"""
Test / Inference Pipeline for Signal DiT V2

Loads a trained checkpoint, preprocesses raw AT2 test data (if needed),
runs DDIM sampling conditioned on lowpass signals, and produces:
  1. Time-domain comparison plots  (generated vs original vs lowpass)
  2. Fourier Amplitude Spectra     (generated vs original, linear + log)
  3. Per-sample and aggregate metrics (MSE, MAE, PGA error, envelope correlation)

Usage:
    python scripts/test.py --test_dir test_data \
                           --checkpoint outputs/best_checkpoint.pt \
                           --output_dir test_results
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import numpy as np
import os
import glob
import argparse
import math

# CRITICAL: Set non-interactive matplotlib backend BEFORE pyplot import
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gen2.model.signal_dit import SignalDiTV2
from gen2.diffusion.noise_schedule import get_noise_schedule
from gen2.diffusion.sampling import generate_broadband
from gen2.evaluation.metrics import compute_metrics
from gen2.evaluation.gof_metrics import evaluate_gof
from scripts.preprocess import preprocess_at2_files, read_at2_file


# get_noise_schedule() -> gen2.diffusion.noise_schedule (imported above)


# ──────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────
def load_model(checkpoint_path, device, use_ema=True):
    """
    Instantiate SignalDiTV2 and load weights from *checkpoint_path*.

    Args:
        checkpoint_path: Path to .pt checkpoint file.
        device: torch device.
        use_ema: If True, prefer EMA weights (smoother predictions).

    Returns:
        model on *device* in eval mode, checkpoint dict.
    """
    print(f"\n{'='*60}")
    print(f"📦 Loading checkpoint: {checkpoint_path}")
    print(f"{'='*60}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Detect whether checkpoint was saved with FrequencySplitPatch
    state_keys = checkpoint.get('model_state_dict', checkpoint.get('ema_model_state_dict', {})).keys()
    use_freq_split = any('patch_proj.broadband_proj' in k for k in state_keys)

    model = SignalDiTV2(
        patch_size=100,
        hidden_dim=384,
        num_encoder_layers=4,
        num_decoder_layers=5,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.0,       # No dropout at inference
        use_rope=True,
        rope_base=10.0,
        stft_n_fft=512,
        stft_hop_length=256,
        metadata_dim=3,
        metadata_hidden_dims=[64, 128, 256],
        use_frequency_split_patch=use_freq_split,
    ).to(device)

    # Choose weight source
    if use_ema and 'ema_model_state_dict' in checkpoint:
        state_dict = checkpoint['ema_model_state_dict']
        print("   Using EMA model weights")
    else:
        state_dict = checkpoint['model_state_dict']
        print("   Using standard model weights")

    # Load with strict=False to handle minor architecture mismatches
    model_state = model.state_dict()
    compatible = {k: v for k, v in state_dict.items()
                  if k in model_state and v.shape == model_state[k].shape}

    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if missing:
        print(f"   ⚠️  Missing keys (re-initialized): {len(missing)}")
    if unexpected:
        print(f"   ⚠️  Unexpected keys (ignored): {len(unexpected)}")

    epoch = checkpoint.get('epoch', '?')
    loss = checkpoint.get('loss', '?')
    print(f"   Checkpoint epoch: {epoch}, loss: {loss}")

    model.eval()
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"   Model parameters: {num_params:.2f}M")
    print(f"{'='*60}\n")

    return model, checkpoint


# generate_broadband() -> gen2.diffusion.sampling (imported above)


# ──────────────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────────────
def plot_signal_comparison(gen_np, orig_np, lowpass_np, sample_rate,
                           metrics_text, title, save_path):
    """
    Three-panel time-domain plot: generated / original / lowpass.
    """
    fig, axes = plt.subplots(3, 1, figsize=(16, 10))
    time = np.arange(len(orig_np)) / sample_rate

    # Generated
    axes[0].plot(time, gen_np, 'b-', linewidth=0.8, alpha=0.8)
    axes[0].set_ylabel('Acceleration', fontsize=11, fontweight='bold')
    axes[0].set_title(f'Generated Broadband — {title}', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)

    # Original
    axes[1].plot(time, orig_np, 'r-', linewidth=0.8, alpha=0.8)
    axes[1].set_ylabel('Acceleration', fontsize=11, fontweight='bold')
    axes[1].set_title('Original Broadband', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)

    # Lowpass
    axes[2].plot(time, lowpass_np, 'g-', linewidth=0.8, alpha=0.8)
    axes[2].set_ylabel('Acceleration', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Time (s)', fontsize=11, fontweight='bold')
    axes[2].set_title('Lowpass Conditioning (<1 Hz)', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)

    fig.text(0.5, 0.01, metrics_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 Signal plot saved: {save_path}")


def plot_fourier_amplitude_spectra(gen_np, orig_np, lowpass_np, sample_rate,
                                    title, save_path):
    """
    Two-panel FAS plot (linear + log scale) with spectral band ratios.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    n = len(orig_np)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    fas_gen = np.abs(np.fft.rfft(gen_np)) * 2.0 / n
    fas_orig = np.abs(np.fft.rfft(orig_np)) * 2.0 / n
    fas_lp = np.abs(np.fft.rfft(lowpass_np)) * 2.0 / n

    # Smooth
    def _smooth(spec, window=15):
        if len(spec) < window:
            return spec
        kernel = np.ones(window) / window
        return np.convolve(spec, kernel, mode='same')

    fas_gen_s = _smooth(fas_gen)
    fas_orig_s = _smooth(fas_orig)
    fas_lp_s = _smooth(fas_lp)

    # Linear scale
    axes[0].plot(freqs, fas_orig_s, 'r-', lw=1.2, alpha=0.8, label='Original')
    axes[0].plot(freqs, fas_gen_s, 'b-', lw=1.2, alpha=0.8, label='Generated')
    axes[0].plot(freqs, fas_lp_s, 'g-', lw=1.0, alpha=0.6, label='Lowpass')
    axes[0].set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Fourier Amplitude', fontsize=11, fontweight='bold')
    axes[0].set_title(f'FAS (Linear) — {title}', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, sample_rate / 2])

    # Log scale
    eps = 1e-12
    axes[1].semilogy(freqs, np.maximum(fas_orig_s, eps), 'r-', lw=1.2, alpha=0.8, label='Original')
    axes[1].semilogy(freqs, np.maximum(fas_gen_s, eps), 'b-', lw=1.2, alpha=0.8, label='Generated')
    axes[1].semilogy(freqs, np.maximum(fas_lp_s, eps), 'g-', lw=1.0, alpha=0.6, label='Lowpass')
    axes[1].set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Fourier Amplitude (log)', fontsize=11, fontweight='bold')
    axes[1].set_title(f'FAS (Log) — {title}', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, which='both')
    axes[1].set_xlim([0, sample_rate / 2])

    # Spectral band ratios
    nyquist = sample_rate / 2.0
    bands = [(0.1, 1.0), (1.0, 5.0), (5.0, 10.0), (10.0, nyquist)]
    labels = []
    for f_lo, f_hi in bands:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if mask.any():
            ratio = np.mean(fas_gen_s[mask]) / (np.mean(fas_orig_s[mask]) + eps)
            labels.append(f'{f_lo:.1f}-{f_hi:.1f} Hz: {ratio:.2f}')
    ratio_text = 'Spectral Ratio (Gen/Orig): ' + ' | '.join(labels)
    fig.text(0.5, 0.01, ratio_text, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📈 FAS plot saved: {save_path}")


# compute_metrics() -> gen2.evaluation.metrics (imported above)


# ──────────────────────────────────────────────────────────────────────
# Main test runner
# ──────────────────────────────────────────────────────────────────────
def run_test(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")

    # ── Step 1: Preprocess if needed ──────────────────────────────────
    if args.already_preprocessed:
        processed_dir = args.test_dir
        print(f"✅ Using pre-processed NPZ files from {processed_dir}")
    else:
        processed_dir = os.path.join(args.output_dir, 'preprocessed')
        print(f"\n🔧 Preprocessing AT2 files from {args.test_dir} ...")
        preprocess_at2_files(args.test_dir, processed_dir)

    npz_paths = sorted(glob.glob(os.path.join(processed_dir, '*.npz')))
    if not npz_paths:
        raise FileNotFoundError(f"No NPZ files found in {processed_dir}")
    print(f"\n📂 Found {len(npz_paths)} test samples\n")

    # ── Step 2: Load model ────────────────────────────────────────────
    model, ckpt = load_model(args.checkpoint, device, use_ema=args.use_ema)
    noise_schedule = get_noise_schedule(num_steps=1000)

    # ── Step 3: Create output dirs ────────────────────────────────────
    signals_dir = os.path.join(args.output_dir, 'signal_plots')
    fas_dir = os.path.join(args.output_dir, 'fas_plots')
    predicted_dir = os.path.join(args.output_dir, 'predicted_signals')
    os.makedirs(signals_dir, exist_ok=True)
    os.makedirs(fas_dir, exist_ok=True)
    os.makedirs(predicted_dir, exist_ok=True)

    # ── Step 4: Inference loop ────────────────────────────────────────
    all_metrics = []
    patch_size = 100

    for idx, npz_path in enumerate(npz_paths):
        fname = os.path.basename(npz_path).replace('_processed.npz', '')
        print(f"\n{'─'*60}")
        print(f"🔬 [{idx+1}/{len(npz_paths)}] {fname}")
        print(f"{'─'*60}")

        # Load NPZ
        data = np.load(npz_path)
        broadband_np = np.array(data['signal_broadband']).squeeze()
        lowpass_np = np.array(data['signal_lowfreq']).squeeze()

        if 'signal_envelope' in data:
            envelope_np = np.array(data['signal_envelope']).squeeze()
        else:
            from scipy.signal import hilbert as _hil
            envelope_np = np.abs(_hil(lowpass_np))

        sample_rate = float(data.get('sampling_rate', 100.0))

        # Truncate to patch-size multiple (and cap length)
        max_length = 50000
        seq_len = min(len(broadband_np), max_length)
        seq_len = (seq_len // patch_size) * patch_size

        broadband_np = broadband_np[:seq_len]
        lowpass_np = lowpass_np[:seq_len]
        envelope_np = envelope_np[:seq_len]

        print(f"   Length: {seq_len} samples ({seq_len / sample_rate:.1f}s), Rate: {sample_rate:.0f} Hz")

        # To tensors
        lowpass_t = torch.tensor(lowpass_np, dtype=torch.float32).unsqueeze(0).to(device)
        envelope_t = torch.tensor(envelope_np, dtype=torch.float32).unsqueeze(0).to(device)

        # Generate
        generated_t, lowpass_denorm_t = generate_broadband(
            model, lowpass_t, envelope_t, noise_schedule, device,
            num_inference_steps=args.ddim_steps,
            normalize=True,
        )

        gen_np = generated_t.squeeze().cpu().numpy()
        lp_denorm_np = lowpass_denorm_t.squeeze().cpu().numpy()

        # Save predicted signal as NPZ file
        pred_npz_path = os.path.join(predicted_dir, f'{fname}_predicted.npz')
        np.savez_compressed(
            pred_npz_path,
            predicted_broadband=gen_np,
            original_broadband=broadband_np,
            lowpass=lp_denorm_np,
            envelope=envelope_np[:seq_len],
            sampling_rate=sample_rate,
        )
        print(f"   💾 Predicted signal saved: {pred_npz_path}")

        # Metrics
        metrics = compute_metrics(gen_np, broadband_np)
        metrics['file'] = fname
        all_metrics.append(metrics)

        print(f"   MSE: {metrics['mse']:.2e}  |  MAE: {metrics['mae']:.2e}  |  "
              f"PGA Error: {metrics['pga_error_pct']:.1f}%  |  Env Corr: {metrics['env_corr']:.3f}")

        metrics_text = (f"MSE: {metrics['mse']:.2e} | MAE: {metrics['mae']:.2e} | "
                        f"PGA Error: {metrics['pga_error_pct']:.1f}% | "
                        f"Env Corr: {metrics['env_corr']:.3f}")

        # Signal comparison plot
        sig_path = os.path.join(signals_dir, f'{fname}_signals.png')
        plot_signal_comparison(gen_np, broadband_np, lp_denorm_np,
                               sample_rate, metrics_text, fname, sig_path)

        # FAS plot
        fas_path = os.path.join(fas_dir, f'{fname}_fas.png')
        plot_fourier_amplitude_spectra(gen_np, broadband_np, lp_denorm_np,
                                        sample_rate, fname, fas_path)

    # ── Step 5: Summary ──────────────────────────────────────────────
    print(f"\n\n{'='*60}")
    print(f"📊 TEST RESULTS SUMMARY ({len(all_metrics)} samples)")
    print(f"{'='*60}")

    avg_mse = np.mean([m['mse'] for m in all_metrics])
    avg_mae = np.mean([m['mae'] for m in all_metrics])
    avg_pga = np.mean([m['pga_error_pct'] for m in all_metrics])
    avg_env = np.mean([m['env_corr'] for m in all_metrics])

    print(f"{'Metric':<25} {'Average':>12}")
    print(f"{'-'*40}")
    print(f"{'MSE':<25} {avg_mse:>12.2e}")
    print(f"{'MAE':<25} {avg_mae:>12.2e}")
    print(f"{'PGA Error (%)':<25} {avg_pga:>12.1f}")
    print(f"{'Envelope Correlation':<25} {avg_env:>12.3f}")

    print(f"\n{'File':<45} {'MSE':>10} {'MAE':>10} {'PGA%':>8} {'EnvCorr':>8}")
    print(f"{'-'*85}")
    for m in all_metrics:
        print(f"{m['file']:<45} {m['mse']:>10.2e} {m['mae']:>10.2e} "
              f"{m['pga_error_pct']:>7.1f}% {m['env_corr']:>8.3f}")

    print(f"\n📁 Results saved to: {os.path.abspath(args.output_dir)}")
    print(f"   Predicted signals: {predicted_dir}/")
    print(f"   Signal plots:      {signals_dir}/")
    print(f"   FAS plots:         {fas_dir}/")
    print(f"{'='*60}")

    # Save metrics to CSV
    csv_path = os.path.join(args.output_dir, 'test_metrics.csv')
    with open(csv_path, 'w') as f:
        f.write('file,mse,mae,pga_gen,pga_orig,pga_error_pct,env_corr\n')
        for m in all_metrics:
            f.write(f"{m['file']},{m['mse']:.6e},{m['mae']:.6e},"
                    f"{m['pga_gen']:.6e},{m['pga_orig']:.6e},"
                    f"{m['pga_error_pct']:.2f},{m['env_corr']:.4f}\n")
    print(f"   Metrics CSV:  {csv_path}")

    # ── Step 6: Goodness-of-Fit evaluation ────────────────────────────
    print(f"\n🔬 Running Goodness-of-Fit evaluation ...")
    gof_result = evaluate_gof(
        predicted_dir=predicted_dir,
        output_dir=args.output_dir,
        f_min=0.0,
        f_max=args.f_max,
    )
    if gof_result:
        print(f"\n{'='*60}")
        print(f"📐 GOF RESULTS")
        print(f"{'='*60}")
        print(f"   FAS GOF (0–{args.f_max:.0f} Hz):  "
              f"{gof_result['overall_fas_mean']:.2f} ± {gof_result['overall_fas_std']:.2f}")
        print(f"   PGA GOF:              "
              f"{gof_result['overall_pga_mean']:.2f} ± {gof_result['overall_pga_std']:.2f}")
        print(f"   GOF plots saved to:   {os.path.join(args.output_dir, 'gof_results')}/")
        print(f"{'='*60}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Test Signal DiT V2 on unseen earthquake data')
    parser.add_argument('--test_dir', type=str, default='test_data',
                        help='Directory with raw AT2 files (or preprocessed NPZ)')
    parser.add_argument('--checkpoint', type=str,
                        default='signal_model_v3/best_checkpoint.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='test_results',
                        help='Directory to save test results')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda / cpu)')
    parser.add_argument('--ddim_steps', type=int, default=50,
                        help='Number of DDIM sampling steps')
    parser.add_argument('--use_ema', action='store_true', default=True,
                        help='Use EMA model weights (recommended)')
    parser.add_argument('--f_max', type=float, default=30.0,
                        help='Upper frequency bound for FAS GOF (Hz)')
    parser.add_argument('--already_preprocessed', action='store_true',
                        default=False,
                        help='Set if test_dir already contains NPZ files')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_test(args)
