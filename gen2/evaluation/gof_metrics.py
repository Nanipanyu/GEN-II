#!/usr/bin/env python3
"""
Goodness-of-Fit (GOF) metrics for seismic signal evaluation.

Converted from MATLAB:
  - gof_FAS_USED.m  → FAS GOF (Fourier Amplitude Spectrum comparison)
  - gof_for_ims.m   → PGA GOF (Peak Ground Acceleration comparison)

The core scoring formula (Anderson 2004-style):
    score_i = 10 * exp( -((rec_i - sim_i) / min(rec_i, sim_i))^2 )

Score interpretation:
    8-10  : Excellent fit
    6-8   : Good fit
    4-6   : Fair fit
    0-4   : Poor fit

Usage (standalone):
    python gof_metrics.py --pred_dir test_results/predicted_signals \
                          --output_dir test_results/gof_results

Usage (integrated): called automatically from test_model.py
"""

import numpy as np
import os
import glob
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────
# Core GOF score (mirrors the MATLAB formula exactly)
# ──────────────────────────────────────────────────────────────────────
def gof_score_pointwise(rec, sim):
    """
    Compute per-point Anderson-style GOF score.

    Formula:  score_i = 10 * exp( -((rec_i - sim_i) / min(rec_i, sim_i))^2 )

    Args:
        rec: 1-D array of recorded (reference) values (must be > 0)
        sim: 1-D array of simulated (predicted) values (must be > 0)

    Returns:
        scores: 1-D array of GOF scores in [0, 10]
    """
    rec = np.asarray(rec, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)

    # Clamp to small positive to avoid division by zero
    eps = 1e-30
    rec_safe = np.maximum(np.abs(rec), eps)
    sim_safe = np.maximum(np.abs(sim), eps)

    min_val = np.minimum(rec_safe, sim_safe)
    diff = rec_safe - sim_safe

    scores = 10.0 * np.exp(-((diff / min_val) ** 2))
    return scores


# ──────────────────────────────────────────────────────────────────────
# FAS GOF  (converted from gof_FAS_USED.m)
# ──────────────────────────────────────────────────────────────────────
def compute_fas(signal_data, sample_rate):
    """
    Compute the Fourier Amplitude Spectrum of a 1-D signal.

    Returns:
        freqs: frequency array (Hz)
        fas: amplitude spectrum (single-sided, normalised)
    """
    n = len(signal_data)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    fas = np.abs(np.fft.rfft(signal_data)) * 2.0 / n
    return freqs, fas


def gof_fas(rec_signal, sim_signal, sample_rate,
            f_min=0.0, f_max=30.0, f_step=0.01):
    """
    FAS Goodness-of-Fit score (converted from gof_FAS_USED.m).

    Computes the FAS of both signals, interpolates onto a common
    frequency grid in [f_min, f_max], then evaluates the point-wise
    Anderson GOF score.

    Args:
        rec_signal: 1-D array — recorded (original) broadband signal
        sim_signal: 1-D array — simulated (generated) broadband signal
        sample_rate: sampling rate in Hz
        f_min: lower frequency bound (Hz), default 0 Hz
        f_max: upper frequency bound (Hz), default 30 Hz
        f_step: frequency interpolation step (Hz)

    Returns:
        dict with keys:
            'mean_score'    – mean GOF score across frequencies
            'std_score'     – std of GOF scores
            'scores'        – per-frequency GOF scores
            'freqs'         – common frequency grid
            'fas_rec'       – interpolated FAS of recorded signal
            'fas_sim'       – interpolated FAS of simulated signal
    """
    # Compute FAS for both signals
    freqs_rec, fas_rec = compute_fas(rec_signal, sample_rate)
    freqs_sim, fas_sim = compute_fas(sim_signal, sample_rate)

    # Clamp f_max to Nyquist
    nyquist = sample_rate / 2.0
    f_max = min(f_max, nyquist - f_step)

    # Common frequency grid (matches MATLAB: f1 = f_min:f_step:f_max)
    f_common = np.arange(f_min, f_max + f_step / 2, f_step)
    # Exclude DC (0 Hz) to avoid divide-by-zero in GOF formula
    f_common = f_common[f_common > 0]

    # Interpolate FAS onto the common grid
    fas_rec_interp = np.interp(f_common, freqs_rec, fas_rec)
    fas_sim_interp = np.interp(f_common, freqs_sim, fas_sim)

    # Compute GOF scores
    scores = gof_score_pointwise(fas_rec_interp, fas_sim_interp)

    return {
        'mean_score': float(np.mean(scores)),
        'std_score': float(np.std(scores)),
        'scores': scores,
        'freqs': f_common,
        'fas_rec': fas_rec_interp,
        'fas_sim': fas_sim_interp,
    }


# ──────────────────────────────────────────────────────────────────────
# PGA GOF  (converted from gof_for_ims.m)
# ──────────────────────────────────────────────────────────────────────
def gof_pga(rec_pga, sim_pga):
    """
    PGA Goodness-of-Fit for a single sample pair.

    Uses the same Anderson formula:
        score = 10 * exp( -((rec - sim) / min(rec, sim))^2 )

    Args:
        rec_pga: scalar — PGA of the recorded (original) signal
        sim_pga: scalar — PGA of the simulated (generated) signal

    Returns:
        float — GOF score in [0, 10]
    """
    eps = 1e-30
    rec_safe = max(abs(rec_pga), eps)
    sim_safe = max(abs(sim_pga), eps)
    min_val = min(rec_safe, sim_safe)
    diff = rec_safe - sim_safe
    score = 10.0 * np.exp(-((diff / min_val) ** 2))
    return float(score)


def gof_pga_batch(rec_pga_list, sim_pga_list):
    """
    PGA Goodness-of-Fit across multiple samples (mirrors gof_for_ims.m).

    Args:
        rec_pga_list: list/array of recorded PGA values
        sim_pga_list: list/array of simulated PGA values

    Returns:
        dict with keys:
            'mean_score'  – mean GOF across all samples
            'std_score'   – std of GOF scores
            'scores'      – per-sample GOF scores
    """
    scores = np.array([gof_pga(r, s)
                       for r, s in zip(rec_pga_list, sim_pga_list)])
    return {
        'mean_score': float(np.mean(scores)),
        'std_score': float(np.std(scores)),
        'scores': scores,
    }


# ──────────────────────────────────────────────────────────────────────
# Plotting (mirrors the MATLAB errorbar + yline style)
# ──────────────────────────────────────────────────────────────────────
def plot_gof_fas_results(per_sample_results, sample_names, save_path):
    """
    Plot FAS GOF scores with error bars (mean ± std) for each sample.
    Adds horizontal reference lines at GOF = 4, 6, 8.
    """
    means = [r['mean_score'] for r in per_sample_results]
    stds = [r['std_score'] for r in per_sample_results]
    x = np.arange(1, len(means) + 1)

    fig, ax = plt.subplots(figsize=(max(10, len(means) * 0.8), 6))

    ax.errorbar(x, means, yerr=stds, fmt='s', markersize=10,
                markeredgecolor='black', markerfacecolor='#e74c3c',
                ecolor='#555555', elinewidth=1.5, capsize=4,
                label='FAS GOF (mean ± std)')

    # Reference lines (poor / fair / good / excellent)
    for y_val, label, color in [(4, 'Poor / Fair', '#3498db'),
                                 (6, 'Fair / Good', '#2ecc71'),
                                 (8, 'Good / Excellent', '#f39c12')]:
        ax.axhline(y=y_val, linestyle='--', linewidth=1.5,
                   color=color, alpha=0.7, label=f'GOF = {y_val} ({label})')

    ax.set_ylim(0, 11)
    ax.set_xlim(0.5, len(means) + 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([_truncate_name(n) for n in sample_names],
                       rotation=45, ha='right', fontsize=9)
    ax.set_xlabel('Sample', fontsize=12, fontweight='bold')
    ax.set_ylabel('GOF Score', fontsize=12, fontweight='bold')
    ax.set_title('FAS Goodness-of-Fit (0–30 Hz)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 FAS GOF plot saved: {save_path}")


def plot_gof_pga_results(pga_result, sample_names, save_path):
    """
    Plot PGA GOF scores with error bars for each sample.
    """
    scores = pga_result['scores']
    x = np.arange(1, len(scores) + 1)

    fig, ax = plt.subplots(figsize=(max(10, len(scores) * 0.8), 6))

    ax.bar(x, scores, color='#e74c3c', edgecolor='black', width=0.6,
           label='PGA GOF Score')

    # Reference lines
    for y_val, label, color in [(4, 'Poor / Fair', '#3498db'),
                                 (6, 'Fair / Good', '#2ecc71'),
                                 (8, 'Good / Excellent', '#f39c12')]:
        ax.axhline(y=y_val, linestyle='--', linewidth=1.5,
                   color=color, alpha=0.7, label=f'GOF = {y_val} ({label})')

    ax.set_ylim(0, 11)
    ax.set_xlim(0.5, len(scores) + 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([_truncate_name(n) for n in sample_names],
                       rotation=45, ha='right', fontsize=9)
    ax.set_xlabel('Sample', fontsize=12, fontweight='bold')
    ax.set_ylabel('GOF Score', fontsize=12, fontweight='bold')
    ax.set_title('PGA Goodness-of-Fit', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')

    # Add score text on top of each bar
    for xi, score in zip(x, scores):
        ax.text(xi, score + 0.2, f'{score:.1f}', ha='center',
                va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 PGA GOF plot saved: {save_path}")


def plot_gof_combined_summary(fas_results, pga_result, sample_names, save_path):
    """
    Combined 2-panel plot: FAS GOF (top) and PGA GOF (bottom).
    """
    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(sample_names) * 0.8), 10))

    x = np.arange(1, len(sample_names) + 1)

    # ── FAS GOF (top panel) ──
    fas_means = [r['mean_score'] for r in fas_results]
    fas_stds = [r['std_score'] for r in fas_results]

    axes[0].errorbar(x, fas_means, yerr=fas_stds, fmt='s', markersize=10,
                     markeredgecolor='black', markerfacecolor='#e74c3c',
                     ecolor='#555555', elinewidth=1.5, capsize=4)
    for y_val, color in [(4, '#3498db'), (6, '#2ecc71'), (8, '#f39c12')]:
        axes[0].axhline(y=y_val, linestyle='--', linewidth=1.5,
                        color=color, alpha=0.7)
    axes[0].set_ylim(0, 11)
    axes[0].set_xlim(0.5, len(fas_means) + 0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([_truncate_name(n) for n in sample_names],
                            rotation=45, ha='right', fontsize=9)
    axes[0].set_ylabel('GOF Score', fontsize=12, fontweight='bold')
    axes[0].set_title('FAS Goodness-of-Fit (0–30 Hz)', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # ── PGA GOF (bottom panel) ──
    pga_scores = pga_result['scores']

    axes[1].bar(x, pga_scores, color='#e74c3c', edgecolor='black', width=0.6)
    for y_val, color in [(4, '#3498db'), (6, '#2ecc71'), (8, '#f39c12')]:
        axes[1].axhline(y=y_val, linestyle='--', linewidth=1.5,
                        color=color, alpha=0.7)
    axes[1].set_ylim(0, 11)
    axes[1].set_xlim(0.5, len(pga_scores) + 0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([_truncate_name(n) for n in sample_names],
                            rotation=45, ha='right', fontsize=9)
    axes[1].set_xlabel('Sample', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('GOF Score', fontsize=12, fontweight='bold')
    axes[1].set_title('PGA Goodness-of-Fit', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    for xi, score in zip(x, pga_scores):
        axes[1].text(xi, score + 0.2, f'{score:.1f}', ha='center',
                     va='bottom', fontsize=9, fontweight='bold')

    # Summary annotation
    overall_fas = np.mean(fas_means)
    overall_pga = pga_result['mean_score']
    summary_text = (f"Overall FAS GOF: {overall_fas:.2f} ± {np.mean(fas_stds):.2f}  |  "
                    f"Overall PGA GOF: {overall_pga:.2f} ± {pga_result['std_score']:.2f}")
    fig.text(0.5, 0.01, summary_text, ha='center', fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 Combined GOF summary saved: {save_path}")


def _truncate_name(name, max_len=25):
    """Truncate long file names for axis labels."""
    if len(name) > max_len:
        return name[:max_len - 3] + '...'
    return name


# ──────────────────────────────────────────────────────────────────────
# Evaluate all predicted signals in a directory
# ──────────────────────────────────────────────────────────────────────
def evaluate_gof(predicted_dir, output_dir, f_min=0.0, f_max=30.0):
    """
    Run FAS GOF and PGA GOF on all predicted signal NPZ files.

    Expected NPZ fields:
        - predicted_broadband
        - original_broadband
        - sampling_rate

    Args:
        predicted_dir: directory with *_predicted.npz files
        output_dir: directory to save GOF results and plots
        f_min: lower frequency bound for FAS GOF
        f_max: upper frequency bound for FAS GOF

    Returns:
        dict with 'fas_results', 'pga_result', 'sample_names'
    """
    gof_dir = os.path.join(output_dir, 'gof_results')
    os.makedirs(gof_dir, exist_ok=True)

    npz_files = sorted(glob.glob(os.path.join(predicted_dir, '*_predicted.npz')))
    if not npz_files:
        print(f"❌ No predicted NPZ files found in {predicted_dir}")
        return None

    print(f"\n{'='*60}")
    print(f"📐 Goodness-of-Fit Evaluation ({len(npz_files)} samples)")
    print(f"   FAS frequency range: {f_min}–{f_max} Hz")
    print(f"{'='*60}")

    sample_names = []
    fas_results = []
    rec_pga_list = []
    sim_pga_list = []

    for npz_path in npz_files:
        data = np.load(npz_path)
        fname = os.path.basename(npz_path).replace('_predicted.npz', '')
        sample_names.append(fname)

        gen_signal = data['predicted_broadband']
        orig_signal = data['original_broadband']
        sample_rate = float(data.get('sampling_rate', 100.0))

        # ── FAS GOF ──
        fas_res = gof_fas(orig_signal, gen_signal, sample_rate,
                          f_min=f_min, f_max=f_max)
        fas_results.append(fas_res)

        # ── PGA ──
        pga_orig = float(np.max(np.abs(orig_signal)))
        pga_gen = float(np.max(np.abs(gen_signal)))
        rec_pga_list.append(pga_orig)
        sim_pga_list.append(pga_gen)

        print(f"   {fname:40s}  FAS GOF: {fas_res['mean_score']:5.2f} ± {fas_res['std_score']:5.2f}  |  "
              f"PGA rec: {pga_orig:.4e}  sim: {pga_gen:.4e}")

    # ── PGA GOF (batch) ──
    pga_result = gof_pga_batch(rec_pga_list, sim_pga_list)

    # ── Print summary ──
    overall_fas = np.mean([r['mean_score'] for r in fas_results])
    overall_fas_std = np.mean([r['std_score'] for r in fas_results])

    print(f"\n{'─'*60}")
    print(f"📊 GOF Summary:")
    print(f"   FAS GOF (0–{f_max:.0f} Hz):  {overall_fas:.2f} ± {overall_fas_std:.2f}")
    print(f"   PGA GOF:              {pga_result['mean_score']:.2f} ± {pga_result['std_score']:.2f}")
    print(f"{'─'*60}")

    # ── Plots ──
    plot_gof_fas_results(fas_results, sample_names,
                         os.path.join(gof_dir, 'gof_fas_scores.png'))
    plot_gof_pga_results(pga_result, sample_names,
                         os.path.join(gof_dir, 'gof_pga_scores.png'))
    plot_gof_combined_summary(fas_results, pga_result, sample_names,
                              os.path.join(gof_dir, 'gof_combined_summary.png'))

    # ── Save CSV ──
    csv_path = os.path.join(gof_dir, 'gof_scores.csv')
    with open(csv_path, 'w') as f:
        f.write('sample,fas_gof_mean,fas_gof_std,pga_orig,pga_gen,pga_gof\n')
        for i, name in enumerate(sample_names):
            f.write(f"{name},"
                    f"{fas_results[i]['mean_score']:.4f},"
                    f"{fas_results[i]['std_score']:.4f},"
                    f"{rec_pga_list[i]:.6e},"
                    f"{sim_pga_list[i]:.6e},"
                    f"{pga_result['scores'][i]:.4f}\n")
        # Overall row
        f.write(f"OVERALL,{overall_fas:.4f},{overall_fas_std:.4f},"
                f",,{pga_result['mean_score']:.4f}\n")
    print(f"   📄 GOF scores CSV: {csv_path}")

    return {
        'fas_results': fas_results,
        'pga_result': pga_result,
        'sample_names': sample_names,
        'overall_fas_mean': overall_fas,
        'overall_fas_std': overall_fas_std,
        'overall_pga_mean': pga_result['mean_score'],
        'overall_pga_std': pga_result['std_score'],
    }


# ──────────────────────────────────────────────────────────────────────
# Standalone CLI
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Compute FAS and PGA Goodness-of-Fit scores')
    parser.add_argument('--pred_dir', type=str,
                        default='test_results/predicted_signals',
                        help='Directory with *_predicted.npz files')
    parser.add_argument('--output_dir', type=str,
                        default='test_results',
                        help='Directory to save GOF results')
    parser.add_argument('--f_min', type=float, default=0.0,
                        help='Lower frequency bound for FAS GOF (Hz)')
    parser.add_argument('--f_max', type=float, default=30.0,
                        help='Upper frequency bound for FAS GOF (Hz)')
    args = parser.parse_args()

    evaluate_gof(args.pred_dir, args.output_dir,
                 f_min=args.f_min, f_max=args.f_max)


if __name__ == '__main__':
    main()
