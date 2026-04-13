"""
Training Script for Signal Diffusion Transformer V2 - Simplified

New architecture with:
- RoPE and packed attention for variable-length sequences
- Spectral ControlNet for frequency-domain conditioning  
- Standard Gaussian diffusion (NO log-space)
- NO normalization (works with raw signals)
- NO metadata conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from collections import OrderedDict
import os
import time
import argparse
import numpy as np
import math

# CRITICAL FIX: Set matplotlib backend BEFORE pyplot import to avoid tkinter threading errors in DataLoader workers
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import matplotlib.pyplot as plt
import warnings
from pathlib import Path

from signal_dit_v2 import SignalDiTV2
from signal_datasets_v2 import EarthquakeSignalDatasetV2, create_dataloader_v2
from signal_config_v2 import CONFIG_V2, get_config
import glob

warnings.filterwarnings("ignore")


def get_noise_schedule(num_steps=1000, beta_start=0.0001, beta_end=0.02):
    """
    Create linear noise schedule for standard DDPM diffusion.
    
    Args:
        num_steps: Number of diffusion timesteps
        beta_start: Starting noise level
        beta_end: Ending noise level
    
    Returns:
        dict with alpha, alpha_cumprod, sqrt_alpha_cumprod, sqrt_one_minus_alpha_cumprod, SNR
    """
    betas = torch.linspace(beta_start, beta_end, num_steps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    
    # Compute SNR (Signal-to-Noise Ratio) for loss weighting
    # SNR = alpha_cumprod / (1 - alpha_cumprod)
    snr = alphas_cumprod / (1.0 - alphas_cumprod)
    
    return {
        'betas': betas,
        'alphas': alphas,
        'alphas_cumprod': alphas_cumprod,
        'sqrt_alphas_cumprod': sqrt_alphas_cumprod,
        'sqrt_one_minus_alphas_cumprod': sqrt_one_minus_alphas_cumprod,
        'snr': snr,
    }


def compute_dataset_statistics(signal_paths, max_samples=100):
    """
    Compute mean and std of signals AND envelopes for proper normalization.
    
    Args:
        signal_paths: List of paths to signal files
        max_samples: Maximum number of samples to use for statistics
    
    Returns:
        dict with signal_mean, signal_std, envelope_mean, envelope_std
    """
    print("📊 Computing dataset statistics for normalization...")
    from scipy.signal import hilbert
    
    signal_values = []
    envelope_values = []
    
    for i, path in enumerate(signal_paths[:max_samples]):
        try:
            data = np.load(path)
            
            # CRITICAL FIX: NPZ files contain RAW signals, not normalized!
            # dynamic_preprocessing.py saves signal_broadband as RAW signal already
            # Don't multiply by PGA - that creates wrong statistics!
            if 'signal_broadband' in data:
                signal_denorm = data['signal_broadband']  # Already RAW
            elif 'signal_normalized' in data:
                # Legacy format (if any old data exists)
                signal_denorm = data['signal_normalized']
            else:
                continue
            
            # Compute envelope
            try:
                analytic = hilbert(signal_denorm)
                envelope = np.abs(analytic)
            except:
                envelope = np.abs(signal_denorm)
            
            signal_values.append(signal_denorm)
            envelope_values.append(envelope)
            
        except Exception as e:
            print(f"Error loading {path}: {e}")
    
    if not signal_values:
        print("Warning: No valid signals found, using default statistics")
        return {'signal_mean': 0.0, 'signal_std': 1.0, 'envelope_mean': 0.0, 'envelope_std': 1.0}
    
    # Signal statistics
    all_signals = np.concatenate(signal_values)
    signal_mean = float(np.mean(all_signals))
    signal_std = float(np.std(all_signals))
    
    # Envelope statistics (always positive, different distribution!)
    all_envelopes = np.concatenate(envelope_values)
    envelope_mean = float(np.mean(all_envelopes))
    envelope_std = float(np.std(all_envelopes))
    
    print(f"   Signal - Mean: {signal_mean:.6f}, Std: {signal_std:.6f}")
    print(f"   Signal - Range: [{np.min(all_signals):.6f}, {np.max(all_signals):.6f}]")
    print(f"   Envelope - Mean: {envelope_mean:.6f}, Std: {envelope_std:.6f}")
    print(f"   Envelope - Range: [{np.min(all_envelopes):.6f}, {np.max(all_envelopes):.6f}]")
    
    return {
        'signal_mean': signal_mean,
        'signal_std': signal_std,
        'envelope_mean': envelope_mean,
        'envelope_std': envelope_std
    }


def compute_snr_weights(snr, loss_type='min_snr', min_snr_gamma=5.0):
    """
    Compute loss weights based on SNR to prevent gradient explosion.
    
    Args:
        snr: Signal-to-Noise Ratio tensor [num_timesteps]
        loss_type: Type of SNR weighting ('min_snr', 'truncated_snr', 'uniform')
        min_snr_gamma: Gamma parameter for min-SNR weighting (default: 5.0)
    
    Returns:
        weights: Loss weights [num_timesteps]
    """
    if loss_type == 'min_snr':
        # Min-SNR weighting: https://arxiv.org/abs/2303.09556
        # Prevents large gradients at low noise levels
        weights = torch.minimum(snr, torch.ones_like(snr) * min_snr_gamma)
    elif loss_type == 'truncated_snr':
        # Truncated SNR: clip both high and low SNR
        weights = torch.clamp(snr, min=0.1, max=min_snr_gamma)
    else:  # uniform
        weights = torch.ones_like(snr)
    
    return weights


def compute_loss_with_weighting(
    predicted_noise,
    target_noise,
    snr_weights,
    timesteps,
    use_l1=False
):
    """
    Compute weighted diffusion loss with SNR weighting.
    
    Args:
        predicted_noise: Model predicted noise [batch, seq_len]
        target_noise: Ground truth noise [batch, seq_len]
        snr_weights: SNR-based weights [num_timesteps]
        timesteps: Timestep indices [batch]
        use_l1: Use L1 loss instead of MSE
    
    Returns:
        weighted_loss: Scalar loss value
    """
    # Get weights for this batch
    batch_weights = snr_weights[timesteps].view(-1, 1)  # [batch, 1]
    
    # Compute per-sample loss
    if use_l1:
        sample_losses = torch.abs(predicted_noise - target_noise).mean(dim=1, keepdim=True)
    else:
        sample_losses = ((predicted_noise - target_noise) ** 2).mean(dim=1, keepdim=True)
    
    # Apply SNR weights
    weighted_loss = (sample_losses * batch_weights).mean()
    
    return weighted_loss


def monitor_gradients(model, max_norm=10.0):
    """
    Monitor gradient statistics for debugging.
    
    Args:
        model: PyTorch model
        max_norm: Maximum gradient norm threshold
    
    Returns:
        dict with gradient statistics
    """
    total_norm = 0.0
    max_grad = 0.0
    grad_count = 0
    
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            # Ensure tensor is on CPU before calling .item() to avoid synchronization issues
            param_norm_val = param_norm.detach().cpu().item() if hasattr(param_norm, 'item') else float(param_norm)
            total_norm += param_norm_val ** 2
            max_grad = max(max_grad, param_norm_val)
            grad_count += 1
    
    total_norm = total_norm ** 0.5
    
    return {
        'total_norm': total_norm,
        'max_grad': max_grad,
        'avg_grad': total_norm / max(grad_count, 1),
        'exploded': total_norm > max_norm
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Train Signal DiT V2')
    parser.add_argument('--data_dir', type=str, default='data_prep_acc/processed_dynamic',
                        help='Directory containing processed signal files')
    parser.add_argument('--output_dir', type=str, default='signal_model_v3',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--epochs', type=int, default=400,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size (number of packed batches)')
    parser.add_argument('--pack_size', type=int, default=2,
                        help='Number of sequences to pack together')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (optimized for 2000+ samples)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of dataloader workers (increased for GPU)')
    parser.add_argument('--multi_gpu', action='store_true', default=True,
                        help='Use multiple GPUs if available (DataParallel)')
    parser.add_argument('--mixed_precision', action='store_true', default=True,
                        help='Use mixed precision training (FP16) for faster GPU training')
    parser.add_argument('--normalize', action='store_true', default=True,
                        help='Normalize signals to target std (STRONGLY RECOMMENDED - keeps diffusion numerically stable)')
    # Force multi_gpu and normalize to always be True
    setattr(parser, 'multi_gpu', True)
    setattr(parser, 'normalize', True)
    parser.add_argument('--target_std', type=float, default=1.0,
                        help='Target standard deviation for normalized signals')
    parser.add_argument('--loss_type', type=str, default='truncated_snr',
                        choices=['min_snr', 'truncated_snr', 'uniform'],
                        help='Loss weighting strategy for stable gradients (truncated_snr recommended)')
    parser.add_argument('--min_snr_gamma', type=float, default=10.0,
                        help='Gamma parameter for min-SNR loss weighting (increased for better learning)')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping threshold')
    parser.add_argument('--use_l1_loss', action='store_true', default=False,
                        help='Use L1 loss instead of MSE (more robust)')
    parser.add_argument('--envelope_loss_weight', type=float, default=0.5,
                        help='Weight for envelope loss (0.0-1.0, default: 0.5, reaches full weight at epoch 30)')
    parser.add_argument('--x0_loss_weight', type=float, default=1.0,
                        help='Weight for x0 reconstruction loss in original scale (default: 1.0)')
    parser.add_argument('--stft_loss_weight', type=float, default=0.5,
                        help='Weight for multi-resolution STFT loss (default: 0.5)')
    parser.add_argument('--hp_loss_weight', type=float, default=0.3,
                        help='Weight for high-pass residual loss (default: 0.3)')
    parser.add_argument('--if_loss_weight', type=float, default=0.15,
                        help='Weight for instantaneous-frequency regularizer (default: 0.15)')
    parser.add_argument('--if_loss_start_epoch', type=int, default=50,
                        help='Start computing IF loss after this epoch (default: 50)')
    parser.add_argument('--if_loss_every_n_batches', type=int, default=5,
                        help='Compute IF loss every N batches when enabled (default: 5)')
    parser.add_argument('--x0_t_threshold_ratio', type=float, default=0.6,
                        help='Fraction of timesteps where x0/spectral losses are active (default: 0.6)')
    parser.add_argument('--self_condition_prob', type=float, default=0.5,
                        help='Probability of using detached self-conditioning during training (default: 0.5)')
    parser.add_argument('--use_frequency_split_patch', action='store_true',
                        help='Enable dual-branch patch projection (broadband + HP residual). Best for from-scratch runs.')
    parser.add_argument('--log_timing_every', type=int, default=20,
                        help='Print timing breakdown every N batches (0 disables timing logs).')
    
    return parser.parse_args()


@torch.no_grad()
def update_ema(ema_model, model, decay=0.999):
    """Update Exponential Moving Average model - handles DataParallel"""
    # Handle DataParallel wrapper
    model_to_use = model.module if isinstance(model, nn.DataParallel) else model
    ema_model_to_use = ema_model.module if isinstance(ema_model, nn.DataParallel) else ema_model
    
    ema_params = OrderedDict(ema_model_to_use.named_parameters())
    model_params = OrderedDict(model_to_use.named_parameters())
    
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def plot_signals_v2(
    generated,
    lowpass,
    original=None,
    save_path='samples.png',
    n_samples=4,
    sample_rate=100.0,
    actual_length=None
):
    """
    Plot generated signals in ORIGINAL scale (no log-space conversion needed).
    
    Args:
        generated: Generated signals in ORIGINAL scale [batch, seq_len]
        lowpass: Lowpass conditioning in ORIGINAL scale [batch, seq_len]
        original: Original signals in ORIGINAL scale (optional) [batch, seq_len]
        save_path: Path to save figure
        n_samples: Number of samples to plot
        sample_rate: Sampling rate
        actual_length: Actual length (excluding padding)
    """
    # DEBUG: Print value ranges
    print(f"\nDEBUG - generated stats:")
    print(f"  Shape: {generated.shape}")
    print(f"  Range: [{generated.min().item():.6f}, {generated.max().item():.6f}]")
    print(f"  Mean: {generated.mean().item():.6f}, Std: {generated.std().item():.6f}")
    
    print(f"DEBUG - lowpass stats:")
    print(f"  Range: [{lowpass.min().item():.6f}, {lowpass.max().item():.6f}]")
    print(f"  Mean: {lowpass.mean().item():.6f}")
    
    if original is not None:
        print(f"DEBUG - original stats:")
        print(f"  Range: [{original.min().item():.6f}, {original.max().item():.6f}]")
        print(f"  Mean: {original.mean().item():.6f}")
    
    n_cols = 3 if original is not None else 2
    fig, axes = plt.subplots(n_samples, n_cols, figsize=(15 if n_cols == 2 else 20, 3*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(min(n_samples, generated.shape[0])):
        # Only plot up to actual_length to avoid padding artifacts
        if actual_length is not None:
            plot_len = actual_length
        else:
            plot_len = generated.shape[1]
        
        seq_len = plot_len
        time_axis = np.arange(seq_len) / sample_rate
        
        # Generated broadband
        axes[i, 0].plot(time_axis, generated[i, :plot_len].cpu().numpy(), 'b-', linewidth=0.5, alpha=0.8)
        axes[i, 0].set_title(f'Generated Broadband {i+1}')
        axes[i, 0].set_xlabel('Time (s)')
        axes[i, 0].set_ylabel('Acceleration')
        axes[i, 0].grid(True, alpha=0.3)
        
        col_idx = 1
        
        # Original broadband if provided
        if original is not None:
            axes[i, 1].plot(time_axis, original[i, :plot_len].cpu().numpy(), 'g-', linewidth=0.8)
            axes[i, 1].set_title(f'Original Broadband {i+1}')
            axes[i, 1].set_xlabel('Time (s)')
            axes[i, 1].set_ylabel('Acceleration')
            axes[i, 1].grid(True, alpha=0.3)
            col_idx = 2
        
        # Lowpass conditioning
        axes[i, col_idx].plot(time_axis, lowpass[i, :plot_len].cpu().numpy(), 'r-', linewidth=0.8)
        axes[i, col_idx].set_title(f'Lowpass Conditioning {i+1}')
        axes[i, col_idx].set_xlabel('Time (s)')
        axes[i, col_idx].set_ylabel('Acceleration')
        axes[i, col_idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {save_path}")


def plot_fourier_amplitude_spectra(
    generated_np,
    original_np,
    lowpass_np,
    save_path,
    sample_rate=100.0,
    sample_idx=0
):
    """
    Plot Fourier Amplitude Spectra (FAS) comparing generated, original, and lowpass signals.
    Useful for checking high-frequency preservation and frequency mapping quality.
    
    Args:
        generated_np: Generated signal numpy array [seq_len]
        original_np: Original broadband signal numpy array [seq_len]
        lowpass_np: Lowpass conditioning signal numpy array [seq_len]
        save_path: Path to save the plot
        sample_rate: Sampling rate in Hz
        sample_idx: Sample index for title labeling
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    n = len(original_np)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    
    # Compute FFT magnitudes (single-sided amplitude spectrum)
    fas_original = np.abs(np.fft.rfft(original_np)) * 2.0 / n
    fas_generated = np.abs(np.fft.rfft(generated_np)) * 2.0 / n
    fas_lowpass = np.abs(np.fft.rfft(lowpass_np)) * 2.0 / n
    
    # Smooth spectra with a moving average for cleaner visualization
    def smooth_spectrum(spec, window=11):
        if len(spec) < window:
            return spec
        kernel = np.ones(window) / window
        return np.convolve(spec, kernel, mode='same')
    
    fas_original_smooth = smooth_spectrum(fas_original, window=15)
    fas_generated_smooth = smooth_spectrum(fas_generated, window=15)
    fas_lowpass_smooth = smooth_spectrum(fas_lowpass, window=15)
    
    # --- Plot 1: Linear-scale FAS ---
    axes[0].plot(freqs, fas_original_smooth, 'r-', linewidth=1.2, alpha=0.8, label='Original Broadband')
    axes[0].plot(freqs, fas_generated_smooth, 'b-', linewidth=1.2, alpha=0.8, label='Generated')
    axes[0].plot(freqs, fas_lowpass_smooth, 'g-', linewidth=1.0, alpha=0.6, label='Lowpass (conditioning)')
    axes[0].set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Fourier Amplitude', fontsize=11, fontweight='bold')
    axes[0].set_title(f'Fourier Amplitude Spectrum - Sample {sample_idx + 1} (Linear Scale)', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, sample_rate / 2])
    
    # --- Plot 2: Log-scale FAS ---
    # Replace zeros with small value for log
    eps = 1e-12
    axes[1].semilogy(freqs, np.maximum(fas_original_smooth, eps), 'r-', linewidth=1.2, alpha=0.8, label='Original Broadband')
    axes[1].semilogy(freqs, np.maximum(fas_generated_smooth, eps), 'b-', linewidth=1.2, alpha=0.8, label='Generated')
    axes[1].semilogy(freqs, np.maximum(fas_lowpass_smooth, eps), 'g-', linewidth=1.0, alpha=0.6, label='Lowpass (conditioning)')
    axes[1].set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Fourier Amplitude (log)', fontsize=11, fontweight='bold')
    axes[1].set_title(f'Fourier Amplitude Spectrum - Sample {sample_idx + 1} (Log Scale)', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, which='both')
    axes[1].set_xlim([0, sample_rate / 2])
    
    # Add spectral ratio annotation
    # Compute ratio of generated/original in frequency bands
    nyquist = sample_rate / 2.0
    bands = [(0.1, 1.0), (1.0, 5.0), (5.0, 10.0), (10.0, nyquist)]
    band_labels = []
    for f_low, f_high in bands:
        mask = (freqs >= f_low) & (freqs < f_high)
        if mask.any():
            ratio = np.mean(fas_generated_smooth[mask]) / (np.mean(fas_original_smooth[mask]) + eps)
            band_labels.append(f'{f_low:.1f}-{f_high:.1f} Hz: ratio={ratio:.2f}')
    
    ratio_text = 'Spectral Ratio (Gen/Orig): ' + ' | '.join(band_labels)
    fig.text(0.5, 0.01, ratio_text, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  FAS plot saved: {save_path}")


def compute_envelope_torch(x, window_size=200):
    """Compute envelope using moving RMS with longer window for stability"""
    x_squared = x ** 2
    # Use 1D convolution for moving average
    kernel = torch.ones(1, 1, window_size, device=x.device) / window_size
    # Pad to maintain length
    x_padded = torch.nn.functional.pad(x_squared.unsqueeze(1), (window_size//2, window_size//2), mode='reflect')
    rms = torch.nn.functional.conv1d(x_padded, kernel)
    envelope = torch.sqrt(rms.squeeze(1) + 1e-8)
    return envelope


def compute_relative_envelope_loss(pred_envelope, target_envelope, epsilon=1e-8):
    """Compute relative envelope loss (ratio-based, scale-invariant)
    
    Uses mean+std normalization for better stability than max normalization.
    Focuses on envelope shape matching rather than absolute amplitude.
    """
    # Normalize both envelopes using mean and std (more stable than max)
    pred_mean = pred_envelope.mean(dim=-1, keepdim=True)
    pred_std = pred_envelope.std(dim=-1, keepdim=True) + epsilon
    pred_norm = (pred_envelope - pred_mean) / pred_std
    
    target_mean = target_envelope.mean(dim=-1, keepdim=True) 
    target_std = target_envelope.std(dim=-1, keepdim=True) + epsilon
    target_norm = (target_envelope - target_mean) / target_std
    
    # MSE on normalized envelopes
    mse_loss = torch.nn.functional.mse_loss(pred_norm, target_norm)
    
    # Add correlation loss to encourage shape matching
    # Compute correlation coefficient
    pred_centered = pred_envelope - pred_mean
    target_centered = target_envelope - target_mean
    
    correlation = (pred_centered * target_centered).sum(dim=-1) / (
        torch.sqrt((pred_centered ** 2).sum(dim=-1) * (target_centered ** 2).sum(dim=-1)) + epsilon
    )
    correlation_loss = 1.0 - correlation.mean()  # 1 - corr, so lower is better
    
    # Combined: 70% MSE + 30% correlation
    combined_loss = 0.7 * mse_loss + 0.3 * correlation_loss
    
    return combined_loss


class MultiResSTFTLoss(nn.Module):
    """
    Log-magnitude STFT loss at multiple resolutions with HF emphasis.
    """
    def __init__(
        self,
        fft_sizes=(256, 512, 1024),
        hop_ratios=(0.25, 0.25, 0.25),
        win_ratios=(1.0, 1.0, 1.0),
        sample_rate=100.0,
        lowpass_cutoff=1.0,
        hf_weight=3.0,
        eps=1e-7,
    ):
        super().__init__()
        if not (len(fft_sizes) == len(hop_ratios) == len(win_ratios)):
            raise ValueError("fft_sizes, hop_ratios, and win_ratios must have the same length")

        self.configs = []
        for n_fft, hr, wr in zip(fft_sizes, hop_ratios, win_ratios):
            hop = max(1, int(n_fft * hr))
            win = int(n_fft * wr)
            self.configs.append((int(n_fft), int(hop), int(win)))

        self.sample_rate = float(sample_rate)
        self.lowpass_cutoff = float(lowpass_cutoff)
        self.hf_weight = float(hf_weight)
        self.eps = float(eps)
        self._window_cache = {}

    def _freq_weights(self, n_fft, device):
        freqs = torch.linspace(0, self.sample_rate / 2.0, n_fft // 2 + 1, device=device)
        w = torch.where(
            freqs >= self.lowpass_cutoff,
            torch.full_like(freqs, self.hf_weight),
            torch.ones_like(freqs)
        )
        return w.unsqueeze(0).unsqueeze(-1)  # [1, F, 1]

    def _get_window(self, n_fft, win_size, device):
        key = (n_fft, win_size, device.type, getattr(device, 'index', None))
        if key in self._window_cache:
            return self._window_cache[key]

        window = torch.hann_window(win_size, device=device)
        if win_size < n_fft:
            window = F.pad(window, (0, n_fft - win_size))
        elif win_size > n_fft:
            window = window[:n_fft]

        self._window_cache[key] = window
        return window

    def _stft_log_mag(self, x, n_fft, hop, win_size):
        x = x.float()
        window = self._get_window(n_fft=n_fft, win_size=win_size, device=x.device)
        stft = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop,
            window=window,
            return_complex=True,
            center=True,
        )
        return torch.log(stft.abs() + self.eps)  # [B, F, T]

    def forward(self, pred_x0, target_x0):
        total = pred_x0.new_tensor(0.0, dtype=torch.float32)
        for n_fft, hop, win in self.configs:
            pred_lm = self._stft_log_mag(pred_x0, n_fft, hop, win)
            tgt_lm = self._stft_log_mag(target_x0, n_fft, hop, win)
            fw = self._freq_weights(n_fft, pred_x0.device)
            diff = (pred_lm - tgt_lm) ** 2
            total = total + (diff * fw).mean()

        return total / len(self.configs)


def compute_hp_residual_loss(pred_x0_original, broadband_original, lowpass_original, eps=1e-8):
    """
    Compare high-pass residuals: HP(x) = broadband - lowpass.
    """
    hp_pred = pred_x0_original - lowpass_original
    hp_target = broadband_original - lowpass_original

    hp_target_rms = hp_target.std(dim=-1, keepdim=True).clamp(min=eps)
    hp_pred_norm = hp_pred / hp_target_rms
    hp_target_norm = hp_target / hp_target_rms

    return F.l1_loss(hp_pred_norm, hp_target_norm)


def instantaneous_frequency_loss(pred_x0, target_x0, sample_rate=100.0, lowpass_cutoff=1.0, n_fft=256, hop=64):
    """
    Instantaneous-frequency consistency in STFT phase progression.
    """
    win = torch.hann_window(n_fft, device=pred_x0.device)

    def _get_if(x):
        x = x.float()
        stft = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, return_complex=True, center=True)
        phase = torch.angle(stft)
        dphase = torch.diff(phase, dim=-1)
        dphase = dphase - 2.0 * math.pi * torch.round(dphase / (2.0 * math.pi))
        return dphase

    nyquist = sample_rate / 2.0
    lp_bin = max(1, int((lowpass_cutoff / max(nyquist, 1e-8)) * (n_fft // 2 + 1)))

    if_pred = _get_if(pred_x0)[:, lp_bin:, :]
    if_target = _get_if(target_x0)[:, lp_bin:, :]

    if if_pred.numel() == 0 or if_target.numel() == 0:
        return pred_x0.new_tensor(0.0, dtype=torch.float32)

    return F.l1_loss(if_pred, if_target)


def train_epoch(
    model,
    ema_model,
    dataloader,
    noise_schedule,
    optimizer,
    device,
    epoch,
    writer,
    signal_mean=0.0,
    signal_std=1.0,
    envelope_mean=0.0,
    envelope_std=1.0,
    normalize=True,
    target_std=1.0,
    loss_type='min_snr',
    min_snr_gamma=5.0,
    grad_clip=1.0,
    use_l1_loss=False,
    envelope_loss_weight=0.3,
    x0_loss_weight=1.0,
    stft_loss_weight=0.5,
    hp_loss_weight=0.3,
    if_loss_weight=0.15,
    if_loss_start_epoch=50,
    if_loss_every_n_batches=5,
    x0_t_threshold_ratio=0.6,
    self_condition_prob=0.5,
    sample_rate=100.0,
    lowpass_cutoff=1.0,
    log_timing_every=20,
    scaler=None,
    use_mixed_precision=False
):
    """Train one epoch with DDPM + envelope + spectral/high-frequency objectives."""
    model.train()
    
    total_loss = 0.0
    total_waveform_loss = 0.0
    total_envelope_loss = 0.0
    total_x0_loss = 0.0
    total_stft_loss = 0.0
    total_hp_loss = 0.0
    total_if_loss = 0.0
    n_batches = 0
    grad_stats_accum = {'total_norm': 0, 'max_grad': 0, 'exploded_count': 0}

    # Timing accumulators (seconds)
    timing_accum = {
        'data_wait': 0.0,
        'batch_move': 0.0,
        'self_cond_forward': 0.0,
        'main_forward': 0.0,
        'loss_compute': 0.0,
        'backward_opt': 0.0,
        'step_total': 0.0,
    }
    last_step_end = time.perf_counter()
    
    sqrt_alphas_cumprod = noise_schedule['sqrt_alphas_cumprod'].to(device)
    sqrt_one_minus_alphas_cumprod = noise_schedule['sqrt_one_minus_alphas_cumprod'].to(device)
    snr = noise_schedule['snr'].to(device)
    num_timesteps = len(sqrt_alphas_cumprod)
    
    # Compute SNR weights for loss
    snr_weights = compute_snr_weights(snr, loss_type=loss_type, min_snr_gamma=min_snr_gamma)

    # Initialize and cache STFT loss module once per training process/device.
    if not hasattr(train_epoch, '_stft_loss'):
        train_epoch._stft_loss = MultiResSTFTLoss(
            fft_sizes=(128, 256, 512),
            sample_rate=sample_rate,
            lowpass_cutoff=lowpass_cutoff,
            hf_weight=3.0,
        ).to(device)
    stft_loss_fn = train_epoch._stft_loss
    
    for batch_idx, batch in enumerate(dataloader):
        step_start = time.perf_counter()
        timing_accum['data_wait'] += max(0.0, step_start - last_step_end)

        move_start = time.perf_counter()
        # Move to device with non-blocking transfer for GPU efficiency
        non_blocking = device.type == 'cuda'
        broadband = batch['broadband'].to(device, non_blocking=non_blocking)  # [pack_size, max_len]
        lowpass = batch['lowpass'].to(device, non_blocking=non_blocking)
        lowpass_original = batch.get('lowpass_original', batch['lowpass']).to(device, non_blocking=non_blocking)
        envelope = batch['envelope'].to(device, non_blocking=non_blocking)
        metadata = batch['metadata'].to(device, non_blocking=non_blocking)
        boundaries = batch['boundaries']  # List of tuples, stays on CPU
        actual_length = batch['actual_length']  # Integer, stays on CPU
        position_ids = batch['position_ids'].to(device, non_blocking=non_blocking)
        timing_accum['batch_move'] += time.perf_counter() - move_start
        
        # Save original broadband BEFORE normalization for x0 reconstruction loss
        broadband_original = broadband.clone()
        
        # LOWPASS-RELATIVE NORMALIZATION
        # Normalize each signal by its own lowpass peak amplitude (per-sample normalization).
        # This ensures each signal is normalized independently for stability.
        if normalize:
            lowpass_scale = lowpass.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [batch, 1]
            broadband = broadband / lowpass_scale
            lowpass = lowpass / lowpass_scale       # Now in [-1, 1]
            envelope = envelope / lowpass_scale     # Same relative scaling
        
        batch_size = broadband.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, num_timesteps, (batch_size,), device=device).long()
        
        # Noise at std=1.0 — broadband in lowpass-relative space has std ~2-5
        # so standard Gaussian noise is a reasonable diffusion scale
        noise = torch.randn_like(broadband)
        
        # Add noise to clean signal: x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
        sqrt_alpha_t = sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_t = sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        
        noisy_broadband = sqrt_alpha_t * broadband + sqrt_one_minus_alpha_t * noise
        
        # Forward pass with mixed precision
        optimizer.zero_grad()

        # Self-conditioning: with probability p, use a detached previous x0 estimate.
        self_cond = None
        use_self_condition = self_condition_prob > 0 and (torch.rand(1, device=device).item() < self_condition_prob)

        if use_self_condition:
            self_cond_start = time.perf_counter()
            with torch.no_grad():
                if use_mixed_precision and scaler is not None:
                    with autocast():
                        pred_prev = model(
                            noisy_broadband,
                            t.float() / num_timesteps,
                            x_lowpass=lowpass,
                            x_envelope=envelope,
                            x_self_cond=None,
                            metadata=metadata,
                            boundaries=boundaries,
                            actual_length=actual_length,
                            position_ids=position_ids
                        )
                else:
                    pred_prev = model(
                        noisy_broadband,
                        t.float() / num_timesteps,
                        x_lowpass=lowpass,
                        x_envelope=envelope,
                        x_self_cond=None,
                        metadata=metadata,
                        boundaries=boundaries,
                        actual_length=actual_length,
                        position_ids=position_ids
                    )

                self_cond = ((noisy_broadband - sqrt_one_minus_alpha_t * pred_prev) / (sqrt_alpha_t + 1e-8)).detach()
            timing_accum['self_cond_forward'] += time.perf_counter() - self_cond_start

        main_forward_start = time.perf_counter()
        
        if use_mixed_precision and scaler is not None:
            # Mixed precision forward pass
            with autocast():
                predicted_noise = model(
                    noisy_broadband,
                    t.float() / num_timesteps,
                    x_lowpass=lowpass,
                    x_envelope=envelope,
                    x_self_cond=self_cond,
                    metadata=metadata,
                    boundaries=boundaries,
                    actual_length=actual_length,
                    position_ids=position_ids
                )
                
                # Compute waveform loss with SNR weighting
                waveform_loss = compute_loss_with_weighting(
                    predicted_noise,
                    noise,
                    snr_weights,
                    t,
                    use_l1=use_l1_loss
                )
        else:
            # Standard precision forward pass
            predicted_noise = model(
                noisy_broadband,
                t.float() / num_timesteps,
                x_lowpass=lowpass,
                x_envelope=envelope,
                x_self_cond=self_cond,
                metadata=metadata,
                boundaries=boundaries,
                actual_length=actual_length,
                position_ids=position_ids
            )
            
            # Compute waveform loss with SNR weighting
            waveform_loss = compute_loss_with_weighting(
                predicted_noise,
                noise,
                snr_weights,
                t,
                use_l1=use_l1_loss
            )

        timing_accum['main_forward'] += time.perf_counter() - main_forward_start
        
        # FIX BUG #2: Verify loss is computed in correct space
        # Add sanity checks to catch scale mismatches early
        if batch_idx == 0:  # Check EVERY epoch
            pred_max = predicted_noise.abs().max().item()
            target_max = noise.abs().max().item()
            signal_max = broadband.abs().max().item()
            pred_mean = predicted_noise.mean().item()
            pred_std = predicted_noise.std().item()
            target_std = noise.std().item()
            print(f"\n  🔍 SCALE CHECK - Epoch {epoch}, Batch {batch_idx}")
            print(f"     Signal: max={signal_max:.6f}")
            print(f"     Noise (target): max={target_max:.6f}, std={target_std:.6f}")
            print(f"     Pred noise: max={pred_max:.6f}, mean={pred_mean:.6f}, std={pred_std:.6f}")
            
            # CRITICAL: Check for NaN values immediately
            if torch.isnan(predicted_noise).any():
                print(f"     ❌ CRITICAL: NaN detected in predicted_noise! Forward pass is broken.")
                print(f"     Model may have diverged or loss is too large for mixed precision.")
                raise RuntimeError("NaN in model output - training cannot continue")
            if torch.isnan(waveform_loss):
                print(f"     ❌ CRITICAL: NaN detected in waveform_loss!")
                raise RuntimeError("NaN in loss computation - training cannot continue")
            
            if abs(pred_std - target_std) > target_std * 2:
                print(f"     ⚠️  WARNING: Predicted noise std differs significantly from target!")
            if pred_max < 0.01:
                print(f"     ⚠️  WARNING: Predicted noise is small - slow learning expected")
        
        # ===== X0 RECONSTRUCTION & ENVELOPE LOSSES (with timestep gating) =====
        # At high noise levels (large t), pred_x0 is dominated by noise,
        # making signal-level gradients meaningless. Only apply at low-noise timesteps.
        x0_loss_value = torch.tensor(0.0, device=device)
        envelope_loss_value = torch.tensor(0.0, device=device)
        stft_loss_value = torch.tensor(0.0, device=device)
        hp_loss_value = torch.tensor(0.0, device=device)
        if_loss_value = torch.tensor(0.0, device=device)
        # Reach full weight by epoch 30 (faster ramp for stronger envelope signal)
        adaptive_env_weight = envelope_loss_weight * min(1.0, epoch / 30.0)
        
        loss_compute_start = time.perf_counter()

        # Timestep gating (shared for both x0 and envelope losses)
        x0_t_threshold = max(1, int(num_timesteps * x0_t_threshold_ratio))
        x0_timestep_weight = torch.clamp(1.0 - t.float() / x0_t_threshold, min=0.0, max=1.0)
        effective_x0_t_weight = x0_timestep_weight.mean()
        
        if effective_x0_t_weight > 0.01 and (
            x0_loss_weight > 0 or adaptive_env_weight > 0 or stft_loss_weight > 0 or hp_loss_weight > 0 or if_loss_weight > 0
        ):
            # Predict clean signal from noise prediction
            sqrt_alpha_t_x0 = sqrt_alphas_cumprod[t].view(-1, 1)
            sqrt_one_minus_alpha_t_x0 = sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
            pred_x0 = (noisy_broadband - sqrt_one_minus_alpha_t_x0 * predicted_noise) / (sqrt_alpha_t_x0 + 1e-8)
            
            # Denormalize pred_x0 back to ORIGINAL physical scale
            if normalize:
                pred_x0_original = pred_x0 * lowpass_scale
            else:
                pred_x0_original = pred_x0
            
            # --- X0 Reconstruction Loss: compare predicted signal with original broadband ---
            # L1 loss in physical units → gradient is proportional to signal amplitude,
            # ensuring the model learns correct amplitude for all signal magnitudes
            if x0_loss_weight > 0:
                x0_loss_value = torch.nn.functional.l1_loss(pred_x0_original, broadband_original) * effective_x0_t_weight
                x0_loss_value = torch.clamp(x0_loss_value, 0.0, 5.0)  # Keep as outlier safety net, avoid constant saturation

            # --- Multi-resolution STFT loss (HF-emphasized spectral objective) ---
            if stft_loss_weight > 0:
                stft_loss_value = stft_loss_fn(pred_x0_original, broadband_original) * effective_x0_t_weight
                stft_loss_value = torch.clamp(stft_loss_value, 0.0, 10.0)

            # --- High-pass residual loss (explicit HF target) ---
            if hp_loss_weight > 0:
                hp_loss_value = compute_hp_residual_loss(
                    pred_x0_original,
                    broadband_original,
                    lowpass_original
                ) * effective_x0_t_weight
                hp_loss_value = torch.clamp(hp_loss_value, 0.0, 5.0)

            # --- Instantaneous-frequency regularizer (phase progression coherence) ---
            if (
                if_loss_weight > 0
                and epoch >= if_loss_start_epoch
                and if_loss_every_n_batches > 0
                and (batch_idx % if_loss_every_n_batches == 0)
            ):
                if_loss_value = instantaneous_frequency_loss(
                    pred_x0_original,
                    broadband_original,
                    sample_rate=sample_rate,
                    lowpass_cutoff=lowpass_cutoff,
                    n_fft=256,
                    hop=64,
                ) * effective_x0_t_weight
                if_loss_value = torch.clamp(if_loss_value, 0.0, 1.0)
            
            # --- Envelope Loss: shape + amplitude matching in original scale ---
            if adaptive_env_weight > 0:
                pred_envelope = compute_envelope_torch(pred_x0_original, window_size=400)
                target_envelope = compute_envelope_torch(broadband_original, window_size=400)
                
                # Shape matching loss (scale-invariant correlation + normalized MSE)
                relative_loss = compute_relative_envelope_loss(pred_envelope, target_envelope)
                
                # Absolute amplitude matching loss (scale-aware, in physical units)
                absolute_loss = torch.nn.functional.mse_loss(pred_envelope, target_envelope)
                
                # Combined: both shape and amplitude matter
                envelope_loss_value = (0.5 * relative_loss + 0.5 * absolute_loss) * effective_x0_t_weight
                
                # Clip envelope loss to prevent explosions (FIX: Much lower limits to prevent gradient explosion)
                envelope_loss_value = torch.clamp(envelope_loss_value, 0.0, 0.5)
        
        # Combined loss:
        # - waveform_loss: noise prediction in normalized space (core diffusion objective)
        # - x0_loss: signal reconstruction in ORIGINAL SCALE (teaches correct amplitude)
        # - envelope_loss: envelope shape + amplitude matching
        # - stft/hp/if losses: HF-aware spectral supervision in physical scale
        loss = (
            (1 - adaptive_env_weight) * waveform_loss
            + adaptive_env_weight * envelope_loss_value
            + x0_loss_weight * x0_loss_value
            + stft_loss_weight * stft_loss_value
            + hp_loss_weight * hp_loss_value
            + if_loss_weight * if_loss_value
        )
        timing_accum['loss_compute'] += time.perf_counter() - loss_compute_start
        
        # CRITICAL FIX: Detect NaN/Inf early to prevent training corruption
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n❌ CRITICAL ERROR at Epoch {epoch}, Batch {batch_idx}:")
            print(f"   Loss is NaN/Inf: {loss.item()}")
            print(f"   Waveform loss: {waveform_loss.item()}")
            print(f"   X0 loss: {x0_loss_value.item()}")
            print(f"   Envelope loss: {envelope_loss_value.item()}")
            print(f"   STFT loss: {stft_loss_value.item()}")
            print(f"   HP loss: {hp_loss_value.item()}")
            print(f"   IF loss: {if_loss_value.item()}")
            print(f"   Adaptive env weight: {adaptive_env_weight}")
            print(f"   This likely indicates:")
            print(f"   1. Loss scale mismatch in mixed precision (check GradScaler)")
            print(f"   2. Model weights have diverged to NaN")
            print(f"   3. Numerical instability in loss computation")
            raise RuntimeError(f"NaN/Inf loss at epoch {epoch} batch {batch_idx}")
        
        # Backward pass with mixed precision
        backprop_start = time.perf_counter()
        if use_mixed_precision and scaler is not None:
            # Scaled backward for mixed precision
            scaler.scale(loss).backward()
            
            # Monitor gradients before clipping
            grad_stats = monitor_gradients(model, max_norm=grad_clip * 2)
            grad_stats_accum['total_norm'] += grad_stats['total_norm']
            grad_stats_accum['max_grad'] = max(grad_stats_accum['max_grad'], grad_stats['max_grad'])
            if grad_stats['exploded']:
                grad_stats_accum['exploded_count'] += 1
            
            # Adaptive gradient clipping
            if grad_stats['total_norm'] > grad_clip * 3:
                effective_clip = grad_clip * 0.3
            elif epoch < 20:
                effective_clip = grad_clip * 0.5
            else:
                effective_clip = grad_clip
            
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=effective_clip)
            
            # Optimizer step with scaler
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard backward pass
            loss.backward()
            
            # Monitor gradients before clipping
            grad_stats = monitor_gradients(model, max_norm=grad_clip * 2)
            grad_stats_accum['total_norm'] += grad_stats['total_norm']
            grad_stats_accum['max_grad'] = max(grad_stats_accum['max_grad'], grad_stats['max_grad'])
            if grad_stats['exploded']:
                grad_stats_accum['exploded_count'] += 1
            
            # Adaptive gradient clipping
            if grad_stats['total_norm'] > grad_clip * 3:
                effective_clip = grad_clip * 0.3
            elif epoch < 20:
                effective_clip = grad_clip * 0.5
            else:
                effective_clip = grad_clip
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=effective_clip)
            optimizer.step()
        timing_accum['backward_opt'] += time.perf_counter() - backprop_start
        
        # Update EMA
        update_ema(ema_model, model, decay=0.999)
        
        total_loss += loss.item()
        total_waveform_loss += waveform_loss.item()
        total_envelope_loss += envelope_loss_value.item()
        total_x0_loss += x0_loss_value.item()
        total_stft_loss += stft_loss_value.item()
        total_hp_loss += hp_loss_value.item()
        total_if_loss += if_loss_value.item()
        n_batches += 1
        
        # Logging
        if batch_idx % 10 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('Loss/train_step', loss.item(), global_step)
            writer.add_scalar('Loss/waveform', waveform_loss.item(), global_step)
            writer.add_scalar('Loss/envelope', envelope_loss_value.item(), global_step)
            writer.add_scalar('Loss/x0_recon', x0_loss_value.item(), global_step)
            writer.add_scalar('Loss/stft', stft_loss_value.item(), global_step)
            writer.add_scalar('Loss/hp_residual', hp_loss_value.item(), global_step)
            writer.add_scalar('Loss/inst_freq', if_loss_value.item(), global_step)
            writer.add_scalar('Gradients/norm', grad_stats['total_norm'], global_step)
            writer.add_scalar('Gradients/max', grad_stats['max_grad'], global_step)
            
            # Compute envelope correlation for monitoring
            if adaptive_env_weight > 0 and envelope_loss_value.item() > 0:
                with torch.no_grad():
                    pred_centered = pred_envelope - pred_envelope.mean(dim=-1, keepdim=True)
                    target_centered = target_envelope - target_envelope.mean(dim=-1, keepdim=True)
                    corr = (pred_centered * target_centered).sum() / (
                        torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum()) + 1e-8
                    )
                    writer.add_scalar('Envelope/correlation', corr.item(), global_step)
                    
                    print(f"Epoch {epoch}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.6f}, "
                                                    f"Wave: {waveform_loss.item():.6f}, X0: {x0_loss_value.item():.6f}, Env: {envelope_loss_value.item():.6f}, "
                                                    f"STFT: {stft_loss_value.item():.6f}, HP: {hp_loss_value.item():.6f}, IF: {if_loss_value.item():.6f}, "
                          f"EnvWeight: {adaptive_env_weight:.3f}, EnvCorr: {corr.item():.3f}, GradNorm: {grad_stats['total_norm']:.3f}")
            else:
                print(f"Epoch {epoch}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.6f}, "
                                            f"Wave: {waveform_loss.item():.6f}, X0: {x0_loss_value.item():.6f}, Env: {envelope_loss_value.item():.6f}, "
                                            f"STFT: {stft_loss_value.item():.6f}, HP: {hp_loss_value.item():.6f}, IF: {if_loss_value.item():.6f}, "
                      f"EnvWeight: {adaptive_env_weight:.3f}, GradNorm: {grad_stats['total_norm']:.3f}")

            if log_timing_every > 0 and (batch_idx % log_timing_every == 0):
                seen = batch_idx + 1
                print(
                    f"  ⏱️ Timing avg/batch [{seen}]: wait={timing_accum['data_wait']/seen:.3f}s, "
                    f"move={timing_accum['batch_move']/seen:.3f}s, selfcond={timing_accum['self_cond_forward']/seen:.3f}s, "
                    f"forward={timing_accum['main_forward']/seen:.3f}s, loss={timing_accum['loss_compute']/seen:.3f}s, "
                    f"backward+opt={timing_accum['backward_opt']/seen:.3f}s"
                )
        
        if batch_idx % 50 == 0 and batch_idx > 0:
            avg_grad = grad_stats_accum['total_norm'] / n_batches
            avg_env_loss = total_envelope_loss / n_batches
            print(f"  [Progress] Processed {batch_idx} batches, avg loss: {total_loss/n_batches:.6f}, "
                  f"avg env loss: {avg_env_loss:.6f}, avg grad: {avg_grad:.3f}")
            if grad_stats_accum['exploded_count'] > 0:
                print(f"  ⚠️  Warning: {grad_stats_accum['exploded_count']} gradient explosions detected")

            step_end = time.perf_counter()
            timing_accum['step_total'] += max(0.0, step_end - step_start)
            last_step_end = step_end
    
    avg_loss = total_loss / n_batches
    avg_waveform_loss = total_waveform_loss / n_batches
    avg_envelope_loss = total_envelope_loss / n_batches
    avg_x0_loss = total_x0_loss / n_batches
    avg_stft_loss = total_stft_loss / n_batches
    avg_hp_loss = total_hp_loss / n_batches
    avg_if_loss = total_if_loss / n_batches
    
    # Log gradient and loss statistics
    avg_grad_norm = grad_stats_accum['total_norm'] / n_batches
    writer.add_scalar('Loss/train_waveform_epoch', avg_waveform_loss, epoch)
    writer.add_scalar('Loss/train_envelope_epoch', avg_envelope_loss, epoch)
    writer.add_scalar('Loss/train_x0_recon_epoch', avg_x0_loss, epoch)
    writer.add_scalar('Loss/train_stft_epoch', avg_stft_loss, epoch)
    writer.add_scalar('Loss/train_hp_epoch', avg_hp_loss, epoch)
    writer.add_scalar('Loss/train_if_epoch', avg_if_loss, epoch)
    writer.add_scalar('Gradients/epoch_avg_norm', avg_grad_norm, epoch)
    writer.add_scalar('Gradients/epoch_max', grad_stats_accum['max_grad'], epoch)
    writer.add_scalar('Timing/data_wait_epoch_sec', timing_accum['data_wait'], epoch)
    writer.add_scalar('Timing/batch_move_epoch_sec', timing_accum['batch_move'], epoch)
    writer.add_scalar('Timing/self_cond_forward_epoch_sec', timing_accum['self_cond_forward'], epoch)
    writer.add_scalar('Timing/main_forward_epoch_sec', timing_accum['main_forward'], epoch)
    writer.add_scalar('Timing/loss_compute_epoch_sec', timing_accum['loss_compute'], epoch)
    writer.add_scalar('Timing/backward_opt_epoch_sec', timing_accum['backward_opt'], epoch)
    writer.add_scalar('Timing/step_total_epoch_sec', timing_accum['step_total'], epoch)
    
    if grad_stats_accum['exploded_count'] > 0:
        print(f"  ⚠️  Epoch {epoch}: {grad_stats_accum['exploded_count']}/{n_batches} batches had gradient explosion")
    
    print(
        f"  📊 Epoch {epoch} - Waveform: {avg_waveform_loss:.6f}, X0: {avg_x0_loss:.6f}, "
        f"Envelope: {avg_envelope_loss:.6f}, STFT: {avg_stft_loss:.6f}, HP: {avg_hp_loss:.6f}, IF: {avg_if_loss:.6f}"
    )
    if n_batches > 0:
        print(
            f"  ⏱️ Epoch timing avg/batch: wait={timing_accum['data_wait']/n_batches:.3f}s, "
            f"move={timing_accum['batch_move']/n_batches:.3f}s, selfcond={timing_accum['self_cond_forward']/n_batches:.3f}s, "
            f"forward={timing_accum['main_forward']/n_batches:.3f}s, loss={timing_accum['loss_compute']/n_batches:.3f}s, "
            f"backward+opt={timing_accum['backward_opt']/n_batches:.3f}s"
        )
    
    # Report envelope learning progress
    current_adaptive_weight = envelope_loss_weight * min(1.0, epoch / 30.0)
    print(f"  📈 Envelope Weight: {current_adaptive_weight:.3f} (reaches {envelope_loss_weight:.3f} at epoch 30)")
    
    return avg_loss


@torch.no_grad()
def evaluate_kfold(
    model,
    val_paths,
    noise_schedule,
    device,
    epoch,
    output_dir,
    writer,
    fold_idx,
    signal_mean=0.0,
    signal_std=1.0,
    envelope_mean=0.0,
    envelope_std=1.0,
    normalize=True,
    target_std=1.0,
    sample_rate=100.0,
    is_last_epoch=False,
    max_validation_samples=20  # NEW: Limit validation plots to 20 samples
):
    """
    K-Fold validation: Generate and evaluate validation samples (subset for plotting).
    Computes metrics on all samples, but only creates plots for first N samples.
    """
    model.eval()
    
    print(f"\n{'='*70}")
    print(f"📊 K-FOLD VALIDATION - Epoch {epoch} - Fold {fold_idx + 1}")
    print(f"{'='*70}")
    
    # Sample validation signals for plotting (not all 1091)
    import random
    if len(val_paths) > max_validation_samples:
        random.seed(epoch)  # Reproducible sampling per epoch
        sampled_paths = random.sample(val_paths, max_validation_samples)
        print(f"📊 Plotting {max_validation_samples}/{len(val_paths)} validation samples to save disk space")
    else:
        sampled_paths = val_paths
    
    # Create mapping of sampled paths for quick lookup
    sampled_set = set(sampled_paths)
    
    # Metrics storage
    all_mse = []
    all_mae = []
    all_pga_error = []
    all_env_corr = []
    all_proxy_lowpass_corr = []
    
    # Process each validation sample (evaluate all, but plot only sampled)
    for idx, signal_path in enumerate(val_paths):
        # Only print progress for sampled signals
        if signal_path in sampled_set:
            print(f"\n--- Processing Validation Sample {idx+1}/{len(val_paths)} [PLOT] ---")
        
        # Load single sample
        try:
            data = np.load(signal_path)
            
            # Load signals and ensure they are 1D
            signal_broadband_np = np.array(data['signal_broadband']).squeeze()  # Ensure 1D
            signal_lowfreq_np = np.array(data['signal_lowfreq']).squeeze()      # Ensure 1D
            
            # Use precomputed lowpass envelope when available; fallback only for legacy data.
            if 'signal_envelope' in data:
                signal_envelope_np = np.array(data['signal_envelope']).squeeze()
            else:
                from scipy.signal import hilbert
                signal_envelope_np = np.abs(hilbert(signal_lowfreq_np))
            
            # Convert to tensors
            signal_broadband = torch.tensor(signal_broadband_np, dtype=torch.float32)
            signal_lowfreq = torch.tensor(signal_lowfreq_np, dtype=torch.float32)
            signal_envelope = torch.tensor(signal_envelope_np, dtype=torch.float32)
            
            # Ensure all are 1D
            if signal_broadband.dim() > 1:
                signal_broadband = signal_broadband.squeeze()
            if signal_lowfreq.dim() > 1:
                signal_lowfreq = signal_lowfreq.squeeze()
            if signal_envelope.dim() > 1:
                signal_envelope = signal_envelope.squeeze()
            
            # Get metadata (use available fields from preprocessing)
            pga_broadband = float(data.get('pga_broadband', 0.0))
            pga_lowfreq = float(data.get('pga_lowfreq', 0.0))
            pgv_broadband = 0.0  # Not saved in preprocessing
            pgv_lowfreq = 0.0    # Not saved in preprocessing
            event_magnitude = 0.0  # Not saved in preprocessing
            station_vs30 = 0.0     # Not saved in preprocessing
            
            # Create metadata tensor (using available data)
            metadata = torch.tensor([
                pga_lowfreq,
                pgv_lowfreq,
                event_magnitude,
                station_vs30
            ], dtype=torch.float32)
            
        except Exception as e:
            print(f"Error loading {signal_path}: {e}")
            continue

        # Fast-path for non-sampled validation items: skip DDIM inference entirely.
        if signal_path not in sampled_set:
            if signal_broadband_np.size > 1 and signal_lowfreq_np.size > 1:
                min_len = min(len(signal_broadband_np), len(signal_lowfreq_np))
                bb = signal_broadband_np[:min_len]
                lp = signal_lowfreq_np[:min_len]
                bb_std = np.std(bb)
                lp_std = np.std(lp)
                if bb_std > 1e-12 and lp_std > 1e-12:
                    proxy_corr = float(np.corrcoef(bb, lp)[0, 1])
                else:
                    proxy_corr = 0.0
            else:
                proxy_corr = 0.0

            all_proxy_lowpass_corr.append(proxy_corr)
            continue
        
        # Prepare data - signals should be 1D at this point
        # Add ONLY batch dimension [1] to get [1, T]
        # Model's TimeSeriesProjection will add channel dimension internally
        original_signal_length = signal_broadband.shape[-1]  # Store before truncation
        broadband = signal_broadband.unsqueeze(0).to(device)  # [1, T]
        lowpass = signal_lowfreq.unsqueeze(0).to(device)      # [1, T]
        envelope = signal_envelope.unsqueeze(0).to(device)    # [1, T]
        metadata = metadata.unsqueeze(0).to(device)  # [1, 4]
        
        # Truncate to be divisible by patch_size for model compatibility
        # Also limit to maximum safe length to avoid RoPE position overflow
        patch_size = 100
        max_val_length = 50000  # Safe limit for validation (model trained on shorter sequences)
        seq_length = broadband.shape[-1]
        
        # First limit to max length
        if seq_length > max_val_length:
            print(f"  Limiting from {seq_length} to {max_val_length} (max validation length)")
            broadband = broadband[:, :max_val_length]
            lowpass = lowpass[:, :max_val_length]
            envelope = envelope[:, :max_val_length]
            seq_length = max_val_length
        
        # Then truncate to patch_size multiple
        truncated_length = (seq_length // patch_size) * patch_size
        if truncated_length < seq_length:
            print(f"  Truncating from {seq_length} to {truncated_length} (divisible by {patch_size})")
            broadband = broadband[:, :truncated_length]
            lowpass = lowpass[:, :truncated_length]
            envelope = envelope[:, :truncated_length]
        
        # For single sample validation (not packed sequences)
        seq_length = broadband.shape[-1]  # Use truncated length
        actual_length = seq_length  # Integer, not list
        boundaries = [(0, seq_length)]  # List of tuples, not list of lists
        position_ids = torch.arange(seq_length, device=device).unsqueeze(0)
        
        # Store original for comparison
        broadband_original = broadband.clone()
        
        # LOWPASS-RELATIVE NORMALIZATION for validation (same as training)
        # Normalize by peak amplitude of lowpass — available at both training and inference
        lowpass_scale = lowpass.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [1, 1]
        
        if normalize:
            broadband = broadband / lowpass_scale      # ratio relative to lowpass peak
            lowpass = lowpass / lowpass_scale            # Now in [-1, 1]
            envelope = envelope / lowpass_scale          # Same relative scaling
        
        # DDIM sampling
        sqrt_alphas_cumprod = noise_schedule['sqrt_alphas_cumprod'].to(device)
        sqrt_one_minus_alphas_cumprod = noise_schedule['sqrt_one_minus_alphas_cumprod'].to(device)
        alphas_cumprod = noise_schedule['alphas_cumprod'].to(device)
        
        # Start with noise at std=1 (correct for [-1,1] normalized data)
        shape = broadband.shape
        x = torch.randn(shape, device=device)
        
        # DDIM sampling loop
        num_inference_steps = 50
        timesteps = torch.linspace(len(sqrt_alphas_cumprod) - 1, 0, num_inference_steps).long()
        eta = 0.0  # Deterministic
        
        for i, t in enumerate(timesteps):
            t_batch = t.expand(shape[0]).to(device)
            t_normalized = t_batch.float() / len(sqrt_alphas_cumprod)
            
            # Predict noise
            predicted_noise = model(
                x,
                t_normalized,
                x_lowpass=lowpass,
                x_envelope=envelope,
                metadata=metadata,
                boundaries=boundaries,
                actual_length=actual_length,
                position_ids=position_ids
            )
            
            # DDIM update
            alpha_t = alphas_cumprod[t]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
            
            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_t_prev = alphas_cumprod[t_prev]
            else:
                alpha_t_prev = torch.ones_like(alpha_t)
            
            sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev)
            sqrt_one_minus_alpha_t_prev = torch.sqrt(1 - alpha_t_prev)
            
            # Predict x0
            pred_x0 = (x - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
            
            # Clamping for lowpass-relative data
            # Broadband/lowpass ratio typically 2-20x, so ±30 gives headroom
            pred_x0 = torch.clamp(pred_x0, -30.0, 30.0)
            
            # Update
            dir_xt = sqrt_one_minus_alpha_t_prev * predicted_noise
            x = sqrt_alpha_t_prev * pred_x0 + dir_xt
        
        generated = x
        
        # Denormalize by multiplying back by lowpass scale
        if normalize:
            generated = generated * lowpass_scale  # Back to physical units
            lowpass_denorm = lowpass * lowpass_scale
            envelope_denorm = envelope * lowpass_scale
        else:
            lowpass_denorm = lowpass
            envelope_denorm = envelope
        
        # Convert to numpy for metrics
        gen_np = generated.squeeze().cpu().numpy()
        orig_np = broadband_original.squeeze().cpu().numpy()
        lowpass_np = lowpass_denorm.squeeze().cpu().numpy()
        env_orig_np = signal_envelope.numpy()
        
        # Compute metrics
        mse = np.mean((gen_np - orig_np) ** 2)
        mae = np.mean(np.abs(gen_np - orig_np))
        
        # PGA error
        pga_gen = np.max(np.abs(gen_np))
        pga_orig = np.max(np.abs(orig_np))
        pga_error = np.abs(pga_gen - pga_orig)
        pga_error_pct = (pga_error / pga_orig) * 100 if pga_orig > 0 else 0
        
        # Envelope correlation using smoothed envelope (Hilbert transform), not raw abs
        from scipy.signal import hilbert as scipy_hilbert
        try:
            gen_env = np.abs(scipy_hilbert(gen_np))
            orig_env = np.abs(scipy_hilbert(orig_np))
        except:
            gen_env = np.abs(gen_np)
            orig_env = np.abs(orig_np)
        # Smooth envelopes with moving average for robust correlation
        window = min(400, len(gen_env) // 10)
        if window > 1:
            kernel = np.ones(window) / window
            gen_env_smooth = np.convolve(gen_env, kernel, mode='same')
            orig_env_smooth = np.convolve(orig_env, kernel, mode='same')
        else:
            gen_env_smooth = gen_env
            orig_env_smooth = orig_env
        env_corr = np.corrcoef(gen_env_smooth, orig_env_smooth)[0, 1]
        
        # Store metrics
        all_mse.append(mse)
        all_mae.append(mae)
        all_pga_error.append(pga_error_pct)
        all_env_corr.append(env_corr)
        
        metrics_text = f'MSE: {mse:.2e} | MAE: {mae:.2e} | PGA Error: {pga_error_pct:.1f}% | Env Corr: {env_corr:.3f}'
        
        # Only create plot if this signal is in sampled set (to save disk space)
        if signal_path in sampled_set:
            print(f"  File: {os.path.basename(signal_path)}")
            
            fig, axes = plt.subplots(3, 1, figsize=(16, 10))
            
            time = np.arange(len(orig_np)) / sample_rate
            
            # Plot 1: Generated signal
            axes[0].plot(time, gen_np, 'b-', linewidth=0.8, alpha=0.8)
            axes[0].set_ylabel('Acceleration (g)', fontsize=11, fontweight='bold')
            axes[0].set_title(f'Generated Signal (Epoch {epoch})', fontsize=12, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            axes[0].axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)
            
            # Plot 2: Original broadband
            axes[1].plot(time, orig_np, 'r-', linewidth=0.8, alpha=0.8)
            axes[1].set_ylabel('Acceleration (g)', fontsize=11, fontweight='bold')
            axes[1].set_title('Original Broadband Signal', fontsize=12, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            axes[1].axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)
            
            # Plot 3: Lowpass (conditioning)
            axes[2].plot(time, lowpass_np, 'g-', linewidth=0.8, alpha=0.8)
            axes[2].set_ylabel('Acceleration (g)', fontsize=11, fontweight='bold')
            axes[2].set_xlabel('Time (s)', fontsize=11, fontweight='bold')
            axes[2].set_title('Lowpass Signal (Conditioning)', fontsize=12, fontweight='bold')
            axes[2].grid(True, alpha=0.3)
            axes[2].axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)
            
            # Add metrics text
            fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=10, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.tight_layout()
            
            # Save plot
            plot_dir = os.path.join(output_dir, 'validation_plots', f'epoch_{epoch:04d}')
            os.makedirs(plot_dir, exist_ok=True)
            plot_path = os.path.join(plot_dir, f'sample_{idx+1}.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  Plot saved: {plot_path}")
            
            # Plot Fourier Amplitude Spectra on last epoch
            if is_last_epoch:
                fas_path = os.path.join(plot_dir, f'fas_sample_{idx+1}.png')
                plot_fourier_amplitude_spectra(
                    gen_np, orig_np, lowpass_np,
                    save_path=fas_path,
                    sample_rate=sample_rate,
                    sample_idx=idx
                )
        else:
            # Still compute metrics but don't plot
            truncation_note = f" (truncated from {original_signal_length})" if len(orig_np) < original_signal_length else ""
            print(f"  Evaluated length: {len(orig_np)}{truncation_note}")
            print(f"  MSE: {mse:.6e}")
            print(f"  MAE: {mae:.6e}")
            print(f"  PGA Error: {pga_error_pct:.2f}% (Gen: {pga_gen:.6f}, Orig: {pga_orig:.6f})")
            print(f"  Envelope Correlation: {env_corr:.4f}")
    
    # Compute average metrics
    avg_mse = np.mean(all_mse) if all_mse else float('nan')
    avg_mae = np.mean(all_mae) if all_mae else float('nan')
    avg_pga_error = np.mean(all_pga_error) if all_pga_error else float('nan')
    avg_env_corr = np.mean(all_env_corr) if all_env_corr else float('nan')
    avg_proxy_lowpass_corr = np.mean(all_proxy_lowpass_corr) if all_proxy_lowpass_corr else 0.0
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"📈 VALIDATION SUMMARY - Epoch {epoch}")
    print(f"{'='*70}")
    print(f"Average MSE: {avg_mse:.6e}")
    print(f"Average MAE: {avg_mae:.6e}")
    print(f"Average PGA Error: {avg_pga_error:.2f}%")
    print(f"Average Envelope Correlation: {avg_env_corr:.4f}")
    print(f"Average Fast Proxy (Broadband-Lowpass Corr, non-DDIM): {avg_proxy_lowpass_corr:.4f}")
    print(f"📊 Plotted: {min(len(sampled_paths), max_validation_samples)} / {len(val_paths)} samples")
    print(f"{'='*70}\n")
    
    # Log to TensorBoard
    writer.add_scalar('Validation/MSE', avg_mse, epoch)
    writer.add_scalar('Validation/MAE', avg_mae, epoch)
    writer.add_scalar('Validation/PGA_Error_Pct', avg_pga_error, epoch)
    writer.add_scalar('Validation/Envelope_Correlation', avg_env_corr, epoch)
    writer.add_scalar('Validation/FastProxy_LowpassCorr', avg_proxy_lowpass_corr, epoch)
    
    # Log individual metrics
    for i, (mse, mae, pga_err, env_corr) in enumerate(zip(all_mse, all_mae, all_pga_error, all_env_corr)):
        writer.add_scalar(f'Validation/Sample_{i+1}/MSE', mse, epoch)
        writer.add_scalar(f'Validation/Sample_{i+1}/MAE', mae, epoch)
        writer.add_scalar(f'Validation/Sample_{i+1}/PGA_Error', pga_err, epoch)
        writer.add_scalar(f'Validation/Sample_{i+1}/Env_Corr', env_corr, epoch)
    
    return avg_mse, avg_mae, avg_pga_error, avg_env_corr


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    noise_schedule,
    device,
    epoch,
    output_dir,
    num_samples=4,
    signal_mean=0.0,
    signal_std=1.0,
    envelope_mean=0.0,
    envelope_std=1.0,
    normalize=True,
    target_std=1.0
):
    """Generate samples for evaluation using DDIM sampling"""
    model.eval()
    
    # Get one batch
    try:
        batch = next(iter(dataloader))
    except StopIteration:
        print("Warning: Validation dataloader is empty, skipping evaluation")
        return
    
    broadband = batch['broadband'].to(device)
    lowpass = batch['lowpass'].to(device)
    envelope = batch['envelope'].to(device)
    metadata = batch['metadata'].to(device)
    boundaries = batch['boundaries']
    actual_length = batch['actual_length']
    position_ids = batch['position_ids'].to(device)
    
    # Store original for comparison
    broadband_original = broadband.clone()
    
    # LOWPASS-RELATIVE NORMALIZATION (same as training)
    lowpass_scale = lowpass.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [batch, 1]
    if normalize:
        broadband = broadband / lowpass_scale
        lowpass = lowpass / lowpass_scale
        envelope = envelope / lowpass_scale
    
    print(f"\n=== EVALUATION (Epoch {epoch}) ===")
    print(f"broadband shape: {broadband.shape}")
    print(f"lowpass shape: {lowpass.shape}")
    print(f"actual_length: {actual_length}")
    
    # DDIM sampling
    sqrt_alphas_cumprod = noise_schedule['sqrt_alphas_cumprod'].to(device)
    sqrt_one_minus_alphas_cumprod = noise_schedule['sqrt_one_minus_alphas_cumprod'].to(device)
    alphas_cumprod = noise_schedule['alphas_cumprod'].to(device)
    
    # Start with noise at std=1
    shape = broadband.shape
    x = torch.randn(shape, device=device)
    print(f"Starting noise - Mean: {x.mean().item():.6f}, Std: {x.std().item():.6f}")
    
    # DDIM sampling
    num_inference_steps = 50
    timesteps = torch.linspace(len(sqrt_alphas_cumprod) - 1, 0, num_inference_steps).long()
    eta = 0.0
    
    for i, t in enumerate(timesteps):
        t_batch = t.expand(shape[0]).to(device)
        t_normalized = t_batch.float() / len(sqrt_alphas_cumprod)
        
        predicted_noise = model(
            x,
            t_normalized,
            x_lowpass=lowpass,
            x_envelope=envelope,
            metadata=metadata,
            boundaries=boundaries,
            actual_length=actual_length,
            position_ids=position_ids
        )
        
        alpha_t = alphas_cumprod[t]
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
        
        if i < len(timesteps) - 1:
            t_prev = timesteps[i + 1]
            alpha_t_prev = alphas_cumprod[t_prev]
        else:
            alpha_t_prev = torch.ones_like(alpha_t)
        
        sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev)
        sqrt_one_minus_alpha_t_prev = torch.sqrt(1 - alpha_t_prev)
        
        pred_x0 = (x - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
        
        # Clamping for lowpass-relative data (ratio can be 2-20x)
        pred_x0 = torch.clamp(pred_x0, -30.0, 30.0)
        
        dir_xt = sqrt_one_minus_alpha_t_prev * predicted_noise
        x = sqrt_alpha_t_prev * pred_x0 + dir_xt
        
        if eta > 0 and i < len(timesteps) - 1:
            noise_scale = eta * sqrt_one_minus_alpha_t_prev
            x = x + noise_scale * torch.randn_like(x)
    
    generated = x
    
    # Denormalize by multiplying back by lowpass scale
    if normalize:
        print(f"Before denorm - Range: [{generated.min().item():.3f}, {generated.max().item():.3f}]")
        generated = generated * lowpass_scale
        lowpass = lowpass * lowpass_scale
        print(f"After denorm - Range: [{generated.min().item():.6f}, {generated.max().item():.6f}]")
    
    print(f"Generated range: [{generated.min().item():.6f}, {generated.max().item():.6f}]")
    print(f"Original range: [{broadband_original.min().item():.6f}, {broadband_original.max().item():.6f}]")
    
    # Plot samples
    save_path = os.path.join(output_dir, 'generated', f'epoch_{epoch:04d}.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plot_signals_v2(
        generated[:num_samples],
        lowpass[:num_samples],
        original=broadband_original[:num_samples],
        save_path=save_path,
        n_samples=num_samples,
        actual_length=actual_length
    )
    
    print(f"Generated samples saved to {save_path}")


def save_checkpoint(
    model,
    ema_model,
    optimizer,
    scheduler,
    epoch,
    loss,
    output_dir,
    filename='checkpoint.pt',
    signal_mean=0.0,
    signal_std=1.0,
    envelope_mean=0.0,
    envelope_std=1.0,
    scaler=None
):
    """Save checkpoint - handles DataParallel models and GradScaler state"""
    try:
        # Handle DataParallel wrapper - save only the underlying model
        model_to_save = model.module if isinstance(model, nn.DataParallel) else model
        ema_model_to_save = ema_model.module if isinstance(ema_model, nn.DataParallel) else ema_model
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'ema_model_state_dict': ema_model_to_save.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': loss,
            'signal_mean': signal_mean,
            'signal_std': signal_std,
            'envelope_mean': envelope_mean,
            'envelope_std': envelope_std
        }
        
        # CRITICAL FIX: Save GradScaler state for mixed precision continuity
        if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        
        # CRITICAL FIX: Ensure output directory exists before saving
        os.makedirs(output_dir, exist_ok=True)
        
        save_path = os.path.join(output_dir, filename)
        torch.save(checkpoint, save_path)
        
        # Verify file was actually created
        if os.path.exists(save_path):
            file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
            print(f"✅ Checkpoint saved to {save_path} ({file_size_mb:.1f} MB)")
        else:
            print(f"⚠️  WARNING: Checkpoint file not found after save attempt: {save_path}")
            
    except Exception as e:
        print(f"❌ ERROR saving checkpoint to {output_dir}/{filename}: {e}")
        import traceback
        traceback.print_exc()


def load_checkpoint(
    model,
    ema_model,
    optimizer,
    scheduler,
    checkpoint_path,
    scaler=None
):
    """Load training checkpoint - handles DataParallel models, architecture changes, and GradScaler state"""
    checkpoint = torch.load(checkpoint_path)
    
    # Handle DataParallel wrapper
    model_to_load = model.module if isinstance(model, nn.DataParallel) else model
    ema_model_to_load = ema_model.module if isinstance(ema_model, nn.DataParallel) else ema_model
    
    # Use strict=False to handle architecture changes (e.g., new pga_embed, envelope_proj)
    # Also filter out keys with size mismatches (e.g., changed envelope_fusion dimensions)
    checkpoint_state = checkpoint['model_state_dict']
    model_state = model_to_load.state_dict()
    
    # Filter out incompatible keys (size mismatch)
    compatible_state = {}
    incompatible_keys = []
    for k, v in checkpoint_state.items():
        if k in model_state and v.shape == model_state[k].shape:
            compatible_state[k] = v
        elif k in model_state:
            incompatible_keys.append(f"{k} (ckpt: {v.shape} vs model: {model_state[k].shape})")
    
    missing_keys, unexpected_keys = model_to_load.load_state_dict(compatible_state, strict=False)
    
    # Do the same for EMA model
    ema_ckpt_state = checkpoint['ema_model_state_dict']
    ema_model_state = ema_model_to_load.state_dict()
    ema_compatible = {k: v for k, v in ema_ckpt_state.items() 
                      if k in ema_model_state and v.shape == ema_model_state[k].shape}
    ema_model_to_load.load_state_dict(ema_compatible, strict=False)
    
    if missing_keys:
        print(f"  ⚠️  New model layers (randomly initialized): {missing_keys}")
    if incompatible_keys:
        print(f"  ⚠️  Shape-mismatched layers (re-initialized): {incompatible_keys}")
    if unexpected_keys:
        print(f"  ℹ️  Removed old layers (ignored): {unexpected_keys}")
    if missing_keys or incompatible_keys:
        print(f"     These layers will be trained from scratch")
    
    # Try to load optimizer state (may fail if architecture changed significantly)
    try:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    except (ValueError, KeyError) as e:
        print(f"  ⚠️  Could not restore optimizer state (architecture changed): {e}")
        print(f"     Optimizer will start fresh")
    
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        try:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        except Exception:
            print(f"  ⚠️  Could not restore scheduler state, starting fresh")
    
    # CRITICAL FIX: Restore GradScaler state for mixed precision continuity
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        try:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            print(f"  ✅ GradScaler state restored from checkpoint")
        except Exception as e:
            print(f"  ⚠️  Could not restore GradScaler state: {e}")
            print(f"     Starting fresh - loss scale may be suboptimal initially")
    
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    
    # Load normalization statistics if available
    signal_mean = checkpoint.get('signal_mean', 0.0)
    signal_std = checkpoint.get('signal_std', 1.0)
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Resuming from epoch {epoch}, loss {loss:.6f}")
    print(f"Signal statistics - Mean: {signal_mean:.6f}, Std: {signal_std:.6f}")


def main():
    args = parse_args()
    
    # Setup device and GPU optimizations
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"🚀 GPU PARALLEL PROCESSING CONFIGURATION")
    print(f"{'='*60}")
    print(f"Device: {device}")
    
    if torch.cuda.is_available() and args.device == 'cuda':
        # Enable CUDA optimizations
        torch.backends.cudnn.benchmark = True  # Auto-tune kernels for better performance
        torch.backends.cudnn.enabled = True
        torch.cuda.empty_cache()  # Clear cache before training
        
        print(f"✅ CUDA optimizations enabled")
        print(f"   Available GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"      Memory: {props.total_memory / 1e9:.2f} GB")
            print(f"      Compute Capability: {props.major}.{props.minor}")
        
        if args.multi_gpu and torch.cuda.device_count() > 1:
            print(f"✅ Multi-GPU training enabled with {torch.cuda.device_count()} GPUs")
        
        if args.mixed_precision:
            print(f"✅ Mixed precision training (FP16) enabled for faster training")
        
        print(f"   DataLoader workers: {args.num_workers} (optimized for GPU)")
    else:
        print(f"⚠️  CUDA not available, using CPU")
        args.multi_gpu = False
        args.mixed_precision = False
    
    print(f"{'='*60}\n")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'generated'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'tensorboard'), exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"📁 OUTPUT CONFIGURATION")
    print(f"{'='*60}")
    print(f"Output directory: {os.path.abspath(args.output_dir)}")
    print(f"  • Checkpoints: {os.path.abspath(args.output_dir)}/*.pt")
    print(f"  • Generated samples: {os.path.abspath(os.path.join(args.output_dir, 'generated'))}")
    print(f"  • TensorBoard logs: {os.path.abspath(os.path.join(args.output_dir, 'tensorboard'))}")
    print(f"  • Checkpoint save frequency: Every 10 epochs + best + last")
    print(f"{'='*60}\n")
    
    # Get signal paths
    signal_paths = glob.glob(os.path.join(args.data_dir, '*.npz'))
    print(f"Found {len(signal_paths)} signal files")
    
    if len(signal_paths) == 0:
        raise ValueError(f"No signal files found in {args.data_dir}")
    
    # K-Fold Cross Validation Setup (K=5)
    np.random.seed(42)  # For reproducibility
    np.random.shuffle(signal_paths)
    
    k_folds = 5
    fold_size = len(signal_paths) // k_folds
    folds = []
    
    for i in range(k_folds):
        start_idx = i * fold_size
        end_idx = (i + 1) * fold_size if i < k_folds - 1 else len(signal_paths)
        folds.append(signal_paths[start_idx:end_idx])
    
    print(f"\n{'='*60}")
    print(f"📊 K-FOLD CROSS VALIDATION SETUP (K={k_folds})")
    print(f"{'='*60}")
    print(f"Total signals: {len(signal_paths)}")
    for i, fold in enumerate(folds):
        print(f"  Fold {i+1}: {len(fold)} signals")
    print(f"Each epoch will use a different fold for validation")
    print(f"{'='*60}\n")
    
    # Create model
    model = SignalDiTV2(
        patch_size=100,
        hidden_dim=384,
        num_encoder_layers=4,
        num_decoder_layers=5,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        use_rope=True,
        rope_base=10.0,
        stft_n_fft=512,
        stft_hop_length=256,
        metadata_dim=3,
        metadata_hidden_dims=[64, 128, 256],
        use_frequency_split_patch=args.use_frequency_split_patch,
    ).to(device)
    
    # Create EMA model
    ema_model = SignalDiTV2(
        patch_size=100,
        hidden_dim=384,
        num_encoder_layers=4,
        num_decoder_layers=5,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        use_rope=True,
        rope_base=10.0,
        stft_n_fft=512,
        stft_hop_length=256,
        metadata_dim=3,
        metadata_hidden_dims=[64, 128, 256],
        use_frequency_split_patch=args.use_frequency_split_patch,
    ).to(device)
    
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    
    # Wrap model with DataParallel for multi-GPU training
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"\n🔧 Wrapping model with DataParallel for {torch.cuda.device_count()} GPUs...")
        model = nn.DataParallel(model)
        ema_model = nn.DataParallel(ema_model)
        print(f"✅ Model parallelized across GPUs: {list(range(torch.cuda.device_count()))}")
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params / 1e6:.2f}M")
    
    # Create standard DDPM noise schedule
    noise_schedule = get_noise_schedule(
        num_steps=1000,
        beta_start=0.0001,
        beta_end=0.02
    )
    print(f"Noise schedule: {len(noise_schedule['betas'])} timesteps")
    print(f"Beta range: [{noise_schedule['betas'][0]:.6f}, {noise_schedule['betas'][-1]:.6f}]")
    
    # Optimizer and scheduler with warmup
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.01
    )
    
    # Add warmup: gradually increase LR from 0 to target over first 10 epochs
    warmup_epochs = 10
    scheduler_main = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - warmup_epochs,
        eta_min=1e-6
    )
    scheduler_warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_main],
        milestones=[warmup_epochs]
    )
    
    # TensorBoard
    writer = SummaryWriter(os.path.join(args.output_dir, 'tensorboard'))
    
    # Initialize mixed precision scaler for GPU acceleration
    scaler = GradScaler() if args.mixed_precision and torch.cuda.is_available() else None
    if scaler:
        print(f"✅ Mixed precision scaler initialized")
    
    # Compute dataset statistics for normalization
    signal_mean = 0.0
    signal_std = 1.0
    envelope_mean = 0.0
    envelope_std = 1.0
    
    if args.normalize:
        print(f"\n{'='*50}")
        print("Computing dataset statistics for normalization...")
        print(f"{'='*50}")
        stats = compute_dataset_statistics(signal_paths, max_samples=500)
        signal_mean = stats['signal_mean']
        signal_std = stats['signal_std']
        envelope_mean = stats['envelope_mean']
        envelope_std = stats['envelope_std']
        print(f"✅ NORMALIZATION ENABLED - Signals will be normalized to target_std={args.target_std}")
        print(f"   This is CRITICAL for stable training!")
        print(f"\nLoss configuration:")
        print(f"  Loss weighting: {args.loss_type}")
        print(f"  Min-SNR gamma: {args.min_snr_gamma}")
        print(f"  Gradient clipping: {args.grad_clip}")
        print(f"  Loss function: {'L1' if args.use_l1_loss else 'MSE'}")
        print(f"  X0 timestep gate ratio: {args.x0_t_threshold_ratio:.2f}")
        print(f"  STFT loss weight: {args.stft_loss_weight}")
        print(f"  HP residual loss weight: {args.hp_loss_weight}")
        print(f"  Inst. frequency loss weight: {args.if_loss_weight}")
        print(f"  IF loss start epoch: {args.if_loss_start_epoch}")
        print(f"  IF loss every N batches: {args.if_loss_every_n_batches}")
        print(f"  Self-conditioning probability: {args.self_condition_prob}")
        print(f"  Timing log every N batches: {args.log_timing_every}")
    else:
        print(f"\n{'='*50}")
        print(f"⚠️  WARNING: NORMALIZATION DISABLED")
        print(f"{'='*50}")
        print(f"Training on raw signal scale (std ≈ {signal_std:.6f})")
        print(f"This may cause training instability!")
        print(f"Consider using --normalize flag for better results.")
        print(f"{'='*50}\n")
    
    # Auto-resume from checkpoint
    start_epoch = 0
    best_loss = float('inf')
    
    # WARNING: Old checkpoints incompatible with new simplified architecture
    # Priority: 1) --resume argument, 2) best_checkpoint.pt, 3) last_checkpoint.pt
    checkpoint_to_load = None
    if args.resume:
        checkpoint_to_load = args.resume
        print(f"Resuming from specified checkpoint: {checkpoint_to_load}")
    else:
        # Auto-resume from best or last checkpoint
        best_ckpt = os.path.join(args.output_dir, 'best_checkpoint.pt')
        last_ckpt = os.path.join(args.output_dir, 'last_checkpoint.pt')
        if os.path.exists(best_ckpt):
            checkpoint_to_load = best_ckpt
            print(f"Auto-resuming from best checkpoint: {best_ckpt}")
        elif os.path.exists(last_ckpt):
            checkpoint_to_load = last_ckpt
            print(f"Auto-resuming from last checkpoint: {last_ckpt}")
    
    if checkpoint_to_load:
        try:
            load_checkpoint(
                model, ema_model, optimizer, scheduler, checkpoint_to_load, scaler=scaler
            )
            # Reload to get metadata
            checkpoint = torch.load(checkpoint_to_load)
            start_epoch = checkpoint['epoch'] + 1
            best_loss = checkpoint['loss']
            signal_mean = checkpoint.get('signal_mean', 0.0)
            signal_std = checkpoint.get('signal_std', 1.0)
            envelope_mean = checkpoint.get('envelope_mean', 0.0)
            envelope_std = checkpoint.get('envelope_std', 1.0)
            # envelope_mean and envelope_std already computed above from compute_dataset_statistics
            print(f"   Using loaded signal statistics - Mean: {signal_mean:.6f}, Std: {signal_std:.6f}")
            print(f"   Using computed envelope statistics - Mean: {envelope_mean:.6f}, Std: {envelope_std:.6f}")
            
            print(f"✅ Successfully resumed from epoch {start_epoch}, loss: {best_loss:.6f}")
            print(f"📊 Envelope loss weight: {args.envelope_loss_weight}")
        except RuntimeError as e:
            print(f"❌ ERROR loading checkpoint: {e}")
            print(f"   Architecture mismatch detected (old checkpoint has metadata_encoder)")
            print(f"   Starting training from scratch instead...")
            start_epoch = 0
            best_loss = float('inf')
    else:
        print("Starting training from scratch")
    
    # Pre-build train dataloaders per fold once to avoid per-epoch worker/process churn.
    print(f"\n{'='*60}")
    print(f"⚡ BUILDING FOLD TRAIN DATALOADERS (ONCE)")
    print(f"{'='*60}")
    train_loaders = {}
    fold_train_paths = {}
    for fold_idx in range(k_folds):
        val_paths_fold = folds[fold_idx]
        train_paths_fold = [p for i, fold in enumerate(folds) if i != fold_idx for p in fold]
        fold_train_paths[fold_idx] = train_paths_fold
        print(f"Preparing fold {fold_idx + 1}: train={len(train_paths_fold)}, val={len(val_paths_fold)}")
        train_loaders[fold_idx] = create_dataloader_v2(
            train_paths_fold,
            batch_size=args.batch_size,
            pack_size=args.pack_size,
            max_length=50000,
            num_workers=args.num_workers,
            shuffle=True,
            sample_rate=100.0,
            min_length=5000,
            validate_signals=False
        )

    # Training loop with K-Fold Cross Validation
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*50}")
        
        # Select validation fold for this epoch (rotate through folds)
        val_fold_idx = epoch % k_folds
        val_paths = folds[val_fold_idx]
        train_paths = fold_train_paths[val_fold_idx]
        
        print(f"Using Fold {val_fold_idx + 1} for validation ({len(val_paths)} signals)")
        print(f"Training on {len(train_paths)} signals")
        
        # Reuse pre-built fold dataloader.
        train_loader = train_loaders[val_fold_idx]
        
        # Train
        train_loss = train_epoch(
            model,
            ema_model,
            train_loader,
            noise_schedule,
            optimizer,
            device,
            epoch,
            writer,
            signal_mean=signal_mean,
            signal_std=signal_std,
            envelope_mean=envelope_mean,
            envelope_std=envelope_std,
            normalize=args.normalize,
            target_std=args.target_std,
            loss_type=args.loss_type,
            min_snr_gamma=args.min_snr_gamma,
            grad_clip=args.grad_clip,
            use_l1_loss=args.use_l1_loss,
            envelope_loss_weight=args.envelope_loss_weight,
            x0_loss_weight=args.x0_loss_weight,
            stft_loss_weight=args.stft_loss_weight,
            hp_loss_weight=args.hp_loss_weight,
            if_loss_weight=args.if_loss_weight,
            if_loss_start_epoch=args.if_loss_start_epoch,
            if_loss_every_n_batches=args.if_loss_every_n_batches,
            x0_t_threshold_ratio=args.x0_t_threshold_ratio,
            self_condition_prob=args.self_condition_prob,
            sample_rate=100.0,
            lowpass_cutoff=1.0,
            log_timing_every=args.log_timing_every,
            scaler=scaler,
            use_mixed_precision=args.mixed_precision
        )
        
        # Log
        writer.add_scalar('Loss/train_epoch', train_loss, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch {epoch} - Train Loss: {train_loss:.6f}")
        
        # Scheduler step
        scheduler.step()
        
        # K-Fold Validation: run expensive DDIM validation only every 20 epochs.
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            eval_model = model if epoch < 20 else ema_model
            evaluate_kfold(
                eval_model,
                val_paths,
                noise_schedule,
                device,
                epoch,
                args.output_dir,
                writer,
                val_fold_idx,
                signal_mean=signal_mean,
                signal_std=signal_std,
                envelope_mean=envelope_mean,
                envelope_std=envelope_std,
                normalize=args.normalize,
                target_std=args.target_std,
                sample_rate=100.0,
                is_last_epoch=(epoch == args.epochs - 1),
                max_validation_samples=5,
            )
        else:
            print("Skipping DDIM validation this epoch (scheduled every 20 epochs)")
        
        # Save checkpoints
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            save_checkpoint(
                model,
                ema_model,
                optimizer,
                scheduler,
                epoch,
                train_loss,
                args.output_dir,
                filename=f'checkpoint_epoch_{epoch:04d}.pt',
                signal_mean=signal_mean,
                signal_std=signal_std,
                envelope_mean=envelope_mean,
                envelope_std=envelope_std,
                scaler=scaler
            )
        
        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            save_checkpoint(
                model,
                ema_model,
                optimizer,
                scheduler,
                epoch,
                train_loss,
                args.output_dir,
                filename='best_checkpoint.pt',
                signal_mean=signal_mean,
                signal_std=signal_std,
                envelope_mean=envelope_mean,
                envelope_std=envelope_std,
                scaler=scaler
            )
        
        # Save last checkpoint
        save_checkpoint(
            model,
            ema_model,
            optimizer,
            scheduler,
            epoch,
            train_loss,
            args.output_dir,
            filename='last_checkpoint.pt',
            signal_mean=signal_mean,
            scaler=scaler,
            signal_std=signal_std,
            envelope_mean=envelope_mean,
            envelope_std=envelope_std
        )
    
    writer.close()
    print("\nTraining completed!")


if __name__ == '__main__':
    main()
