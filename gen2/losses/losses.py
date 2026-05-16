"""
Loss functions for Signal DiT V2 training.

Includes:
    - SNR-weighted diffusion loss
    - Envelope shape + amplitude matching
    - Multi-resolution STFT loss with HF emphasis
    - High-pass residual loss
    - Instantaneous-frequency regulariser
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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
