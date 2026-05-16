"""
Loss functions for Signal DiT V2 training.

Modules:
    losses – SNR-weighted diffusion loss, envelope loss, multi-resolution
             STFT loss, high-pass residual loss, instantaneous-frequency loss
"""

from gen2.losses.losses import (
    compute_snr_weights,
    compute_loss_with_weighting,
    compute_envelope_torch,
    compute_relative_envelope_loss,
    MultiResSTFTLoss,
    compute_hp_residual_loss,
    instantaneous_frequency_loss,
)
