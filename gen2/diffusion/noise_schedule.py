"""
Linear DDPM noise schedule construction.

Used by both training and inference to ensure identical noise distributions.
"""

import torch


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
