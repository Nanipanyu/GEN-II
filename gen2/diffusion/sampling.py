"""
DDIM sampling for broadband seismic signal generation.

Provides the generate_broadband() function used at inference time.
"""

import torch


@torch.no_grad()
def generate_broadband(
    model, lowpass, envelope, noise_schedule, device,
    num_inference_steps=50, eta=0.0, normalize=True,
):
    """
    Run DDIM sampling to generate a broadband signal from lowpass conditioning.

    Args:
        model: SignalDiTV2 in eval mode.
        lowpass: Lowpass signal tensor [1, seq_len] on *device*.
        envelope: Envelope signal tensor [1, seq_len] on *device*.
        noise_schedule: dict from get_noise_schedule().
        device: torch device.
        num_inference_steps: Number of DDIM steps (default 50).
        eta: DDIM stochasticity (0 = deterministic).
        normalize: Apply lowpass-relative normalization (match training).

    Returns:
        generated: Generated broadband [1, seq_len] in physical units.
        lowpass_denorm: Lowpass in physical units [1, seq_len].
    """
    alphas_cumprod = noise_schedule['alphas_cumprod'].to(device)
    num_timesteps = len(alphas_cumprod)

    # Store physical-scale lowpass for denormalization
    lowpass_original = lowpass.clone()

    # Lowpass-relative normalization (same as training)
    if normalize:
        lowpass_scale = lowpass.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        lowpass = lowpass / lowpass_scale
        envelope = envelope / lowpass_scale

    seq_len = lowpass.shape[-1]
    boundaries = [(0, seq_len)]
    actual_length = seq_len
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    # Dummy metadata (model ignores it in simplified arch, but interface requires it)
    metadata = torch.zeros(1, 3, device=device)

    # Start from pure noise
    x = torch.randn(1, seq_len, device=device)

    # DDIM timestep schedule (linearly spaced, high -> low)
    timesteps = torch.linspace(num_timesteps - 1, 0, num_inference_steps).long()

    for i, t in enumerate(timesteps):
        t_batch = t.expand(1).to(device)
        t_normalized = t_batch.float() / num_timesteps

        predicted_noise = model(
            x,
            t_normalized,
            x_lowpass=lowpass,
            x_envelope=envelope,
            x_self_cond=None,
            metadata=metadata,
            boundaries=boundaries,
            actual_length=actual_length,
            position_ids=position_ids,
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

        # Predict x0
        pred_x0 = (x - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
        pred_x0 = torch.clamp(pred_x0, -30.0, 30.0)

        # DDIM update
        dir_xt = sqrt_one_minus_alpha_t_prev * predicted_noise
        x = sqrt_alpha_t_prev * pred_x0 + dir_xt

        if eta > 0 and i < len(timesteps) - 1:
            noise_scale = eta * sqrt_one_minus_alpha_t_prev
            x = x + noise_scale * torch.randn_like(x)

    generated = x

    # Denormalize back to physical units
    if normalize:
        generated = generated * lowpass_scale
        lowpass_denorm = lowpass * lowpass_scale
    else:
        lowpass_denorm = lowpass

    return generated, lowpass_denorm
