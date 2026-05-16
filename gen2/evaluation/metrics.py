"""
Per-sample evaluation metrics for seismic signal comparison.
"""

import numpy as np


def compute_metrics(gen_np, orig_np):
    """
    Compute evaluation metrics between generated and original signals.

    Args:
        gen_np: Generated signal numpy array [seq_len]
        orig_np: Original signal numpy array [seq_len]

    Returns:
        dict with mse, mae, pga_gen, pga_orig, pga_error_pct, env_corr
    """
    from scipy.signal import hilbert as scipy_hilbert

    mse = float(np.mean((gen_np - orig_np) ** 2))
    mae = float(np.mean(np.abs(gen_np - orig_np)))

    pga_gen = float(np.max(np.abs(gen_np)))
    pga_orig = float(np.max(np.abs(orig_np)))
    pga_err_pct = abs(pga_gen - pga_orig) / pga_orig * 100 if pga_orig > 0 else 0.0

    # Envelope correlation (smoothed Hilbert envelope)
    try:
        gen_env = np.abs(scipy_hilbert(gen_np))
        orig_env = np.abs(scipy_hilbert(orig_np))
    except Exception:
        gen_env = np.abs(gen_np)
        orig_env = np.abs(orig_np)

    window = min(400, len(gen_env) // 10)
    if window > 1:
        kernel = np.ones(window) / window
        gen_env = np.convolve(gen_env, kernel, mode='same')
        orig_env = np.convolve(orig_env, kernel, mode='same')

    env_corr = float(np.corrcoef(gen_env, orig_env)[0, 1])

    return {
        'mse': mse,
        'mae': mae,
        'pga_gen': pga_gen,
        'pga_orig': pga_orig,
        'pga_error_pct': pga_err_pct,
        'env_corr': env_corr,
    }
