"""
GEN-II: Signal Diffusion Transformer V2

A diffusion-based deep learning framework for broadband seismic signal
generation conditioned on low-frequency waveforms.

Architecture highlights:
    - Rotary Position Embeddings (RoPE) for variable-length generalisation
    - Packed attention with block-diagonal masks
    - Spectral ControlNet for frequency-domain conditioning
    - Envelope-aware FiLM modulation
    - Standard DDPM / DDIM diffusion
"""

__version__ = "2.0.0"
