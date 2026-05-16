"""
Model architecture components for Signal DiT V2.

Modules:
    signal_dit          – Main SignalDiTV2 transformer model
    spectral_controlnet – STFT-based ControlNet adapter
    rope_embeddings     – Rotary Position Embeddings (1D)
    packed_attention    – Block-diagonal packed attention
    metadata_encoder    – Metadata cross-attention encoder
"""

from gen2.model.signal_dit import SignalDiTV2
from gen2.model.spectral_controlnet import SpectralControlNet
from gen2.model.rope_embeddings import RotaryPositionEmbedding
from gen2.model.packed_attention import PackedMultiHeadAttention, PackedSequenceManager
from gen2.model.metadata_encoder import MetadataEncoder, MetadataConditionedBlock
