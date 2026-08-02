"""Dataset and dataloader helpers for Signal DiT V2 training."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from scipy.signal import hilbert
except Exception:  # pragma: no cover - optional fallback
    hilbert = None


PATCH_SIZE = 100  # Must match model patch size


class EarthquakeSignalDatasetV2(Dataset):
    """Load preprocessed NPZ files for broadband/lowpass/envelope signals."""

    def __init__(
        self,
        signal_paths: List[str],
        max_length: int = 50000,
        min_length: int = 5000,
        sample_rate: float = 100.0,
        validate_signals: bool = False,
    ) -> None:
        self.signal_paths = [p for p in signal_paths if p.endswith(".npz")]
        self.max_length = max_length
        self.min_length = min_length
        self.sample_rate = sample_rate

        if validate_signals:
            self.signal_paths = [p for p in self.signal_paths if self._is_valid_file(p)]

        if not self.signal_paths:
            raise ValueError("No valid NPZ files found for dataset")

    def __len__(self) -> int:
        return len(self.signal_paths)

    def _is_valid_file(self, path: str) -> bool:
        try:
            with np.load(path) as data:
                if "signal_broadband" not in data or "signal_lowfreq" not in data:
                    return False
                signal_len = int(np.array(data["signal_broadband"]).size)
                return signal_len >= self.min_length
        except Exception:
            return False

    def _load_signal(self, data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
        arr = np.array(data[key]).squeeze()
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        return arr

    def _compute_envelope(self, lowpass: np.ndarray) -> np.ndarray:
        if hilbert is None:
            return np.abs(lowpass)
        try:
            return np.abs(hilbert(lowpass))
        except Exception:
            return np.abs(lowpass)

    def _trim_to_patch(self, length: int) -> int:
        length = min(length, self.max_length)
        length = (length // PATCH_SIZE) * PATCH_SIZE
        return max(length, PATCH_SIZE)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path = self.signal_paths[idx]
        with np.load(path) as data:
            broadband = self._load_signal(data, "signal_broadband")
            lowpass = self._load_signal(data, "signal_lowfreq")
            if "signal_envelope" in data:
                envelope = self._load_signal(data, "signal_envelope")
            else:
                envelope = self._compute_envelope(lowpass)

            length = min(len(broadband), len(lowpass), len(envelope))
            length = self._trim_to_patch(length)

            broadband = broadband[:length]
            lowpass = lowpass[:length]
            envelope = envelope[:length]

            pga_lowfreq = float(data.get("pga_lowfreq", 0.0))
            pga_broadband = float(data.get("pga_broadband", 0.0))

        # Metadata is currently ignored by the model, keep a stable 3D vector
        metadata = np.array([pga_lowfreq, pga_broadband, self.sample_rate], dtype=np.float32)

        return {
            "broadband": torch.tensor(broadband, dtype=torch.float32),
            "lowpass": torch.tensor(lowpass, dtype=torch.float32),
            "envelope": torch.tensor(envelope, dtype=torch.float32),
            "metadata": torch.tensor(metadata, dtype=torch.float32),
            "actual_length": length,
            "file_path": path,
        }


def _pad_to_length(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.numel() == length:
        return x
    padded = torch.zeros(length, dtype=x.dtype)
    padded[: x.numel()] = x
    return padded


def create_dataloader_v2(
    signal_paths: List[str],
    batch_size: int = 4,
    pack_size: int = 2,
    max_length: int = 50000,
    num_workers: int = 0,
    shuffle: bool = True,
    sample_rate: float = 100.0,
    min_length: int = 5000,
    validate_signals: bool = False,
) -> DataLoader:
    """Create a DataLoader for training. pack_size is kept for API compatibility."""

    dataset = EarthquakeSignalDatasetV2(
        signal_paths=signal_paths,
        max_length=max_length,
        min_length=min_length,
        sample_rate=sample_rate,
        validate_signals=validate_signals,
    )

    def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        lengths = [item["broadband"].numel() for item in batch]
        max_len = max(lengths)

        broadband = torch.stack([_pad_to_length(item["broadband"], max_len) for item in batch])
        lowpass = torch.stack([_pad_to_length(item["lowpass"], max_len) for item in batch])
        envelope = torch.stack([_pad_to_length(item["envelope"], max_len) for item in batch])
        metadata = torch.stack([item["metadata"] for item in batch])

        # Use repeat to avoid shared storage views that break pin_memory.
        position_ids = torch.arange(max_len, dtype=torch.long).unsqueeze(0).repeat(len(batch), 1)

        return {
            "broadband": broadband,
            "lowpass": lowpass,
            "envelope": envelope,
            "metadata": metadata,
            "boundaries": None,
            "actual_length": max_len,
            "position_ids": position_ids,
        }

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
