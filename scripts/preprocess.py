#!/usr/bin/env python3
"""
Preprocess AT2 test data into NPZ files for inference.

Reads raw AT2 files from a directory, applies broadband + lowpass filtering,
computes envelope, and saves each component as an NPZ file — the same format
expected by the inference pipeline.

Usage:
    python scripts/preprocess.py --input_dir test_data --output_dir test_data_processed
"""

import numpy as np
import os
import glob
import argparse
from scipy import signal
from scipy.signal import hilbert


def read_at2_file(file_path):
    """Read AT2 format earthquake data.

    Returns:
        acceleration: numpy array of acceleration values
        sampling_rate: sampling rate in Hz
        dt: time step in seconds
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()

    # Parse header - format: "NPTS=   8900, DT=   .0100 SEC"
    header_line = lines[3].strip()

    # Extract NPTS
    npts_part = header_line.split(',')[0]
    npts = int(npts_part.split('=')[1].strip())

    # Extract DT
    dt_part = header_line.split(',')[1]
    dt = float(dt_part.split('=')[1].replace('SEC', '').strip())

    # Read data values (skip header lines)
    data_lines = lines[4:]
    values = []
    for line in data_lines:
        values.extend([float(x) for x in line.split()])

    acceleration = np.array(values[:npts])
    sampling_rate = 1.0 / dt

    return acceleration, sampling_rate, dt


def apply_filters(signal_data, sampling_rate):
    """Apply broadband bandpass and lowpass filters.

    Returns:
        broadband: bandpass filtered signal (0.1–30 Hz)
        lowfreq: lowpass filtered signal (<1 Hz)
    """
    nyquist = sampling_rate / 2

    # Broadband filter: 0.1–30 Hz
    low_broad = 0.1 / nyquist
    high_broad = min(30.0 / nyquist, 0.95)

    if high_broad > low_broad and low_broad < 0.95:
        try:
            sos_broad = signal.butter(4, [low_broad, high_broad], btype='band', output='sos')
            broadband = signal.sosfilt(sos_broad, signal_data)
        except Exception:
            broadband = signal_data.copy()
    else:
        broadband = signal_data.copy()

    # Lowpass filter: <1 Hz
    low_freq_cutoff = min(1.0 / nyquist, 0.45)
    try:
        sos_low = signal.butter(4, low_freq_cutoff, btype='low', output='sos')
        lowfreq = signal.sosfilt(sos_low, signal_data)
    except Exception:
        lowfreq = signal_data.copy()

    return broadband, lowfreq


def preprocess_at2_files(input_dir, output_dir):
    """Convert all AT2 files in *input_dir* to NPZ files in *output_dir*."""
    os.makedirs(output_dir, exist_ok=True)

    at2_files = sorted(glob.glob(os.path.join(input_dir, '*.AT2')))
    if not at2_files:
        print(f"❌ No AT2 files found in {input_dir}")
        return []

    print(f"🔍 Found {len(at2_files)} AT2 files in {input_dir}")

    processed_paths = []

    for file_path in at2_files:
        try:
            acceleration, original_rate, dt = read_at2_file(file_path)
            duration = len(acceleration) / original_rate

            print(f"\n📁 Processing: {os.path.basename(file_path)}")
            print(f"   Samples: {len(acceleration)}, Rate: {original_rate:.1f} Hz, Duration: {duration:.1f}s")

            # Apply filters
            broadband, lowfreq = apply_filters(acceleration, original_rate)

            # PGA values for reference
            pga_broadband = float(np.max(np.abs(broadband)))
            pga_lowfreq = float(np.max(np.abs(lowfreq)))

            # Precompute lowpass envelope
            envelope_lowfreq = np.abs(hilbert(lowfreq))

            # Save as NPZ (same format as training preprocessing)
            output_name = os.path.basename(file_path).replace('.AT2', '_processed.npz')
            output_path = os.path.join(output_dir, output_name)

            np.savez_compressed(
                output_path,
                signal_broadband=broadband,
                signal_lowfreq=lowfreq,
                signal_envelope=envelope_lowfreq,
                pga_broadband=pga_broadband,
                pga_lowfreq=pga_lowfreq,
                sampling_rate=original_rate,
                duration=duration,
                actual_samples=len(acceleration),
                file_path=file_path,
            )

            print(f"   ✅ Saved: {output_name}")
            print(f"   PGA broadband: {pga_broadband:.6f}")
            print(f"   Signal range: [{broadband.min():.6f}, {broadband.max():.6f}]")

            processed_paths.append(output_path)

        except Exception as e:
            print(f"   ❌ Error processing {file_path}: {e}")
            continue

    print(f"\n🎉 Preprocessing complete: {len(processed_paths)}/{len(at2_files)} files")
    return processed_paths


def main():
    parser = argparse.ArgumentParser(description='Preprocess AT2 test data')
    parser.add_argument('--input_dir', type=str, default='test_data',
                        help='Directory containing raw AT2 files')
    parser.add_argument('--output_dir', type=str, default='test_data_processed',
                        help='Directory to save processed NPZ files')
    args = parser.parse_args()

    preprocess_at2_files(args.input_dir, args.output_dir)


if __name__ == '__main__':
    main()
