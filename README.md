# GEN-II: Signal Diffusion Transformer V2

A diffusion-based deep learning framework for **broadband seismic signal generation** conditioned on low-frequency waveforms.

---

## Architecture Overview

The model uses a **Diffusion Transformer (DiT)** architecture with several domain-specific innovations:

| Component | Description |
|---|---|
| **SignalDiTV2** | Encoder–decoder transformer with FiLM-modulated timestep conditioning |
| **Spectral ControlNet** | STFT-based frequency-domain feature injection into encoder blocks |
| **RoPE** | Rotary Position Embeddings for variable-length sequence generalization |
| **Packed Attention** | Block-diagonal attention masks for efficient variable-length batching |
| **Metadata Encoder** | Cross-attention conditioning on seismic metadata (magnitude, Vs30, distance) |

### Diffusion Process

- **Forward**: Standard DDPM with linear noise schedule (1000 timesteps)
- **Reverse**: DDIM sampling (50 steps, deterministic) for fast inference
- **Normalization**: Lowpass-relative normalization (each signal scaled by its own lowpass peak)
- **Loss**: SNR-weighted noise prediction + envelope matching + multi-resolution STFT + high-pass residual

---

## Project Structure

```
GEN-II/
├── gen2/                          Python package (core library)
│   ├── model/                     Architecture components
│   │   ├── signal_dit.py          Main DiT model
│   │   ├── spectral_controlnet.py STFT-based ControlNet
│   │   ├── rope_embeddings.py     Rotary Position Embeddings
│   │   ├── packed_attention.py    Variable-length packed attention
│   │   └── metadata_encoder.py   Metadata cross-attention
│   ├── data/                      Data pipeline
│   │   ├── dataset.py             Dataset & packed collation
│   │   └── preprocessing.py       AT2 → NPZ signal processing
│   ├── diffusion/                 Diffusion utilities
│   │   ├── noise_schedule.py      Linear DDPM noise schedule
│   │   └── sampling.py            DDIM broadband generation
│   ├── losses/                    Training objectives
│   │   └── losses.py              SNR loss, envelope, STFT, HP, IF
│   └── evaluation/                Metrics & evaluation
│       ├── gof_metrics.py         Goodness-of-Fit (Anderson 2004)
│       └── metrics.py             MSE, MAE, PGA, envelope correlation
│
├── configs/
│   └── default.py                 All hyperparameter defaults
│
├── scripts/                       Runnable entry points
│   ├── train.py                   Training with K-fold validation
│   ├── test.py                    Inference & evaluation pipeline
│   ├── preprocess.py              AT2 → NPZ preprocessing
│   ├── train_with_kfold.sh        Training launcher script
│   ├── run_test.sh                Testing launcher script
│   └── restart_training.sh        Fresh training restart
│
├── test_data/                     Sample AT2 test files
├── legacy/matlab/                 Original MATLAB GOF scripts (reference)
├── setup.py                       Package installation
├── requirements.txt               Python dependencies
└── README.md                      This file
```

---

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd GEN-II

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install gen2 package in development mode
pip install -e .
```

---

## Data Preparation

### Step 1: Organize Raw Data

Place raw AT2 earthquake records in a directory:
```
data_prep_acc/rawdata/
├── RSN001_EVENT_STATION.AT2
├── RSN002_EVENT_STATION.AT2
└── ...
```

### Step 2: Preprocess

```bash
# For training data (variable-length, preserves original sampling rates)
python gen2/data/preprocessing.py

# For test data (AT2 → NPZ)
python scripts/preprocess.py --input_dir test_data --output_dir test_data_processed
```

Each NPZ file contains:
- `signal_broadband` — Bandpass filtered (0.1–30 Hz) in physical units
- `signal_lowfreq` — Lowpass filtered (<1 Hz) in physical units
- `signal_envelope` — Hilbert envelope of lowpass signal
- `sampling_rate` — Original sampling rate (Hz)
- `pga_broadband`, `pga_lowfreq` — Peak ground acceleration (reference only)

---

## Training

### Quick Start

```bash
bash scripts/train_with_kfold.sh
```

### Custom Training

```bash
python scripts/train.py \
    --data_dir data_prep_acc/processed_dynamic \
    --output_dir outputs \
    --epochs 500 \
    --batch_size 2 \
    --pack_size 2 \
    --lr 1e-4 \
    --normalize \
    --loss_type truncated_snr \
    --envelope_loss_weight 0.3 \
    --stft_loss_weight 0.3 \
    --mixed_precision
```

### Key Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--normalize` | `True` | Lowpass-relative normalization (critical for stability) |
| `--loss_type` | `truncated_snr` | SNR-based loss weighting strategy |
| `--envelope_loss_weight` | `0.3` | Envelope shape matching weight |
| `--stft_loss_weight` | `0.3` | Multi-resolution STFT loss weight |
| `--mixed_precision` | `True` | FP16 for faster GPU training |
| `--self_condition_prob` | `0.5` | Self-conditioning probability |

### Monitor Training

```bash
tensorboard --logdir outputs/tensorboard --port 6006
```

---

## Testing & Inference

### Quick Start

```bash
bash scripts/run_test.sh
```

### Custom Testing

```bash
python scripts/test.py \
    --test_dir test_data \
    --checkpoint outputs/best_checkpoint.pt \
    --output_dir test_results \
    --ddim_steps 50 \
    --use_ema
```

### Outputs

- `test_results/signal_plots/` — Time-domain comparison (generated vs original vs lowpass)
- `test_results/fas_plots/` — Fourier Amplitude Spectra (linear + log scale)
- `test_results/predicted_signals/` — Generated broadband signals (NPZ)
- `test_results/test_metrics.csv` — Per-sample evaluation metrics
- `test_results/gof_results/` — Goodness-of-Fit scores and plots

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **MSE / MAE** | Waveform-level reconstruction error |
| **PGA Error** | Peak Ground Acceleration mismatch (%) |
| **Envelope Correlation** | Smoothed Hilbert envelope shape similarity |
| **FAS GOF** | Fourier Amplitude Spectrum Goodness-of-Fit (Anderson 2004) |
| **PGA GOF** | Peak acceleration Goodness-of-Fit (Anderson 2004) |

GOF Score interpretation:
- **8–10**: Excellent fit
- **6–8**: Good fit
- **4–6**: Fair fit
- **0–4**: Poor fit

---

## Design Decisions

### Why Raw Signal Scale?
Signals are processed in their original physical units (g). Log-space transformations were removed in favor of lowpass-relative normalization, which provides better numerical stability without distorting the physical amplitude distribution.

### Why Spectral ControlNet?
Low-frequency conditioning alone cannot capture the frequency-domain structure needed for accurate broadband generation. The Spectral ControlNet computes STFT features from the lowpass signal and injects them directly into encoder blocks, giving the model explicit frequency-domain awareness.

### Why Packed Attention?
Seismic signals have highly variable lengths (1k–50k samples). Padding to maximum length wastes computation. Packed attention uses block-diagonal masks to batch variable-length sequences efficiently without padding overhead.

---

## Citation

```bibtex
[CITATION PLACEHOLDER]
```

---

## License

[LICENSE PLACEHOLDER]
