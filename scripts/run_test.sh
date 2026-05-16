#!/bin/bash
# Run the testing pipeline on test_data
#
# Usage:
#   bash scripts/run_test.sh
#   bash scripts/run_test.sh --ddim_steps 100   # more sampling steps for better quality

set -euo pipefail

echo "========================================================================"
echo "🧪 Running Test Pipeline — Signal DiT V2"
echo "========================================================================"
echo ""
echo "Steps:"
echo "  1. Preprocess AT2 → NPZ  (lowpass extraction + envelope)"
echo "  2. Load best checkpoint from outputs/"
echo "  3. DDIM sampling for broadband generation"
echo "  4. Plot signal comparisons + Fourier Amplitude Spectra"
echo ""
echo "========================================================================"
echo ""

# Activate virtual environment if present
if [ -d "mtp" ]; then
    echo "Activating virtual environment..."
    source mtp/bin/activate
fi

python scripts/test.py \
    --test_dir test_data \
    --checkpoint outputs/best_checkpoint.pt \
    --output_dir test_results \
    --ddim_steps 50 \
    --use_ema \
    "$@"

echo ""
echo "========================================================================"
echo "✅ Testing complete!"
echo ""
echo "Results:"
echo "  Signal plots:  test_results/signal_plots/"
echo "  FAS plots:     test_results/fas_plots/"
echo "  Metrics CSV:   test_results/test_metrics.csv"
echo "========================================================================"
