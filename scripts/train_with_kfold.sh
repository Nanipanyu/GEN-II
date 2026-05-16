#!/bin/bash
# K-Fold Cross Validation Training Script
# Starts fresh training with comprehensive K-fold validation

set -euo pipefail

echo "========================================================================"
echo "🚀 Starting Training with K-Fold Cross Validation (K=5)"
echo "========================================================================"
echo ""
echo "Features:"
echo "  ✅ K-Fold Cross Validation with rotating folds"
echo "  ✅ Comprehensive metrics (MSE, MAE, PGA error, envelope correlation)"
echo "  ✅ Individual comparison plots for each validation sample"
echo "  ✅ TensorBoard logging for all metrics"
echo "  ✅ Scheduled validation every 20 epochs (plus final epoch)"
echo ""
echo "Output:"
echo "  • Checkpoints: outputs/*.pt"
echo "  • Validation plots: outputs/validation_plots/epoch_XXXX/"
echo "  • TensorBoard: outputs/tensorboard/"
echo ""
echo "========================================================================"
echo ""

# Activate virtual environment if needed
if [ -d "mtp" ]; then
    echo "Activating virtual environment..."
    source mtp/bin/activate
fi

# Start training
python scripts/train.py \
    --data_dir data_prep_acc/processed_dynamic \
    --output_dir outputs \
    --epochs 500 \
    --batch_size 2 \
    --pack_size 2 \
    --lr 1e-4 \
    --num_workers 4 \
    --normalize \
    --target_std 1.0 \
    --loss_type truncated_snr \
    --min_snr_gamma 5.0 \
    --grad_clip 1.0 \
    --envelope_loss_weight 0.3 \
    --x0_loss_weight 0.1 \
    --stft_loss_weight 0.3 \
    --hp_loss_weight 0.2 \
    --if_loss_weight 0.0 \
    --x0_t_threshold_ratio 0.6 \
    --self_condition_prob 0.3 \
    --log_timing_every 20 \
    --mixed_precision

echo ""
echo "========================================================================"
echo "Training complete!"
echo ""
echo "To view results:"
echo "  tensorboard --logdir outputs/tensorboard --port 6006"
echo ""
echo "To check validation plots:"
echo "  ls -lh outputs/validation_plots/epoch_*/"
echo ""
echo "========================================================================"
