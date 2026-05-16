#!/bin/bash

# Script to restart training with fixed settings
# CRITICAL: This will start FRESH training (no resume from old broken checkpoints)

echo "=================================================="
echo "🔧 RESTARTING TRAINING WITH CRITICAL FIXES"
echo "=================================================="
echo ""

# Check if in correct directory
if [ ! -f "scripts/train.py" ]; then
    echo "❌ ERROR: Not in correct directory!"
    echo "   Please run from the project root (where scripts/ directory is)"
    exit 1
fi

# Check if data exists
if [ ! -d "data_prep_acc/processed_dynamic" ]; then
    echo "❌ ERROR: Data directory not found!"
    echo "   Expected: data_prep_acc/processed_dynamic"
    exit 1
fi

# Count data files
NUM_FILES=$(find data_prep_acc/processed_dynamic -name "*.npz" | wc -l)
echo "✅ Found $NUM_FILES signal files"

if [ $NUM_FILES -eq 0 ]; then
    echo "❌ ERROR: No .npz files found in data directory!"
    exit 1
fi

# Check GPU
if command -v nvidia-smi &> /dev/null; then
    echo "✅ GPU available:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
else
    echo "⚠️  WARNING: No GPU detected, training will be very slow!"
fi

echo ""
echo "=================================================="
echo "🚨 IMPORTANT: OLD CHECKPOINTS WILL BE ARCHIVED"
echo "=================================================="
echo ""

# Archive old broken model
if [ -d "outputs" ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    BACKUP_DIR="outputs_OLD_${TIMESTAMP}"
    echo "📦 Archiving old model..."
    mv outputs "$BACKUP_DIR"
    echo "   Moved to: $BACKUP_DIR"
fi

# Create fresh directory
mkdir -p outputs
echo "✅ Created fresh model directory: outputs"

echo ""
echo "=================================================="
echo "🚀 STARTING FRESH TRAINING WITH FIXES"
echo "=================================================="
echo ""
echo "Key changes applied:"
echo "  ✓ Normalization ENABLED (default=True)"
echo "  ✓ ControlNet scale: 0.1 → 1.0"
echo "  ✓ Learning rate: 1e-4 → 5e-5 with warmup"
echo "  ✓ SNR weighting: min_snr → truncated_snr"
echo "  ✓ Better diagnostics added"
echo ""
echo "Press Ctrl+C to cancel, or Enter to start training..."
read

# Activate virtual environment if not already active
if [ -z "$VIRTUAL_ENV" ]; then
    echo "🔄 Activating virtual environment..."
    if [ -f "mtp/bin/activate" ]; then
        source mtp/bin/activate
    else
        echo "⚠️  Virtual environment not found, proceeding anyway..."
    fi
fi

# Start training with fixed settings
echo "🏃 Starting training..."
echo ""

python scripts/train.py \
    --data_dir data_prep_acc/processed_dynamic \
    --output_dir outputs \
    --batch_size 2 \
    --pack_size 1 \
    --epochs 500 \
    --mixed_precision \
    --multi_gpu \
    2>&1 | tee outputs/training.log

# Note: --normalize is now TRUE by default, no need to specify!

echo ""
echo "=================================================="
echo "Training completed or interrupted"
echo "=================================================="
echo ""
echo "Check results:"
echo "  Generated samples: outputs/generated/"
echo "  TensorBoard: tensorboard --logdir outputs/tensorboard"
echo "  Training log: outputs/training.log"
echo ""
