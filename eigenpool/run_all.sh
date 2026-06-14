#!/bin/bash
# =============================================================================
# EigenPool Training Script: Baseline vs ICE (CE + SVD)
# 8 GPUs parallel: each dataset on a separate GPU
# =============================================================================

set -e

# ---- Step 1: Download TU Datasets ----
DATA_DIR="data"
mkdir -p "$DATA_DIR"

DATASETS=("MUTAG" "PROTEINS" "DD" "NCI1" "NCI109" "IMDB-BINARY" "IMDB-MULTI" "COLLAB")
NUM_CLASSES=(2 2 2 2 2 2 3 3)
# Feature types: datasets with node labels use 'node-label', others use 'deg'
FEAT_TYPES=("node-label" "node-label" "node-label" "node-label" "node-label" "deg" "deg" "deg")
# Max nodes (filter out very large graphs for efficiency)
MAX_NODES=(500 500 1000 500 500 500 500 500)
# Min nodes
MIN_NODES=(0 0 0 0 0 0 0 0)
# Pool sizes (hierarchical pooling ratios)
POOL_SIZES=("10" "10" "20_5" "10" "10" "10" "10" "10")

echo "=== Downloading TU Datasets ==="
for ds in "${DATASETS[@]}"; do
    if [ ! -d "$DATA_DIR/$ds" ]; then
        echo "Downloading $ds..."
        wget -q "https://www.chrsmrrs.com/graphkerneldatasets/${ds}.zip" -O "/tmp/${ds}.zip"
        unzip -q -o "/tmp/${ds}.zip" -d "$DATA_DIR/"
        rm "/tmp/${ds}.zip"
        echo "$ds downloaded."
    else
        echo "$ds already exists, skipping."
    fi
done

echo "=== All datasets ready ==="

# ---- Step 2: Run Baseline EigenPool (no ICE) ----
echo ""
echo "=============================================="
echo "  Running BASELINE EigenPool (8 datasets)"
echo "=============================================="

for i in "${!DATASETS[@]}"; do
    ds="${DATASETS[$i]}"
    nc="${NUM_CLASSES[$i]}"
    ft="${FEAT_TYPES[$i]}"
    mn="${MAX_NODES[$i]}"
    minn="${MIN_NODES[$i]}"
    ps="${POOL_SIZES[$i]}"
    gpu=$((i % 8))

    echo "[GPU $gpu] Starting baseline: $ds"
    CUDA_VISIBLE_DEVICES=$gpu python train.py \
        --bmname "$ds" \
        --datadir "$DATA_DIR" \
        --num-classes $nc \
        --feat "$ft" \
        --max-nodes $mn \
        --min_nodes $minn \
        --pool_sizes "$ps" \
        --num_pool_matrix 1 \
        --num_pool_final_matrix 0 \
        --hidden-dim 64 \
        --output-dim 64 \
        --num-gc-layers 3 \
        --lr 0.001 \
        --clip 2.0 \
        --batch-size 20 \
        --epochs 200 \
        --dropout 0.0 \
        --weight_decay 0.0001 \
        --normalize 1 \
        --pred_hidden "64" \
        --concat 1 \
        --mask 1 \
        --norm "l2" \
        --with_test 1 \
        --con_final 1 \
        --device "cuda:0" \
        --use_edgefeat 0 \
        --use_SVD 0 \
        --SVD_only 0 \
        --edge_pool_weight 0.5 \
        --Eigen_concat_Singular 0 \
        --use_simple_gat 0 \
        --egat_hidden_dims 64 \
        --egat_dropout 0.1 \
        --egat_alpha 0.2 \
        --egat_num_heads 4 \
        --DSN 1 \
        > "logs/baseline_${ds}.log" 2>&1 &
done

echo "Waiting for all baseline runs to finish..."
wait
echo "=== Baseline EigenPool done ==="

# ---- Step 3: Run ICE EigenPool (CE + SVD) ----
echo ""
echo "=============================================="
echo "  Running ICE EigenPool: CE + SVD (8 datasets)"
echo "=============================================="

for i in "${!DATASETS[@]}"; do
    ds="${DATASETS[$i]}"
    nc="${NUM_CLASSES[$i]}"
    ft="${FEAT_TYPES[$i]}"
    mn="${MAX_NODES[$i]}"
    minn="${MIN_NODES[$i]}"
    ps="${POOL_SIZES[$i]}"
    gpu=$((i % 8))

    echo "[GPU $gpu] Starting ICE (CE+SVD): $ds"
    CUDA_VISIBLE_DEVICES=$gpu python train.py \
        --bmname "$ds" \
        --datadir "$DATA_DIR" \
        --num-classes $nc \
        --feat "$ft" \
        --max-nodes $mn \
        --min_nodes $minn \
        --pool_sizes "$ps" \
        --num_pool_matrix 1 \
        --num_pool_final_matrix 0 \
        --hidden-dim 64 \
        --output-dim 64 \
        --num-gc-layers 3 \
        --lr 0.001 \
        --clip 2.0 \
        --batch-size 20 \
        --epochs 200 \
        --dropout 0.0 \
        --weight_decay 0.0001 \
        --normalize 1 \
        --pred_hidden "64" \
        --concat 1 \
        --mask 1 \
        --norm "l2" \
        --with_test 1 \
        --con_final 1 \
        --device "cuda:0" \
        --use_edgefeat 1 \
        --use_SVD 1 \
        --SVD_only 0 \
        --edge_pool_weight 0.5 \
        --Eigen_concat_Singular 1 \
        --use_simple_gat 0 \
        --egat_hidden_dims 64 \
        --egat_dropout 0.1 \
        --egat_alpha 0.2 \
        --egat_num_heads 4 \
        --DSN 1 \
        > "logs/ice_ce_svd_${ds}.log" 2>&1 &
done

echo "Waiting for all ICE runs to finish..."
wait
echo "=== ICE EigenPool (CE+SVD) done ==="

# ---- Step 4: Additionally run CE-only (no SVD) for ablation ----
echo ""
echo "=============================================="
echo "  Running ICE EigenPool: CE only (8 datasets)"
echo "=============================================="

for i in "${!DATASETS[@]}"; do
    ds="${DATASETS[$i]}"
    nc="${NUM_CLASSES[$i]}"
    ft="${FEAT_TYPES[$i]}"
    mn="${MAX_NODES[$i]}"
    minn="${MIN_NODES[$i]}"
    ps="${POOL_SIZES[$i]}"
    gpu=$((i % 8))

    echo "[GPU $gpu] Starting ICE (CE only): $ds"
    CUDA_VISIBLE_DEVICES=$gpu python train.py \
        --bmname "$ds" \
        --datadir "$DATA_DIR" \
        --num-classes $nc \
        --feat "$ft" \
        --max-nodes $mn \
        --min_nodes $minn \
        --pool_sizes "$ps" \
        --num_pool_matrix 1 \
        --num_pool_final_matrix 0 \
        --hidden-dim 64 \
        --output-dim 64 \
        --num-gc-layers 3 \
        --lr 0.001 \
        --clip 2.0 \
        --batch-size 20 \
        --epochs 200 \
        --dropout 0.0 \
        --weight_decay 0.0001 \
        --normalize 1 \
        --pred_hidden "64" \
        --concat 1 \
        --mask 1 \
        --norm "l2" \
        --with_test 1 \
        --con_final 1 \
        --device "cuda:0" \
        --use_edgefeat 1 \
        --use_SVD 0 \
        --SVD_only 0 \
        --edge_pool_weight 0.5 \
        --Eigen_concat_Singular 0 \
        --use_simple_gat 0 \
        --egat_hidden_dims 64 \
        --egat_dropout 0.1 \
        --egat_alpha 0.2 \
        --egat_num_heads 4 \
        --DSN 1 \
        > "logs/ice_ce_only_${ds}.log" 2>&1 &
done

echo "Waiting for all CE-only runs to finish..."
wait
echo "=== ICE EigenPool (CE only) done ==="

echo ""
echo "=============================================="
echo "  ALL TRAINING COMPLETE"
echo "  Results in: ../ICE-results/EigenPool/"
echo "  Logs in: logs/"
echo "=============================================="
