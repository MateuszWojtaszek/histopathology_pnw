#!/bin/bash
# Tile features from the ORIGINAL SAM ViT-L encoder (uncertainty/tile_embeddings.py) for all
# train + val images (never test), grids g250 and g256s248. Needed by the kcenter / kmeans_hard
# tile selectors (submit those with --dependency=afterok:<this job>). A few minutes.
# Submit from the repository root on the WCSS login node, after `uv sync` and `uv run dvc pull`:
#   sbatch -o "$PD/mateusz/logs/%x-%j.log" slurm/monuseg_tile_embeddings.sbatch
# Results: $PNW_OUTPUTS_DIR/tile_embeddings/monuseg/sam_vitl_<grid>_{neck,blocks}.npy + _index.csv
#SBATCH --job-name=tile-embeddings
#SBATCH --account=hpc-martinta-1783643755
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD)"
uv run --no-sync python -m histopathology_pnw.uncertainty.tile_embeddings
echo "done $(date '+%F %T')"
