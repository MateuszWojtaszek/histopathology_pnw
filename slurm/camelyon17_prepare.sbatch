#!/bin/bash
# CAMELYON17 tile AL, once before the runs: oracle masks of the 224 pool and validation images and
# the SAM features of their 256 px tiles. The runs of an array start together and would otherwise
# all compute the same masks. Test images are never read.
# Submit from the repository root on the WCSS login node, after
#   uv run dvc pull data/processed/camelyon17.dvc models/oracle/cpsam.dvc \
#       models/student_init/sam_vit_l_0b3195.pth.dvc
#   sbatch -o "$HOME/logs/%x-%j.log" slurm/camelyon17_prepare.sbatch
# Results: $PNW_OUTPUTS_DIR/oracle_masks/camelyon17/ and $PNW_OUTPUTS_DIR/tile_embeddings/camelyon17/
#SBATCH --job-name=c17-prepare
#SBATCH --account=hpc-martinta-1783643755
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD)"
uv run --no-sync python -c '
from histopathology_pnw.datasets.al_images import load_al_images

data = load_al_images("camelyon17")
masks = data.oracle(data.pool + data.val)
print(f"oracle masks: {len(masks)} images, {sum(int(m.max()) for m in masks)} nuclei")
'
uv run --no-sync python -m histopathology_pnw.uncertainty.tile_embeddings \
    --dataset camelyon17 --grids g256s248
echo "done $(date '+%F %T')"
