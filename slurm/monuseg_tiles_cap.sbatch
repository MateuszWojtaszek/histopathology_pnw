#!/bin/bash
# MoNuSeg tile AL, seed 0: top-32 tta_kd tiles per round, at most MAX_PER_IMAGE new tiles from one
# image (default 4); tiles with 64 px context and whole-image flows (`fullflows_m64`), rounds
# 32-192. Then the example tiles (rounds 64, 160) and the tables of notebook 12 (fit at round 192).
# Test images are never used. Every step resumes when the job is resubmitted.
# Submit from the repository root on the WCSS login node, after `uv sync` and
#   uv run dvc pull data/raw/monuseg.dvc models/oracle/cpsam.dvc \
#       models/student_init/sam_vit_l_0b3195.pth.dvc
#   INIT_FROM=<run dir with seed0/student_init.pth> sbatch -o "$HOME/logs/%x-%j.log" \
#       slurm/monuseg_tiles_cap.sbatch
# INIT_FROM gives the paired comparison: the same student_init as the earlier tile runs.
# Results: $PNW_OUTPUTS_DIR/al_tiles_tta_kd_cap4/fullflows_m64/seed0/,
#          $PNW_OUTPUTS_DIR/tile_selection_examples/, $PNW_OUTPUTS_DIR/tile_selector_analysis/.
#SBATCH --job-name=tiles-cap4
#SBATCH --account=hpc-martinta-1783643755
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
MAX_PER_IMAGE="${MAX_PER_IMAGE:-4}"
OUT="$(uv run --no-sync python -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
INIT_ARGS=()
if [[ -n "${INIT_FROM:-}" ]]; then INIT_ARGS=(--init-from "$INIT_FROM"); fi

echo "job $SLURM_JOB_ID on $(hostname), max $MAX_PER_IMAGE per image, commit $(git rev-parse --short HEAD)"
# --no-sync: compute nodes may have no network; the environment is synced on the login node
uv run --no-sync python -m histopathology_pnw.al.tile_random_loop \
    --seeds 0 --selector tta_kd --full-image-flows --margin 64 --max-labeled 192 \
    --no-gradient-checkpointing --max-per-image "$MAX_PER_IMAGE" "${INIT_ARGS[@]}" \
    --out-dir "$OUT/al_tiles_tta_kd_cap4/fullflows_m64"
uv run --no-sync python -m histopathology_pnw.al.tile_selection_examples \
    --rounds 64 160 --methods tta_kd_cap4
uv run --no-sync python -m histopathology_pnw.al.tile_selector_analysis --fit-round 192
echo "done $(date '+%F %T')"
