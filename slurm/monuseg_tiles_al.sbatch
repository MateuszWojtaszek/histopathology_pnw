#!/bin/bash
# MoNuSeg tile AL (al/tile_random_loop.py), one seed per array task (task index = seed), in the
# setting of the tile selector runs: whole-image flows, 64 px context outside the loss
# (`fullflows_m64`), 32 -> 192 tiles. Every seed starts from al_random/full/seed<k>/student_init.pth,
# so the runs are paired with the image runs and with each other.
# Submit from the repository root on the WCSS login node, after `uv sync` and `uv run dvc pull`:
#   SELECTOR=random sbatch --array=0-5 -o "$PD/mateusz/logs/%x-%A_%a.log" slurm/monuseg_tiles_al.sbatch
#   SELECTOR=tta_kd sbatch --array=0,3,4,5 -o "$PD/mateusz/logs/%x-%A_%a.log" slurm/monuseg_tiles_al.sbatch
# Optional: TOTAL=8 (at most 8 labelled tiles per image over all rounds, run tta_kd_total8).
# The loop never reads the round checkpoints back (selection uses the student in memory), so they
# are deleted while the job runs and only the CSV tables stay; set KEEP_CHECKPOINTS=1 to keep them.
# student_init.pth is a link to the image run's file, not a 1.2 GB copy.
# Results: $PNW_OUTPUTS_DIR/al_tiles_<run>/fullflows_m64/seed<k>/ (PNW_OUTPUTS_DIR from .env).
#SBATCH --job-name=monuseg-tiles
#SBATCH --account=hpc-martinta-1783643755
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-5
#SBATCH --output=%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
SELECTOR="${SELECTOR:-random}"
SEED="$SLURM_ARRAY_TASK_ID"
RUN="$SELECTOR"
EXTRA=()
if [ -n "${TOTAL:-}" ]; then
    RUN="${SELECTOR}_total$TOTAL"
    EXTRA+=(--max-per-image-total "$TOTAL")
fi
OUT="$(uv run --no-sync python -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
RUN_DIR="$OUT/al_tiles_$RUN/fullflows_m64"
SEED_DIR="$RUN_DIR/seed$SEED"
INIT="$OUT/al_random/full/seed$SEED/student_init.pth"
test -f "$INIT"
mkdir -p "$SEED_DIR"
if [ ! -e "$SEED_DIR/student_init.pth" ]; then ln -s "$INIT" "$SEED_DIR/student_init.pth"; fi

echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname), run $RUN seed $SEED, commit $(git rev-parse --short HEAD)"
CLEAN=""
if [ -z "${KEEP_CHECKPOINTS:-}" ]; then
    ( while true; do find "$SEED_DIR" -path '*/models/*' -type f -mmin +1 -delete 2>/dev/null || true; sleep 60; done ) &
    CLEAN=$!
fi
# --no-sync: compute nodes may have no network; the environment is synced on the login node
uv run --no-sync python -m histopathology_pnw.al.tile_random_loop \
    --seeds "$SEED" --selector "$SELECTOR" --full-image-flows --margin 64 --max-labeled 192 \
    --no-gradient-checkpointing ${EXTRA[@]+"${EXTRA[@]}"} --out-dir "$RUN_DIR"
if [ -n "$CLEAN" ]; then
    kill "$CLEAN" || true
    find "$SEED_DIR" -path '*/models/*' -type f -delete || true
fi
echo "done $(date '+%F %T')"
