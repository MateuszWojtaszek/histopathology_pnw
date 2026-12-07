#!/bin/bash
# MoNuSeg tile AL with a SMALL budget: 8 -> 64 tiles in rounds of 8 (one round = one annotation
# session of 8 tiles), one seed per array task (task index = seed). Same setting as
# monuseg_tiles_al.sbatch (whole-image flows, 64 px context outside the loss, student_init of
# al_random/full/seed<k>, cold start every round), so all selectors are paired by seed.
# Selectors (al/tile_selectors.py): random, med_kd, mc_kd, kcenter, kmeans_hard (kcenter and
# kmeans_hard need the SAM tile features: submit with --dependency=afterok:<tile-embeddings job>).
# Submit from the repository root on the WCSS login node, after `uv sync` and `uv run dvc pull`:
#   SELECTOR=med_kd sbatch -o "$PD/mateusz/logs/%x-%A_%a.log" slurm/monuseg_tiles_al_small.sbatch
# Ceiling (student trained on all 480 pool tiles = all oracle masks):
#   SELECTOR=random ROUNDS=480 RUN=full sbatch -o "$PD/mateusz/logs/%x-%A_%a.log" slurm/monuseg_tiles_al_small.sbatch
# Round checkpoints are deleted while the job runs (the loop never reads them back); only the
# CSV tables stay. Resubmitting skips finished rounds.
# Results: $PNW_OUTPUTS_DIR/al_tiles_<RUN>/fullflows_m64/seed<k>/ (RUN default: small_<selector>).
#SBATCH --job-name=tiles-small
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
ROUNDS=(${ROUNDS:-8 16 24 32 40 48 56 64})
RUN="${RUN:-small_$SELECTOR}"
SEED="$SLURM_ARRAY_TASK_ID"
OUT="$(uv run --no-sync python -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
RUN_DIR="$OUT/al_tiles_$RUN/fullflows_m64"
SEED_DIR="$RUN_DIR/seed$SEED"
INIT="$OUT/al_random/full/seed$SEED/student_init.pth"
test -f "$INIT"
mkdir -p "$SEED_DIR"
if [ ! -e "$SEED_DIR/student_init.pth" ]; then ln -s "$INIT" "$SEED_DIR/student_init.pth"; fi

echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname), run $RUN selector $SELECTOR seed $SEED, rounds ${ROUNDS[*]}, commit $(git rev-parse --short HEAD)"
( while true; do find "$SEED_DIR" -path '*/models/*' -type f -mmin +1 -delete 2>/dev/null || true; sleep 60; done ) &
CLEAN=$!
# --no-sync: compute nodes may have no network; the environment is synced on the login node
uv run --no-sync python -m histopathology_pnw.al.tile_random_loop \
    --seeds "$SEED" --selector "$SELECTOR" --full-image-flows --margin 64 \
    --rounds "${ROUNDS[@]}" --max-labeled "${ROUNDS[-1]}" \
    --no-gradient-checkpointing --out-dir "$RUN_DIR"
kill "$CLEAN" || true
find "$SEED_DIR" -path '*/models/*' -type f -delete || true
echo "done $(date '+%F %T')"
