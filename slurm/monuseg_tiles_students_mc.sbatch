#!/bin/bash
# Stage 1 for students trained on TILES (one seed per array task, task index = seed):
# 1. the tile AL loop of monuseg_tiles_al.sbatch (random tile selection, whole-image flows,
#    64 px context, same student_init as al_random/full/seed<k>), but only rounds 16 and 32
#    tiles (default ROUNDS) and with their checkpoints kept; the random order depends only on the seed, so
#    these students have the same labelled tiles as the night run al_tiles_random,
# 2. D4 TTA + MC over rdrop (T = 8) + nucleus geometry of these students on the grid of the loop
#    (256 px every 248 px), with the labelled tiles marked (`labeled`) (uncertainty/tile_scores_mc.py),
# 3. the checkpoints are deleted (1.2 GB each; at most 2 per seed exist at the same time).
# Submit from the repository root on the WCSS login node, after `uv sync` and `uv run dvc pull`:
#   sbatch -o "$PD/mateusz/logs/%x-%A_%a.log" slurm/monuseg_tiles_students_mc.sbatch
# Results: $PNW_OUTPUTS_DIR/al_tiles_random_keep/fullflows_m64/seed<k>/results.csv (training) and
#          $PNW_OUTPUTS_DIR/tile_scores_mc/tiles_random/seed<k>/round_XX/{nuclei,tiles,images}.csv.
# Resubmitting skips finished rounds (training and scoring).
#SBATCH --job-name=tiles-students-mc
#SBATCH --account=hpc-martinta-1783643755
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
SEED="$SLURM_ARRAY_TASK_ID"
ROUNDS=(${ROUNDS:-16 32})
MC_PASSES="${MC_PASSES:-8}"
OUT="$(uv run --no-sync python -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
RUN_DIR="$OUT/al_tiles_random_keep/fullflows_m64"
SEED_DIR="$RUN_DIR/seed$SEED"
INIT="$OUT/al_random/full/seed$SEED/student_init.pth"
test -f "$INIT"
mkdir -p "$SEED_DIR"
if [ ! -e "$SEED_DIR/student_init.pth" ]; then ln -s "$INIT" "$SEED_DIR/student_init.pth"; fi

echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname), seed $SEED, rounds ${ROUNDS[*]}, commit $(git rev-parse --short HEAD)"
# --no-sync: compute nodes may have no network; the environment is synced on the login node
uv run --no-sync python -m histopathology_pnw.al.tile_random_loop \
    --seeds "$SEED" --selector random --full-image-flows --margin 64 \
    --rounds "${ROUNDS[@]}" --max-labeled "${ROUNDS[-1]}" \
    --no-gradient-checkpointing --out-dir "$RUN_DIR"

uv run --no-sync python -m histopathology_pnw.uncertainty.tile_scores_mc \
    --runs-dir "$RUN_DIR" --seeds "$SEED" --rounds "${ROUNDS[@]}" \
    --tile 256 --stride 248 --mc-passes "$MC_PASSES" --out-dir "$OUT/tile_scores_mc/tiles_random"

find "$SEED_DIR" -path '*/models/*' -type f -delete
du -sh "$SEED_DIR" "$OUT/tile_scores_mc/tiles_random/seed$SEED"
echo "done $(date '+%F %T')"
