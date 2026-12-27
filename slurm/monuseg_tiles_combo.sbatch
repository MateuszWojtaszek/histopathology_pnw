#!/bin/bash
# MoNuSeg tile AL, 32 -> 192 tiles: one run (selector) on one seed, about 1 h on an H100.
# One seed per array task (task index = seed). Same setting as the earlier tile runs
# (whole-image flows, 64 px context outside the loss); runs of a seed are paired through
# INIT_FROM/seed<k>/student_init.pth. Test images are never used.
# Submit from the repository root on the WCSS login node, after `uv sync` and
#   uv run dvc pull data/raw/monuseg.dvc preprocess_monuseg models/oracle/cpsam.dvc
#   RUN=combo_mid_organ ARGS="--selector combo_div --band 0.5 0.9 --organ-cap" INIT_FROM=<dir with seed<k>/student_init.pth> \
#       sbatch -o "$HOME/logs/%x-%A_%a.log" slurm/monuseg_tiles_combo.sbatch
#   other runs: RUN=random ARGS="--selector random"; RUN=combo ARGS="--selector combo";
#       RUN=combo_div_organ ARGS="--selector combo_div --organ-cap" (the hardest tiles, no band)
#       RUN=fuzzy_organ ARGS="--selector fuzzy --organ-cap" (type-1 Mamdani, needs EMBEDDINGS)
#       RUN=mean_mid_organ ARGS="--selector mean_mid --organ-cap" (its control: same measures, plain mean)
#   LOG_SCORES=1   every measure + the real error of every pool tile, each round (scores_all/)
#   SMOKE=1        2 tiny rounds: code check and cost of LOG_SCORES (add --array=0 --time=00:20:00)
#   EMBEDDINGS=<..._neck.npy>   SAM tile features (combo_div), default: under $PNW_OUTPUTS_DIR
#   DATASET=camelyon17   the same loop on CAMELYON17 (--organ-cap = limit per medical centre). First
#       slurm/camelyon17_prepare.sbatch (oracle masks, SAM features); fuzzy and mean_mid take about
#       2 h per seed there, so add --time=04:00:00. Results: $PNW_OUTPUTS_DIR/c17_al_tiles_<RUN>/
# Slurm reserves CPUs x time limit from the grant (4 x 2 h = 8 CPU-h per task) until a job ends.
# Resubmitting continues after the last finished round.
# Results: $PNW_OUTPUTS_DIR/al_tiles_<RUN>/fullflows_m64/seed<k>/
#SBATCH --job-name=tiles-combo
#SBATCH --account=hpc-martinta-1783643755
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
RUN="${RUN:?set RUN, e.g. combo_div}"
read -r -a SEL <<< "${ARGS:?set ARGS, e.g. --selector combo_div}"
SEED="$SLURM_ARRAY_TASK_ID"
OUT="$(uv run --no-sync python -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
INIT_FROM="${INIT_FROM:-$OUT/al_random/full}"
test -f "$INIT_FROM/seed$SEED/student_init.pth"
SUB=fullflows_m64
DATASET="${DATASET:-monuseg}"
PREFIX=""
if [[ "$DATASET" == camelyon17 ]]; then PREFIX="c17_"; fi
EXTRA=()
if [[ -n "${LOG_SCORES:-}" ]]; then EXTRA+=(--log-scores); fi
if [[ -n "${EMBEDDINGS:-}" ]]; then EXTRA+=(--embeddings "$EMBEDDINGS"); fi
if [[ -n "${SMOKE:-}" ]]; then EXTRA+=(--smoke); SUB=smoke; else EXTRA+=(--max-labeled 192); fi

echo "job $SLURM_JOB_ID on $(hostname), $DATASET run $RUN seed $SEED: ${SEL[*]} ${EXTRA[*]}, commit $(git rev-parse --short HEAD)"
# --no-sync: compute nodes may have no network; the environment is synced on the login node
uv run --no-sync python -m histopathology_pnw.al.tile_random_loop \
    --dataset "$DATASET" --seeds "$SEED" "${SEL[@]}" "${EXTRA[@]}" --full-image-flows --margin 64 \
    --no-gradient-checkpointing --no-stop-at-oracle --init-from "$INIT_FROM" --link-init \
    --keep-checkpoints last --out-dir "$OUT/${PREFIX}al_tiles_$RUN/$SUB"
echo "done $(date '+%F %T')"
