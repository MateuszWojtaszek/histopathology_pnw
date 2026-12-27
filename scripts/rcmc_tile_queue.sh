#!/bin/bash
# Queue of full tile AL runs (32 -> 192 tiles, `fullflows_m64`) on a machine without Slurm
# (rcmc-gpu). Runs go in waves by seed: every selector on seed 0, then every selector on seed 1,
# then seed 2, so each finished wave is a complete paired comparison. Every run of seed k starts
# from $INIT_FROM/seed<k>/student_init.pth (a symlink, not a copy). Only the newest round's
# checkpoint is kept (KEEP=last; KEEP=none keeps none); the CSV tables always stay.
# A run whose results.csv already has the round 192 is skipped; an interrupted run resumes from
# its last finished round. Test images are never used.
#
# Start from the repository root, detached from the terminal:
#   setsid nohup scripts/rcmc_tile_queue.sh > outputs/logs/tile_queue.log 2>&1 &
# Options (environment): SEEDS="0 1 2", LANES=1 (runs at the same time on the GPU), KEEP=last,
#   INIT_FROM=<outputs>/al_random/full, DRY_RUN=1 (print the queue only), LOG_SCORES=1 (every
#   round: all selection measures + real error of every pool tile, round_XXX/scores_all/),
#   PY="uv run --no-sync python" (or e.g. "<repo>/.venv/bin/python" with PYTHONPATH=<worktree>/src).
# Results: <outputs>/al_tiles_<run>/fullflows_m64/seed<k>/, logs: <outputs>/logs/tile_queue/.
set -euo pipefail

SEEDS=${SEEDS:-"0 1 2"}
LANES=${LANES:-1}
KEEP=${KEEP:-last}
EXTRA=""
[[ -n "${LOG_SCORES:-}" ]] && EXTRA="--log-scores"
PY=${PY:-"uv run --no-sync python"}
OUT="$($PY -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
INIT_FROM=${INIT_FROM:-$OUT/al_random/full}
LOGS="$OUT/logs/tile_queue"
mkdir -p "$LOGS"
export PYTHONUNBUFFERED=1

# run name | selector arguments
RUNS=(
    "random|--selector random"
    "tta_kd|--selector tta_kd"
    "tta_kd_total8|--selector tta_kd --max-per-image-total 8"
    "med_kd|--selector med_kd"
    "mc_kd|--selector mc_kd"
    "kcenter|--selector kcenter"
    "kmeans_hard|--selector kmeans_hard"
    "dist_kd|--selector dist_kd"
    "combo|--selector combo"
    "combo_div|--selector combo_div"
    "combo_div_organ|--selector combo_div --organ-cap"
    "fuzzy_organ|--selector fuzzy --organ-cap"
    "mean_mid_organ|--selector mean_mid --organ-cap"
    "combo_mid_organ|--selector combo_div --band 0.5 0.9 --organ-cap"
)

finished() {  # results.csv of the run has the last round
    local csv="$OUT/al_tiles_$1/fullflows_m64/seed$2/results.csv"
    [[ -f "$csv" ]] && cut -d, -f1 "$csv" | grep -qx 192
}

QUEUE=()
for seed in $SEEDS; do
    for entry in "${RUNS[@]}"; do
        run=${entry%%|*}
        finished "$run" "$seed" && { echo "skip $run seed $seed: finished"; continue; }
        QUEUE+=("$seed|$entry")
    done
done
echo "$(date '+%F %T') queue of ${#QUEUE[@]} runs, $LANES lane(s), commit $(git rev-parse --short HEAD)"
printf '  %s\n' "${QUEUE[@]}"
[[ -n "${DRY_RUN:-}" ]] && exit 0

embeddings="$OUT/tile_embeddings/monuseg/sam_vitl_g256s248_neck.npy"
if [[ ! -f "$embeddings" ]]; then
    echo "$(date '+%F %T') SAM tile features (kcenter, kmeans_hard)"
    $PY -m histopathology_pnw.uncertainty.tile_embeddings > "$LOGS/tile_embeddings.log" 2>&1
fi

run_one() {  # seed|run|selector arguments
    local seed=${1%%|*} rest=${1#*|}
    local run=${rest%%|*} args=${rest#*|}
    local log="$LOGS/${run}_seed${seed}.log"
    echo "$(date '+%F %T') start $run seed $seed"
    # shellcheck disable=SC2086
    if $PY -m histopathology_pnw.al.tile_random_loop \
        --seeds "$seed" $args --full-image-flows --margin 64 --max-labeled 192 \
        --no-gradient-checkpointing --init-from "$INIT_FROM" --link-init \
        --keep-checkpoints "$KEEP" $EXTRA --out-dir "$OUT/al_tiles_$run/fullflows_m64" >> "$log" 2>&1; then
        echo "$(date '+%F %T') done  $run seed $seed: $(grep -c 'round n_labeled' "$log") round lines"
    else
        echo "$(date '+%F %T') FAILED $run seed $seed (see $log)"
    fi
}

lane() {  # every LANES-th run of the queue, starting at $1
    for ((i = $1; i < ${#QUEUE[@]}; i += LANES)); do run_one "${QUEUE[$i]}"; done
}

for ((l = 0; l < LANES; l++)); do lane "$l" & done
wait
echo "$(date '+%F %T') queue finished"
