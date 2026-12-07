#!/bin/bash
# Stage 1 of the tile plan (inference only, no checkpoint is written):
# (the SAM tile features are a separate job: slurm/monuseg_tile_embeddings.sbatch)
# D4 TTA + MC over rdrop (T = 8 stochastic-depth passes) + nucleus geometry per tile
#    (uncertainty/tile_scores_mc.py) for the same 24 students as monuseg_tile_scores.sbatch:
#    oracle_peek rounds 2 and 4 (parked in $PARKED, default ~/parked_checkpoints), seeds 0-5,
#    the best round of al_tta_kd/full and of al_random/full, seeds 0-5.
# Submit from the repository root on the WCSS login node, after `uv sync` and `uv run dvc pull`:
#   sbatch -o "$PD/mateusz/logs/%x-%j.log" slurm/monuseg_tile_scores_mc.sbatch
# Results: $PNW_OUTPUTS_DIR/tile_scores_mc/<set>/seed<k>/round_XX/{nuclei,tiles,images}.csv.
# Finished rounds are skipped when the job is submitted again.
#SBATCH --job-name=tile-scores-mc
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
PARKED="${PARKED:-$HOME/parked_checkpoints}"
MC_PASSES="${MC_PASSES:-8}"
OUT="$(uv run --no-sync python -c 'from histopathology_pnw.config import Settings; print(Settings().outputs_dir)')"
SCORES="$OUT/tile_scores_mc"

# the parked checkpoints have no results.csv: build the layout tile_scores_mc.py reads
# (seed<k>/results.csv + seed<k>/round_XX/models/student) out of links
PEEK="$SCORES/_runs_oracle_peek_parked"
for k in 0 1 2 3 4 5; do
    mkdir -p "$PEEK/seed$k"
    ln -sfn "$OUT/al_oracle_peek/full/seed$k/results.csv" "$PEEK/seed$k/results.csv"
    for r in 02 04; do
        ln -sfn "$PARKED/al_oracle_peek/full/seed$k/round_$r" "$PEEK/seed$k/round_$r"
    done
done

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), MC T=$MC_PASSES"
SCORE=(uv run --no-sync python -m histopathology_pnw.uncertainty.tile_scores_mc
       --seeds 0 1 2 3 4 5 --mc-passes "$MC_PASSES")
"${SCORE[@]}" --runs-dir "$PEEK" --out-dir "$SCORES/oracle_peek_r02_r04"
"${SCORE[@]}" --runs-dir "$OUT/al_tta_kd/full" --out-dir "$SCORES/tta_kd_best"
"${SCORE[@]}" --runs-dir "$OUT/al_random/full" --out-dir "$SCORES/random_best"
du -sh "$SCORES"
echo "done $(date '+%F %T')"
