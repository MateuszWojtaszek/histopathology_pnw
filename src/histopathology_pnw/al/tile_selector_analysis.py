"""Tables for notebooks 11 and 12: what the tile selectors chose and how well the students fit it.

1. `pool_tiles.csv`: every pool tile (480): oracle and GT nuclei (owned by centroid), PQ of the
   oracle against GT on the tile, whether it touches the image border.
2. `labeled_<method>.csv`: for each round, the labelled tiles (and the round they were added in).
3. `fit_r<n>_<method>.csv`: the round-n student of each method segments all pool images; PQ against
   the oracle per tile, with a flag whether the tile was in its training set (GPU, inference only).

    uv run --no-sync python -m histopathology_pnw.al.tile_selector_analysis --fit-round 192
"""

import argparse
import json

import pandas as pd

from histopathology_pnw.al.tile_random_loop import tile_key
from histopathology_pnw.config import Settings
from histopathology_pnw.datasets import monuseg
from histopathology_pnw.device import get_device
from histopathology_pnw.inference import predict
from histopathology_pnw.models.oracle import oracle_masks
from histopathology_pnw.models.student import load_student
from histopathology_pnw.uncertainty.patches import TileGrid, tile_quality

RUNS = {
    "random": "al_random_tiles/fullflows_m64",
    "oracle_peek": "al_tiles_oracle_peek/fullflows_m64",
    "tta_kd": "al_tiles_tta_kd/fullflows_m64",
    "tta_kd_band": "al_tiles_tta_kd_band/fullflows_m64",  # A: percentiles 50-90
    "tta_kd_band_cap4": "al_tiles_tta_kd_band_cap4/fullflows_m64",  # B: + max 4 per image
    "tta_kd_cap4": "al_tiles_tta_kd_cap4/fullflows_m64",  # C: top-32, max 4 per image
    "tta_kd_total8": "al_tiles_tta_kd_total8/fullflows_m64",  # D: top-32, max 8 per image in total
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fit-round", type=int, default=192)
    p.add_argument("--max-round", type=int, default=192)
    args = p.parse_args()
    out = Settings().outputs_dir
    dest = out / "tile_selector_analysis"
    dest.mkdir(parents=True, exist_ok=True)

    split = monuseg.load_train_val_split()
    by_id = monuseg.samples_by_id("train")
    pool = [by_id[i] for i in split["train"]]
    ids = [s.image_id for s in pool]
    oracle = dict(zip(ids, oracle_masks(pool), strict=True))
    gt = {s.image_id: monuseg.read_mask(s) for s in pool}

    rows = []
    for i in ids:
        grid = TileGrid(*gt[i].shape, size=256, stride=248)
        q = tile_quality(oracle[i], gt[i], grid).set_index("tile")
        for t in range(grid.n_tiles):
            r, c = divmod(t, grid.n_cols)
            rows.append(
                {
                    "tile_id": tile_key(i, t),
                    "image_id": i,
                    "tile": t,
                    "edge": r in (0, grid.n_rows - 1) or c in (0, grid.n_cols - 1),
                    "n_gt": int(q.loc[t, "n_oracle"]),
                    "n_oracle_owned": int(q.loc[t, "tp"] + q.loc[t, "fp"]),
                    "pq_oracle_gt": q.loc[t, "pq"],
                }
            )
    pd.DataFrame(rows).to_csv(dest / "pool_tiles.csv", index=False)
    print("pool tiles:", len(rows))

    for method, run in RUNS.items():
        seed_dir = out / run / "seed0"
        if not (seed_dir / "results.csv").is_file():
            print(f"skip {method}: no run")
            continue
        res = pd.read_csv(seed_dir / "results.csv").sort_values("n_labeled")
        res = res[res["n_labeled"] <= args.max_round]
        lab, seen = [], set()
        for _, r in res.iterrows():
            for t in json.loads(r["labeled_ids"]):
                if t not in seen:
                    seen.add(t)
                    lab.append({"tile_id": t, "added_in": int(r["n_labeled"])})
        pd.DataFrame(lab).to_csv(dest / f"labeled_{method}.csv", index=False)
        res.drop(columns=["labeled_ids", "selected_next"], errors="ignore").to_csv(
            dest / f"results_{method}.csv", index=False
        )

        path = dest / f"fit_r{args.fit_round:03d}_{method}.csv"
        if path.is_file():
            continue
        device = get_device()
        student = load_student(
            seed_dir / f"round_{args.fit_round:03d}" / "models" / "student", device
        )
        preds = predict(
            student,
            [s_img for s_img in (monuseg.read_image(s.image_path) for s in pool)],
            progress=False,
        )
        del student
        labeled = {t["tile_id"] for t in lab if t["added_in"] <= args.fit_round}
        fit = []
        for i, pred in zip(ids, preds, strict=True):
            grid = TileGrid(*pred.shape, size=256, stride=248)
            q = tile_quality(pred, oracle[i], grid).set_index("tile")
            for t in range(grid.n_tiles):
                k = tile_key(i, t)
                fit.append(
                    {"tile_id": k, "pq_student_oracle": q.loc[t, "pq"], "labeled": k in labeled}
                )
        pd.DataFrame(fit).to_csv(path, index=False)
        print(method, "fit done")


if __name__ == "__main__":
    main()
