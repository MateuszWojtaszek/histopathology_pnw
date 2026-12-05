"""Example tiles chosen by each tile selector, for visual inspection (notebooks 11, 12).

For a run and round n: the tiles the round-n student chose for the next round (every 4th of the
32, best first, so the whole range of scores is shown), the crops of the H&E image, of the student
mask (the prediction the selector saw), of the oracle mask (the labels it gets) and of the
MoNuSeg GT, and per-tile PQ (student vs oracle, oracle vs GT; owned by centroid).

    uv run --no-sync python -m histopathology_pnw.al.tile_selection_examples --rounds 64 160 --methods ...
"""

import argparse
import json

import numpy as np
import pandas as pd

from histopathology_pnw.al.tile_random_loop import split_key
from histopathology_pnw.config import Settings
from histopathology_pnw.datasets import monuseg
from histopathology_pnw.device import get_device
from histopathology_pnw.inference import predict
from histopathology_pnw.models.oracle import oracle_masks
from histopathology_pnw.models.student import load_student
from histopathology_pnw.tile_metrics import crop_mask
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
    p.add_argument("--rounds", type=int, nargs="+", default=[64])
    p.add_argument("--methods", nargs="+", default=list(RUNS), choices=list(RUNS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=4)
    args = p.parse_args()
    out = Settings().outputs_dir
    dest = out / "tile_selection_examples"
    dest.mkdir(parents=True, exist_ok=True)
    device = get_device()
    by_id = monuseg.samples_by_id("train")
    oracle_cache: dict[str, np.ndarray] = {}

    for method in args.methods:
        seed_dir = out / RUNS[method] / f"seed{args.seed}"
        if not (seed_dir / "results.csv").is_file():
            print(f"skip {method}: no run")
            continue
        results = pd.read_csv(seed_dir / "results.csv").set_index("n_labeled")
        for n in args.rounds:
            path = dest / f"seed{args.seed}_r{n:03d}_{method}.npz"
            if path.is_file() or n not in results.index:
                print(f"skip {method} {n}")
                continue
            if "selected_next" in results.columns:
                nxt = json.loads(results.loc[n, "selected_next"])
            else:  # old random runs: the next round's labelled set is order[:n + step]
                nxt = json.loads(
                    results.loc[results.index[results.index > n].min(), "labeled_ids"]
                )[n:]
            chosen = nxt[:: args.every]
            student = load_student(seed_dir / f"round_{n:03d}" / "models" / "student", device)
            ids = sorted({split_key(t)[0] for t in chosen})
            samples = [by_id[i] for i in ids]
            images = {s.image_id: monuseg.read_image(s.image_path) for s in samples}
            gts = {s.image_id: monuseg.read_mask(s) for s in samples}
            for s, m in zip(samples, oracle_masks(samples), strict=True):
                oracle_cache.setdefault(s.image_id, m)
            preds = dict(
                zip(ids, predict(student, [images[i] for i in ids], progress=False), strict=True)
            )
            del student
            arrays = {k: [] for k in ("image", "student", "oracle", "gt")}
            rows = []
            for rank, key in enumerate(chosen):
                image_id, t = split_key(key)
                grid = TileGrid(*gts[image_id].shape, size=256, stride=248)
                box = grid.box(t)
                q_so = tile_quality(preds[image_id], oracle_cache[image_id], grid).set_index("tile")
                q_og = tile_quality(oracle_cache[image_id], gts[image_id], grid).set_index("tile")
                arrays["image"].append(images[image_id][box])
                arrays["student"].append(crop_mask(preds[image_id], box))
                arrays["oracle"].append(crop_mask(oracle_cache[image_id], box))
                arrays["gt"].append(crop_mask(gts[image_id], box))
                rows.append(
                    {
                        "method": method,
                        "round": n,
                        "pick": rank * args.every,
                        "tile_id": key,
                        "image_id": image_id,
                        "tile": t,
                        "row": t // grid.n_cols,
                        "col": t % grid.n_cols,
                        "n_student": int(arrays["student"][-1].max()),
                        "n_oracle": int(q_so.loc[t, "n_oracle"]),
                        "pq_student_oracle": q_so.loc[t, "pq"],
                        "pq_oracle_gt": q_og.loc[t, "pq"],
                    }
                )
            np.savez_compressed(path, **{k: np.stack(v) for k, v in arrays.items()})
            pd.DataFrame(rows).to_csv(path.with_suffix(".csv"), index=False)
            print(f"{method} round {n}: {len(rows)} tiles from {len(ids)} images -> {path.name}")


if __name__ == "__main__":
    main()
