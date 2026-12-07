"""Tile tables of `tile_scores.py` extended with MC over rdrop and nucleus geometry (inference only).

One pass per student and image: D4 TTA (`uncertainty/tta.py`), then T stochastic-depth passes
(`uncertainty/mc_rdrop.py`) that reuse the TTA identity prediction as their reference, so both
sets of measures and the geometry (`uncertainty/geometry.py`) describe the same nuclei (labels).
Written to `<out-dir>/seed<k>/round_XX/`:
- `nuclei.csv`: the columns of `tile_scores.py` + D_mc, K_mc, Top_mc, split_rate_mc,
  merge_rate_mc, mean_best_iou_mc, U_TTA_mc, U_MI_mc (MC analogues of the TTA measures; U_H is
  the same for both) + perimeter, circularity, solidity, eccentricity, irregularity,
  touches_border,
- `tiles.csv`: the columns of `tile_scores.py` + the tile aggregates of the MC passes
  (`patches.tile_uncertainty`) with suffix `_mc`,
- `images.csv`: the columns of `tile_scores.py` + K_mean_mc, low_D_mc, E_extra_mc, unstable_mc
  (image scores as `tta_kd`, from MC) + pq_mc_single (mean PQ of the single MC masks vs the
  oracle) and pq_mc_mean (PQ of the mask from the flows averaged over the T passes vs the
  oracle; with pq this checks that the stochastic passes still segment well) + seconds_mc.
Students of the tile AL loop (`al/tile_random_loop.py`, labelled ids `<image_id>#tNN`) are
scored on its grid (`--tile 256 --stride 248`): every training image is in the pool and the
column `labeled` (tiles.csv, nuclei.csv) marks the tiles the student was trained on, which the
analysis leaves out; images.csv gets n_labeled_tiles. For image AL students `labeled` is False.
Oracle columns are for OFFLINE analysis only. Checkpoints are only read; finished rounds are
skipped (resume).

    uv run --no-sync python -m histopathology_pnw.uncertainty.tile_scores_mc --seeds 0 --rounds 4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from histopathology_pnw.al.tile_random_loop import KEY_SEP, split_key
from histopathology_pnw.config import Settings
from histopathology_pnw.device import get_device
from histopathology_pnw.metrics import iou_matrix, panoptic_quality
from histopathology_pnw.models.student import load_student
from histopathology_pnw.uncertainty import mc_rdrop, patches, tta
from histopathology_pnw.uncertainty.geometry import nucleus_geometry
from histopathology_pnw.uncertainty.tile_scores import (
    FILES,
    SYMMETRIES,
    _write,
    load_dataset,
    score_image,
)

MC_NUCLEUS_COLS = (
    "D",
    "K",
    "Top",
    "split_rate",
    "merge_rate",
    "mean_best_iou",
    "U_TTA",
    "U_MI",
)
MC_TILE_COLS = (
    "K_mean",
    "U_MI_mean",
    "Top_mean",
    "D_mean",
    "frac_D_lt1",
    "n_extra",
    "E_extra",
    "unstable",
)


TILE_AL_GRID = (256, 248)  # tile, stride of al/tile_random_loop.py


def tile_keys(labeled_ids: set[str]) -> dict[str, set[int]]:
    """{image_id: tile ids} from the tile keys of the tile AL loop; {} for image AL (whole images)."""
    is_tile = [KEY_SEP in k for k in labeled_ids]
    if any(is_tile) and not all(is_tile):
        raise ValueError("labelled ids mix whole images and tiles")
    out: dict[str, set[int]] = {}
    for key in labeled_ids if any(is_tile) else ():
        image_id, tile = split_key(key)
        out.setdefault(image_id, set()).add(tile)
    return out


def score_image_grid(
    pred: tta.TTAPrediction,
    oracle: np.ndarray,
    grid: patches.TileGrid,
    alpha: float = 0.2,
    ring: int = 2,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """`tile_scores.score_image` on any tile grid (also overlapping, e.g. 256 px every 248 px).

    Without overlap it calls `score_image` itself; with overlap it does the same steps with
    the given grid (a nucleus belongs to the tile owning its centroid, `patches.TileGrid`).
    """
    ref = pred.masks[0]
    if grid.step == grid.size:
        return score_image(pred, oracle, grid.size, alpha, ring)
    nuclei, stats = tta.nucleus_uncertainty(pred, alpha, ring)
    tiles = patches.tile_uncertainty(nuclei, pred, grid, alpha).merge(
        patches.tile_quality(ref, oracle, grid), on="tile"
    )
    cy, cx = patches.centroids(ref)
    labels = nuclei["label"].to_numpy()
    iou = iou_matrix(oracle, ref)
    nuclei = nuclei.assign(
        tile=grid.tile_of(cy[labels - 1], cx[labels - 1]),
        iou_oracle=iou.max(axis=0) if iou.shape[0] else 0.0,
    )
    pq = panoptic_quality(oracle, ref)
    n = len(nuclei)
    low_d = float((nuclei["D"] < 1).mean()) if n else 1.0
    image = {
        "n_nuclei": n,
        "n_oracle": int(oracle.max()),
        "K_mean": float(nuclei["K"].mean()) if n else 1.0,
        "U_MI_mean": float(nuclei["U_MI"].mean()) if n else np.nan,
        "Top_mean": float(nuclei["Top"].mean()) if n else np.nan,
        "low_D": low_d,
        "E_extra": stats["E_extra"],
        "unstable": low_d + stats["E_extra"],
        "pq": pq["pq"],
        "u": 1.0 - pq["pq"],
    }
    return tiles, image, nuclei


def score_image_mc(
    pred: tta.TTAPrediction,
    pred_mc: tta.TTAPrediction,
    mean_mask: np.ndarray,
    oracle: np.ndarray,
    tile: int = 250,
    alpha: float = 0.2,
    ring: int = 2,
    stride: int | None = None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """`tile_scores.score_image` of the TTA prediction + MC and geometry columns."""
    if not np.array_equal(pred.masks[0], pred_mc.masks[0]):
        raise ValueError("the MC reference must be the TTA identity prediction")
    ref = pred.masks[0]
    grid = patches.TileGrid(*ref.shape[:2], tile, stride)
    tiles, image, nuclei = score_image_grid(pred, oracle, grid, alpha, ring)

    nuc_mc, stats_mc = tta.nucleus_uncertainty(pred_mc, alpha, ring)
    nuclei = nuclei.merge(
        nuc_mc[["label", *MC_NUCLEUS_COLS]].rename(columns={c: f"{c}_mc" for c in MC_NUCLEUS_COLS}),
        on="label",
        how="left",
    ).merge(nucleus_geometry(ref), on="label", how="left")

    t_mc = patches.tile_uncertainty(nuc_mc, pred_mc, grid, alpha)
    tiles = tiles.merge(
        t_mc[["tile", *MC_TILE_COLS]].rename(columns={c: f"{c}_mc" for c in MC_TILE_COLS}),
        on="tile",
        how="left",
    )

    n = len(nuc_mc)
    low_d = float((nuc_mc["D"] < 1).mean()) if n else 1.0
    single = [panoptic_quality(oracle, m)["pq"] for m in pred_mc.masks[1:]]
    image |= {
        "K_mean_mc": float(nuc_mc["K"].mean()) if n else 1.0,
        "low_D_mc": low_d,
        "E_extra_mc": stats_mc["E_extra"],
        "unstable_mc": low_d + stats_mc["E_extra"],
        "pq_mc_single": float(np.mean(single)),
        "pq_mc_mean": panoptic_quality(oracle, mean_mask)["pq"],
    }
    return tiles, image, nuclei


def score_round_mc(
    model,
    ids: list[str],
    images: dict[str, np.ndarray],
    oracle: dict[str, np.ndarray],
    part: dict[str, str],
    symmetries=tta.D4,
    passes: int = 8,
    mc_seed: int = 0,
    tile: int = 250,
    alpha: float = 0.2,
    ring: int = 2,
    eval_kwargs: dict | None = None,
    stride: int | None = None,
    labeled_tiles: dict[str, set[int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """TTA + MC + geometry + tile split for `ids`: (tiles, images, nuclei) with `image_id`, `part`.

    The MC passes of image i use the seed `mc_seed + i` (reproducible, different per image).
    `labeled_tiles` (tile AL students): tiles of each image already annotated by the oracle; the
    column `labeled` marks them (and the nuclei whose centroid lies in them) in both tables.
    """
    labeled_tiles = labeled_tiles or {}
    tiles, rows, nuclei = [], [], []
    for i, image_id in enumerate(ids):
        t0 = time.time()
        pred = tta.predict_tta(model, images[image_id], symmetries, eval_kwargs=eval_kwargs)
        t1 = time.time()
        pred_mc, mean_mask = mc_rdrop.predict_mc(
            model,
            images[image_id],
            passes,
            seed=mc_seed + i,
            reference=pred,
            eval_kwargs=eval_kwargs,
        )
        t2 = time.time()
        t, row, nuc = score_image_mc(
            pred, pred_mc, mean_mask, oracle[image_id], tile, alpha, ring, stride
        )
        done = labeled_tiles.get(image_id, set())
        t["labeled"] = t["tile"].isin(done)
        nuc["labeled"] = nuc["tile"].isin(done)
        row["n_labeled_tiles"] = len(done)
        key = {"image_id": image_id, "part": part[image_id]}
        tiles.append(t.assign(**key))
        nuclei.append(nuc.assign(**key))
        rows.append(
            {
                **key,
                **row,
                "seconds": round(time.time() - t0, 2),
                "seconds_tta": round(t1 - t0, 2),
                "seconds_mc": round(t2 - t1, 2),
            }
        )
    return (
        pd.concat(tiles, ignore_index=True),
        pd.DataFrame(rows),
        pd.concat(nuclei, ignore_index=True),
    )


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Tile-level TTA + MC-over-rdrop uncertainty and geometry of saved AL students."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        help="folder with seed<k>/results.csv and seed<k>/round_XX/models/student (read only); "
        "default: <outputs>/al_random/full (MoNuSeg) or <outputs>/al_random_c17 (CAMELYON17)",
    )
    parser.add_argument(
        "--out-dir", type=Path, help="default: <outputs>/tile_scores_mc/<runs folder name>"
    )
    parser.add_argument("--dataset", choices=("monuseg", "camelyon17"), default="monuseg")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--rounds", type=int, nargs="*", help="n_labeled; default: every checkpoint"
    )
    parser.add_argument("--symmetries", choices=tuple(SYMMETRIES), default="D4")
    parser.add_argument("--mc-passes", type=int, default=8, help="T stochastic-depth passes")
    parser.add_argument("--mc-seed", type=int, default=0)
    parser.add_argument("--tile", type=int, default=250)
    parser.add_argument(
        "--stride",
        type=int,
        help="tile start every STRIDE px (default: = tile, no overlap); students of the tile AL "
        "loop need its grid: --tile 256 --stride 248",
    )
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--ring", type=int, default=2)
    parser.add_argument("--max-images", type=int, help="first N images only (quick check)")
    args = parser.parse_args()

    runs = {"monuseg": "al_random/full", "camelyon17": "al_random_c17"}[args.dataset]
    args.runs_dir = args.runs_dir or settings.outputs_dir / runs
    args.out_dir = args.out_dir or settings.outputs_dir / "tile_scores_mc" / runs.replace("/", "_")
    split, images, oracle = load_dataset(args.dataset)
    device = get_device()
    print(
        f"device: {device} | runs: {args.runs_dir} | out: {args.out_dir} | {args.symmetries} "
        f"+ MC T={args.mc_passes}"
    )

    for seed in args.seeds:
        results = pd.read_csv(args.runs_dir / f"seed{seed}" / "results.csv")
        for row in results.itertuples():
            n = int(row.n_labeled)
            if args.rounds and n not in args.rounds:
                continue
            # image AL writes round_04, tile AL round_032
            checkpoint = next(
                (
                    p
                    for name in (f"round_{n:02d}", f"round_{n:03d}")
                    if (p := args.runs_dir / f"seed{seed}" / name / "models" / "student").is_file()
                ),
                args.runs_dir / f"seed{seed}" / f"round_{n:02d}" / "models" / "student",
            )
            suffix = "" if args.max_images is None else f"_first{args.max_images}"
            out = args.out_dir / f"seed{seed}" / f"round_{n:02d}{suffix}"
            if not checkpoint.is_file():
                print(f"seed {seed} round {n}: no checkpoint, skipping")
                continue
            if all((out / f).is_file() for f in FILES):
                print(f"seed {seed} round {n}: already done, skipping")
                continue
            labeled = set(json.loads(row.labeled_ids))
            labeled_tiles = tile_keys(labeled)
            if labeled_tiles:  # tile AL: every training image stays in the pool, minus its tiles
                if (args.tile, args.stride) != TILE_AL_GRID:
                    raise ValueError(
                        f"tile AL students need --tile 256 --stride 248, not "
                        f"{args.tile} / {args.stride}"
                    )
                labeled = set()
            part = {i: "pool" for i in split["train"] if i not in labeled}
            part |= {i: "val" for i in split["val"]}
            ids = list(part)[: args.max_images]

            t0 = time.time()
            student = load_student(checkpoint, device)
            tables = score_round_mc(
                student,
                ids,
                images,
                oracle,
                part,
                SYMMETRIES[args.symmetries],
                args.mc_passes,
                args.mc_seed,
                args.tile,
                args.alpha,
                args.ring,
                stride=args.stride,
                labeled_tiles=labeled_tiles,
            )
            info = {"seed": seed, "n_labeled": n}
            for name, table in zip(FILES, tables, strict=True):
                _write(table.assign(**info), out / name)
            (out / "info.json").write_text(
                json.dumps({**info, **vars(args)}, default=str, indent=1)
            )
            im = tables[1]
            print(
                f"seed {seed} round {n}: {len(ids)} images, {len(tables[0])} tiles, "
                f"{im['seconds'].mean():.1f} s per image (MC {im['seconds_mc'].mean():.1f} s), "
                f"PQ vs oracle {im['pq'].mean():.3f} | MC single {im['pq_mc_single'].mean():.3f} "
                f"| MC mean {im['pq_mc_mean'].mean():.3f} ({(time.time() - t0) / 60:.1f} min)"
            )
            del student


if __name__ == "__main__":
    main()
