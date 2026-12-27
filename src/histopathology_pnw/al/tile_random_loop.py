"""Active learning on tiles instead of whole images: random selection (the tile baseline) and the
tile versions of the image selectors (`--selector oracle_peek | tta_kd`, `al/tile_selectors.py`).

Same simulation and training recipe as `random_loop.py`, but the unit of annotation is a tile:
1. pool: the training images (the frozen train/val split, never the test set) cut into 256 x 256
   tiles on a 4 x 4 grid started every 248 px (1000 = 3 * 248 + 256, 8 px overlap), 16 tiles per
   image, every pixel covered,
2. annotation: the oracle predicts the whole image (full context, cached as before) and the mask
   of a queried tile is cut out of it; nuclei cut by the border stay as fragments,
   (`--full-image-flows`: the Cellpose training target - labels and flows - is computed on the
   whole-image mask and then cut, so a cut nucleus keeps the flow towards its real centre),
3. the labelled set grows by `step` tiles drawn at random (one permutation fixed by the seed,
   nested sets); 16 tiles = 1 image in pixels, so the defaults (32 + 32 per round) give round k
   the pixel budget of round k of the image AL (2 + 2 images per round),
4. every round a fresh student is built from the SAM initialisation (cold start) and trained on
   the labelled tiles only, with the same `train_seg` settings and the same number of steps,
5. evaluation on validation as in `random_loop.py` (whole images against GT and against the
   oracle), plus the per-tile metrics of the validation images (`tile_metrics`). The test set
   is evaluated separately and only for reporting (`al/test_eval.py`).

Each finished round is appended to `results.csv`; rerunning skips finished rounds (resume).

    uv run --no-sync python -m histopathology_pnw.al.tile_random_loop --seeds 0 1 2

`--dataset camelyon17` runs the same loop on the CAMELYON17 images (`datasets/al_images.py`).
They have no nucleus masks: `val_*` then equals `val_oracle_*`, the oracle being the reference.
"""

import argparse
import json
import shutil
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cellpose.train import train_seg

from histopathology_pnw.al.fuzzy_selector import fuzzy_select, typicality
from histopathology_pnw.al.random_loop import RandomALConfig, _free_memory, round_sizes
from histopathology_pnw.al.tile_selectors import (
    SELECTORS,
    combo_tile_scores,
    dist_kd_tile_scores,
    kcenter_select,
    kmeans_hard_select,
    load_tile_embeddings,
    mc_kd_tile_scores,
    med_kd_tile_scores,
    oracle_peek_tile_scores,
    organ_quota,
    pick_tiles,
    spread_over_groups,
    tta_kd_tile_scores,
)
from histopathology_pnw.config import Settings
from histopathology_pnw.datasets.al_images import DATASETS, ALImages, load_al_images
from histopathology_pnw.device import get_device
from histopathology_pnw.inference import predict
from histopathology_pnw.metrics import evaluate_all, summarize
from histopathology_pnw.models.student import (
    build_student_init,
    enable_gradient_checkpointing,
    load_student,
)
from histopathology_pnw.seed import set_seed
from histopathology_pnw.tile_metrics import crop_mask, evaluate_tiles, summarize_tiles
from histopathology_pnw.uncertainty.patches import TileGrid

KEY_SEP = "#t"  # tile key: "<image_id>#t<tile:02d>"


@dataclass
class TileALConfig(RandomALConfig):
    dataset: str = "monuseg"  # datasets/al_images.py
    initial: int = 32  # labelled tiles in the first round (= 2 images in pixels)
    step: int = 32  # tiles added per round
    tile: int = 256
    stride: int = 248
    # True: Cellpose flows computed on the whole-image oracle mask, then cut (a nucleus cut by the
    # border keeps the flow towards its real centre); False: flows computed on the cut tile mask
    full_image_flows: bool = False
    # > 0 (needs full_image_flows): the student also sees this many px of tissue around the tile,
    # marked as not annotated (foreground = -1) and left out of the loss; the budget is unchanged
    margin: int = 0
    rounds: list[int] | None = None  # train only these n_labeled (default: round_sizes)
    # how the next tiles are chosen (al/tile_selectors.py; "oracle_peek" is a diagnostic)
    tile_selector: str = "random"
    # SAM tile features (uncertainty/tile_embeddings.py, grid 256/248) for kcenter / kmeans_hard;
    # None: <outputs>/tile_embeddings/<dataset>/sam_vitl_g256s248_neck.npy
    embeddings: str | None = None
    # (lo, hi): draw the next tiles at random from the score percentiles (lo, hi] instead of
    # taking the top; None: the top of the ranking (al/tile_selectors.pick_tiles)
    band: tuple[float, float] | None = None
    max_per_image: int | None = None  # at most this many new tiles of one image per round
    max_per_image_total: int | None = None  # at most this many labelled tiles of one image
    # True: at most ceil(k * share of the organ in the pool) new tiles of an organ per round
    # (configs/monuseg_train_organs_tcga.csv); not for random, kcenter, kmeans_hard.
    # CAMELYON17 is one tissue: there the limit is per medical centre
    organ_cap: bool = False
    # pool images of these organs are left out (another pool: needs its own random baseline)
    exclude_organs: list[str] | None = None
    # round checkpoints on disk: "all", "last" (only the newest round's student) or "none";
    # the loop never reads them back (selection uses the student in memory)
    keep_checkpoints: str = "all"
    # True: after each selection, score every pool tile on the round's student with ALL measures
    # (D4 TTA, MC over rdrop, cellprob, nucleus geometry, SAM cluster) and its real error against
    # the oracle, into round_XXX/scores_all/ (offline analysis only; selection is unchanged)
    log_scores: bool = False
    log_mc_passes: int = 8

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}")
        if self.exclude_organs and self.dataset != "monuseg":
            raise ValueError("exclude_organs is for MoNuSeg only")
        if self.tile_selector not in SELECTORS:
            raise ValueError(f"tile_selector must be one of {SELECTORS}")
        if self.keep_checkpoints not in ("all", "last", "none"):
            raise ValueError("keep_checkpoints must be all, last or none")
        if self.tile_selector in ("fuzzy", "mean_mid") and (
            self.band or self.max_per_image or self.max_per_image_total
        ):
            raise ValueError(f"{self.tile_selector} takes no band and no limit per image")
        if self.organ_cap and self.tile_selector in ("random", "kcenter", "kmeans_hard"):
            raise ValueError(f"organ_cap has no effect with {self.tile_selector}")
        if self.band is not None:
            self.band = tuple(self.band)
            if not 0 <= self.band[0] < self.band[1] <= 1:
                raise ValueError("band must be 0 <= lo < hi <= 1")


def tile_key(image_id: str, tile: int) -> str:
    return f"{image_id}{KEY_SEP}{tile:02d}"


def split_key(key: str) -> tuple[str, int]:
    image_id, tile = key.rsplit(KEY_SEP, 1)
    return image_id, int(tile)


def full_image_flows(mask: np.ndarray, device: torch.device | None = None) -> np.ndarray:
    """Cellpose training target of a whole image: [labels, foreground, flow Y, flow X]."""
    from cellpose.dynamics import labels_to_flows

    return labels_to_flows([mask.astype(np.int32)], device=device)[0]


def crop_flows(flows: np.ndarray, box: tuple[slice, slice]) -> np.ndarray:
    """Cut a [4, H, W] training target to a tile; labels relabelled 1..N, flows unchanged."""
    out = np.ascontiguousarray(flows[:, box[0], box[1]]).astype(np.float32)
    out[0] = crop_mask(out[0].astype(np.int32), (slice(None), slice(None)))
    return out


def margin_target(
    flows: np.ndarray, box: tuple[slice, slice], margin: int
) -> tuple[tuple[slice, slice], np.ndarray]:
    """Box widened by `margin` (clipped to the image) and its target with the margin unannotated."""
    h, w = flows.shape[-2:]
    ys, xs = box
    wide = (
        slice(max(ys.start - margin, 0), min(ys.stop + margin, h)),
        slice(max(xs.start - margin, 0), min(xs.stop + margin, w)),
    )
    out = np.ascontiguousarray(flows[:, wide[0], wide[1]]).astype(np.float32)
    inside = np.zeros(out.shape[1:], bool)
    inside[
        ys.start - wide[0].start : ys.stop - wide[0].start,
        xs.start - wide[1].start : xs.stop - wide[1].start,
    ] = True
    out[0][~inside] = 0
    out[0] = crop_mask(out[0].astype(np.int32), (slice(None), slice(None)))
    out[1][~inside] = -1  # not annotated: ignored by the loss
    out[2:, ~inside] = 0
    return wide, out


@contextmanager
def loss_ignoring_unannotated():
    """Cellpose segmentation loss without the pixels whose foreground target is -1.

    Same as `cellpose.train._loss_fn_seg` (MSE of 5 x flows / 2 + BCE of the cell probability,
    both averaged over pixels) but averaged over annotated pixels only. Patched for the duration
    of the `with` block; identical to the original when no pixel is -1.
    """
    import cellpose.train as cp_train

    original = cp_train._loss_fn_seg

    def loss_fn(lbl, y, device):
        valid = (lbl[:, -3] > -0.5).to(y.dtype)
        n = valid.sum().clamp(min=1)
        mse = (((y[:, -3:-1] - 5.0 * lbl[:, -2:]) ** 2) * valid[:, None]).sum() / (2 * n)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            y[:, -1], (lbl[:, -3] > 0.5).to(y.dtype), reduction="none"
        )
        return mse / 2.0 + (bce * valid).sum() / n

    cp_train._loss_fn_seg = loss_fn
    try:
        yield
    finally:
        cp_train._loss_fn_seg = original


def n_labels(target: np.ndarray) -> int:
    """Number of nuclei in a tile target (a label mask or a [4, H, W] flow target)."""
    return int(target[0].max() if target.ndim == 3 else target.max())


def cut_pool(
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    tile: int,
    stride: int,
    flows: dict[str, np.ndarray] | None = None,
    margin: int = 0,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Tile keys (image order, then row-major), tile images and tile targets.

    Targets are the cut masks (relabelled), or the cut whole-image flows when `flows` is given.
    """
    keys, tile_images, tile_masks = [], {}, {}
    for image_id, image in images.items():
        grid = TileGrid(*image.shape[:2], size=tile, stride=stride)
        for t in range(grid.n_tiles):
            box = grid.box(t)
            key = tile_key(image_id, t)
            keys.append(key)
            if margin:
                if flows is None:
                    raise ValueError("margin needs the whole-image flows")
                wide, tile_masks[key] = margin_target(flows[image_id], box, margin)
                tile_images[key] = np.ascontiguousarray(image[wide])
                continue
            tile_images[key] = np.ascontiguousarray(image[box])
            if flows is None:
                tile_masks[key] = crop_mask(masks[image_id], box)
            else:
                tile_masks[key] = crop_flows(flows[image_id], box)
    return keys, tile_images, tile_masks


def prune_checkpoints(out_dir: Path, keep: str, newest: Path) -> None:
    """Delete round checkpoints: all but `newest` ("last"), all ("none"), none ("all")."""
    if keep == "all":
        return
    for path in out_dir.glob("round_*/models/student"):
        if keep == "none" or path.resolve() != newest.resolve():
            path.unlink()


def log_round_scores(
    student,
    labeled: list[str],
    selected: list[str],
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    features: dict[str, np.ndarray] | None,
    cfg: TileALConfig,
    out: Path,
    seed: int,
) -> float:
    """Every selection measure for every pool tile on this round's student, and its real error.

    Writes `out`/tiles.csv, images.csv, nuclei.csv.gz: the tables of
    `uncertainty/tile_scores_mc.py` (D4 TTA, MC over rdrop, cellprob U_MI / U_H / U_TTA, nucleus
    geometry; per-tile PQ of the student against the oracle = the real error, for OFFLINE
    analysis only) + `tile_id`, `selected_next` (what this run's selector picked) and
    `sam_cluster` (k-means of the unlabelled tiles' SAM features into as many groups as tiles
    picked, when the features are given). Returns the seconds spent.
    """
    from scipy.cluster.vq import kmeans2

    from histopathology_pnw.uncertainty.tile_scores_mc import score_round_mc, tile_keys

    t0 = time.time()
    ids = list(images)
    tiles, imgs, nuclei = score_round_mc(
        student,
        ids,
        images,
        masks,
        dict.fromkeys(ids, "pool"),
        passes=cfg.log_mc_passes,
        mc_seed=seed,
        tile=cfg.tile,
        stride=cfg.stride,
        labeled_tiles=tile_keys(set(labeled)),
    )
    tiles["tile_id"] = [
        tile_key(i, t) for i, t in zip(tiles["image_id"], tiles["tile"], strict=True)
    ]
    tiles["selected_next"] = tiles["tile_id"].isin(set(selected))
    tiles["sam_cluster"] = -1
    cand = tiles.index[~tiles["labeled"] & tiles["tile_id"].isin(features or {})]
    if features is not None and len(cand) >= 2:
        X = np.stack([features[t] for t in tiles.loc[cand, "tile_id"]]).astype(np.float64)
        _, groups = kmeans2(X, min(max(len(selected), 2), len(cand)), minit="++", seed=seed)
        tiles.loc[cand, "sam_cluster"] = groups
    out.mkdir(parents=True, exist_ok=True)
    tiles.to_csv(out / "tiles.csv", index=False)
    imgs.to_csv(out / "images.csv", index=False)
    nuclei.to_csv(out / "nuclei.csv.gz", index=False)
    return time.time() - t0


def draw_order(keys: list[str], seed: int) -> list[str]:
    """The seed's permutation of the pool tiles; round n labels the first n."""
    rng = np.random.default_rng(seed)
    return [keys[i] for i in rng.permutation(len(keys))]


def evaluate_val_tiles(
    gts: list[np.ndarray], preds: list[np.ndarray], ids: list[str], cfg: TileALConfig
) -> pd.DataFrame:
    frames = []
    for gt, pred, image_id in zip(gts, preds, ids, strict=True):
        grid = TileGrid(*gt.shape, size=cfg.tile, stride=cfg.stride)
        frames.append(evaluate_tiles(gt, pred, grid).assign(image_id=image_id))
    return pd.concat(frames, ignore_index=True)


def run_tile_random_al(
    cfg: TileALConfig,
    data: ALImages,
    out_dir: Path,
    oracle_val_pq: float | None = None,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """Run (or resume) one random tile-selection AL experiment; return one row per round."""
    device = device or get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    results_path = out_dir / "results.csv"
    results = pd.read_csv(results_path) if results_path.is_file() else pd.DataFrame()
    done = set(results["n_labeled"]) if len(results) else set()

    # oracle "annotations": whole pool images, cached, then cut into tiles
    masks = dict(zip(data.pool, data.oracle(data.pool), strict=True))
    images = {i: data.read(i) for i in data.pool}
    flows = None
    if cfg.full_image_flows:
        flows = {i: full_image_flows(m, device) for i, m in masks.items()}
    keys, tile_images, tile_masks = cut_pool(images, masks, cfg.tile, cfg.stride, flows, cfg.margin)
    del flows
    if cfg.tile_selector == "random" and not cfg.log_scores:
        del images, masks  # the other selectors (and the score log) segment the whole images
    order = draw_order(keys, cfg.seed)
    organ_of = data.groups() if cfg.organ_cap else None
    rank = {k: r for r, k in enumerate(order)}
    features = None
    emb = cfg.embeddings or (
        Settings().outputs_dir / "tile_embeddings" / data.name / "sam_vitl_g256s248_neck.npy"
    )
    if cfg.tile_selector in ("kcenter", "kmeans_hard", "combo_div", "fuzzy", "mean_mid") or (
        cfg.log_scores and Path(emb).is_file()
    ):
        features = load_tile_embeddings(emb, tile_key, cfg.tile, cfg.stride)
        missing = [k for k in keys if k not in features]
        if missing:
            raise ValueError(f"{len(missing)} pool tiles have no SAM features, e.g. {missing[0]}")

    typical = None
    if cfg.tile_selector in ("fuzzy", "mean_mid"):
        typical = typicality(features, keys, split_key, slide_of=data.slides())

    def select_next(student, labeled: list[str], k: int) -> tuple[list[str], pd.DataFrame | None]:
        done_tiles = set(labeled)
        unlabeled = [t for t in order if t not in done_tiles]
        if cfg.tile_selector == "random" or k == 0:
            return unlabeled[:k], None
        if cfg.tile_selector in ("fuzzy", "mean_mid"):
            return fuzzy_select(
                student,
                unlabeled,
                labeled,
                k,
                images,
                features,
                typical,
                rank,
                split_key,
                tile_key,
                cfg.tile,
                cfg.stride,
                organ_of=organ_of,
                max_per_organ=organ_quota(keys, organ_of, split_key, k) if cfg.organ_cap else None,
                fuzzy=cfg.tile_selector == "fuzzy",
            )
        if cfg.tile_selector == "kcenter":
            return kcenter_select(
                student,
                unlabeled,
                labeled,
                k,
                images,
                features,
                rank,
                split_key,
                tile_key,
                cfg.tile,
                cfg.stride,
            )
        if cfg.tile_selector == "kmeans_hard":
            return kmeans_hard_select(
                student,
                unlabeled,
                k,
                images,
                features,
                rank,
                split_key,
                tile_key,
                cfg.tile,
                cfg.stride,
                seed=cfg.seed * 1000 + len(labeled),
            )
        if cfg.tile_selector == "oracle_peek":
            scores = oracle_peek_tile_scores(
                student, unlabeled, images, masks, split_key, tile_key, cfg.tile, cfg.stride
            )
        elif cfg.tile_selector == "med_kd":
            scores = med_kd_tile_scores(
                student, unlabeled, images, split_key, tile_key, cfg.tile, cfg.stride
            )
        elif cfg.tile_selector == "dist_kd":
            scores = dist_kd_tile_scores(
                student, unlabeled, images, split_key, tile_key, cfg.tile, cfg.stride
            )
        elif cfg.tile_selector in ("combo", "combo_div"):
            scores = combo_tile_scores(
                student, unlabeled, images, split_key, tile_key, cfg.tile, cfg.stride
            )
            if cfg.tile_selector == "combo_div":
                scores = spread_over_groups(
                    scores, features, k, seed=cfg.seed * 1000 + len(labeled), band=cfg.band
                )
        elif cfg.tile_selector == "mc_kd":
            scores = mc_kd_tile_scores(
                student,
                unlabeled,
                images,
                split_key,
                tile_key,
                cfg.tile,
                cfg.stride,
                seed=cfg.seed * 1000 + len(labeled),
            )
        else:
            scores = tta_kd_tile_scores(
                student, unlabeled, images, split_key, tile_key, masks, cfg.tile, cfg.stride
            )
        return pick_tiles(
            scores,
            k,
            rank,
            band=None if cfg.tile_selector == "combo_div" else cfg.band,  # applied above
            max_per_image=cfg.max_per_image,
            rng=np.random.default_rng(cfg.seed * 1000 + len(labeled)),
            split_key=split_key,
            max_per_image_total=cfg.max_per_image_total,
            labeled_per_image=Counter(split_key(t)[0] for t in labeled),
            organ_of=organ_of,
            max_per_organ=organ_quota(keys, organ_of, split_key, k) if cfg.organ_cap else None,
        )

    val_ids = data.val
    val_images = [data.read(i) for i in val_ids]
    val_gt = data.reference(val_ids)
    val_oracle = data.oracle(val_ids)

    init_path = out_dir / "student_init.pth"
    if not init_path.is_file():
        build_student_init(cfg.seed, init_path)

    reached = cfg.stop_at_oracle and oracle_val_pq is not None and len(results) > 0
    if reached and results["val_pq"].max() >= oracle_val_pq:
        print("student already reached the oracle in a previous run; nothing to do")
        return results

    sizes = cfg.rounds or round_sizes(cfg, len(keys))
    # every selector starts from the first `initial` tiles of the seed's permutation; random
    # keeps the nested sets order[:n], the others add what the previous student chose
    labeled: list[str] = []
    selected = order[: sizes[0]]
    if cfg.tile_selector != "random" and len(results):
        last = results.iloc[-1]
        labeled, selected = json.loads(last["labeled_ids"]), json.loads(last["selected_next"])
    for idx, n in enumerate(sizes):
        if n in done:
            print(f"round n_labeled={n}: already done, skipping")
            continue
        labeled = order[:n] if cfg.tile_selector == "random" else labeled + selected
        if len(labeled) != n or len(set(labeled)) != n:
            raise RuntimeError(f"round n_labeled={n}: labelled set has {len(labeled)} tiles")
        round_dir = out_dir / f"round_{n:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        set_seed(cfg.seed * 1000 + n)

        t0 = time.time()
        student = load_student(init_path, device)
        if cfg.gradient_checkpointing:
            enable_gradient_checkpointing(student.net)
        with loss_ignoring_unannotated() if cfg.margin else nullcontext():
            checkpoint, train_losses, _ = train_seg(
                student.net,
                train_data=[tile_images[k] for k in labeled],
                train_labels=[tile_masks[k] for k in labeled],
                channel_axis=-1,
                n_epochs=cfg.n_epochs,
                nimg_per_epoch=cfg.nimg_per_epoch,
                batch_size=cfg.batch_size,
                learning_rate=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                min_train_masks=1,  # keep tiles with few nuclei (the default 5 drops them silently)
                save_path=round_dir,
                model_name="student",
            )
        train_time = time.time() - t0

        preds = predict(student, val_images, progress=False)
        per_image = evaluate_all(val_gt, preds, val_ids)
        per_image.to_csv(round_dir / "val_metrics.csv", index=False)
        summary = summarize(per_image)
        per_image_oracle = evaluate_all(val_oracle, preds, val_ids)
        per_image_oracle.to_csv(round_dir / "val_metrics_oracle.csv", index=False)
        summary_oracle = summarize(per_image_oracle)
        per_tile = evaluate_val_tiles(val_gt, preds, val_ids, cfg)
        per_tile.to_csv(round_dir / "val_metrics_tiles.csv", index=False)

        t1 = time.time()
        k_next = sizes[idx + 1] - n if idx + 1 < len(sizes) else 0
        selected, selection = select_next(student, labeled, k_next)
        if selection is not None:
            selection.to_csv(round_dir / "selection.csv", index=False)
        select_time = time.time() - t1
        log_time = 0.0
        if cfg.log_scores and k_next > 0:
            log_time = log_round_scores(
                student,
                labeled,
                selected,
                images,
                masks,
                features,
                cfg,
                round_dir / "scores_all",
                seed=cfg.seed * 1000 + n,
            )

        row = {
            "n_labeled": n,
            "n_images_equiv": n / 16,
            "n_source_images": len({split_key(k)[0] for k in labeled}),
            "n_labeled_nuclei": sum(n_labels(tile_masks[k]) for k in labeled),
            "labeled_ids": json.dumps(labeled),
            "selected_next": json.dumps(selected),
            **{f"val_{k}": v for k, v in summary.items()},
            **{f"val_{k}": v for k, v in summarize_tiles(per_tile).items()},
            **{f"val_oracle_{k}": v for k, v in summary_oracle.items()},
            "final_train_loss": float(train_losses[-1]),
            "train_time_s": round(train_time, 1),
            "select_time_s": round(select_time, 1),
            "log_scores_time_s": round(log_time, 1),
            "checkpoint": str(checkpoint),
        }
        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
        results.to_csv(results_path, index=False)
        print(
            f"round n_labeled={n} tiles ({row['n_source_images']} images): "
            f"val PQ={summary['pq']:.4f}, tile PQ={row['val_tile_pq']:.4f}, "
            f"vs oracle PQ={summary_oracle['pq']:.4f} ({train_time / 60:.1f} min)"
        )

        del student
        _free_memory()
        prune_checkpoints(out_dir, cfg.keep_checkpoints, Path(checkpoint))
        if cfg.stop_at_oracle and oracle_val_pq is not None and summary["pq"] >= oracle_val_pq:
            print(f"student reached the oracle (PQ {oracle_val_pq:.4f}); stopping")
            break

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile-selection AL on MoNuSeg or CAMELYON17.")
    parser.add_argument("--dataset", choices=DATASETS, default="monuseg")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--out-dir", type=Path, help="default: <outputs>/al_random_tiles/{full,smoke}"
    )
    parser.add_argument("--max-labeled", type=int, help="last round (tiles); default: whole pool")
    parser.add_argument(
        "--no-gradient-checkpointing", action="store_true", help="for >= 40 GB GPUs"
    )
    parser.add_argument("--no-stop-at-oracle", action="store_true")
    parser.add_argument("--rounds", type=int, nargs="+", help="only these n_labeled (tiles)")
    parser.add_argument(
        "--full-image-flows", action="store_true", help="flows from the whole-image mask, then cut"
    )
    parser.add_argument(
        "--margin", type=int, default=0, help="px of unannotated context (needs --full-image-flows)"
    )
    parser.add_argument("--selector", choices=SELECTORS, default="random")
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help="draw from these score percentiles, e.g. 0.5 0.9 (default: take the top)",
    )
    parser.add_argument("--max-per-image", type=int, help="new tiles per image and round")
    parser.add_argument(
        "--max-per-image-total", type=int, help="labelled tiles per image over all rounds"
    )
    parser.add_argument(
        "--organ-cap",
        action="store_true",
        help="new tiles of an organ (CAMELYON17: of a centre) per round: at most its pool share",
    )
    parser.add_argument(
        "--exclude-organs", nargs="+", metavar="ORGAN", help="leave out these organs, e.g. Kidney"
    )
    parser.add_argument(
        "--init-from", type=Path, help="copy student_init.pth from this run (paired comparison)"
    )
    parser.add_argument(
        "--keep-checkpoints",
        choices=("all", "last", "none"),
        default="all",
        help="round checkpoints kept on disk (last: only the newest round's student)",
    )
    parser.add_argument(
        "--link-init",
        action="store_true",
        help="with --init-from: symlink student_init.pth instead of copying 1.2 GB",
    )
    parser.add_argument(
        "--embeddings", help="SAM tile features (.npy, grid 256/248) for kcenter / kmeans_hard"
    )
    parser.add_argument(
        "--log-scores",
        action="store_true",
        help="each round: all selection measures + real error of every pool tile (scores_all/)",
    )
    parser.add_argument("--log-mc-passes", type=int, default=8, help="MC passes of --log-scores")
    parser.add_argument("--smoke", action="store_true", help="2 tiny rounds, 1 epoch (code check)")
    args = parser.parse_args()

    settings = Settings()
    mode = "smoke" if args.smoke else "full"
    name = "al_random_tiles" if args.dataset == "monuseg" else f"al_random_tiles_{args.dataset}"
    out_root = args.out_dir or settings.outputs_dir / name / mode
    data = load_al_images(args.dataset)
    if args.exclude_organs:
        if args.dataset != "monuseg":
            parser.error("--exclude-organs is for MoNuSeg only")
        organ_of = data.groups()
        unknown = set(args.exclude_organs) - {organ_of[i] for i in data.pool}
        if unknown:
            parser.error(f"--exclude-organs: not in the pool: {sorted(unknown)}")
        pool = [i for i in data.pool if organ_of[i] not in args.exclude_organs]
        data = replace(data, pool=pool)
    device = get_device()
    print(
        f"device: {device} | {data.name}: pool {len(data.pool)} images | val {len(data.val)} | "
        f"out {out_root}"
    )
    oracle_val_pq = None  # without GT the oracle is the reference: nothing to reach
    if data.truth is not None:
        table = evaluate_all(data.truth(data.val), data.oracle(data.val), data.val)
        oracle_val_pq = summarize(table)["pq"]
        print(f"oracle val PQ: {oracle_val_pq:.4f}")

    for seed in args.seeds:
        cfg = TileALConfig(
            dataset=args.dataset,
            seed=seed,
            max_labeled=args.max_labeled,
            gradient_checkpointing=not args.no_gradient_checkpointing,
            stop_at_oracle=not args.no_stop_at_oracle,
            full_image_flows=args.full_image_flows,
            margin=args.margin,
            rounds=args.rounds,
            tile_selector=args.selector,
            band=args.band,
            max_per_image=args.max_per_image,
            max_per_image_total=args.max_per_image_total,
            embeddings=args.embeddings,
            organ_cap=args.organ_cap,
            exclude_organs=args.exclude_organs,
            keep_checkpoints=args.keep_checkpoints,
            log_scores=args.log_scores,
            log_mc_passes=args.log_mc_passes,
        )
        if args.smoke:
            cfg.initial, cfg.step, cfg.max_labeled = 4, 4, 8
            cfg.n_epochs, cfg.nimg_per_epoch, cfg.batch_size = 1, 4, 2
        out_dir = out_root / f"seed{seed}"
        init = out_dir / "student_init.pth"
        if args.init_from and not init.is_file():
            source = args.init_from / f"seed{seed}" / "student_init.pth"
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.link_init:
                init.symlink_to(source.resolve())
                print(f"student init linked to {source}")
            else:
                shutil.copyfile(source, init.with_suffix(".partial"))
                init.with_suffix(".partial").replace(init)
                print(f"student init copied from {source}")
        run_tile_random_al(cfg, data, out_dir, oracle_val_pq, device)


if __name__ == "__main__":
    main()
