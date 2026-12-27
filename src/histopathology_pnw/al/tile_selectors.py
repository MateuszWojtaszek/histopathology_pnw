"""Selectors for AL on tiles: which unlabelled tiles are queried next.

The image-level selectors of the AL loop (`random`, `oracle_peek`, `tta_kd`; branch
`oracle-peek`, `al/selectors.py`) carried over to tiles. The student always segments the whole
pool image (full context, no artificial borders); only the scores are split into tiles of the
same grid as the pool (256 px every 248 px). A nucleus belongs to the tile that owns its
centroid (`patches.TileGrid.tile_of`).

- "random": the next tiles of the seed's permutation (nested labelled sets).
- "oracle_peek": a DIAGNOSTIC, not a method: score = 1 - PQ of the student against the oracle
  per tile (matches found on the whole image, `patches.tile_quality`). It reads the pool labels,
  so it bounds what any "query the hardest tiles" selector can gain over random.
- "tta_kd": no labels. Per tile, from the D4 TTA of the whole image: `K_mean` (mean contour
  instability of its nuclei) and `unstable` = share of nuclei not found in every version +
  extra nuclei per nucleus (`patches.tile_uncertainty`). Score = mean of the two percentile
  ranks among the candidate tiles.

A tile with fewer than `min_nuclei` nuclei of the student (background, stroma, a cut corner) has
too few nuclei for a stable tile score (1 - PQ of a tile with one nucleus is 0 or 1). Such tiles
are candidates only after all the others, in the order of the seed's permutation. At image level
this rule was not needed (every MoNuSeg image has hundreds of nuclei).
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from histopathology_pnw.inference import predict
from histopathology_pnw.uncertainty import tta
from histopathology_pnw.uncertainty.geometry import nucleus_geometry
from histopathology_pnw.uncertainty.patches import (
    TileGrid,
    centroids,
    tile_quality,
    tile_uncertainty,
)

SELECTORS = ("random", "oracle_peek", "tta_kd")
# added for the small-budget tile runs (8 -> 64 tiles); see the section at the end of this module
NEW_SELECTORS = ("med_kd", "mc_kd", "kcenter", "kmeans_hard")
SELECTORS = SELECTORS + NEW_SELECTORS + ("dist_kd",)  # dist_kd: section at the end
SELECTORS = (*SELECTORS, "combo", "combo_div")  # several measures at once: last section
# al/fuzzy_selector.py: type-1 Mamdani system and its control, a plain mean of the same measures
SELECTORS = (*SELECTORS, "fuzzy", "mean_mid")
MIN_NUCLEI = 5


def _by_image(keys: list[str], split_key) -> dict[str, list[int]]:
    tiles = defaultdict(list)
    for key in keys:
        image_id, t = split_key(key)
        tiles[image_id].append(t)
    return tiles


def _student_counts(mask: np.ndarray, grid: TileGrid) -> np.ndarray:
    cy, cx = centroids(mask)
    owner = grid.tile_of(cy, cx)
    return np.bincount(owner[owner >= 0], minlength=grid.n_tiles)


def oracle_peek_tile_scores(
    student, keys, images, oracle, split_key, tile_key, size=256, stride=248
) -> pd.DataFrame:
    """1 - PQ (student vs oracle) of every unlabelled tile; one prediction per pool image."""
    rows = []
    for image_id, tiles in _by_image(keys, split_key).items():
        pred = predict(student, [images[image_id]], progress=False)[0]
        grid = TileGrid(*pred.shape, size=size, stride=stride)
        q = tile_quality(pred, oracle[image_id], grid).set_index("tile")
        n = _student_counts(pred, grid)
        for t in tiles:
            rows.append(
                {
                    "tile_id": tile_key(image_id, t),
                    "n_nuclei": int(n[t]),
                    "n_oracle": int(q.loc[t, "n_oracle"]),
                    "pq_oracle": q.loc[t, "pq"],
                    "score": 1.0 - q.loc[t, "pq"] if np.isfinite(q.loc[t, "pq"]) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def tta_kd_tile_scores(
    student, keys, images, split_key, tile_key, oracle=None, size=256, stride=248
) -> pd.DataFrame:
    """Mean rank of contour and detection instability under D4 TTA, per unlabelled tile.

    `oracle` is NOT used for the score; when given, the student's PQ against it per tile is
    stored as `pq_oracle_offline` for analysis after the run.
    """
    rows = []
    for image_id, tiles in _by_image(keys, split_key).items():
        pred = tta.predict_tta(student, images[image_id])
        nuclei, _ = tta.nucleus_uncertainty(pred)
        grid = TileGrid(*pred.masks[0].shape, size=size, stride=stride)
        u = tile_uncertainty(nuclei, pred, grid).set_index("tile")
        q = None
        if oracle is not None:
            q = tile_quality(pred.masks[0], oracle[image_id], grid).set_index("tile")
        for t in tiles:
            row = {
                "tile_id": tile_key(image_id, t),
                "n_nuclei": int(u.loc[t, "n_nuclei"]),
                "K_mean": u.loc[t, "K_mean"],
                "frac_D_lt1": u.loc[t, "frac_D_lt1"],
                "E_extra": u.loc[t, "E_extra"],
                "unstable": u.loc[t, "unstable"],
            }
            if q is not None:
                row["pq_oracle_offline"] = q.loc[t, "pq"]
            rows.append(row)
    return combine_tta(pd.DataFrame(rows))


def combine_tta(table: pd.DataFrame, min_nuclei: int = MIN_NUCLEI) -> pd.DataFrame:
    """Score = mean percentile rank of K_mean and unstable among tiles with >= min_nuclei."""
    ok = table["n_nuclei"] >= min_nuclei
    ranks = table.loc[ok, ["K_mean", "unstable"]].rank(pct=True)
    table = table.assign(rank_K=ranks["K_mean"], rank_unstable=ranks["unstable"])
    return table.assign(score=table[["rank_K", "rank_unstable"]].mean(axis=1).fillna(0.0))


def pick_tiles(
    scores: pd.DataFrame,
    k: int,
    rank: dict[str, int],
    min_nuclei: int = MIN_NUCLEI,
    band: tuple[float, float] | None = None,
    max_per_image: int | None = None,
    rng: np.random.Generator | None = None,
    split_key=None,
    max_per_image_total: int | None = None,
    labeled_per_image: dict[str, int] | None = None,
    organ_of: dict[str, str] | None = None,
    max_per_organ: dict[str, int] | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Choose `k` tiles; returns the chosen ids (in the order taken) and `scores` with
    `eligible`, `order_rank`, `pct`, `in_band` and `selected` columns.

    Default: candidates with >= min_nuclei by score (ties: earlier in the seed's permutation),
    then the remaining tiles in permutation order.

    `band=(lo, hi)`: take the tiles whose score percentile among the candidates is in (lo, hi],
    in random order (`rng`), before all others. The top of the ranking (most uncertain) is
    skipped on purpose: those tiles are often ambiguous even for an expert.

    `max_per_image`: at most this many tiles of one source image (`split_key` gives it); when
    the cap leaves fewer than `k` tiles, the rest is filled in the same order without the cap.

    `max_per_image_total`: at most this many labelled tiles of one image over all rounds;
    `labeled_per_image` gives the tiles each image already has. Filled the same way.

    `max_per_organ`: at most this many new tiles of an organ in this round (`organ_of` maps the
    image to its organ, `organ_quota` gives proportional limits). Filled the same way.
    """
    table = scores.assign(
        eligible=scores["n_nuclei"] >= min_nuclei,
        order_rank=[rank[t] for t in scores["tile_id"]],
    )
    table["pct"] = table["score"].where(table["eligible"]).rank(pct=True)
    in_band = pd.Series(False, index=table.index)
    if band is not None:
        lo, hi = band
        in_band = table["eligible"] & (table["pct"] > lo) & (table["pct"] <= hi)
    table["in_band"] = in_band
    table["_shuffle"] = 0.0
    if band is not None:
        rng = rng or np.random.default_rng(0)
        table.loc[in_band, "_shuffle"] = rng.random(int(in_band.sum()))
    best = table.sort_values(
        ["in_band", "_shuffle", "eligible", "score", "order_rank"],
        ascending=[False, True, False, False, True],
    )["tile_id"].tolist()

    chosen = best[:k]
    if any(m is not None for m in (max_per_image, max_per_image_total, max_per_organ)):
        before = labeled_per_image or {}
        chosen, per_image, per_organ = [], {}, {}
        for t in best:
            image_id = split_key(t)[0]
            new = per_image.get(image_id, 0)
            organ = organ_of[image_id] if max_per_organ is not None else None
            if (
                (max_per_image is None or new < max_per_image)
                and (
                    max_per_image_total is None
                    or before.get(image_id, 0) + new < max_per_image_total
                )
                and (organ is None or per_organ.get(organ, 0) < max_per_organ[organ])
            ):
                chosen.append(t)
                per_image[image_id] = new + 1
                per_organ[organ] = per_organ.get(organ, 0) + 1
            if len(chosen) == k:
                break
        chosen += [t for t in best if t not in set(chosen)][: k - len(chosen)]
    table = table.drop(columns="_shuffle")
    return chosen, table.assign(selected=table["tile_id"].isin(chosen))


# ---- selectors of the small-budget tile runs ---------------------------------------------------
# - "med_kd": like "tta_kd", but with the MEDIAN contour instability K of the nuclei of a tile
#   (K_median) instead of the mean: offline (2026-12-07) it tracked the contour error of the tile
#   better than the mean in 22/22 students. Score = mean percentile rank of K_median and unstable.
# - "mc_kd": the same score from MC over rdrop (`uncertainty/mc_rdrop.py`: the ordinary
#   prediction + T passes with stochastic depth, i.e. whole encoder blocks randomly skipped, the
#   CPSAM analogue of MC-Dropout) instead of the D4 rotations.
# - "kcenter": diversity only, greedy k-Center (Sener & Savarese 2018) on the tile features of
#   the ORIGINAL SAM encoder (`uncertainty/tile_embeddings.py`, never trained on cells): every
#   pick is the candidate farthest from its nearest labelled or already picked tile.
# - "kmeans_hard": diversity + difficulty: k-means of the candidate features into k groups, from
#   each group the tile with the highest med_kd score.
# Candidates of every selector are tiles with >= min_nuclei nuclei of the student; when there are
# too few, the rest is filled in the order of the seed's permutation (as `pick_tiles`).


def _kd_from_prediction(
    pred: tta.TTAPrediction, image_id, tiles, size, stride, tile_key, nuclei=None
) -> list:
    """Rows (tile_id, n_nuclei, K_mean, K_median, unstable, ...) of `tiles` from a prediction
    with versions (TTA or MC); `nuclei`: `tta.nucleus_uncertainty(pred)` if already computed."""
    if nuclei is None:
        nuclei, _ = tta.nucleus_uncertainty(pred)
    grid = TileGrid(*pred.masks[0].shape, size=size, stride=stride)
    u = tile_uncertainty(nuclei, pred, grid).set_index("tile")
    cy, cx = centroids(pred.masks[0])
    lab = nuclei["label"].to_numpy()
    owner = grid.tile_of(cy[lab - 1], cx[lab - 1]) if len(lab) else np.zeros(0, int)
    k_median = nuclei.assign(tile=owner).groupby("tile")["K"].median()
    return [
        {
            "tile_id": tile_key(image_id, t),
            "n_nuclei": int(u.loc[t, "n_nuclei"]),
            "K_mean": u.loc[t, "K_mean"],
            "K_median": k_median.get(t, np.nan),
            "frac_D_lt1": u.loc[t, "frac_D_lt1"],
            "E_extra": u.loc[t, "E_extra"],
            "unstable": u.loc[t, "unstable"],
        }
        for t in tiles
    ]


def combine_kd(table: pd.DataFrame, min_nuclei: int = MIN_NUCLEI) -> pd.DataFrame:
    """Score = mean percentile rank of K_median and unstable among tiles with >= min_nuclei."""
    ok = table["n_nuclei"] >= min_nuclei
    ranks = table.loc[ok, ["K_median", "unstable"]].rank(pct=True)
    table = table.assign(rank_K=ranks["K_median"], rank_unstable=ranks["unstable"])
    return table.assign(score=table[["rank_K", "rank_unstable"]].mean(axis=1).fillna(0.0))


def med_kd_tile_scores(
    student, keys, images, split_key, tile_key, size=256, stride=248
) -> pd.DataFrame:
    """med_kd score of every unlabelled tile from the D4 TTA of its whole pool image."""
    rows = []
    for image_id, tiles in _by_image(keys, split_key).items():
        pred = tta.predict_tta(student, images[image_id])
        rows += _kd_from_prediction(pred, image_id, tiles, size, stride, tile_key)
    return combine_kd(pd.DataFrame(rows))


def mc_kd_tile_scores(
    student, keys, images, split_key, tile_key, size=256, stride=248, passes=8, seed=0
) -> pd.DataFrame:
    """med_kd score from MC over rdrop (`passes` stochastic-depth passes per pool image).

    The passes of the i-th image use the seed `seed + i` (reproducible, different per image).
    """
    from histopathology_pnw.uncertainty.mc_rdrop import predict_mc

    rows = []
    for i, (image_id, tiles) in enumerate(_by_image(keys, split_key).items()):
        pred, _ = predict_mc(student, images[image_id], passes, seed=seed + i)
        rows += _kd_from_prediction(pred, image_id, tiles, size, stride, tile_key)
    return combine_kd(pd.DataFrame(rows))


def load_tile_embeddings(path, tile_key, size=256, stride=248) -> dict[str, np.ndarray]:
    """{tile key: L2-normalised feature vector} from `tile_embeddings.py` output
    (`<stem>_neck.npy` or `<stem>_blocks.npy` and `<stem>_index.csv`)."""
    from pathlib import Path

    path = Path(path)
    stem = str(path)[: str(path).rfind("_")]
    feats = np.load(path)
    index = pd.read_csv(f"{stem}_index.csv")
    if len(index) != len(feats):
        raise ValueError(f"{path}: {len(feats)} vectors but {len(index)} index rows")
    steps = index.groupby("image_id")["x0"].apply(lambda x: sorted(set(x)))
    if not all(len(v) < 2 or (v[1] - v[0] == stride) for v in steps) or not (
        index["w"].max() == size
    ):
        raise ValueError(f"{path}: not the grid of the tile AL loop ({size} px every {stride} px)")
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    return {
        tile_key(i, int(t)): f
        for i, t, f in zip(index["image_id"], index["tile"], feats, strict=True)
    }


def _nuclei_per_tile(student, keys, images, split_key, tile_key, size, stride) -> dict[str, int]:
    """Number of the student's nuclei in every tile of `keys` (one prediction per image)."""
    out = {}
    for image_id, tiles in _by_image(keys, split_key).items():
        pred = predict(student, [images[image_id]], progress=False)[0]
        n = _student_counts(pred, TileGrid(*pred.shape, size=size, stride=stride))
        out |= {tile_key(image_id, t): int(n[t]) for t in tiles}
    return out


def _fill(chosen: list[str], k: int, rank: dict[str, int], unlabeled: list[str]) -> list[str]:
    """Complete `chosen` to k tiles in the order of the seed's permutation."""
    taken = set(chosen)
    rest = sorted((t for t in unlabeled if t not in taken), key=rank.__getitem__)
    return chosen + rest[: k - len(chosen)]


def kcenter_pick(
    features: dict[str, np.ndarray],
    candidates: list[str],
    labeled: list[str],
    k: int,
) -> list[str]:
    """Greedy k-Center: k candidates, each the farthest (Euclidean) from its nearest centre;
    centres = labelled tiles + tiles picked so far. Without labelled tiles the first pick is the
    first candidate."""
    if k <= 0 or not candidates:
        return []
    X = np.stack([features[t] for t in candidates])
    if labeled:
        C = np.stack([features[t] for t in labeled])
        d = np.min(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
    else:
        d = np.full(len(candidates), np.inf)
    chosen = []
    for _ in range(min(k, len(candidates))):
        j = int(np.argmax(d)) if np.isfinite(d).any() else 0
        chosen.append(candidates[j])
        d = np.minimum(d, ((X - X[j]) ** 2).sum(-1))
        d[j] = -np.inf
    return chosen


def kcenter_select(
    student,
    unlabeled,
    labeled,
    k,
    images,
    features,
    rank,
    split_key,
    tile_key,
    size=256,
    stride=248,
    min_nuclei=MIN_NUCLEI,
) -> tuple[list[str], pd.DataFrame]:
    """k-Center on the SAM features among tiles with >= min_nuclei nuclei of the student."""
    n = _nuclei_per_tile(student, unlabeled, images, split_key, tile_key, size, stride)
    candidates = [t for t in unlabeled if n[t] >= min_nuclei]
    chosen = _fill(kcenter_pick(features, candidates, labeled, k), k, rank, unlabeled)
    table = pd.DataFrame({"tile_id": unlabeled, "n_nuclei": [n[t] for t in unlabeled]})
    table["eligible"] = table["n_nuclei"] >= min_nuclei
    table["order"] = table["tile_id"].map({t: i for i, t in enumerate(chosen)})
    return chosen, table.assign(selected=table["tile_id"].isin(chosen))


def kmeans_hard_pick(
    features: dict[str, np.ndarray], scores: pd.DataFrame, k: int, seed: int = 0
) -> tuple[list[str], np.ndarray]:
    """k-means of the candidate features (`scores.tile_id`) into k groups; from each group the
    tile with the highest `score`. Returns (picked, group of every row of `scores`). Empty groups
    are filled from the overall score ranking."""
    from scipy.cluster.vq import kmeans2

    if k <= 0 or scores.empty:
        return [], np.zeros(len(scores), int)
    X = np.stack([features[t] for t in scores["tile_id"]]).astype(np.float64)
    k_eff = min(k, len(scores))
    _, groups = kmeans2(X, k_eff, minit="++", seed=seed)
    tab = scores.assign(group=groups)
    best = tab.sort_values("score", ascending=False).groupby("group", sort=False).head(1)
    picked = best["tile_id"].tolist()
    if len(picked) < k_eff:
        rest = tab.sort_values("score", ascending=False)["tile_id"]
        picked += [t for t in rest if t not in set(picked)][: k_eff - len(picked)]
    return picked, groups


def kmeans_hard_select(
    student,
    unlabeled,
    k,
    images,
    features,
    rank,
    split_key,
    tile_key,
    size=256,
    stride=248,
    min_nuclei=MIN_NUCLEI,
    seed=0,
) -> tuple[list[str], pd.DataFrame]:
    """k-means groups on the SAM features, the hardest tile (med_kd score) of every group."""
    scores = med_kd_tile_scores(student, unlabeled, images, split_key, tile_key, size, stride)
    ok = scores["n_nuclei"] >= min_nuclei
    picked, groups = kmeans_hard_pick(features, scores[ok].reset_index(drop=True), k, seed)
    chosen = _fill(picked, k, rank, unlabeled)
    table = scores.assign(eligible=ok, group=-1)
    table.loc[ok, "group"] = groups
    return chosen, table.assign(selected=table["tile_id"].isin(chosen))


# ---- "dist_kd": the distribution of K in a tile instead of its mean ---------------------------
# Score = mean percentile rank of `frac_K_hi` (share of the tile's nuclei whose contour
# instability K is above the `K_QUANTILE` quantile of K over all nuclei of the candidate tiles,
# i.e. of the unlabelled pool scored in this round; no labels) and `unstable`. A mean K hides a
# few very unstable nuclei among many stable ones; the share counts them. Offline screening
# (2026-12-12, tile_scores_mc of Mateusz: 12 tile-AL students, seeds 0-5, rounds 16 and 32):
# Spearman rho with 1 - PQ(student, oracle) per tile 0.640 (tta_kd 0.636), top-32 gap closure
# 0.771 (tta_kd 0.705, med_kd 0.783), above tta_kd in 11/12 students. Cellprob (U_MI, U_H,
# U_TTA) and nucleus shape (geometry.py) scored clearly below `unstable` alone and were left out.
K_QUANTILE = 0.75


def combine_dist(table: pd.DataFrame, min_nuclei: int = MIN_NUCLEI) -> pd.DataFrame:
    """Score = mean percentile rank of frac_K_hi and unstable among tiles with >= min_nuclei."""
    ok = table["n_nuclei"] >= min_nuclei
    ranks = table.loc[ok, ["frac_K_hi", "unstable"]].rank(pct=True)
    table = table.assign(rank_K=ranks["frac_K_hi"], rank_unstable=ranks["unstable"])
    return table.assign(score=table[["rank_K", "rank_unstable"]].mean(axis=1).fillna(0.0))


def dist_kd_tile_scores(
    student,
    keys,
    images,
    split_key,
    tile_key,
    size=256,
    stride=248,
    q=K_QUANTILE,
    min_nuclei=MIN_NUCLEI,
    with_shape=False,
) -> pd.DataFrame:
    """dist_kd score of every unlabelled tile from the D4 TTA of its whole pool image.

    `with_shape`: also `frac_atyp`, the share of nuclei of atypical shape (`atypical_shape`).
    """
    rows, k_of_tile, shapes = [], {}, []
    for image_id, tiles in _by_image(keys, split_key).items():
        pred = tta.predict_tta(student, images[image_id])
        nuclei, _ = tta.nucleus_uncertainty(pred)
        grid = TileGrid(*pred.masks[0].shape, size=size, stride=stride)
        cy, cx = centroids(pred.masks[0])
        lab = nuclei["label"].to_numpy()
        owner = grid.tile_of(cy[lab - 1], cx[lab - 1]) if len(lab) else np.zeros(0, int)
        k_by = nuclei.assign(tile=owner).groupby("tile")["K"]
        if with_shape:
            shape = nucleus_geometry(pred.masks[0]).set_index("label").loc[lab]
            names = {t: tile_key(image_id, t) for t in tiles}
            shape = shape.assign(
                area=nuclei["area"].to_numpy(), tile_id=pd.Series(owner).map(names).to_numpy()
            )
            shapes.append(shape.dropna(subset=["tile_id"]))
        for row in _kd_from_prediction(pred, image_id, tiles, size, stride, tile_key, nuclei):
            t = split_key(row["tile_id"])[1]
            k_of_tile[row["tile_id"]] = k_by.get_group(t).to_numpy() if t in k_by.groups else []
            rows.append(row)
    table = pd.DataFrame(rows)
    cand = table.loc[table["n_nuclei"] >= min_nuclei, "tile_id"]
    pool_k = np.concatenate([np.asarray(k_of_tile[t], float) for t in cand] or [np.zeros(0)])
    thr = np.quantile(pool_k, q) if len(pool_k) else np.inf
    table["K_threshold"] = thr
    table["frac_K_hi"] = [
        float(np.mean(np.asarray(k_of_tile[t]) > thr)) if len(k_of_tile[t]) else np.nan
        for t in table["tile_id"]
    ]
    if with_shape:
        nuc = pd.concat(shapes, ignore_index=True)
        nuc = nuc[nuc["tile_id"].isin(set(cand))]
        share = nuc.assign(atyp=atypical_shape(nuc)).groupby("tile_id")["atyp"].mean()
        table["frac_atyp"] = table["tile_id"].map(share)
    return combine_dist(table, min_nuclei)


# ---- "combo" and "combo_div": several measures in one score ------------------------------------
# "combo": mean percentile rank of K_median, frac_K_hi, unstable (D4 TTA) and frac_atyp (share of
# nuclei of atypical shape). One TTA per image, no labels. Offline screening (2026-12-27, all sets
# of up to 5 of 10 measures, tile_scores_mc: 12 tile-AL students, seeds 0-5, rounds 16 and 32):
# top-32 gap closure 0.787 (med_kd 0.774). Adding MC gave 0.791 for twice the inference; adding
# cellprob (U_H, U_TTA) lowered it to 0.43-0.57. The gain over med_kd is small, so hitting the
# errors of the student is close to its ceiling: "combo_div" adds what those measures lack.
# "combo_div": k-means of the candidates' SAM features into k groups (as "kmeans_hard"), the tile
# with the highest combo score of each group first, then the rest by combo score. Both go through
# `pick_tiles`, so the limits per image and per organ apply to them.
# "combo_div" with a band (lo, hi): only tiles whose combo percentile is in (lo, hi] are grouped,
# and each group gives the tile nearest its centre (typical, not the hardest). The top is left
# out because the hardest tiles for the student are also hard for the annotator: offline
# (2026-12-27, the same 12 students, oracle against the manual masks of the pool) the oracle PQ
# falls from 0.69 in the easiest quarter to 0.59 in the top 5% of combo, and 27% of those tiles
# are among the oracle's worst 10%.
COMBO = ("K_median", "frac_K_hi", "unstable", "frac_atyp")
SHAPE_Q = 0.05  # tails of the shape measures over the candidate nuclei that count as atypical


def atypical_shape(nuclei: pd.DataFrame, q: float = SHAPE_Q) -> pd.Series:
    """True for a nucleus not cut by the image border with a shape in a tail of `nuclei`: low
    circularity or solidity, high eccentricity or irregularity, very small or very large area."""
    inner = ~nuclei["touches_border"].astype(bool)
    lo, hi = (nuclei.loc[inner, [*SHAPE, "area"]].quantile(x) for x in (q, 1 - q))
    odd = (nuclei["area"] < lo["area"]) | (nuclei["area"] > hi["area"])
    odd |= (nuclei["circularity"] < lo["circularity"]) | (nuclei["solidity"] < lo["solidity"])
    odd |= nuclei["eccentricity"] > hi["eccentricity"]
    odd |= nuclei["irregularity"] > hi["irregularity"]
    return inner & odd


SHAPE = ("circularity", "solidity", "eccentricity", "irregularity")


def combine_ranks(
    table: pd.DataFrame, columns: tuple[str, ...] = COMBO, min_nuclei: int = MIN_NUCLEI
) -> pd.DataFrame:
    """Score = mean percentile rank of `columns` among tiles with >= min_nuclei."""
    ranks = table.loc[table["n_nuclei"] >= min_nuclei, list(columns)].rank(pct=True)
    table = table.assign(**{f"rank_{c}": ranks[c] for c in columns})
    return table.assign(score=table[[f"rank_{c}" for c in columns]].mean(axis=1).fillna(0.0))


def combo_tile_scores(
    student, keys, images, split_key, tile_key, size=256, stride=248
) -> pd.DataFrame:
    """combo score of every unlabelled tile from the D4 TTA of its whole pool image."""
    table = dist_kd_tile_scores(
        student, keys, images, split_key, tile_key, size, stride, with_shape=True
    )
    return combine_ranks(table.drop(columns=["rank_K", "rank_unstable", "score"]))


def spread_over_groups(
    scores: pd.DataFrame,
    features: dict[str, np.ndarray],
    k: int,
    seed: int = 0,
    min_nuclei: int = MIN_NUCLEI,
    band: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Put the best tile of each of k feature groups first: `score` + 1 for those tiles.

    With `band` the groups are made of the tiles whose score percentile is in (lo, hi], each
    gives the tile nearest its centre (+ 2), then come the other tiles of the band (+ 1).

    The original score stays in `score_combo`; `group` is -1 for tiles that are not candidates.
    """
    table = scores.assign(score_combo=scores["score"], group=-1)
    ok = table["n_nuclei"] >= min_nuclei
    if k <= 0 or not ok.any():
        return table
    if band is not None:
        pct = table["score"].where(ok).rank(pct=True)
        ok = table["in_combo_band"] = (pct > band[0]) & (pct <= band[1])
        if not ok.any():
            return table
        table.loc[ok, "score"] += 1
    cand = table[ok].reset_index(drop=True)
    picked, groups = kmeans_hard_pick(features, cand, k, seed)
    if band is not None:
        X = pd.DataFrame(np.stack([features[t] for t in cand["tile_id"]]))
        dist = ((X - X.groupby(groups).transform("mean")) ** 2).sum(axis=1)
        picked = cand.loc[dist.groupby(groups).idxmin(), "tile_id"]
    table.loc[ok, "group"] = groups
    return table.assign(score=table["score"] + table["tile_id"].isin(picked))


def organ_quota(keys: list[str], organ_of: dict[str, str], split_key, k: int) -> dict[str, int]:
    """New tiles allowed per organ in a round of k: its share of the pool tiles, rounded up."""
    organs = pd.Series([organ_of[split_key(t)[0]] for t in keys])
    share = organs.value_counts(normalize=True)
    return {o: int(np.ceil(k * s - 1e-9)) for o, s in share.items()}
