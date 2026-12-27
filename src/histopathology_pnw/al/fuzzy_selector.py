"""Type-1 fuzzy tile selector ("fuzzy"): two Mamdani systems, nucleus -> tile.

Level 1, every nucleus of the student: is it badly segmented?
  instability   1 - mean best IoU of the nucleus with its counterparts in the 7 other D4 versions,
  uncertainty   spread of the cell probability between the versions at the contour (U_TTA),
  irregularity  1 - solidity (concave outline, e.g. two merged nuclei),
  size          log2(area / median area of the nuclei of the tile).
  -> suspicion in [0, 1]. The sets of the first three follow percentiles of the nuclei scored in
  the round, those of size are fixed (half / equal / double the median). No labels are used.
Level 2, every unlabelled tile: is it worth labelling?
  difficulty    percentile, among the candidates, of the share of suspicious nuclei: cardinality
                of the fuzzy set "suspicious" (sum of memberships) over the number of nuclei.
                Nuclei found only in rotated / flipped versions (probably missed ones, mean count
                per version) count as fully suspicious,
  typicality    percentile (reversed) of the mean distance to the 20 nearest pool tiles of OTHER
                images; fixed for the whole experiment,
  novelty       percentile of the distance to the nearest labelled tile, on a scale fixed at the
                start of the round.
  -> usefulness in [0, 1]. Distances: Euclidean between L2-normalised features of the original
  SAM encoder. The most difficult tiles get a LOW usefulness: there the annotator is worse too
  (oracle PQ against the manual masks of the pool 0.59 in the top 5%, 0.69 in the easiest 25%).
The tiles are taken one by one; each pick counts as labelled for the novelty of the others.

"mean_mid" is the control without fuzzy sets and rules: the same measures, distances and picking.
Nucleus: mean percentile of the four measures (size: |log2 ratio|); tile difficulty: percentile of
the mean over its nuclei, missed ones counted as 1 as above; usefulness: plain mean of difficulty, typicality and novelty, only for
tiles with a difficulty in MID_BAND (the crisp counterpart of the set "suitable").
"""

from itertools import product

import numpy as np
import pandas as pd

from histopathology_pnw.al.tile_selectors import MIN_NUCLEI, _by_image
from histopathology_pnw.fuzzy.type1 import Mamdani, Rule, Variable, partition, trapezoid
from histopathology_pnw.uncertainty import tta
from histopathology_pnw.uncertainty.geometry import nucleus_geometry
from histopathology_pnw.uncertainty.patches import TileGrid, centroids, extra_per_tile

NEIGHBOURS = 20
NUCLEUS_INPUTS = ("instability", "uncertainty", "irregularity", "size")

# ---- level 1: nucleus -> suspicion of a segmentation error ------------------------------------
SUSPICION = Variable(
    "suspicion",
    dict(
        zip(
            ("low", "medium", "high", "very_high"),
            partition([(0, 0), (1 / 3, 1 / 3), (2 / 3, 2 / 3), (1, 1)]),
            strict=True,
        )
    ),
)
# Rule names follow the design notes (R1-R11). Changed after the offline check of 2026-12-27
# (12 tile-AL students, AUC of the suspicion for nuclei with IoU < 0.5 with the oracle):
# - R1, R2, R7, R10 (large or irregular nucleus = suspicious) left out: 0.83 -> 0.89. The badly
#   segmented nuclei of these students are mostly small, not large and irregular;
# - R11 only for a stable nucleus: with an unstable one it contradicted R9 (0.89 -> 0.90).
# Combinations without a rule get "medium" (`complete`).
EXPERT_RULES = (
    Rule("R3", {"size": "large", "irregularity": "low", "uncertainty": "low"}, "medium"),
    Rule("R4", {"size": "small", "uncertainty": "high"}, "high"),  # fragment or noise
    Rule("R5", {"size": "small", "irregularity": "low", "uncertainty": "low"}, "low"),
    Rule(
        "R6",
        {"size": "typical", "irregularity": "low", "uncertainty": "low", "instability": "low"},
        "low",
    ),
    Rule("R8", {"instability": "high"}, "high"),
    Rule("R9", {"instability": "high", "uncertainty": "high"}, "very_high"),
    Rule("R11", {"size": "typical", "uncertainty": "high", "instability": "low"}, "medium"),
)


def _knots(values: np.ndarray, percentiles: tuple[float, ...]) -> list[tuple[float, float]]:
    """Strictly increasing single-point plateaus at the percentiles of `values`."""
    q = np.percentile(values, percentiles)
    for i in range(1, len(q)):
        q[i] = max(q[i], q[i - 1] + 1e-6)
    return [(float(v), float(v)) for v in q]


def complete(rules: tuple[Rule, ...], inputs: tuple[Variable, ...], then: str) -> tuple[Rule, ...]:
    """`rules` + one rule with the conclusion `then` for each combination none of them covers."""
    names = [v.name for v in inputs]
    extra = []
    for combo in product(*(v.sets for v in inputs)):
        case = dict(zip(names, combo, strict=True))
        if not any(all(case[k] == v for k, v in r.when.items()) for r in rules):
            extra.append(Rule("default:" + "/".join(combo), case, then))
    return (*rules, *extra)


def nucleus_system(reference: pd.DataFrame) -> Mamdani:
    """Level 1 with the sets placed at percentiles of `reference` (the round's nuclei):
    low up to the 25th, medium at the 50th, high from the 90th (instability: low / high)."""
    three = ("low", "medium", "high")
    inputs = (
        Variable(
            "instability",
            dict(
                zip(
                    ("low", "high"),
                    partition(_knots(reference["instability"], (50, 90))),
                    strict=True,
                )
            ),
        ),
        *(
            Variable(
                name,
                dict(zip(three, partition(_knots(reference[name], (25, 50, 90))), strict=True)),
            )
            for name in ("uncertainty", "irregularity")
        ),
        Variable(
            "size",
            dict(
                zip(
                    ("small", "typical", "large"),
                    partition([(-1, -1), (0, 0), (1, 1)]),
                    strict=True,
                )
            ),
        ),
    )
    return Mamdani(inputs, SUSPICION, complete(EXPERT_RULES, inputs, "medium"))


def nucleus_inputs(nuclei: pd.DataFrame) -> pd.DataFrame:
    """The four level-1 inputs from the columns of `tta.nucleus_uncertainty` +
    `nucleus_geometry` + image_id, tile. A nucleus cut by the image border has no reliable shape:
    it counts as convex and of typical size."""
    median = nuclei.groupby(["image_id", "tile"])["area"].transform("median")
    cut = nuclei["touches_border"].astype(bool)
    return pd.DataFrame(
        {
            "instability": 1 - nuclei["mean_best_iou"],
            "uncertainty": nuclei["U_TTA"],
            "irregularity": (1 - nuclei["solidity"]).mask(cut).fillna(0.0),
            "size": np.log2(nuclei["area"] / median).mask(cut).fillna(0.0),
        }
    )


def suspicion(nuclei: pd.DataFrame) -> np.ndarray:
    """Suspicion in [0, 1] of every nucleus; the sets are placed on these same nuclei."""
    x = nucleus_inputs(nuclei)
    return nucleus_system(x).evaluate({c: x[c].to_numpy() for c in NUCLEUS_INPUTS})


def mean_percentile(nuclei: pd.DataFrame) -> np.ndarray:
    """Suspicion without fuzzy sets ("mean_mid"): mean percentile of the four measures."""
    x = nucleus_inputs(nuclei)
    return x.assign(size=x["size"].abs()).rank(pct=True).mean(axis=1).to_numpy()


def score_nuclei(student, keys, images, split_key, size=256, stride=248) -> pd.DataFrame:
    """Nuclei of the tiles `keys` (D4 TTA of whole images) with their measures, `suspicion`
    (fuzzy) and `mean_percentile` (without fuzzy sets). Empty when there are no nuclei."""
    frames = []
    for image_id, tiles in _by_image(keys, split_key).items():
        pred = tta.predict_tta(student, images[image_id])
        nuclei, _ = tta.nucleus_uncertainty(pred)
        if nuclei.empty:
            continue
        mask = pred.masks[0]
        cy, cx = centroids(mask)
        lab = nuclei["label"].to_numpy()
        grid = TileGrid(*mask.shape, size=size, stride=stride)
        nuclei = nuclei.merge(nucleus_geometry(mask), on="label", validate="one_to_one")
        nuclei["tile"] = grid.tile_of(cy[lab - 1], cx[lab - 1])
        nuclei["n_extra"] = extra_per_tile(pred, grid)[nuclei["tile"]]
        nuclei.insert(0, "image_id", image_id)
        frames.append(nuclei[nuclei["tile"].isin(tiles)])
    if not frames or not sum(map(len, frames)):
        print("WARNING: the student finds no nuclei in the unlabelled tiles")
        cols = ["image_id", "tile", "n_extra", "suspicion", "mean_percentile"]
        return pd.DataFrame(columns=cols, dtype=float)
    table = pd.concat(frames, ignore_index=True)
    return table.assign(suspicion=suspicion(table), mean_percentile=mean_percentile(table))


# Set "suspicious" of a nucleus = "high" or "very_high" of SUSPICION. Against the real tile error
# (12 students, 2026-12-27) the rank correlation is 0.54 for the mean suspicion, 0.60 for the share
# of suspicious nuclei and 0.62 with the missed ones (better than the mean in 12 of 12).
SUSPICIOUS = (1 / 3, 2 / 3, np.inf, np.inf)


def tile_scores(nuclei: pd.DataFrame, tile_ids) -> pd.DataFrame:
    """Per tile: n_nuclei, n_extra and the scores behind the difficulty of "fuzzy"
    (`suspicious_share`) and "mean_mid" (`mean_percentile`). `nuclei`: columns suspicion,
    mean_percentile and n_extra (value of the tile, repeated for its nuclei)."""
    x = pd.DataFrame(
        {
            "n_extra": nuclei["n_extra"].to_numpy(float),
            "suspicious_share": trapezoid(nuclei["suspicion"].to_numpy(float), SUSPICIOUS),
            "mean_percentile": nuclei["mean_percentile"].to_numpy(float),
        }
    ).groupby(np.asarray(tile_ids))
    out = pd.DataFrame({"n_nuclei": x.size(), "n_extra": x["n_extra"].first()})
    for c in ("suspicious_share", "mean_percentile"):
        out[c] = (x[c].sum() + out["n_extra"]) / (out["n_nuclei"] + out["n_extra"])
    return out


# ---- level 2: tile -> usefulness of a label ---------------------------------------------------
# Difficulty: "suitable" is full from 0.75 because the tiles at 0.5-0.7 are only average (student
# error 0.29, pool mean 0.295; 0.32-0.35 at 0.7-0.9; 12 students, 2026-12-27).
# Typicality and novelty pull apart (rank correlation about -0.7: a tile far from the labelled ones
# is mostly far from everything). With "atypical but new -> medium" the picks were less typical
# than random ones (0.32 vs 0.50, 6 students, 2026-12-27), so T2 gives "low" and T6 accepts a
# typical tile of medium novelty (0.64).
TILE_SYSTEM = Mamdani(
    inputs=(
        Variable(
            "difficulty",
            dict(
                zip(
                    ("low", "suitable", "extreme"),
                    partition([(0, 0.6), (0.75, 0.85), (0.95, 1)]),
                    strict=True,
                )
            ),
        ),
        Variable(
            "typicality", dict(zip(("low", "high"), partition([(0, 0), (1, 1)]), strict=True))
        ),
        Variable(
            "novelty",
            dict(
                zip(
                    ("low", "medium", "high"),
                    partition([(0, 0), (0.5, 0.5), (1, 1)]),
                    strict=True,
                )
            ),
        ),
    ),
    output=Variable(
        "usefulness",
        dict(
            zip(
                ("low", "medium", "very_high"),
                partition([(0, 0), (0.5, 0.5), (1, 1)]),
                strict=True,
            )
        ),
    ),
    rules=(
        Rule(
            "T1", {"difficulty": "suitable", "typicality": "high", "novelty": "high"}, "very_high"
        ),
        Rule("T2", {"difficulty": "suitable", "typicality": "low"}, "low"),
        Rule("T3", {"difficulty": "suitable", "typicality": "high", "novelty": "low"}, "low"),
        Rule("T4", {"difficulty": "low"}, "low"),
        Rule("T5", {"difficulty": "extreme"}, "low"),
        Rule("T6", {"difficulty": "suitable", "typicality": "high", "novelty": "medium"}, "medium"),
    ),
)


MID_BAND = (0.7, 0.9)  # "mean_mid": difficulties (lo, hi] that may be taken


def percentile_of(values, reference) -> np.ndarray:
    """Share of `reference` that is <= each value (0-1)."""
    ref = np.sort(np.asarray(reference, dtype=float))
    return np.searchsorted(ref, np.asarray(values, dtype=float), side="right") / len(ref)


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def typicality(
    features: dict[str, np.ndarray],
    keys: list[str],
    split_key,
    k: int = NEIGHBOURS,
    slide_of: dict[str, str] | None = None,
) -> dict[str, float]:
    """1 for the tile of the pool `keys` with the closest neighbours, towards 0 for outliers.

    Mean distance to the k nearest tiles of OTHER slides (tiles of one slide share the staining,
    they would make every tile look typical). `slide_of`: image id -> slide, for datasets with
    several images of one slide (CAMELYON17); None: every image is a slide of its own."""
    X = np.stack([features[t] for t in keys]).astype(float)
    slide = [split_key(t)[0] for t in keys]
    slide = np.array(slide if slide_of is None else [slide_of[i] for i in slide])
    d = distances(X, X)
    d[slide[:, None] == slide[None, :]] = np.inf
    if np.isfinite(d).sum(axis=1).min() == 0:
        raise ValueError("typicality needs tiles of at least two slides")
    near = np.sort(d, axis=1)[:, :k]
    mean = np.nanmean(np.where(np.isfinite(near), near, np.nan), axis=1)
    return dict(zip(keys, 1 - percentile_of(mean, mean) + 1 / len(keys), strict=True))


def fuzzy_pick(
    difficulty: pd.Series,
    typical: dict[str, float],
    features: dict[str, np.ndarray],
    labeled: list[str],
    k: int,
    rank: dict[str, int],
    split_key=None,
    organ_of: dict[str, str] | None = None,
    max_per_organ: dict[str, int] | None = None,
    fuzzy: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """Take k tiles one by one by usefulness, updating the novelty after every pick.

    `difficulty`: percentile per candidate tile (index = tile key). Ties: the earlier tile in the
    seed's permutation `rank`. A full organ is skipped while other candidates are left.
    `fuzzy=False`: plain mean instead of the rules; tiles outside MID_BAND are taken only when no
    other tile is left (before the organ limit is dropped). Returns
    the picks and a table with the inputs and usefulness at the start of the round and at the
    moment of the pick (`pick`, `novelty_at_pick`, `usefulness_at_pick`)."""
    ids = sorted(difficulty.index, key=rank.__getitem__)
    X = np.stack([features[t] for t in ids]).astype(float)
    typ = np.array([typical[t] for t in ids])
    dif = difficulty.loc[ids].to_numpy(float)
    if labeled:
        near = distances(X, np.stack([features[t] for t in labeled]).astype(float)).min(axis=1)
        scale = near.copy()
    else:  # nothing labelled yet: everything is new; the scale is the spread of the pool
        near = np.full(len(ids), np.inf)
        d = distances(X, X)
        scale = d[~np.eye(len(ids), dtype=bool)] if len(ids) > 1 else np.zeros(1)

    def usefulness(novelty):
        if not fuzzy:
            return (dif + typ + novelty) / 3
        return TILE_SYSTEM.evaluate({"difficulty": dif, "typicality": typ, "novelty": novelty})

    novelty = percentile_of(near, scale)
    use = usefulness(novelty)
    table = pd.DataFrame(
        {
            "tile_id": ids,
            "difficulty": dif,
            "typicality": typ,
            "novelty": novelty,
            "usefulness": use,
            "pick": -1,
            "novelty_at_pick": np.nan,
            "usefulness_at_pick": np.nan,
        }
    )
    organ = np.array([organ_of[split_key(t)[0]] for t in ids]) if max_per_organ else None
    free = np.ones(len(ids), bool)
    band = free.copy() if fuzzy else (dif > MID_BAND[0]) & (dif <= MID_BAND[1])
    chosen, per_organ = [], {}
    for step in range(min(k, len(ids))):
        allowed = free
        if max_per_organ:
            full = [o for o, n in per_organ.items() if n >= max_per_organ[o]]
            allowed = free & ~np.isin(organ, full)
            allowed = allowed if allowed.any() else free
        allowed = allowed & band if (allowed & band).any() else allowed
        j = int(np.argmax(np.where(allowed, use, -np.inf)))
        chosen.append(ids[j])
        free[j] = False
        table.loc[j, ["pick", "novelty_at_pick", "usefulness_at_pick"]] = step, novelty[j], use[j]
        if max_per_organ:
            per_organ[organ[j]] = per_organ.get(organ[j], 0) + 1
        near = np.minimum(near, distances(X, X[j : j + 1])[:, 0])
        novelty = percentile_of(near, scale)
        use = usefulness(novelty)
    return chosen, table


def fuzzy_select(
    student,
    unlabeled: list[str],
    labeled: list[str],
    k: int,
    images,
    features,
    typical: dict[str, float],
    rank,
    split_key,
    tile_key,
    size=256,
    stride=248,
    min_nuclei=MIN_NUCLEI,
    organ_of=None,
    max_per_organ=None,
    fuzzy=True,
) -> tuple[list[str], pd.DataFrame]:
    """One selection ("fuzzy", or "mean_mid" with `fuzzy=False`): k tiles of `unlabeled` and the
    table of all of them, with the tile scores of both. Tiles with fewer than
    `min_nuclei` nuclei are taken only when nothing else is left (order of the permutation), so a student
    that finds no nuclei at all gives a random selection, as with the other selectors."""
    nuclei = score_nuclei(student, unlabeled, images, split_key, size, stride)
    names = [tile_key(i, t) for i, t in zip(nuclei["image_id"], nuclei["tile"], strict=True)]
    table = pd.DataFrame({"tile_id": unlabeled}).set_index("tile_id")
    table = table.join(tile_scores(nuclei, names))
    table["n_nuclei"] = table["n_nuclei"].fillna(0).astype(int)
    table["eligible"] = table["n_nuclei"] >= min_nuclei
    score = "suspicious_share" if fuzzy else "mean_percentile"
    score = table.loc[table["eligible"], score]
    chosen = []
    if len(score):
        chosen, picked = fuzzy_pick(
            score.rank(pct=True),
            typical,
            features,
            labeled,
            k,
            rank,
            split_key,
            organ_of,
            max_per_organ,
            fuzzy,
        )
        table = table.join(picked.set_index("tile_id"))
    rest = sorted(set(unlabeled) - set(chosen), key=rank.__getitem__)
    chosen = chosen + rest[: k - len(chosen)]
    table = table.reset_index()
    return chosen, table.assign(selected=table["tile_id"].isin(chosen))
