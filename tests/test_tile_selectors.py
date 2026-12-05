import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import disk

from histopathology_pnw.al.tile_random_loop import split_key, tile_key
from histopathology_pnw.al.tile_selectors import (
    combine_tta,
    oracle_peek_tile_scores,
    pick_tiles,
    tta_kd_tile_scores,
)


class ThresholdModel:
    """Threshold + connected components: the same nuclei in every orientation."""

    def eval(self, img, batch_size=8, **kw):
        fg = img[..., 0] > 128
        lab, _ = ndi.label(fg)
        return lab, [None, None, np.where(fg, 4.0, -4.0).astype(np.float32)], None


def scene(centers, shape=(1000, 1000), r=8):
    img = np.zeros((*shape, 3), np.uint8)
    lab = np.zeros(shape, np.int32)
    for i, c in enumerate(centers, 1):
        rr = disk(c, r, shape=shape)
        img[rr] = 255
        lab[rr] = i
    return img, lab


def grid_centers(y0, x0, n=6, step=30):
    return [(y0 + 20 + step * (i // 3), x0 + 20 + step * (i % 3)) for i in range(n)]


def test_oracle_peek_ranks_the_tile_the_student_gets_wrong():
    # 6 nuclei in tile 0 and in tile 5; the oracle has 3 more nuclei in tile 5 (student misses them)
    img, _ = scene(grid_centers(0, 0) + grid_centers(248, 248))
    _, oracle = scene(
        grid_centers(0, 0) + grid_centers(248, 248) + [(400, 300), (420, 340), (440, 380)]
    )
    keys = [tile_key("a", t) for t in range(16)]
    s = oracle_peek_tile_scores(
        ThresholdModel(), keys, {"a": img}, {"a": oracle}, split_key, tile_key
    ).set_index("tile_id")
    assert s.loc["a#t00", "score"] == 0 and s.loc["a#t05", "score"] > 0.15  # 6 TP, 3 FN: 1 - 6/7.5
    assert s.loc["a#t00", "n_nuclei"] == 6 and s.loc["a#t15", "score"] == 0  # empty tile
    rank = {k: i for i, k in enumerate(keys)}
    chosen, table = pick_tiles(s.reset_index(), 2, rank)
    assert chosen == ["a#t05", "a#t00"] and table["selected"].sum() == 2


def test_tta_kd_scores_only_rank_tiles_with_enough_nuclei():
    img, _ = scene([*grid_centers(0, 0), (300, 300)])  # tile 0: 6 nuclei, tile 5: 1 nucleus
    keys = [tile_key("a", t) for t in range(16)]
    s = tta_kd_tile_scores(ThresholdModel(), keys, {"a": img}, split_key, tile_key).set_index(
        "tile_id"
    )
    assert s.loc["a#t00", "n_nuclei"] == 6 and s.loc["a#t05", "n_nuclei"] == 1
    assert np.isfinite(s.loc["a#t00", "rank_K"]) and np.isnan(s.loc["a#t05", "rank_K"])
    assert s.loc["a#t05", "score"] == 0


def test_combine_tta_and_pick_fill_with_permutation_order():
    t = pd.DataFrame(
        {
            "tile_id": ["x", "y", "z", "w"],
            "n_nuclei": [10, 10, 2, 0],
            "K_mean": [0.1, 0.3, 0.9, np.nan],
            "unstable": [0.2, 0.4, 0.9, 0.0],
        }
    )
    s = combine_tta(t).set_index("tile_id")
    assert s.loc["y", "score"] == 1.0 and s.loc["x", "score"] == 0.5 and s.loc["z", "score"] == 0
    chosen, _ = pick_tiles(s.reset_index(), 3, {"x": 3, "y": 2, "z": 1, "w": 0})
    assert chosen == ["y", "x", "w"]  # ineligible tiles last, in permutation order


def ranked(n_images=4, per_image=10):
    """Scores 0..1 spread over tiles of several images, all eligible."""
    ids = [tile_key(f"im{i}", t) for i in range(n_images) for t in range(per_image)]
    score = np.linspace(0, 1, len(ids))
    table = pd.DataFrame({"tile_id": ids, "n_nuclei": 10, "score": score})
    return table, {k: i for i, k in enumerate(ids)}


def test_pick_band_skips_the_top_and_draws_inside_the_band():
    table, rank = ranked()  # 40 tiles; band (0.5, 0.9] = 16 tiles
    chosen, t = pick_tiles(table, 8, rank, band=(0.5, 0.9), rng=np.random.default_rng(0))
    t = t.set_index("tile_id")
    assert len(chosen) == 8 == len(set(chosen)) and t.loc[chosen, "in_band"].all()
    assert t["in_band"].sum() == 16 and not t.loc[chosen, "pct"].gt(0.9).any()
    again, _ = pick_tiles(table, 8, rank, band=(0.5, 0.9), rng=np.random.default_rng(0))
    other, _ = pick_tiles(table, 8, rank, band=(0.5, 0.9), rng=np.random.default_rng(1))
    assert again == chosen and other != chosen  # random inside the band, fixed by the seed
    many, _ = pick_tiles(table, 20, rank, band=(0.5, 0.9), rng=np.random.default_rng(0))
    assert set(t.index[t["in_band"]]) <= set(many) and len(many) == 20  # band, then the top


def test_pick_max_per_image_spreads_and_fills():
    table, rank = ranked()  # top 10 scores all in image im3
    chosen, _ = pick_tiles(table, 8, rank, max_per_image=2, split_key=split_key)
    per = pd.Series([split_key(c)[0] for c in chosen]).value_counts()
    assert per.max() == 2 and len(per) == 4
    chosen, _ = pick_tiles(table, 12, rank, max_per_image=2, split_key=split_key)
    assert len(chosen) == 12 == len(set(chosen))  # the cap allows only 8: filled without it


def test_pick_max_per_image_total_counts_earlier_rounds():
    table, rank = ranked()  # top 10 scores all in image im3, next 10 in im2
    before = {"im3": 3, "im2": 1}
    chosen, _ = pick_tiles(
        table, 6, rank, split_key=split_key, max_per_image_total=4, labeled_per_image=before
    )
    per = pd.Series([split_key(c)[0] for c in chosen]).value_counts().to_dict()
    assert per == {"im3": 1, "im2": 3, "im1": 2}
    chosen, _ = pick_tiles(
        table, 20, rank, split_key=split_key, max_per_image_total=4, labeled_per_image=before
    )
    assert len(chosen) == 20 == len(set(chosen))  # the cap allows only 8: filled without it
