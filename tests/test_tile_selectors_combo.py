import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi
from skimage.draw import disk, ellipse

from histopathology_pnw.al import tile_selectors as ts
from histopathology_pnw.al.tile_random_loop import TileALConfig, split_key, tile_key
from histopathology_pnw.datasets import monuseg


class ThresholdModel:
    """Threshold + connected components: the same nuclei in every orientation (K = 0)."""

    def eval(self, img, batch_size=8, **kw):
        fg = img[..., 0] > 128
        lab, _ = ndi.label(fg)
        return lab, [None, None, np.where(fg, 4.0, -4.0).astype(np.float32)], None


def centers(y0, x0, n=6, step=35):
    return [(y0 + 25 + step * (i // 3), x0 + 25 + step * (i % 3)) for i in range(n)]


def table(ids, score, n=10):
    return pd.DataFrame({"tile_id": ids, "n_nuclei": n, "score": score})


def test_combo_ranks_the_tile_with_atypical_nuclei_first():
    img = np.zeros((1000, 1000, 3), np.uint8)
    for c in [*centers(0, 0), *centers(248, 248), *centers(496, 496)]:
        img[disk(c, 8)] = 255
    for c in centers(744, 744, n=5):
        img[disk(c, 8)] = 255
    img[ellipse(840, 780, 4, 15)] = 255  # the only odd shape: 1 of 24 nuclei, inside the 5% tail
    img[disk((620, 100), 8)] = 255  # a tile with one nucleus: not a candidate
    keys = [tile_key("a", t) for t in range(16)]
    s = ts.combo_tile_scores(ThresholdModel(), keys, {"a": img}, split_key, tile_key)
    s = s.set_index("tile_id")
    assert s.loc["a#t15", "frac_atyp"] == pytest.approx(1 / 6)
    assert s.loc["a#t00", "frac_atyp"] == 0
    assert s["score"].idxmax() == "a#t15"
    assert s.loc["a#t08", "n_nuclei"] == 1 and s.loc["a#t08", "score"] == 0


def test_atypical_shape_ignores_nuclei_cut_by_the_border():
    n = pd.DataFrame(
        {
            "area": [100.0] * 20,
            "circularity": [0.9] * 18 + [0.2, 0.2],
            "solidity": 0.95,
            "eccentricity": 0.5,
            "irregularity": 0.01,
            "touches_border": [False] * 19 + [True],
        }
    )
    assert ts.atypical_shape(n).tolist() == [False] * 18 + [True, False]


def test_spread_takes_one_tile_of_every_group_before_the_rest():
    ids = [tile_key("a", t) for t in range(6)]
    feats = {t: np.eye(2)[int(i >= 4)] for i, t in enumerate(ids)}  # groups 0-3 and 4-5
    s = ts.spread_over_groups(table(ids, [0.9, 0.8, 0.7, 0.6, 0.2, 0.1]), feats, 2)
    chosen, _ = ts.pick_tiles(s, 3, {t: i for i, t in enumerate(ids)})
    assert chosen == [ids[0], ids[4], ids[1]]
    assert s["score_combo"].tolist() == [0.9, 0.8, 0.7, 0.6, 0.2, 0.1]


def test_band_skips_the_hardest_tiles_and_takes_the_typical_tile_of_each_group():
    ids = [tile_key("a", t) for t in range(10)]
    # band (0.4, 0.9] = tiles 1-5; groups {1, 2, 3} (centre: 2) and {4, 5}
    xy = [(0, 0), (0, 0), (0, 1), (0, 2.5), (9, 0), (9, 0.1), (0, 0), (0, 0), (9, 0), (9, 0)]
    feats = {t: np.array(v, float) for t, v in zip(ids, xy, strict=True)}
    s = ts.spread_over_groups(table(ids, np.linspace(1, 0.1, 10)), feats, 2, band=(0.4, 0.9))
    assert s.loc[s["in_combo_band"], "tile_id"].tolist() == ids[1:6]
    rank = {t: i for i, t in enumerate(ids)}
    chosen, _ = ts.pick_tiles(s, 2, rank)
    assert chosen[0] == ids[2] and chosen[1] in ids[4:6]
    chosen, _ = ts.pick_tiles(s, 6, rank)
    assert set(chosen[:5]) == set(ids[1:6]) and chosen[5] == ids[0]


def test_organ_limit_holds_and_is_dropped_only_when_nothing_else_is_left():
    organ_of = {"k": "Kidney", "b": "Breast"}
    ids = [tile_key("k", t) for t in range(6)] + [tile_key("b", t) for t in range(2)]
    quota = ts.organ_quota(ids, organ_of, split_key, 4)
    assert quota == {"Kidney": 3, "Breast": 1}
    s, rank = table(ids, np.linspace(1, 0.1, 8)), {t: i for i, t in enumerate(ids)}
    kw = {"split_key": split_key, "organ_of": organ_of}
    chosen, _ = ts.pick_tiles(s, 4, rank, max_per_organ=quota, **kw)
    assert chosen == [*ids[:3], ids[6]]
    chosen, _ = ts.pick_tiles(s, 5, rank, max_per_organ=quota, **kw)
    assert len(set(chosen)) == 5


def test_organ_table_covers_every_training_image():
    organs, split = monuseg.organ_of_image(), monuseg.load_train_val_split()
    assert set(organs) == set(split["train"]) | set(split["val"])
    assert sum(organs[i] == "Kidney" for i in split["train"]) == 10
    old = monuseg.organs()
    assert all(organs[i] == o for i, o in zip(old["image_id"], old["organ"], strict=True))


def test_organ_cap_is_refused_where_it_would_do_nothing():
    TileALConfig(tile_selector="combo_div", organ_cap=True)
    with pytest.raises(ValueError):
        TileALConfig(tile_selector="random", organ_cap=True)
