from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi
from skimage.draw import disk

from histopathology_pnw.al import fuzzy_selector as fs
from histopathology_pnw.al.tile_random_loop import TileALConfig, split_key, tile_key
from histopathology_pnw.fuzzy.type1 import Mamdani, Rule, Variable, partition, trapezoid


def usefulness(difficulty, typicality, novelty):
    x = {"difficulty": difficulty, "typicality": typicality, "novelty": novelty}
    return fs.TILE_SYSTEM.evaluate({k: np.atleast_1d(v).astype(float) for k, v in x.items()})


def reference(n=400):
    g = np.random.default_rng(0)
    return pd.DataFrame({c: g.random(n) for c in ("instability", "uncertainty", "irregularity")})


def test_trapezoid_triangle_and_shoulders():
    np.testing.assert_allclose(trapezoid([0, 1, 1.5, 2, 3], (0, 1, 1, 2)), [0, 1, 0.5, 0, 0])
    np.testing.assert_allclose(trapezoid([-9, 0, 0.5, 1], (-np.inf, -np.inf, 0, 1)), [1, 1, 0.5, 0])


def test_variable_refuses_sets_that_do_not_sum_to_one():
    Variable("x", dict(zip("abc", partition([(0, 0.2), (0.5, 0.6), (0.9, 1)]), strict=True)))
    with pytest.raises(ValueError):
        Variable("x", {"a": (-np.inf, -np.inf, 0.2, 0.4), "b": (0.5, 0.8, np.inf, np.inf)})


def test_mamdani_matches_a_hand_computed_centre_of_gravity():
    v = Variable("x", dict(zip(("low", "high"), partition([(0, 0), (1, 1)]), strict=True)))
    out = Variable("y", dict(zip(("no", "yes"), partition([(0, 0), (1, 1)]), strict=True)))
    m = Mamdani((v,), out, (Rule("a", {"x": "low"}, "no"), Rule("b", {"x": "high"}, "yes")), 2001)
    # x = 0.25: "no" cut at 0.75, "yes" at 0.25 -> mu = 0.75 on [0, .25], 1 - y down to 0.25
    y = np.linspace(0, 1, 100001)
    mu = np.maximum(np.minimum(0.75, 1 - y), np.minimum(0.25, y))
    np.testing.assert_allclose(
        m.evaluate({"x": np.array([0.25])}), (mu * y).sum() / mu.sum(), atol=1e-3
    )
    np.testing.assert_allclose(m.evaluate({"x": np.array([0.5])}), 0.5, atol=1e-6)


def test_mamdani_refuses_unknown_values_and_uncovered_input():
    v = Variable("x", dict(zip(("low", "high"), partition([(0, 0), (1, 1)]), strict=True)))
    with pytest.raises(ValueError):
        Mamdani((v,), v, (Rule("a", {"x": "huge"}, "low"),))
    with pytest.raises(ValueError):
        Mamdani((v,), v, (Rule("a", {"x": "low"}, "low"),)).evaluate({"x": np.array([1.0])})


def test_both_rule_bases_cover_every_combination():
    system = fs.nucleus_system(reference())
    for m in (system, fs.TILE_SYSTEM):
        for combo in product(*(v.sets for v in m.inputs)):
            case = dict(zip([v.name for v in m.inputs], combo, strict=True))
            assert any(all(case[k] == v for k, v in r.when.items()) for r in m.rules), case


def test_nucleus_rules_put_the_unstable_nucleus_above_the_irregular_and_the_normal():
    m = fs.nucleus_system(reference())
    # normal, large + irregular (merged), unstable + uncertain
    x = {
        "instability": np.array([0.1, 0.1, 0.99]),
        "uncertainty": np.array([0.1, 0.1, 0.99]),
        "irregularity": np.array([0.1, 0.99, 0.1]),
        "size": np.array([0.0, 1.5, 0.0]),
    }
    normal, merged, unstable = m.evaluate(x)
    assert normal < 0.2 < merged < 0.6  # shape alone is no strong sign of an error
    assert unstable > 0.7  # R9 (very high) together with R8 (high)


def test_equal_measures_do_not_break_the_percentiles():
    ref = reference() * 0
    s = fs.nucleus_system(ref).evaluate({**{c: np.zeros(3) for c in ref}, "size": np.zeros(3)})
    assert np.isfinite(s).all()


def test_tile_rules_on_the_examples_of_the_design():
    p, r, t, s, q, u = usefulness(
        [0.80, 0.80, 0.80, 0.91, 0.80, 0.97],
        [0.90, 0.80, 0.10, 0.90, 0.88, 0.90],
        [0.90, 0.50, 0.90, 0.90, 0.02, 0.90],
    )
    np.testing.assert_allclose([p, r, t, s, q, u], [0.67, 0.49, 0.27, 0.45, 0.21, 0.17], atol=0.01)


def test_usefulness_hardly_falls_with_novelty_or_typicality():
    # the centre of gravity ripples between two sets: at most 0.045 of the 0.17-0.83 range,
    # and only for tiles of low usefulness
    x = np.linspace(0, 1, 41)
    d, t, n = np.meshgrid(x, x, x, indexing="ij")
    y = usefulness(d.ravel(), t.ravel(), n.ravel()).reshape(d.shape)
    for axis in (1, 2):
        fall = np.maximum.accumulate(y, axis=axis) - y
        assert fall.max() < 0.05
        assert fall[y > 0.5].max() < 0.01


def test_typicality_ignores_tiles_of_the_same_image():
    # b, c, d: similar tiles; a: three identical tiles far from every other image
    xy = {"a": [(9, 9)] * 3, "b": [(0, 0)], "c": [(0, 1)], "d": [(1, 0)]}
    feats = {tile_key(i, t): np.array(p, float) for i, ps in xy.items() for t, p in enumerate(ps)}
    typ = fs.typicality(feats, list(feats), split_key, k=2)
    assert max(typ[tile_key("a", t)] for t in range(3)) < min(typ[f"{i}#t00"] for i in "bcd")
    assert typ["b#t00"] == 1.0


def picks(xy, difficulty, labeled, k, **kw):
    ids = [tile_key(i, t) for i, t in kw.pop("names", [("a", t) for t in range(len(xy))])]
    feats = {t: np.array(p, float) for t, p in zip(ids, xy, strict=True)}
    feats |= {f"L#t{i:02d}": np.array(p, float) for i, p in enumerate(labeled)}
    rank = {t: i for i, t in enumerate(ids)}
    dif = pd.Series(difficulty, index=ids, dtype=float)
    out = fs.fuzzy_pick(
        dif,
        dict.fromkeys(ids, 0.9),
        feats,
        [t for t in feats if t[0] == "L"],
        k,
        rank,
        split_key,
        **kw,
    )
    return ids, *out


def test_a_copy_of_a_pick_loses_its_novelty_and_other_tiles_keep_theirs():
    # 0 and 1 are near copies far from the label, 2 lies elsewhere, 3 next to the label
    ids, chosen, table = picks([(5, 0), (5, 0.01), (0, 4), (0.1, 0)], [0.7] * 4, [(0, 0)], 2)
    assert set(chosen) == {ids[2], ids[1]} or set(chosen) == {ids[2], ids[0]}
    t = table.set_index("tile_id")
    assert t.loc[ids[2], "novelty"] == t.loc[ids[2], "novelty_at_pick"]


def test_extreme_tiles_are_not_taken_first_and_no_tile_is_taken_twice():
    xy = [(i, 0) for i in range(1, 9)]
    ids, chosen, _ = picks(xy, [0.7, 0.99, 0.7, 0.99, 0.7, 0.1, 0.7, 0.99], [(0, 0)], 8)
    assert len(set(chosen)) == 8
    assert chosen[0] in {ids[i] for i in (0, 2, 4, 6)}


def test_organ_limit_and_empty_labelled_set():
    names = [("k", 0), ("k", 1), ("k", 2), ("b", 0)]
    kw = {"names": names, "organ_of": {"k": "Kidney", "b": "Breast"}}
    xy, dif = [(9, 0), (0, 9), (5, 5), (1, 0)], [0.7, 0.7, 0.7, 0.1]
    _, chosen, _ = picks(xy, dif, [], 3, max_per_organ={"Kidney": 2, "Breast": 1}, **kw)
    assert sorted(split_key(t)[0] for t in chosen) == ["b", "k", "k"]
    _, chosen, _ = picks(xy, dif, [], 4, max_per_organ={"Kidney": 2, "Breast": 1}, **kw)
    assert len(set(chosen)) == 4


def test_plain_mean_uses_the_sum_and_leaves_the_band_only_when_it_is_empty():
    # same typicality; 0 is outside the band although it is the newest and most difficult
    xy, dif = [(9, 0), (0, 5), (0, 1), (1, 0)], [0.95, 0.75, 0.85, 0.4]
    ids, chosen, table = picks(xy, dif, [(0, 0)], 4, fuzzy=False)
    assert chosen[:2] == [ids[1], ids[2]] and set(chosen) == set(ids)
    t = table.set_index("tile_id").loc[ids[1]]
    assert t["usefulness"] == pytest.approx((0.75 + 0.9 + t["novelty"]) / 3)


def test_plain_mean_keeps_the_organ_limit_before_the_band():
    kw = {"names": [("k", 0), ("k", 1), ("b", 0)], "organ_of": {"k": "Kidney", "b": "Breast"}}
    quota = {"Kidney": 1, "Breast": 1}
    _, chosen, _ = picks(
        [(9, 0), (0, 9), (1, 0)], [0.75, 0.8, 0.1], [], 2, max_per_organ=quota, fuzzy=False, **kw
    )
    assert sorted(split_key(t)[0] for t in chosen) == ["b", "k"]


def test_mean_percentile_treats_small_and_large_nuclei_alike():
    base = {"mean_best_iou": 0.9, "U_TTA": 0.1, "solidity": 0.9, "touches_border": False}
    rows = [{**base, "area": a, "image_id": "a", "tile": 0} for a in (50, 100, 100, 100, 200)]
    p = fs.mean_percentile(pd.DataFrame(rows))
    assert p[0] == p[4] > p[1]


def test_tile_scores_count_suspicious_and_missed_nuclei():
    n = pd.DataFrame(
        {
            "suspicion": [0.2, 0.5, 0.9, 0.2, 0.2],
            "mean_percentile": [0.1, 0.2, 0.3, 0.4, 0.4],
            "n_extra": [1, 1, 1, 0, 0],
        }
    )
    t = fs.tile_scores(n, ["a", "a", "a", "b", "b"])
    # memberships 0, 0.5, 1 and one missed nucleus: 2.5 of 4
    np.testing.assert_allclose(t["suspicious_share"], [2.5 / 4, 0])
    np.testing.assert_allclose(t["mean_percentile"], [1.6 / 4, 0.4])
    assert t["n_nuclei"].tolist() == [3, 2]


class ThresholdModel:
    def eval(self, img, batch_size=8, **kw):
        fg = img[..., 0] > 128
        lab, _ = ndi.label(fg)
        return lab, [None, None, np.where(fg, 4.0, -4.0).astype(np.float32)], None


@pytest.mark.parametrize("fuzzy", [True, False])
def test_fuzzy_select_runs_on_images_and_puts_empty_tiles_last(fuzzy):
    images, blank = {}, np.zeros((1000, 1000, 3), np.uint8)
    for name in ("a", "b"):
        img = np.zeros((1000, 1000, 3), np.uint8)
        for r, c in product(range(2), range(4)):  # nuclei only in the upper 8 tiles
            for i in range(6):
                img[disk((r * 248 + 30 + 40 * (i // 3), c * 248 + 30 + 40 * (i % 3)), 6 + i)] = 255
        images[name] = img
    keys = [tile_key(i, t) for i in images for t in range(16)]
    g = np.random.default_rng(0)
    feats = {t: g.random(4) for t in keys}
    typ = fs.typicality(feats, keys, split_key)
    rank = {t: i for i, t in enumerate(keys)}
    labeled, unlabeled = keys[:2], keys[2:]
    chosen, table = fs.fuzzy_select(
        ThresholdModel(),
        unlabeled,
        labeled,
        16,
        images,
        feats,
        typ,
        rank,
        split_key,
        tile_key,
        fuzzy=fuzzy,
    )
    assert len(set(chosen)) == 16 and not set(chosen) & set(labeled)
    assert all(split_key(t)[1] < 8 for t in chosen[:14])  # the 14 tiles with nuclei come first
    assert table["selected"].sum() == 16 and table["eligible"].sum() == 14
    # a student that finds nothing: the order of the seed's permutation, no crash
    chosen, table = fs.fuzzy_select(
        ThresholdModel(),
        unlabeled,
        labeled,
        5,
        dict.fromkeys(images, blank),
        feats,
        typ,
        rank,
        split_key,
        tile_key,
        fuzzy=fuzzy,
    )
    assert chosen == unlabeled[:5] and table["selected"].sum() == 5


@pytest.mark.parametrize("name", ["fuzzy", "mean_mid"])
def test_config_refuses_options_the_fuzzy_selector_ignores(name):
    TileALConfig(tile_selector=name, organ_cap=True)
    with pytest.raises(ValueError):
        TileALConfig(tile_selector=name, band=(0.5, 0.9))
