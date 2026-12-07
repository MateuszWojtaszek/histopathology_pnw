from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest
import torch
from cellpose import dynamics
from scipy import ndimage as ndi
from skimage.draw import disk

from histopathology_pnw.al import tile_selectors as ts
from histopathology_pnw.al.tile_random_loop import split_key, tile_key
from histopathology_pnw.uncertainty import mc_rdrop
from histopathology_pnw.uncertainty.patches import TileGrid


class ThresholdModel:
    """Threshold + connected components with network-scaled flows: the same nuclei every time."""

    device = torch.device("cpu")

    def eval(self, img, batch_size=8, **kw):
        fg = img[..., 0] > 128
        lab, _ = ndi.label(fg)
        dP = 5 * dynamics.masks_to_flows_gpu(lab)[0].astype(np.float32)
        return lab, [None, dP, np.where(fg, 4.0, -4.0).astype(np.float32)], None


def scene(centers, shape=(1000, 1000), r=8):
    img = np.zeros((*shape, 3), np.uint8)
    for c in centers:
        img[disk(c, r, shape=shape)] = 255
    return img


def grid_centers(y0, x0, n=6, step=30):
    return [(y0 + 20 + step * (i // 3), x0 + 20 + step * (i % 3)) for i in range(n)]


KEYS = [tile_key("a", t) for t in range(16)]
RANK = {k: i for i, k in enumerate(KEYS)}


def _pred(masks):
    return ts.tta.TTAPrediction(
        [f"v{i}" for i in range(len(masks))],
        masks,
        [np.zeros(masks[0].shape, np.float32)] * len(masks),
    )


def test_kd_rows_give_the_median_of_k_per_tile():
    # tile 0: three nuclei; in the other version one keeps its shape, one shrinks, one vanishes
    ref = np.zeros((1000, 1000), np.int32)
    other = np.zeros_like(ref)
    for i, c in enumerate([(30, 30), (30, 90), (30, 150)], 1):
        ref[disk(c, 10, shape=ref.shape)] = i
    other[disk((30, 30), 10, shape=ref.shape)] = 1
    other[disk((30, 90), 8, shape=ref.shape)] = 2
    rows = ts._kd_from_prediction(_pred([ref, other]), "a", [0, 1], 256, 248, tile_key)
    k_shrunk = 1 - (other == 2).sum() / (ref == 2).sum()  # IoU of nested discs = area ratio
    assert rows[0]["n_nuclei"] == 3
    assert rows[0]["K_median"] == pytest.approx(k_shrunk, abs=1e-6)  # median of 0, k, 1
    assert rows[0]["K_mean"] == pytest.approx((0 + k_shrunk + 1) / 3, abs=1e-6)
    assert np.isnan(rows[1]["K_median"]) and rows[1]["n_nuclei"] == 0


def test_med_kd_and_mc_kd_rank_only_tiles_with_enough_nuclei(monkeypatch):
    monkeypatch.setattr(mc_rdrop, "stochastic_depth", lambda model: nullcontext())
    img = scene([*grid_centers(0, 0), (300, 300)])  # tile 0: 6 nuclei, tile 5: 1 nucleus
    for fn, kw in ((ts.med_kd_tile_scores, {}), (ts.mc_kd_tile_scores, {"passes": 2})):
        s = fn(ThresholdModel(), KEYS, {"a": img}, split_key, tile_key, **kw).set_index("tile_id")
        assert s.loc["a#t00", "n_nuclei"] == 6 and s.loc["a#t00", "K_median"] == pytest.approx(0)
        assert s.loc["a#t00", "score"] > 0 and s.loc["a#t05", "score"] == 0


def test_kcenter_pick_takes_the_farthest_points():
    f = {
        "l": np.array([0.0, 0.0]),
        "near": np.array([0.1, 0.0]),
        "mid": np.array([1.0, 0.0]),
        "far": np.array([3.0, 0.0]),
        "other": np.array([0.0, 2.9]),
    }
    assert ts.kcenter_pick(f, ["near", "mid", "far", "other"], ["l"], 2) == ["far", "other"]
    assert ts.kcenter_pick(f, ["near", "far"], [], 2) == ["near", "far"]  # no centre yet
    assert ts.kcenter_pick(f, ["near"], ["l"], 3) == ["near"]
    assert ts.kcenter_pick(f, [], ["l"], 3) == []


def test_kcenter_select_skips_empty_tiles_and_fills_k():
    img = scene(grid_centers(0, 0) + grid_centers(248, 248))  # nuclei only in tiles 0 and 5
    rng = np.random.default_rng(0)
    features = {k: rng.normal(size=4) for k in KEYS}
    unlabeled = [k for k in KEYS if k != "a#t15"]
    chosen, table = ts.kcenter_select(
        ThresholdModel(), unlabeled, ["a#t15"], 4, {"a": img}, features, RANK, split_key, tile_key
    )
    assert len(chosen) == 4 and set(chosen[:2]) == {"a#t00", "a#t05"}
    assert chosen[2:] == ["a#t01", "a#t02"]  # filled in permutation order
    assert "a#t15" not in chosen and table["selected"].sum() == 4


def test_kmeans_hard_takes_the_hardest_tile_of_each_group():
    f = {f"t{i}": np.array([0.0, 0.0]) + 0.01 * i for i in range(3)}
    f |= {f"u{i}": np.array([5.0, 5.0]) + 0.01 * i for i in range(3)}
    scores = pd.DataFrame({"tile_id": list(f), "score": [0.1, 0.9, 0.2, 0.3, 0.1, 0.8]})
    picked, groups = ts.kmeans_hard_pick(f, scores, 2, seed=0)
    assert set(picked) == {"t1", "u2"} and len(set(groups)) == 2


def test_load_tile_embeddings_checks_the_grid(tmp_path):
    for name, (size, stride) in {"ok": (256, 248), "bad": (250, 250)}.items():
        grid = TileGrid(1000, 1000, size, stride if stride != size else None)
        idx = grid.frame().assign(image_id="a", part="train")
        idx.to_csv(tmp_path / f"{name}_g_index.csv", index_label="row_id")
        np.save(tmp_path / f"{name}_g_neck.npy", np.ones((len(idx), 3), np.float32))
    emb = ts.load_tile_embeddings(tmp_path / "ok_g_neck.npy", tile_key)
    assert set(emb) == set(KEYS) and np.allclose(np.linalg.norm(emb["a#t03"]), 1)
    with pytest.raises(ValueError):
        ts.load_tile_embeddings(tmp_path / "bad_g_neck.npy", tile_key)
