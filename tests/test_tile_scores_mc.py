from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest
import torch
from cellpose import dynamics
from scipy import ndimage as ndi
from skimage.draw import disk

from histopathology_pnw.uncertainty import mc_rdrop
from histopathology_pnw.uncertainty.tile_scores import score_round
from histopathology_pnw.uncertainty.tile_scores_mc import score_round_mc, tile_keys


class ThresholdModel:
    """Threshold + connected components, with network-scaled flows: no instability at all."""

    device = torch.device("cpu")

    def eval(self, img, batch_size=8, **kw):
        fg = img[..., 0] > 128
        lab, _ = ndi.label(fg)
        dP = 5 * dynamics.masks_to_flows_gpu(lab)[0].astype(np.float32)
        return lab, [None, dP, np.where(fg, 4.0, -4.0).astype(np.float32)], None


def scene(centers, shape=(200, 200), r=6):
    img = np.zeros((*shape, 3), np.uint8)
    lab = np.zeros(shape, np.int32)
    for i, c in enumerate(centers, 1):
        rr = disk(c, r, shape=shape)
        img[rr] = 255
        lab[rr] = i
    return img, lab


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(mc_rdrop, "stochastic_depth", lambda model: nullcontext())
    img_a, _ = scene([(20, 20), (30, 150), (150, 40), (160, 160)])
    img_b, _ = scene([])
    _, oracle_a = scene([(20, 20), (30, 150), (150, 40), (100, 100)])
    images = {"a": img_a, "b": img_b}
    oracle = {"a": oracle_a, "b": np.zeros((200, 200), np.int32)}
    return images, oracle, {"a": "pool", "b": "val"}


def test_tables_extend_tile_scores(data):
    images, oracle, part = data
    old = score_round(ThresholdModel(), ["a", "b"], images, oracle, part, tile=100)
    new = score_round_mc(ThresholdModel(), ["a", "b"], images, oracle, part, passes=3, tile=100)
    for o, n in zip(old, new, strict=True):
        cols = [c for c in o.columns if not c.startswith("seconds")]
        pd.testing.assert_frame_equal(o[cols], n[cols])
    tiles, imgs, nuclei = new
    assert {"D_mc", "K_mc", "U_MI_mc", "solidity", "touches_border"} <= set(nuclei.columns)
    assert {"K_mean_mc", "unstable_mc"} <= set(tiles.columns)
    assert (nuclei["D_mc"] == 1).all() and np.allclose(nuclei["K_mc"], 0)
    a = imgs.set_index("image_id").loc["a"]
    assert a["pq_mc_single"] == pytest.approx(a["pq"]) and a["pq_mc_mean"] == pytest.approx(a["pq"])
    assert {"seconds_tta", "seconds_mc"} <= set(imgs.columns)


def test_overlapping_grid_and_labeled_tiles(data):
    images, oracle, part = data
    tiles, imgs, nuclei = score_round_mc(
        ThresholdModel(),
        ["a"],
        images,
        oracle,
        part,
        passes=2,
        tile=104,
        stride=96,  # 200 = 96 + 104: 2 x 2 tiles with 8 px overlap
        labeled_tiles={"a": {0}},
    )
    a = imgs.iloc[0]
    assert len(tiles) == 4 and a["n_labeled_tiles"] == 1
    # tiles own disjoint bands, so the counts still add up to the image counts
    assert tiles["tp"].sum() == 3 and tiles["fp"].sum() == 1 and tiles["fn"].sum() == 1
    assert tiles["labeled"].tolist() == [True, False, False, False]
    assert nuclei.loc[nuclei["tile"] == 0, "labeled"].all()
    assert not nuclei.loc[nuclei["tile"] != 0, "labeled"].any()


def test_tile_keys():
    assert tile_keys({"img1", "img2"}) == {}
    assert tile_keys({"a#t01", "a#t15", "b#t00"}) == {"a": {1, 15}, "b": {0}}
    with pytest.raises(ValueError):
        tile_keys({"a#t01", "b"})
