from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from cellpose import dynamics
from scipy import ndimage as ndi
from skimage.draw import disk

from histopathology_pnw.al.tile_random_loop import TileALConfig, log_round_scores, tile_key
from histopathology_pnw.uncertainty import mc_rdrop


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


def test_log_round_scores_writes_every_measure_and_the_real_error(monkeypatch, tmp_path):
    monkeypatch.setattr(mc_rdrop, "stochastic_depth", lambda model: nullcontext())
    img, _ = scene([(20, 20), (30, 150), (150, 40), (160, 160)])
    _, oracle = scene([(20, 20), (30, 150), (150, 40), (100, 100)])
    cfg = TileALConfig(tile=104, stride=96, log_mc_passes=2)  # 2 x 2 tiles of 200 px
    keys = [tile_key("a", t) for t in range(4)]
    features = {k: np.eye(4)[i] for i, k in enumerate(keys)}

    secs = log_round_scores(
        ThresholdModel(),
        labeled=[keys[0]],
        selected=[keys[3]],
        images={"a": img},
        masks={"a": oracle},
        features=features,
        cfg=cfg,
        out=tmp_path / "scores_all",
        seed=7,
    )

    assert secs >= 0
    tiles = pd.read_csv(tmp_path / "scores_all" / "tiles.csv")
    nuclei = pd.read_csv(tmp_path / "scores_all" / "nuclei.csv.gz")
    assert (tmp_path / "scores_all" / "images.csv").is_file()
    assert tiles["tile_id"].tolist() == keys
    assert tiles["labeled"].tolist() == [True, False, False, False]
    assert tiles["selected_next"].tolist() == [False, False, False, True]
    # labelled tiles get no SAM cluster, the others one of k = max(picked, 2) groups
    assert tiles["sam_cluster"].iloc[0] == -1 and set(tiles["sam_cluster"].iloc[1:]) <= {0, 1}
    assert {"K_mean", "unstable", "U_MI_mean", "K_mean_mc", "unstable_mc", "pq"} <= set(tiles)
    assert {"K", "U_MI", "U_H", "K_mc", "solidity", "circularity"} <= set(nuclei)
    # real error: the oracle nucleus at (100, 100) is missed and (160, 160) is extra
    assert tiles[["tp", "fp", "fn"]].sum().tolist() == [3, 1, 1]


def test_log_round_scores_without_features(monkeypatch, tmp_path):
    monkeypatch.setattr(mc_rdrop, "stochastic_depth", lambda model: nullcontext())
    img, oracle = scene([(20, 20), (150, 150)])
    cfg = TileALConfig(tile=104, stride=96, log_mc_passes=2)
    log_round_scores(
        ThresholdModel(), [], [], {"a": img}, {"a": oracle}, None, cfg, tmp_path, seed=0
    )
    tiles = pd.read_csv(tmp_path / "tiles.csv")
    assert (tiles["sam_cluster"] == -1).all() and not tiles["selected_next"].any()
