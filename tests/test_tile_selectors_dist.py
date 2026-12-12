import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import disk

from histopathology_pnw.al import tile_selectors as ts
from histopathology_pnw.al.tile_random_loop import prune_checkpoints, split_key, tile_key


class ThresholdModel:
    """Threshold + connected components: the same nuclei in every orientation (K = 0)."""

    def eval(self, img, batch_size=8, **kw):
        fg = img[..., 0] > 128
        lab, _ = ndi.label(fg)
        return lab, [None, None, np.where(fg, 4.0, -4.0).astype(np.float32)], None


def scene(centers, shape=(1000, 1000), r=8):
    img = np.zeros((*shape, 3), np.uint8)
    for c in centers:
        img[disk(c, r, shape=shape)] = 255
    return img


def grid_centers(y0, x0, n=6, step=30):
    return [(y0 + 20 + step * (i // 3), x0 + 20 + step * (i % 3)) for i in range(n)]


def test_combine_dist_ranks_the_share_of_unstable_nuclei():
    t = pd.DataFrame(
        {
            "tile_id": ["x", "y", "z", "w"],
            "n_nuclei": [10, 10, 10, 2],
            "frac_K_hi": [0.1, 0.5, 0.3, 1.0],
            "unstable": [0.1, 0.4, 0.2, 1.0],
        }
    )
    s = ts.combine_dist(t).set_index("tile_id")
    assert s.loc["y", "score"] == 1.0 and s.loc["x", "score"] < s.loc["z", "score"]
    assert s.loc["w", "score"] == 0  # too few nuclei: not a candidate


def test_dist_kd_scores_stable_tiles_and_skips_small_ones():
    img = scene([*grid_centers(0, 0), *grid_centers(248, 248), (600, 600)])
    keys = [tile_key("a", t) for t in range(16)]
    s = ts.dist_kd_tile_scores(ThresholdModel(), keys, {"a": img}, split_key, tile_key)
    s = s.set_index("tile_id")
    assert s.loc["a#t00", "n_nuclei"] == 6 and s.loc["a#t05", "n_nuclei"] == 6
    assert s.loc["a#t00", "frac_K_hi"] == 0  # K = 0 everywhere: nothing above the quantile
    assert np.isnan(s.loc["a#t10", "rank_K"])  # 1 nucleus: not a candidate
    rank = {k: i for i, k in enumerate(keys)}
    chosen, _ = ts.pick_tiles(s.reset_index(), 2, rank)
    assert set(chosen) == {"a#t00", "a#t05"}


def test_prune_checkpoints_keeps_only_the_newest(tmp_path):
    paths = []
    for n in (32, 64, 96):
        p = tmp_path / f"round_{n:03d}" / "models" / "student"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")
        paths.append(p)
    prune_checkpoints(tmp_path, "all", paths[-1])
    assert all(p.exists() for p in paths)
    prune_checkpoints(tmp_path, "last", paths[-1])
    assert [p.exists() for p in paths] == [False, False, True]
    prune_checkpoints(tmp_path, "none", paths[-1])
    assert not paths[-1].exists()
