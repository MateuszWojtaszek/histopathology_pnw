import numpy as np
from PIL import Image

from histopathology_pnw.datasets.registry import get_dataset
from histopathology_pnw.fuzzy.fcm import fit_fcm


def test_fcm_not_degenerate_in_high_dim():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 256))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    x = centers[np.repeat(np.arange(4), 30)] + rng.normal(0, 0.05, (120, 256))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    U, info = fit_fcm(x, 4, seed=1)
    assert np.allclose(U.sum(axis=1), 1)
    assert not info["fcm_degenerate"] and len(set(U.argmax(axis=1))) == 4


def test_folder_dataset(tmp_path):
    for split in ("train", "val", "test"):
        (tmp_path / split / "images").mkdir(parents=True)
        Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(tmp_path / split / "images" / "a.png")
    data = get_dataset("folder", root=str(tmp_path))
    assert data.default_ref == "oracle" and data.ids("train") == ["train__a"]
    assert data.read_image("train__a").shape == (256, 256, 3)
