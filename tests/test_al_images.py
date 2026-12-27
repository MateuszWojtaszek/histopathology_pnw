import numpy as np
import pandas as pd
import pytest

from histopathology_pnw.al import fuzzy_selector as fs
from histopathology_pnw.al.tile_random_loop import TileALConfig, split_key, tile_key
from histopathology_pnw.al.tile_selectors import organ_quota
from histopathology_pnw.datasets import al_images, monuseg
from histopathology_pnw.datasets import camelyon17_tiles as c17


@pytest.fixture
def manifest(monkeypatch):
    rows = [
        ("p0_a", "p0", 0, "train"),
        ("p0_b", "p0", 0, "train"),
        ("p1_a", "p1", 0, "train"),
        ("p2_a", "p2", 1, "train"),
        ("p3_a", "p3", 1, "val"),
        ("p4_a", "p4", 2, "test"),
    ]
    table = pd.DataFrame(rows, columns=["tile_id", "slide_id", "center", "split"])
    monkeypatch.setattr(c17, "manifest", lambda settings=None: table)
    return table


def test_camelyon17_leaves_out_the_test_images(manifest):
    data = al_images.load_al_images("camelyon17")
    assert data.pool == ["p0_a", "p0_b", "p1_a", "p2_a"] and data.val == ["p3_a"]
    known = set(data.pool + data.val)
    assert set(data.groups()) == known and set(data.slides()) == known


def test_camelyon17_uses_the_oracle_as_reference(manifest, monkeypatch):
    monkeypatch.setattr(c17, "oracle_tile_masks", lambda ids: [f"oracle {i}" for i in ids])
    data = al_images.load_al_images("camelyon17")
    assert data.truth is None and data.reference(["p3_a"]) == ["oracle p3_a"]


def test_centre_limit_is_proportional_to_the_pool(manifest):
    data = al_images.load_al_images("camelyon17")
    keys = [tile_key(i, t) for i in data.pool for t in range(16)]
    assert organ_quota(keys, data.groups(), split_key, 8) == {"centre 0": 6, "centre 1": 2}


def test_monuseg_is_the_frozen_split():
    try:
        monuseg.samples_by_id("train")
    except FileNotFoundError:
        pytest.skip("MoNuSeg images not pulled")
    data, split = al_images.load_al_images("monuseg"), monuseg.load_train_val_split()
    assert data.pool == split["train"] and data.val == split["val"]
    assert data.slides() is None and data.truth is not None


def test_typicality_ignores_the_other_images_of_the_slide():
    # a and b are near twins from one slide, far from every other slide; c, d, e are close
    points = {"a": 0.0, "b": 0.1, "c": 50.0, "d": 51.0, "e": 52.0}
    feats = {tile_key(i, 0): np.array([x, 0.0]) for i, x in points.items()}
    slide = {"a": "s1", "b": "s1", "c": "s2", "d": "s3", "e": "s4"}
    keys = list(feats)
    per_image = fs.typicality(feats, keys, split_key, k=1)
    per_slide = fs.typicality(feats, keys, split_key, k=1, slide_of=slide)
    twins, others = [tile_key(i, 0) for i in "ab"], [tile_key(i, 0) for i in "cde"]
    assert min(per_image[t] for t in twins) > max(per_image[t] for t in others)
    assert max(per_slide[t] for t in twins) < min(per_slide[t] for t in others)
    own = {i: i for i in points}  # one image per slide (MoNuSeg): nothing changes
    assert fs.typicality(feats, keys, split_key, k=1, slide_of=own) == per_image


def test_dataset_names_are_checked():
    assert TileALConfig().dataset == "monuseg"
    TileALConfig(dataset="camelyon17", tile_selector="fuzzy", organ_cap=True)
    with pytest.raises(ValueError):
        TileALConfig(dataset="camelyon")
    with pytest.raises(ValueError):
        TileALConfig(dataset="camelyon17", exclude_organs=["Kidney"])
    with pytest.raises(ValueError):
        al_images.load_al_images("camelyon")
