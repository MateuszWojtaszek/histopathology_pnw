import numpy as np
import pytest
import torch
import torch.nn.functional as F

from histopathology_pnw.models.student import sam_checkpoint_path
from histopathology_pnw.uncertainty import tile_embeddings as te
from histopathology_pnw.uncertainty.patches import TileGrid


def pooled_encoder(x: torch.Tensor):
    """Fake encoder: 8 px average pooling, the same token layout as CPSAM (32 x 32 tokens)."""
    p = F.avg_pool2d(x, te.PS)  # (B, 3, 32, 32)
    return p.permute(0, 2, 3, 1)[..., :2], p


def test_tile_vectors_are_token_means_inside_the_tile():
    img = np.zeros((496, 496, 3), np.float32)
    for k, (y, x) in enumerate([(0, 0), (0, 248), (248, 0), (248, 248)], 1):
        img[y : y + 248, x : x + 248] = k  # constant value per tile
    blocks, neck = te.image_tile_features(
        pooled_encoder, img, TileGrid(496, 496, 248), torch.device("cpu"), batch_size=3
    )
    assert blocks.shape == (4, 2) and neck.shape == (4, 3)
    # the zero padding (248 -> 256 px) is left out of the mean
    np.testing.assert_allclose(neck, np.repeat([[1], [2], [3], [4]], 3, axis=1), rtol=1e-6)


@pytest.mark.parametrize(("size", "stride"), list(te.GRIDS.values()))
def test_both_grids_give_16_tiles_per_image(size, stride):
    rng = np.random.default_rng(0)
    images = {i: rng.integers(0, 255, (1000, 1000, 3), dtype=np.uint8) for i in ("a", "b")}
    part = {"a": "train", "b": "val"}
    blocks, neck, idx = te.tile_features(
        pooled_encoder, images, part, size, stride, torch.device("cpu")
    )
    assert blocks.shape == (32, 2) and neck.shape == (32, 3) and len(idx) == 32
    assert idx.columns.tolist() == ["image_id", "part", "tile", "row", "col", "y0", "x0", "h", "w"]
    assert idx["tile"].tolist() == list(range(16)) * 2
    assert (idx["h"] == size).all() and idx.groupby("image_id")["part"].first().to_dict() == part


def test_tile_larger_than_input_fails():
    img = np.zeros((300, 300, 3), np.float32)
    with pytest.raises(ValueError):
        te.image_tile_features(pooled_encoder, img, TileGrid(300, 300, 300), torch.device("cpu"))


@pytest.mark.skipif(not sam_checkpoint_path().is_file(), reason="SAM weights not pulled")
def test_sam_init_network_matches_student_init(tmp_path):
    from histopathology_pnw.models.student import build_student_init

    net = te.sam_init_network()
    saved = torch.load(build_student_init(0, tmp_path / "init"), weights_only=True)
    for k, v in net.encoder.state_dict().items():
        torch.testing.assert_close(v, saved[f"encoder.{k}"])
