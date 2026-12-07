"""Feature vector of every tile from the ORIGINAL SAM ViT-L encoder (for k-Center / clustering).

The encoder is the one the student starts from (`models/student.build_student_init`: SAM ViT-L
weights adapted to 8 px patches and 256 px input), never trained on cells. The oracle encoder
(cpsam, trained among others on MoNuSeg) is never used. Features do not depend on any student,
so they are computed once for every training (pool) and validation image; the test images are
never loaded.

Per image: cellpose normalisation of the whole image (`transforms.normalize_img`, percentiles
1-99 per channel, as `CellposeModel.eval`), then every tile of the grid is cut out, padded with
zeros to 256 x 256 px (as cellpose pads) and passed through patch embedding + 24 blocks + neck
in eval mode (no stochastic depth). A tile vector is the mean over the tokens that cover the
tile (padding tokens left out):
- `blocks`: output of the last block, 1024 dims,
- `neck`: output of the neck, 256 dims (what the readout of CPSAM sees).

Grids: `g250` (250 px, no overlap, as `tile_scores.py`) and `g256s248` (256 px every 248 px, as
the tile AL loop). Written to `<out-dir>/sam_vitl_<grid>_{neck,blocks}.npy` (float32, one row
per tile) and `sam_vitl_<grid>_index.csv` (row i = matrix row i: image_id, part, tile, row, col,
y0, x0, h, w).

    uv run --no-sync python -m histopathology_pnw.uncertainty.tile_embeddings
"""

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from cellpose import transforms
from cellpose.vit import CPSAM

from histopathology_pnw.config import Settings
from histopathology_pnw.datasets import camelyon17_tiles as c17
from histopathology_pnw.datasets import monuseg
from histopathology_pnw.device import get_device
from histopathology_pnw.models import verify_file
from histopathology_pnw.models.student import SAM_VIT_L_SHA256, sam_checkpoint_path
from histopathology_pnw.uncertainty.patches import TileGrid

GRIDS = {"g250": (250, None), "g256s248": (256, 248)}
BSIZE = 256  # CPSAM input size
PS = 8  # CPSAM patch size

# (B, 3, 256, 256) -> (last-block tokens (B, 32, 32, 1024), neck output (B, 256, 32, 32))
Encoder = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def sam_init_network() -> CPSAM:
    """CPSAM with the SAM ViT-L encoder adapted as in `build_student_init` (encoder only matters).

    Same adaptation and `strict=True` loading as `models/student.build_student_init`, kept in
    memory instead of being written as a checkpoint.
    """
    sam_path = sam_checkpoint_path()
    verify_file(sam_path, SAM_VIT_L_SHA256)
    net = CPSAM(dtype=torch.float32)
    sam = torch.load(sam_path, map_location="cpu", weights_only=True)
    prefix = "image_encoder."
    encoder = {k.removeprefix(prefix): v for k, v in sam.items() if k.startswith(prefix)}
    patch = encoder["patch_embed.proj.weight"]
    encoder["patch_embed.proj.weight"] = patch[
        :, :, :: patch.shape[-1] // net.ps, :: patch.shape[-1] // net.ps
    ].contiguous()
    pos = encoder["pos_embed"]
    ds = pos.shape[1] // net.encoder.pos_embed.shape[1]
    encoder["pos_embed"] = pos[:, ::ds, ::ds].contiguous()
    net.encoder.load_state_dict(encoder, strict=True)
    return net.eval()


def encoder_of(net: CPSAM) -> Encoder:
    """The encoder part of `CPSAM.forward` in eval mode (no stochastic depth, no readout)."""
    enc = net.encoder

    @torch.no_grad()
    def run(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.conv2d(x, enc.patch_embed.proj.weight, bias=enc.patch_embed.proj.bias, stride=net.ps)
        x = x.permute(0, 2, 3, 1) + enc.pos_embed
        for blk in enc.blocks:
            x = blk(x)
        return x, enc.neck(x.permute(0, 3, 1, 2))

    return run


def normalize(image: np.ndarray) -> np.ndarray:
    """H x W x 3 image -> float32, cellpose percentile normalisation per channel (whole image)."""
    return transforms.normalize_img(image.astype(np.float32), axis=-1).astype(np.float32)


def image_tile_features(
    encoder: Encoder,
    image: np.ndarray,
    grid: TileGrid,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """(blocks (n_tiles, C1), neck (n_tiles, C2)) of the tiles of one normalised image."""
    crops, sizes = [], []
    for t in range(grid.n_tiles):
        ys, xs = grid.box(t)
        crop = image[ys, xs]
        h, w = crop.shape[:2]
        if h > BSIZE or w > BSIZE:
            raise ValueError(f"tile {h}x{w} larger than the CPSAM input {BSIZE}")
        pad = np.zeros((BSIZE, BSIZE, crop.shape[2]), np.float32)
        pad[:h, :w] = crop
        crops.append(pad.transpose(2, 0, 1))
        sizes.append((math.ceil(h / PS), math.ceil(w / PS)))
    blocks, neck = [], []
    for b in range(0, len(crops), batch_size):
        x = torch.from_numpy(np.stack(crops[b : b + batch_size])).to(device)
        tok, nk = encoder(x)
        tok, nk = tok.float().cpu().numpy(), nk.float().cpu().numpy()
        for j, (th, tw) in enumerate(sizes[b : b + batch_size]):
            blocks.append(tok[j, :th, :tw].reshape(-1, tok.shape[-1]).mean(axis=0))
            neck.append(nk[j, :, :th, :tw].reshape(nk.shape[1], -1).mean(axis=1))
    return np.stack(blocks).astype(np.float32), np.stack(neck).astype(np.float32)


def tile_features(
    encoder: Encoder,
    images: dict[str, np.ndarray],
    part: dict[str, str],
    size: int,
    stride: int | None,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(blocks, neck, index) for all tiles of `images` on the grid (size, stride)."""
    blocks, neck, index = [], [], []
    for image_id, image in images.items():
        grid = TileGrid(*image.shape[:2], size, stride)
        b, n = image_tile_features(encoder, normalize(image), grid, device, batch_size)
        blocks.append(b)
        neck.append(n)
        index.append(grid.frame().assign(image_id=image_id, part=part[image_id]))
    idx = pd.concat(index, ignore_index=True)
    idx = idx[["image_id", "part", "tile", "row", "col", "y0", "x0", "h", "w"]]
    return np.concatenate(blocks), np.concatenate(neck), idx


def load_images(name: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Training and validation images (never the test set) and their part ('train' / 'val')."""
    if name == "monuseg":
        split = monuseg.load_train_val_split()
        by_id = monuseg.samples_by_id("train")
        read = lambda i: monuseg.read_image(by_id[i].image_path)  # noqa: E731
    elif name == "camelyon17":
        split = {"train": c17.tile_ids("train"), "val": c17.tile_ids("val")}
        read = c17.read_tile
    else:
        raise ValueError(f"unknown dataset {name!r}")
    part = {i: "train" for i in split["train"]} | {i: "val" for i in split["val"]}
    return {i: read(i) for i in part}, part


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Tile features from the original SAM encoder.")
    parser.add_argument("--dataset", choices=("monuseg", "camelyon17"), default="monuseg")
    parser.add_argument("--grids", nargs="+", choices=tuple(GRIDS), default=list(GRIDS))
    parser.add_argument("--out-dir", type=Path, help="default: <outputs>/tile_embeddings/<dataset>")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-images", type=int, help="first N images only (quick check)")
    args = parser.parse_args()
    args.out_dir = args.out_dir or settings.outputs_dir / "tile_embeddings" / args.dataset

    images, part = load_images(args.dataset)
    if args.max_images is not None:
        images = dict(list(images.items())[: args.max_images])
    device = get_device()
    encoder = encoder_of(sam_init_network().to(device))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.grids:
        t0 = time.time()
        size, stride = GRIDS[name]
        blocks, neck, index = tile_features(
            encoder, images, part, size, stride, device, args.batch_size
        )
        stem = args.out_dir / f"sam_vitl_{name}"
        np.save(f"{stem}_blocks.npy", blocks)
        np.save(f"{stem}_neck.npy", neck)
        index.to_csv(f"{stem}_index.csv", index_label="row_id")
        print(
            f"{name}: {len(images)} images, {len(index)} tiles, blocks {blocks.shape}, "
            f"neck {neck.shape} ({time.time() - t0:.0f} s)"
        )
    (args.out_dir / "info.json").write_text(
        json.dumps(
            {**vars(args), "sam_sha256": SAM_VIT_L_SHA256, "device": str(device)},
            default=str,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
