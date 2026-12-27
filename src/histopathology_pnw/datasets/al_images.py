"""Images of one dataset for the tile AL loop: pool, validation, annotations and groups.

    monuseg      the frozen train/val split; GT masks exist; group = organ
    camelyon17   the tiles of `camelyon17_tiles` (1000 px, split by patient); no nucleus masks, so
                 the oracle is also the reference; group = medical centre (0-4)

The test images of either dataset are never loaded here.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from histopathology_pnw.datasets import camelyon17_tiles as c17
from histopathology_pnw.datasets import monuseg
from histopathology_pnw.models.oracle import oracle_masks

DATASETS = ("monuseg", "camelyon17")


@dataclass(frozen=True)
class ALImages:
    name: str
    pool: list[str]
    val: list[str]
    read: Callable[[str], np.ndarray]  # image id -> H x W x 3 uint8
    oracle: Callable[[list[str]], list[np.ndarray]]  # cached oracle masks
    truth: Callable[[list[str]], list[np.ndarray]] | None  # GT masks; None: there are none
    groups: Callable[[], dict[str, str]]  # image id -> organ / centre (limit per round)
    # image id -> slide; None: every image is a slide of its own
    slides: Callable[[], dict[str, str] | None] = lambda: None

    def reference(self, ids: list[str]) -> list[np.ndarray]:
        """GT masks, or the oracle's masks when the dataset has none."""
        return (self.truth or self.oracle)(ids)


def _monuseg() -> ALImages:
    split = monuseg.load_train_val_split()
    by_id = monuseg.samples_by_id("train")
    return ALImages(
        name="monuseg",
        pool=list(split["train"]),
        val=list(split["val"]),
        read=lambda i: monuseg.read_image(by_id[i].image_path),
        oracle=lambda ids: oracle_masks([by_id[i] for i in ids]),
        truth=lambda ids: [monuseg.read_mask(by_id[i]) for i in ids],
        groups=monuseg.organ_of_image,
    )


def _camelyon17() -> ALImages:
    return ALImages(
        name="camelyon17",
        pool=c17.tile_ids("train"),
        val=c17.tile_ids("val"),
        read=c17.read_tile,
        oracle=c17.oracle_tile_masks,
        truth=None,
        groups=c17.center_of_tile,
        slides=c17.slide_of_tile,
    )


def load_al_images(name: str) -> ALImages:
    if name not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, not {name!r}")
    return _monuseg() if name == "monuseg" else _camelyon17()
