"""Zbiory dla pętli AL. Nowy zbiór = nowa klasa z tymi samymi metodami i wpis w DATASETS.

Kontrakt:
  name            klucz (katalog cache masek wyroczni)
  suffix          końcówka katalogu wyników: outputs/al_<selektor>_<suffix>/
  default_ref     względem czego mierzymy val/test: "gt" albo "oracle"
  has_gt          czy są prawdziwe maski
  prepare()       jednorazowe przygotowanie
  ids(split)      "train" (pula) | "val" | "test"
  read_image(id)  RGB uint8, bok >= 256 px
  read_gt(id)     maska instancji (tylko gdy has_gt)
  oracle_predict(oracle, ids)  maski wyroczni
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


class ALDataset:
    name = "base"
    suffix = "base"
    default_ref = "oracle"
    has_gt = False

    def prepare(self) -> None:
        pass

    def ids(self, split: str) -> list[str]:
        raise NotImplementedError

    def read_image(self, image_id: str) -> np.ndarray:
        raise NotImplementedError

    def read_gt(self, image_id: str) -> np.ndarray:
        raise NotImplementedError(f"{self.name} nie ma masek GT")

    def oracle_predict(self, oracle, ids: list[str]) -> list[np.ndarray]:
        from histopathology_pnw.inference import predict

        return predict(oracle, [self.read_image(i) for i in ids])


class Camelyon17(ALDataset):
    name = "camelyon17"
    suffix = "c17"  # jak dotąd, żeby istniejące wyniki dało się wznawiać

    def __init__(self, per_group: int = 4, **_):
        self.per_group = per_group

    def prepare(self) -> None:
        from histopathology_pnw.datasets import camelyon17 as c17

        c17.extract_tiles(per_group=self.per_group)

    def ids(self, split):
        from histopathology_pnw.datasets import camelyon17 as c17

        return c17.list_tiles(split)["tile_id"].tolist()

    def read_image(self, image_id):
        from histopathology_pnw.datasets import camelyon17 as c17

        return c17.read_tile(image_id)


class MoNuSeg(ALDataset):
    name = "monuseg"
    suffix = "monuseg"
    default_ref = "gt"
    has_gt = True

    def __init__(self, **_):
        self._samples = None

    def _load(self):
        if self._samples is None:
            from histopathology_pnw.datasets import monuseg

            split = monuseg.load_train_val_split()
            train = monuseg.samples_by_id("train")
            test = {s.image_id: s for s in monuseg.list_split("test")}
            self._split = dict(train=list(split["train"]), val=list(split["val"]), test=list(test))
            self._samples = {**train, **test}
        return self._samples

    def ids(self, split):
        self._load()
        return self._split[split]

    def read_image(self, image_id):
        from histopathology_pnw.datasets import monuseg

        return monuseg.read_image(self._load()[image_id].image_path)

    def read_gt(self, image_id):
        from histopathology_pnw.datasets import monuseg

        return monuseg.read_mask(self._load()[image_id])

    def oracle_predict(self, oracle, ids):
        from histopathology_pnw.models.oracle import oracle_masks

        return oracle_masks([self._load()[i] for i in ids], model=oracle)


class Folder(ALDataset):
    """Dowolny zbiór: <root>/{train,val,test}/images/* i opcjonalnie <root>/{split}/masks/<nazwa>.npy|png|tif."""

    def __init__(self, root: str | None = None, **_):
        if not root:
            raise SystemExit("--dataset folder wymaga --data-dir")
        self.root = Path(root)
        self.name = self.suffix = f"folder-{self.root.resolve().name}"
        self.has_gt = all((self.root / s / "masks").is_dir() for s in ("train", "val", "test"))
        self.default_ref = "gt" if self.has_gt else "oracle"
        self._paths: dict[str, Path] = {}

    def ids(self, split):
        d = self.root / split / "images"
        if not d.is_dir():
            raise SystemExit(f"brak katalogu {d}")
        out = []
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXT:
                key = f"{split}__{p.stem}"
                if key in self._paths and self._paths[key] != p:
                    raise SystemExit(f"powtórzona nazwa obrazu: {p.stem} w {d}")
                self._paths[key] = p
                out.append(key)
        return out

    def read_image(self, image_id):
        from PIL import Image

        return np.asarray(Image.open(self._paths[image_id]).convert("RGB"))

    def read_gt(self, image_id):
        from PIL import Image

        p = self._paths[image_id]
        base = p.parent.parent / "masks" / p.stem
        if base.with_suffix(".npy").exists():
            return np.load(base.with_suffix(".npy"))
        for ext in (".png", ".tif", ".tiff"):
            if base.with_suffix(ext).exists():
                return np.asarray(Image.open(base.with_suffix(ext)))
        raise FileNotFoundError(f"brak maski dla {p}")


DATASETS = {"camelyon17": Camelyon17, "monuseg": MoNuSeg, "folder": Folder}


def get_dataset(name: str, **kw) -> ALDataset:
    if name not in DATASETS:
        raise ValueError(f"nieznany zbiór '{name}', dostępne: {tuple(DATASETS)}")
    return DATASETS[name](**kw)
