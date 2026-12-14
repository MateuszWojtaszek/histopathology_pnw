# Podgląd działania selektorów z reprezentacji na DOWOLNYM zbiorze obrazów, bez trenowania i bez pętli AL.
# Umieść w: src/histopathology_pnw/al/latent_selection_demo.py
#
#   uv run python -m histopathology_pnw.al.latent_selection_demo --dataset monuseg --init --initial 2 --n-select 4
#   uv run python -m histopathology_pnw.al.latent_selection_demo --dataset camelyon17 --checkpoint <ścieżka/student> --n-select 6
#   uv run python -m histopathology_pnw.al.latent_selection_demo --dataset folder --images-dir /ścieżka/do/obrazów --init
#
# Liczy embeddingi puli studentem (checkpoint albo inicjalizacja SAM), uruchamia wszystkie metody z tego samego zbioru
# początkowego (permutacja seeda, jak w pętlach AL) i zapisuje: wybory, metryki pokrycia, embeddings.npy (do dalszej analizy,
# np. FLS) i wykres PCA 2D. Wymagania: obrazy RGB uint8 o boku co najmniej 256 px.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from histopathology_pnw.al.latent_selection import METHODS, select  # noqa: E402
from histopathology_pnw.datasets.registry import DATASETS, IMAGE_EXT, get_dataset  # noqa: E402


def load_pool(dataset: str, images_dir: str | None):
    if dataset == "folder":  # tu: płaski folder z obrazami, bez podziału
        from PIL import Image

        if not images_dir:
            raise SystemExit("--dataset folder wymaga --images-dir")
        files = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXT)
        return [p.stem for p in files], [np.asarray(Image.open(p).convert("RGB")) for p in files]
    data = get_dataset(dataset)
    ids = data.ids("train")
    return ids, [data.read_image(i) for i in ids]


def run_selectors(emb: np.ndarray, ids: list[str], labeled_idx: list[int], methods, n_select: int, seed: int, fcm_m: float = 2.0):
    rows, chosen_by = [], {}
    for m in methods:
        chosen, info = select(m, emb, labeled_idx, n_select, seed, fcm_m=fcm_m)
        chosen_by[m] = chosen
        rows.append(dict(method=m, chosen=[ids[i] for i in chosen], **info))
    return pd.DataFrame(rows), chosen_by


def pca2(emb: np.ndarray) -> np.ndarray:
    x = emb - emb.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def plot_selections(emb: np.ndarray, labeled_idx: list[int], chosen_by: dict, path: Path) -> None:
    z = pca2(emb)
    n = len(chosen_by)
    fig, ax = plt.subplots(1, n, figsize=(3.2 * n, 3.2), squeeze=False)
    for a, (m, ch) in zip(ax[0], chosen_by.items(), strict=True):
        a.scatter(z[:, 0], z[:, 1], s=14, c="#b4b9c6", lw=0)
        a.scatter(z[labeled_idx, 0], z[labeled_idx, 1], s=46, c="#2b5aa8", marker="s", label="oznaczone")
        a.scatter(z[ch, 0], z[ch, 1], s=70, c="#c47f16", marker="*", label="wybrane")
        a.set_title(m, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    ax[0][0].legend(fontsize=7, loc="best", frameon=False)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Podgląd selektorów z reprezentacji na dowolnym zbiorze obrazów")
    ap.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    ap.add_argument("--images-dir", default=None, help="dla --dataset folder")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="checkpoint studenta (np. round_XXX/models/student)")
    g.add_argument("--init", action="store_true", help="cechy z inicjalizacji SAM (student_init, losowa głowica)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--initial", type=int, default=2, help="rozmiar losowego zbioru początkowego")
    ap.add_argument("--n-select", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-crops", type=int, default=3)
    ap.add_argument("--fcm-m", type=float, default=2.0)
    ap.add_argument("--out", default="latent_selection_demo", help="katalog wyników")
    a = ap.parse_args()

    from histopathology_pnw.al.embeddings import extract_embeddings
    from histopathology_pnw.device import get_device
    from histopathology_pnw.models.student import build_student_init, load_student

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    ids, images = load_pool(a.dataset, a.images_dir)
    print(f"zbiór: {a.dataset}, obrazów: {len(images)}, urządzenie: {device}", flush=True)
    if a.init:
        model = load_student(build_student_init(seed=a.seed, out_path=out / "student_init.pth"), device)
    else:
        model = load_student(Path(a.checkpoint), device)
    emb = extract_embeddings(model, images, device, n_crops=a.embed_crops)
    np.save(out / "embeddings.npy", emb)
    (out / "ids.json").write_text(json.dumps(ids))
    print("embeddingi:", emb.shape, flush=True)

    order = np.random.default_rng(a.seed).permutation(len(ids))
    labeled = [int(i) for i in order[: a.initial]]
    df, chosen_by = run_selectors(emb, ids, labeled, a.methods, a.n_select, a.seed, a.fcm_m)
    df.insert(0, "initial", [[ids[i] for i in labeled]] * len(df))
    df.to_csv(out / "selections.csv", index=False)
    plot_selections(emb, labeled, chosen_by, out / "selections_pca.png")
    print(df.to_string(index=False))
    print("zapisano w:", out)


if __name__ == "__main__":
    main()
