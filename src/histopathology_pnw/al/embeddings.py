# Reprezentacje (latent) kafli z enkodera studenta Cellpose-SAM.
# Umieść w: src/histopathology_pnw/al/embeddings.py
#
# extract_embeddings(model, images, device) -> (N, 256): wektor cech na obraz, bez trenowania, bez zmian w modelu.
# Używane przez selektor Core-set (al/latent_selectors.py) i przydatne do kolejnych selektorów (np. FLS, klasteryzacja, wizualizacja UMAP/t-SNE).
#
# Cechy bierzemy ZA enkoderem SAM (po "neck", 256 kanałów) przez forward hook, uśredniamy po przestrzeni i po
# wycinkach 256x256 z kafla (siatka n x n). Zakłada, że net.out (konwolucja 1x1 po neck) albo net.encoder.neck istnieją;
# jeśli nie, funkcja zgłosi błąd z listą warstw modelu (wklej mi ją, dopasuję nazwę).
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _hook_target(net: nn.Module):
    out = getattr(net, "out", None)
    if isinstance(out, nn.Module):
        return out, "input"  # wejście warstwy 'out' to cechy po neck
    enc = getattr(net, "encoder", None)
    neck = getattr(enc, "neck", None) if enc is not None else None
    if isinstance(neck, nn.Module):
        return neck, "output"
    names = [n for n, _ in net.named_children()]
    raise RuntimeError(f"Nie znaleziono warstwy cech (net.out / net.encoder.neck). Warstwy najwyższego poziomu: {names}")


def _normalize(img: np.ndarray) -> np.ndarray:
    # percentylowa normalizacja każdego kanału do ~[0, 1] (jak w Cellpose), niezależna od API Cellposa
    x = img.astype(np.float32)
    for c in range(x.shape[-1]):
        lo, hi = np.percentile(x[..., c], (1, 99))
        x[..., c] = (x[..., c] - lo) / max(hi - lo, 1e-3)
    return x


def _grid_crops(x: np.ndarray, crop: int, n: int) -> np.ndarray:
    h, w = x.shape[:2]
    ys = np.linspace(0, max(h - crop, 0), n).astype(int)
    xs = np.linspace(0, max(w - crop, 0), n).astype(int)
    return np.stack([x[y : y + crop, xx : xx + crop] for y in ys for xx in xs]).transpose(0, 3, 1, 2)


@torch.no_grad()
def extract_embeddings(model, images: list[np.ndarray], device, crop: int = 256, n_crops: int = 3,
                       batch_size: int = 16, l2_normalize: bool = True) -> np.ndarray:
    # model: CellposeModel (np. z load_student), images: lista obrazów HxWx3 uint8
    net = model.net.to(device).eval()
    dtype = next(net.parameters()).dtype  # Cellpose-SAM trzyma wagi w bfloat16: wejście musi mieć ten sam typ
    layer, where = _hook_target(net)
    store: dict = {}

    def hook(_m, inp, out):
        store["x"] = inp[0] if where == "input" else out

    handle = layer.register_forward_hook(hook)
    embs = []
    try:
        for img in images:
            crops = torch.from_numpy(_grid_crops(_normalize(img), crop, n_crops))
            vecs = []
            for i in range(0, len(crops), batch_size):
                net(crops[i : i + batch_size].to(device=device, dtype=dtype))
                f = store["x"]
                if f.dim() != 4:
                    raise RuntimeError(f"Oczekiwano cech 4D (B,C,h,w), jest {tuple(f.shape)}")
                dims = (2, 3) if f.shape[1] >= f.shape[-1] else (1, 2)  # NCHW albo NHWC
                vecs.append(f.float().mean(dim=dims).cpu())
            embs.append(torch.cat(vecs).mean(0).numpy())
    finally:
        handle.remove()
    e = np.stack(embs).astype(np.float32)
    if l2_normalize:
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
    return e
