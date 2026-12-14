# Uniwersalny interfejs selektorów opartych na reprezentacji (latent): coreset, typiclust, kmeans, fcm, fcm_boundary.
# Umieść w: src/histopathology_pnw/al/latent_selection.py
#
# Nie zależy od zbioru danych ani od konkretnej pętli AL: wejściem są embeddingi (N, d) i indeksy już oznaczonych,
# wyjściem indeksy do oznaczenia. Działa tak samo dla kafli CAMELYON17, obrazów MoNuSeg, wycinków czy dowolnych obrazów.
#
#   chosen, info = select("fcm", emb, labeled_idx, n_select, seed=0)
#   chosen, info, emb = embed_and_select("fcm", student, images, labeled_idx, n_select, device, seed=0)
#   scores = scores_from_selection(len(images), chosen)   # dla pętli, które biorą "wynik na obraz, największe wygrywają"
from __future__ import annotations

import numpy as np

from histopathology_pnw.al.latent_selectors import cluster_select, coverage, fcm_select, kcenter_greedy

METHODS = ("coreset", "typiclust", "kmeans", "fcm", "fcm_boundary")


def select(method: str, emb: np.ndarray, labeled_idx: list[int], n_select: int, seed: int = 0, *,
           fcm_m: float = 2.0, **kw) -> tuple[list[int], dict]:
    # emb: (N, d) embeddingi całej puli (oznaczone i nieoznaczone); labeled_idx: indeksy już oznaczonych (niepuste);
    # zwraca (indeksy nowych elementów, info). info zawiera metryki pokrycia (coverage_*) i diagnostykę metody.
    # **kw trafia do metody (np. k_neighbors, min_cluster dla typiclust/kmeans, c dla fcm).
    if method not in METHODS:
        raise ValueError(f"nieznana metoda '{method}', dostępne: {METHODS}")
    emb = np.asarray(emb, dtype=np.float64)
    labeled_idx = [int(i) for i in labeled_idx]
    if not labeled_idx:
        raise ValueError("selektory z reprezentacji wymagają niepustego zbioru początkowego (np. losowego)")
    if len(set(labeled_idx)) != len(labeled_idx) or max(labeled_idx) >= len(emb):
        raise ValueError("labeled_idx: powtórzenia lub indeks poza zakresem")
    n_select = min(int(n_select), len(emb) - len(labeled_idx))
    if n_select <= 0:
        return [], {}
    rng = np.random.default_rng(seed)
    info: dict = {}
    if method == "coreset":
        chosen = kcenter_greedy(emb, labeled_idx, n_select)
    elif method in ("typiclust", "kmeans"):
        chosen, info = cluster_select(emb, labeled_idx, n_select, rng,
                                      pick="typical" if method == "typiclust" else "centroid", **kw)
    else:
        chosen, info = fcm_select(emb, labeled_idx, n_select, rng,
                                  rule="uncovered" if method == "fcm" else "boundary", m=fcm_m, **kw)
    chosen = [int(i) for i in chosen]
    assert len(set(chosen)) == len(chosen) and not set(chosen) & set(labeled_idx)
    return chosen, {**info, **coverage(emb, labeled_idx + chosen)}


def scores_from_selection(n_items: int, chosen: list[int]) -> np.ndarray:
    # adapter do pętli typu "wynik dla każdego nieoznaczonego elementu, wybierz k największych":
    # wybrane dostają malejące wyniki w kolejności wyboru, reszta 0. Kolejność wyboru ma znaczenie (selekcja jest zachłanna).
    s = np.zeros(n_items, dtype=np.float64)
    for rank, i in enumerate(chosen):
        s[i] = n_items - rank
    return s


def embed_and_select(method: str, model, images: list[np.ndarray], labeled_idx: list[int], n_select: int, device,
                     seed: int = 0, *, embed_crops: int = 3, emb: np.ndarray | None = None, **kw):
    # jeden punkt wejścia dla dowolnej pętli: embeddingi z modelu (CellposeModel) + wybór. Jeśli embeddingi są już
    # policzone (np. stałe cechy z inicjalizacji), podaj je w emb. Zwraca (chosen, info, emb).
    if emb is None:
        from histopathology_pnw.al.embeddings import extract_embeddings  # import leniwy: select() nie wymaga torcha

        emb = extract_embeddings(model, images, device, n_crops=embed_crops)
    chosen, info = select(method, emb, labeled_idx, n_select, seed, **kw)
    return chosen, info, emb
