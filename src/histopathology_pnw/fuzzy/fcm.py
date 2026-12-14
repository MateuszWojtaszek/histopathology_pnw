"""Fuzzy C-Means (FCM) na reprezentacjach (embeddingach) obrazów. Tylko numpy.

W wysokim wymiarze (np. 256) przy m=2 przynależności FCM potrafią się wyrównać (każda ~1/c),
a wtedy selekcja traci sens. Dlatego fit_fcm:
  1) redukuje wymiar przez PCA (domyślnie do 16),
  2) startuje od centrów k-means++ (a nie od losowej macierzy U),
  3) zmniejsza m, jeśli średnia entropia przynależności nadal jest bliska 1,
i zwraca użyte parametry, żeby dało się je zaraportować w pracy.
"""
from __future__ import annotations

import numpy as np

M_FALLBACK = (1.5, 1.25, 1.1)


def pca_reduce(x: np.ndarray, dim: int | None) -> np.ndarray:
    if not dim or x.shape[1] <= dim or len(x) < 3:
        return x
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[: min(dim, len(vt))].T


def _init_centers(x: np.ndarray, c: int, rng: np.random.Generator) -> np.ndarray:
    centers = [x[rng.integers(len(x))]]
    d2 = ((x - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, c):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(x), 1.0 / len(x))
        centers.append(x[rng.choice(len(x), p=p)])
        d2 = np.minimum(d2, ((x - centers[-1]) ** 2).sum(axis=1))
    return np.stack(centers)


def _memberships(x: np.ndarray, V: np.ndarray, m: float) -> np.ndarray:
    d = np.sqrt(((x[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)) + 1e-12
    # odległości względem najbliższego centrum: stabilne numerycznie także dla m bliskiego 1
    inv = (d / d.min(axis=1, keepdims=True)) ** (-2.0 / (m - 1.0))
    return inv / inv.sum(axis=1, keepdims=True)


def fuzzy_cmeans(emb: np.ndarray, c: int, m: float = 2.0, n_iter: int = 100, tol: float = 1e-5, seed: int = 0):
    """Zwraca (U: (N, c) przynależności, V: (c, d) centra)."""
    if m <= 1:
        raise ValueError("m musi być > 1")
    x = np.asarray(emb, dtype=np.float64)
    c = max(1, min(c, len(x)))
    V = _init_centers(x, c, np.random.default_rng(seed))
    U = _memberships(x, V, m)
    for _ in range(n_iter):
        Um = U**m
        V = (Um.T @ x) / np.maximum(Um.sum(axis=0), 1e-12)[:, None]
        U_new = _memberships(x, V, m)
        done = np.abs(U_new - U).max() < tol
        U = U_new
        if done:
            break
    return U, V


def membership_entropy(U: np.ndarray) -> np.ndarray:
    """0 = pewne przypisanie do jednego klastra, 1 = równa przynależność do wszystkich."""
    p = np.clip(U, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1) / np.log(max(U.shape[1], 2))


def fit_fcm(emb: np.ndarray, c: int, m: float = 2.0, dim: int | None = 16, seed: int = 0,
            max_entropy: float = 0.9) -> tuple[np.ndarray, dict]:
    x = pca_reduce(np.asarray(emb, dtype=np.float64), dim)
    for mm in [m, *[v for v in M_FALLBACK if v < m]]:
        U, _ = fuzzy_cmeans(x, c, m=mm, seed=seed)
        H = float(membership_entropy(U).mean())
        if H <= max_entropy:
            break
    return U, dict(fcm_m_used=float(mm), fcm_dim=int(x.shape[1]), fcm_entropy_mean=H,
                   fcm_degenerate=bool(H > max_entropy))
