# Selektory AL oparte na reprezentacji (latent).
# Umieść w: src/histopathology_pnw/al/latent_selectors.py
from __future__ import annotations

import numpy as np

from histopathology_pnw.fuzzy.fcm import fit_fcm, fuzzy_cmeans, membership_entropy  # noqa: F401


def min_dist_to_set(emb: np.ndarray, idx: list[int]) -> np.ndarray:
    # dla każdego punktu: odległość euklidesowa do najbliższego z punktów `idx`
    d = np.full(len(emb), np.inf, dtype=np.float64)
    for j in idx:
        d = np.minimum(d, np.sqrt(((emb - emb[j]) ** 2).sum(axis=1)))
    return d


def kcenter_greedy(emb: np.ndarray, labeled_idx: list[int], n_select: int) -> list[int]:
    # Core-set (Sener i Savarese 2018): zachłanny k-center. W każdym kroku bierzemy punkt najdalszy od zbioru oznaczonego,
    # czyli taki, który najgorzej "pokrywają" już oznaczone próbki w przestrzeni cech.
    if not labeled_idx:
        raise ValueError("kcenter_greedy wymaga niepustego zbioru początkowego")
    n_select = min(n_select, len(emb) - len(set(labeled_idx)))
    d = min_dist_to_set(emb, list(labeled_idx))
    chosen: list[int] = []
    taken = set(labeled_idx)
    for _ in range(n_select):
        d_masked = d.copy()
        d_masked[list(taken)] = -1.0
        j = int(np.argmax(d_masked))
        chosen.append(j)
        taken.add(j)
        d = np.minimum(d, np.sqrt(((emb - emb[j]) ** 2).sum(axis=1)))
    return chosen


def coverage(emb: np.ndarray, labeled_idx: list[int]) -> dict:
    # jak dobrze zbiór oznaczony pokrywa pulę: max (wartość celu k-center) i średnia odległość do najbliższego oznaczonego
    d = min_dist_to_set(emb, list(labeled_idx))
    mask = np.ones(len(emb), bool)
    mask[list(labeled_idx)] = False
    return dict(coverage_max=float(d[mask].max()) if mask.any() else 0.0,
                coverage_mean=float(d[mask].mean()) if mask.any() else 0.0)


# ---------------------------------------------------------------------------------------------------------------
# Selektory oparte na klastrowaniu reprezentacji (reprezentatywność zamiast "najdalszego punktu").
# Core-set (k-center) przy małym budżecie lubi brać obserwacje odstające; poniższe biorą punkty TYPOWE w
# niepokrytych klastrach (Hacohen i in. 2022, TypiClust) albo najbliższe środkom klastrów (kmeans).
# ---------------------------------------------------------------------------------------------------------------
def kmeans_np(emb: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 50):
    # prosty k-means (k-means++), bez zależności od scikit-learn; zwraca (etykiety, centra)
    n = len(emb)
    k = max(1, min(k, n))
    centers = [emb[rng.integers(n)]]
    d2 = ((emb - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(emb[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((emb - centers[-1]) ** 2).sum(axis=1))
    centers = np.stack(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        dist = ((emb[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new = dist.argmin(axis=1)
        if _ > 0 and np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            m = labels == c
            if m.any():
                centers[c] = emb[m].mean(axis=0)
    return labels, centers


def _typicality(emb: np.ndarray, members: np.ndarray, k_neighbors: int) -> np.ndarray:
    # 1 / średnia odległość do k najbliższych sąsiadów wewnątrz klastra (większa = bardziej typowy punkt)
    x = emb[members]
    if len(x) == 1:
        return np.ones(1)
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    k = min(k_neighbors, len(x) - 1)
    knn = np.sort(d, axis=1)[:, 1 : k + 1].mean(axis=1)
    return 1.0 / (knn + 1e-8)


def cluster_select(emb: np.ndarray, labeled_idx: list[int], n_select: int, rng: np.random.Generator,
                   pick: str = "typical", k_neighbors: int = 20, min_cluster: int = 5) -> tuple[list[int], dict]:
    # TypiClust (pick="typical") i wariant "kmeans" (pick="centroid").
    # 1) k-means na CAŁEJ puli z K = |L| + n_select klastrami,
    # 2) n_select razy: wybierz klaster z najmniejszą liczbą oznaczonych (przy remisie największy),
    #    a w nim niezaznaczony punkt: najbardziej typowy (typical) albo najbliższy centrum (centroid).
    n = len(emb)
    labeled = set(labeled_idx)
    n_select = min(n_select, n - len(labeled))
    k = min(len(labeled) + n_select, n)
    labels, centers = kmeans_np(emb, k, rng)
    sizes = np.bincount(labels, minlength=k)
    lab_count = np.zeros(k, dtype=int)
    for i in labeled:
        lab_count[labels[i]] += 1
    chosen: list[int] = []
    for _ in range(n_select):
        free = np.array([np.any((labels == c) & ~np.isin(np.arange(n), list(labeled))) for c in range(k)])
        ok = free & (sizes >= min_cluster)
        if not ok.any():  # za małe klastry: poluzuj próg
            ok = free
        cand = np.where(ok)[0]
        # najmniej oznaczonych, potem największy klaster
        c = cand[np.lexsort((-sizes[cand], lab_count[cand]))[0]]
        members = np.where((labels == c) & ~np.isin(np.arange(n), list(labeled)))[0]
        if pick == "typical":
            all_members = np.where(labels == c)[0]
            typ = _typicality(emb, all_members, k_neighbors)
            pos = {m: i for i, m in enumerate(all_members)}
            j = int(members[np.argmax([typ[pos[m]] for m in members])])
        else:
            j = int(members[np.argmin(((emb[members] - centers[c]) ** 2).sum(axis=1))])
        chosen.append(j)
        labeled.add(j)
        lab_count[c] += 1
    covered = int((lab_count > 0).sum())
    return chosen, dict(n_clusters=int(k), cluster_cover=covered / k)


def fcm_select(emb: np.ndarray, labeled_idx: list[int], n_select: int, rng: np.random.Generator,
               rule: str = "uncovered", m: float = 2.0, c: int | None = None,
               dim: int | None = 16) -> tuple[list[int], dict]:
    # rule="uncovered": jak TypiClust, ale miękko. Pokrycie klastra j = suma przynależności oznaczonych kafli do j.
    #   n_select razy: klaster o najmniejszym pokryciu (remis: największa masa przynależności), w nim nieoznaczony kafel
    #   o największej przynależności do tego klastra (najbardziej typowy), potem pokrycie rośnie o wiersz U wybranego kafla.
    # rule="boundary": n_select nieoznaczonych kafli o największej entropii przynależności (najbardziej "graniczne").
    #   Uwaga: bez mechanizmu różnorodności, więc wybrane kafle mogą leżeć blisko siebie.
    n = len(emb)
    lab = set(labeled_idx)
    n_select = min(n_select, n - len(lab))
    c = max(2, min(c or (len(lab) + n_select), n))
    U, fit = fit_fcm(emb, c, m=m, dim=dim, seed=int(rng.integers(2**31 - 1)))
    H = membership_entropy(U)
    unl = np.array([i for i in range(n) if i not in lab], dtype=int)
    cov = U[list(lab)].sum(axis=0) if lab else np.zeros(c)
    chosen: list[int] = []
    if rule == "boundary":
        chosen = [int(i) for i in unl[np.argsort(-H[unl], kind="stable")][:n_select]]
        cov = cov + U[chosen].sum(axis=0)
    elif rule == "uncovered":
        mass = U.sum(axis=0)
        avail = set(unl.tolist())
        for _ in range(n_select):
            j = int(np.lexsort((-mass, cov))[0])
            cand = np.array(sorted(avail))
            i = int(cand[np.argmax(U[cand, j])])
            chosen.append(i)
            avail.remove(i)
            cov = cov + U[i]
    else:
        raise ValueError(f"nieznana reguła FCM: {rule}")
    info = dict(n_clusters=int(c), cluster_cover=float((cov >= 0.5).mean()),  # miękko: klaster pokryty, gdy suma przynależności >= 0,5
                entropy_selected=float(H[chosen].mean()) if chosen else 0.0, **fit)
    return chosen, info
