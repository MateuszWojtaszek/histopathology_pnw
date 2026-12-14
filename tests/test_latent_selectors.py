# Umieść w: tests/test_latent_selectors.py (syntetyczne dane)
import numpy as np

from histopathology_pnw.al.latent_selectors import coverage, kcenter_greedy


def _clusters(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [10, 0], [0, 10]], float)
    return np.concatenate([centers[i] + rng.normal(0, 0.1, (20, 2)) for i in range(3)])


def test_kcenter_picks_other_clusters():
    emb = _clusters()
    chosen = kcenter_greedy(emb, [0], 2)  # start w klastrze 0
    assert sorted(i // 20 for i in chosen) == [1, 2]


def test_kcenter_never_picks_labeled_and_is_unique():
    emb = _clusters(1)
    labeled = [0, 21, 45]
    chosen = kcenter_greedy(emb, labeled, 10)
    assert len(set(chosen)) == 10 and not set(chosen) & set(labeled)


def test_coverage_improves_with_kcenter():
    emb = _clusters(2)
    before = coverage(emb, [0])["coverage_max"]
    after = coverage(emb, [0] + kcenter_greedy(emb, [0], 2))["coverage_max"]
    assert after < before


def test_typiclust_covers_clusters_and_avoids_outlier():
    from histopathology_pnw.al.latent_selectors import cluster_select

    rng = np.random.default_rng(0)
    emb = _clusters(3)
    emb = np.concatenate([emb, [[30.0, 30.0]]])  # odstający punkt (indeks 60)
    chosen, info = cluster_select(emb, [0], 2, np.random.default_rng(0), pick="typical", min_cluster=3)
    assert 60 not in chosen                      # typowy, a nie odstający
    assert sorted({i // 20 for i in chosen} | {0}) == [0, 1, 2]  # trafia do niepokrytych klastrów
    assert 0 < info["cluster_cover"] <= 1.0
    assert not set(chosen) & {0} and len(set(chosen)) == 2
    assert rng is not None


def test_kmeans_pick_returns_unique_unlabeled():
    from histopathology_pnw.al.latent_selectors import cluster_select

    emb = _clusters(4)
    chosen, _ = cluster_select(emb, [0, 20], 5, np.random.default_rng(1), pick="centroid", min_cluster=3)
    assert len(set(chosen)) == 5 and not set(chosen) & {0, 20}


def _three_clusters_plus_border(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [6, 0], [0, 6]], float)
    pts = np.concatenate([c + rng.normal(0, 0.5, (30, 2)) for c in centers])
    return np.concatenate([pts, [[3.0, 3.0]]])  # indeks 90: punkt graniczny między klastrami


def test_fcm_memberships_sum_to_one():
    from histopathology_pnw.al.latent_selectors import fuzzy_cmeans, membership_entropy

    emb = _three_clusters_plus_border()
    U, V = fuzzy_cmeans(emb, 3, seed=0)
    assert U.shape == (91, 3) and V.shape == (3, 2)
    assert np.allclose(U.sum(axis=1), 1.0)
    assert int(np.argmax(membership_entropy(U))) == 90


def test_fcm_boundary_rule_picks_border_point():
    from histopathology_pnw.al.latent_selectors import fcm_select

    emb = _three_clusters_plus_border()
    chosen, info = fcm_select(emb, [0], 1, np.random.default_rng(0), rule="boundary", c=3)
    assert chosen == [90] and info["entropy_selected"] > 0.9


def test_fcm_uncovered_rule_covers_other_clusters_and_is_unique():
    from histopathology_pnw.al.latent_selectors import fcm_select

    emb = _three_clusters_plus_border()
    chosen, info = fcm_select(emb, [0], 2, np.random.default_rng(1), rule="uncovered")
    assert 0 not in chosen and len(set(chosen)) == 2
    assert {i // 30 for i in chosen if i < 90} | {0} == {0, 1, 2}
    assert 0 < info["cluster_cover"] <= 1.0
