# Umieść w: tests/test_latent_selection.py (syntetyczne dane, bez torcha i bez Cellposa)
import numpy as np
import pytest

from histopathology_pnw.al.latent_selection import METHODS, scores_from_selection, select


def _emb(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [6, 0], [0, 6]], float)
    return np.concatenate([c + rng.normal(0, 0.5, (20, 2)) for c in centers])


@pytest.mark.parametrize("method", METHODS)
def test_select_contract_for_every_method(method):
    emb = _emb()
    chosen, info = select(method, emb, [0, 21], 5, seed=3)
    assert len(chosen) == 5 and len(set(chosen)) == 5 and not set(chosen) & {0, 21}
    assert "coverage_mean" in info and "coverage_max" in info


@pytest.mark.parametrize("method", METHODS)
def test_select_is_deterministic_for_same_seed(method):
    emb = _emb(1)
    a, _ = select(method, emb, [0], 4, seed=7)
    b, _ = select(method, emb, [0], 4, seed=7)
    assert a == b


def test_select_caps_n_select_and_rejects_bad_input():
    emb = _emb()[:6]
    chosen, _ = select("coreset", emb, [0, 1], 100)
    assert len(chosen) == 4
    with pytest.raises(ValueError):
        select("coreset", emb, [], 2)
    with pytest.raises(ValueError):
        select("nieistniejaca", emb, [0], 2)
    with pytest.raises(ValueError):
        select("coreset", emb, [0, 0], 2)


def test_scores_from_selection_keeps_selection_order():
    s = scores_from_selection(10, [7, 2, 5])
    assert list(np.argsort(-s)[:3]) == [7, 2, 5]
    assert s[0] == 0 and s[7] > s[2] > s[5] > 0


def test_demo_helpers_run_on_synthetic_embeddings(tmp_path):
    from histopathology_pnw.al.latent_selection_demo import pca2, plot_selections, run_selectors

    emb = _emb()
    ids = [f"img{i}" for i in range(len(emb))]
    df, chosen_by = run_selectors(emb, ids, [0, 25], list(METHODS), 3, seed=0)
    assert set(df["method"]) == set(METHODS) and all(len(v) == 3 for v in chosen_by.values())
    assert pca2(emb).shape == (len(emb), 2)
    plot_selections(emb, [0, 25], chosen_by, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000
