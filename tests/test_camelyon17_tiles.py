# Umieść w: tests/test_camelyon17_tiles.py (syntetyczne dane, bez prawdziwych slajdów)
import numpy as np

from histopathology_pnw.datasets.camelyon17 import slide_meta, tile_grid


def test_tile_grid_fractions_and_coords():
    ds = 32.0  # 1000 px / 32 -> okno 31 px maski, krok ~992 px poziomu 0
    tumor = np.zeros((62, 93), bool)
    tissue = np.ones((62, 93), bool)
    tumor[:31, :31] = True  # całe pierwsze okno to guz
    g = tile_grid(tumor, tissue, ds)
    assert len(g) == 2 * 3
    first = g[(g.row == 0) & (g.col == 0)].iloc[0]
    assert first.tumor_frac == 1.0 and first.tissue_frac == 1.0
    assert (first.x0, first.y0) == (0, 0)
    second = g[(g.row == 1) & (g.col == 2)].iloc[0]
    assert second.tumor_frac == 0.0
    assert (second.x0, second.y0) == (int(2 * 31 * ds), int(1 * 31 * ds))


def test_slide_meta_center():
    assert slide_meta("patient_019_node_2") == (19, 0)
    assert slide_meta("patient_020_node_0") == (20, 1)
    assert slide_meta("patient_099_node_4") == (99, 4)
