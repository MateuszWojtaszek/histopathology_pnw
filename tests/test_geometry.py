import numpy as np
import pytest
from skimage.draw import disk, ellipse

from histopathology_pnw.uncertainty.geometry import nucleus_geometry


def test_disc_square_l_shape_ellipse_and_border():
    m = np.zeros((200, 200), np.int32)
    m[disk((40, 40), 15, shape=m.shape)] = 1  # disc
    m[100:130, 20:60] = 2  # rectangle
    m[150:190, 20:30] = 3  # L shape: vertical bar ...
    m[180:190, 20:60] = 3  # ... and horizontal bar
    m[ellipse(60, 140, 10, 30, shape=m.shape)] = 4  # semi-axes 10 and 30
    m[0:12, 180:195] = 5  # touches the top border
    g = nucleus_geometry(m).set_index("label")

    assert list(g.index) == [1, 2, 3, 4, 5]
    assert g.loc[1, "circularity"] == pytest.approx(1, abs=0.15)
    assert g.loc[1, "solidity"] > 0.95 and g.loc[1, "eccentricity"] < 0.2
    assert g.loc[2, "solidity"] == pytest.approx(1)
    assert g.loc[3, "solidity"] < 0.7 and g.loc[3, "irregularity"] > 0.05
    assert g.loc[4, "eccentricity"] == pytest.approx(np.sqrt(1 - (10 / 30) ** 2), abs=0.02)
    assert g.loc[1, "irregularity"] < 0.05
    assert g["touches_border"].tolist() == [False, False, False, False, True]


def test_missing_label_and_empty_mask():
    m = np.zeros((50, 50), np.int32)
    m[10:20, 10:20] = 2  # label 1 missing
    g = nucleus_geometry(m)
    assert g["label"].tolist() == [1, 2]
    assert np.isnan(g.loc[0, "solidity"]) and g.loc[1, "solidity"] == pytest.approx(1)
    assert len(nucleus_geometry(np.zeros((10, 10), np.int32))) == 0
