"""Shape of every nucleus of a predicted instance mask (student only, usable by a selector).

Per label (1..N, the same labels as `tta.nucleus_uncertainty` on the same mask):
- perimeter     length of the contour (skimage `perimeter`, 4-connected estimate),
- circularity   4 pi area / perimeter^2 (1 = disc, lower = elongated or ragged; can exceed 1
                slightly for tiny objects because the perimeter is discretised),
- solidity      area / area of the convex hull (low = concave, e.g. two merged nuclei),
- eccentricity  of the ellipse with the same second moments (0 = circle, -> 1 = line),
- irregularity  1 - perimeter of the convex hull / perimeter (0 = convex outline, higher =
                jagged or indented contour),
- touches_border  the nucleus touches the image border: it is cut, so its shape is unreliable.
Labels without pixels get NaN.
"""

import numpy as np
import pandas as pd
from skimage.measure import perimeter, regionprops

COLUMNS = ("perimeter", "circularity", "solidity", "eccentricity", "irregularity")


def nucleus_geometry(mask: np.ndarray) -> pd.DataFrame:
    """One row per label 1..mask.max() with the columns of the module docstring."""
    n = int(mask.max())
    out = pd.DataFrame({"label": np.arange(1, n + 1)})
    for col in COLUMNS:
        out[col] = np.nan
    out["touches_border"] = False
    if n == 0:
        return out
    H, W = mask.shape[:2]
    rows = {}
    for r in regionprops(mask.astype(np.int32)):
        y0, x0, y1, x1 = r.bbox
        p = float(r.perimeter)
        # perimeter of the convex hull, measured the same way as the nucleus perimeter
        p_hull = float(perimeter(np.pad(r.image_convex, 1)))
        rows[r.label] = (
            p,
            4 * np.pi * r.area / p**2 if p > 0 else np.nan,
            float(r.solidity),
            float(r.eccentricity),
            1 - p_hull / p if p > 0 else np.nan,
            y0 == 0 or x0 == 0 or y1 == H or x1 == W,
        )
    labels = np.fromiter(rows, int)
    vals = list(zip(*rows.values(), strict=True))
    idx = labels - 1
    for col, v in zip((*COLUMNS, "touches_border"), vals, strict=True):
        out.loc[idx, col] = np.asarray(v)
    out["touches_border"] = out["touches_border"].astype(bool)
    return out
