"""Per-nucleus model uncertainty from Monte Carlo over stochastic depth (MC over rdrop).

CPSAM has no dropout layers. Its analogue is stochastic depth (`rdrop` in `cellpose.vit.CPSAM`):
in training mode each of the 24 encoder blocks is skipped for a sample with a probability that
rises linearly from 0 (first block) to `rdrop` = 0.4 (last block). Keeping it switched on at
inference gives T different sub-networks of the same student; their disagreement is the
model (epistemic) uncertainty, as in MC-Dropout (Gal & Ghahramani 2016), while TTA
(`uncertainty/tta.py`) measures how the prediction changes with the orientation of the image.

Checked in cellpose 4.2.1.1:
- `CPSAM.forward` uses rdrop only when `self.training and self.rdrop > 0`; the skip pattern is
  drawn per sample of the batch (every 256 px tile of a large image gets its own pattern, and
  overlapping tiles are averaged by cellpose) and per block,
- `cellpose.core._forward` calls `net.eval()` before every forward pass, so `net.train()` alone
  has no effect,
- the SAM encoder has LayerNorm only (no BatchNorm, no nn.Dropout) and the only mode-dependent
  code is the `training` flag of the top `CPSAM` module.
`stochastic_depth` therefore sets `training = True` on the top module only and replaces its
`eval` method for the duration of the context.

The MC prediction has the same form as a TTA prediction: version 0 is the ordinary
(deterministic) prediction, versions 1..T the stochastic passes, all in the same orientation.
So `tta.nucleus_uncertainty` gives D, K, Top, U_TTA, U_MI of the MC passes without changes
(U_H depends only on version 0 and is the same as for TTA). When the TTA prediction is passed as
`reference`, its version 0 is reused: the nuclei (labels) are then the same in both tables.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
from cellpose import dynamics
from cellpose.vit import CPSAM
from skimage.segmentation import relabel_sequential

from histopathology_pnw.uncertainty.tta import TTAPrediction


@contextmanager
def stochastic_depth(model) -> Iterator[None]:
    """Inside the context `model.eval(...)` (a CellposeModel) runs with stochastic depth on.

    Only the `training` flag of the top `CPSAM` module is set (not of its children), and
    `net.eval` is replaced by a no-op so that `cellpose.core._forward` cannot switch it off.
    Gradients stay off (`_forward` uses `torch.no_grad`). Everything is restored on exit.
    """
    net = model.net
    if not isinstance(net, CPSAM):
        raise TypeError(f"stochastic depth needs a CPSAM network, got {type(net).__name__}")
    if not net.rdrop > 0:
        raise ValueError(f"rdrop = {net.rdrop}: stochastic depth is switched off in this network")

    def keep_stochastic(*_args, **_kwargs):
        net.training = True  # only the top module: blocks, LayerNorms etc. stay in eval mode
        return net

    net.eval()
    net.eval = keep_stochastic  # instance attribute shadows nn.Module.eval
    net.training = True
    try:
        yield
    finally:
        del net.eval  # back to nn.Module.eval
        net.eval()


def mean_prediction_mask(
    dP: np.ndarray, cellprob: np.ndarray, eval_kwargs: dict, device: torch.device
) -> np.ndarray:
    """Instance mask from (averaged) flows `dP` (2 x H x W) and cellprob logits (H x W).

    Same post-processing as `CellposeModel.eval` with the given eval settings and the cellpose
    defaults (niter 200 without rescaling, min_size 15, max_size_fraction 0.4).
    """
    mask = dynamics.compute_masks(
        dP,
        cellprob,
        niter=200,
        cellprob_threshold=eval_kwargs.get("cellprob_threshold", 0.0),
        flow_threshold=eval_kwargs.get("flow_threshold", 0.4),
        min_size=15,
        max_size_fraction=0.4,
        device=device,
    )
    return relabel_sequential(np.asarray(mask))[0].astype(np.int32)


def predict_mc(
    model,
    image: np.ndarray,
    passes: int = 8,
    seed: int = 0,
    reference: TTAPrediction | None = None,
    batch_size: int = 8,
    eval_kwargs: dict | None = None,
) -> tuple[TTAPrediction, np.ndarray]:
    """Ordinary prediction + `passes` stochastic-depth passes of `image` (H x W x C).

    Returns (prediction, mean mask): `prediction` has version 0 = the ordinary prediction
    (taken from `reference`, e.g. the TTA prediction of the same model, when given) and
    versions mc1..mcT; `mean mask` is the mask computed from the flows and cellprob averaged
    over the T stochastic passes (the MC estimate of the prediction, for the quality check).
    """
    if passes < 1:
        raise ValueError("need at least one stochastic pass")
    if eval_kwargs is None:
        from histopathology_pnw.inference import EVAL_KWARGS

        eval_kwargs = EVAL_KWARGS
    if reference is None:
        m, flows, _ = model.eval(image, batch_size=batch_size, **eval_kwargs)
        ref_mask = relabel_sequential(np.asarray(m))[0].astype(np.int32)
        ref_prob = np.asarray(flows[2], dtype=np.float32)
    else:
        ref_mask, ref_prob = reference.masks[0], reference.cellprob[0]

    names, masks, probs = ["reference"], [ref_mask], [ref_prob]
    dP_sum, cp_sum = None, None
    torch.manual_seed(seed)  # the skip patterns are drawn with torch's global generator
    with stochastic_depth(model):
        for t in range(1, passes + 1):
            m, flows, _ = model.eval(image, batch_size=batch_size, **eval_kwargs)
            dP = np.asarray(flows[1], dtype=np.float32)
            cp = np.asarray(flows[2], dtype=np.float32)
            m = np.asarray(m)
            if cp.shape != m.shape or dP.shape != (2, *m.shape):
                raise ValueError(
                    f"unexpected flows: dP {dP.shape}, cellprob {cp.shape}, mask {m.shape}"
                )
            names.append(f"mc{t}")
            masks.append(m.astype(np.int32))
            probs.append(cp)
            dP_sum = dP if dP_sum is None else dP_sum + dP
            cp_sum = cp if cp_sum is None else cp_sum + cp
    mean_mask = mean_prediction_mask(dP_sum / passes, cp_sum / passes, eval_kwargs, model.device)
    return TTAPrediction(names, masks, probs), mean_mask
