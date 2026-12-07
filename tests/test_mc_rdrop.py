from contextlib import nullcontext

import numpy as np
import pytest
import torch
from cellpose import dynamics
from cellpose.core import _forward
from cellpose.vit import CPSAM
from skimage.draw import disk

from histopathology_pnw.uncertainty import mc_rdrop, tta


class Wrapper:
    """Stands for a CellposeModel: only `net` is used by the context."""

    def __init__(self, net):
        self.net = net


@pytest.fixture(scope="module")
def small_net():
    torch.manual_seed(0)
    net = CPSAM(dtype=torch.float32)  # random weights, no download
    net.encoder.blocks = net.encoder.blocks[:4]  # faster; rdrop probabilities 0, .13, .27, .4
    return net.eval()


@pytest.fixture(scope="module")
def batch():
    rng = np.random.default_rng(0)
    return rng.random((4, 3, 256, 256), dtype=np.float32)


def test_forward_is_deterministic_outside_the_context(small_net, batch):
    a, _ = _forward(small_net, batch)
    b, _ = _forward(small_net, batch)
    np.testing.assert_array_equal(a, b)


def test_stochastic_depth_survives_cellpose_eval_call(small_net, batch):
    torch.manual_seed(1)
    with mc_rdrop.stochastic_depth(Wrapper(small_net)):
        a, _ = _forward(small_net, batch)  # _forward calls net.eval() itself
        b, _ = _forward(small_net, batch)
        assert small_net.training
        # only the top module is switched: blocks and norms stay in eval mode
        assert not any(m.training for m in small_net.modules() if m is not small_net)
    assert not np.allclose(a, b)
    assert not small_net.training and "eval" not in small_net.__dict__
    c, _ = _forward(small_net, batch)
    d, _ = _forward(small_net, batch)
    np.testing.assert_array_equal(c, d)


def test_context_restores_after_an_error(small_net):
    with pytest.raises(RuntimeError), mc_rdrop.stochastic_depth(Wrapper(small_net)):
        raise RuntimeError
    assert not small_net.training and "eval" not in small_net.__dict__


def test_context_needs_cpsam_with_rdrop(small_net):
    with pytest.raises(TypeError), mc_rdrop.stochastic_depth(Wrapper(torch.nn.Linear(2, 2))):
        pass
    small_net.rdrop, old = 0.0, small_net.rdrop
    try:
        with pytest.raises(ValueError), mc_rdrop.stochastic_depth(Wrapper(small_net)):
            pass
    finally:
        small_net.rdrop = old


# ---- predict_mc with a model that always returns the same nuclei ------------------------------
def _labels(shape=(120, 120)):
    lab = np.zeros(shape, np.int32)
    for i, c in enumerate([(30, 30), (80, 70), (40, 90)], 1):
        lab[disk(c, 9, shape=shape)] = i
    return lab


class FixedModel:
    """Returns the same labels, network-scaled flows (x5, as CPSAM) and cellprob for any input."""

    device = torch.device("cpu")

    def __init__(self, lab):
        self.lab = lab
        self.dP = 5 * dynamics.masks_to_flows_gpu(lab)[0].astype(np.float32)
        self.cp = np.where(lab > 0, 4.0, -4.0).astype(np.float32)
        self.calls = 0

    def eval(self, img, batch_size=8, **kw):
        self.calls += 1
        return self.lab.copy(), [None, self.dP, self.cp], None


@pytest.fixture
def no_context(monkeypatch):
    monkeypatch.setattr(mc_rdrop, "stochastic_depth", lambda model: nullcontext())


def test_predict_mc_shapes_and_mean_mask(no_context):
    lab = _labels()
    model = FixedModel(lab)
    pred, mean_mask = mc_rdrop.predict_mc(model, np.zeros((*lab.shape, 3), np.uint8), passes=3)
    assert model.calls == 4 and pred.names == ["reference", "mc1", "mc2", "mc3"]
    assert len(pred.masks) == len(pred.cellprob) == 4
    assert mean_mask.max() == 3 and np.array_equal(mean_mask > 0, lab > 0)
    df, _ = tta.nucleus_uncertainty(pred)
    assert (df["D"] == 1).all() and np.allclose(df["K"], 0)


def test_predict_mc_reuses_the_reference(no_context):
    lab = _labels()
    model = FixedModel(lab)
    ref = tta.TTAPrediction(["identity"], [lab.copy()], [model.cp.copy()])
    pred, _ = mc_rdrop.predict_mc(model, np.zeros((*lab.shape, 3), np.uint8), 2, reference=ref)
    assert model.calls == 2  # no extra deterministic pass
    assert pred.masks[0] is ref.masks[0] and pred.cellprob[0] is ref.cellprob[0]
