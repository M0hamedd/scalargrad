"""Cross-check gradients against PyTorch -- an independent correctness oracle.

PyTorch is a *dev-only* dependency, used here purely as a trusted reference
implementation of reverse-mode autodiff. It is imported lazily via
``importorskip`` so the rest of the project (and ``test_gradcheck.py``) runs with
zero ML dependencies. We build the *same* expression with our :class:`Value` and
with ``torch`` tensors, call ``.backward()`` on both, and assert the forward
values and input gradients agree to within floating-point tolerance.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # skip this whole module if torch is absent

from engine import Value  # noqa: E402  (import after importorskip by design)

TOL = 1e-6


def _t(x: float) -> "torch.Tensor":
    """A scalar double tensor that tracks gradients."""
    return torch.tensor([x], dtype=torch.double, requires_grad=True)


def test_sanity_check() -> None:
    """A small graph mixing +, *, constants and relu (from micrograd's suite)."""
    # ---- our engine ----
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()
    x_ours, y_ours = x, y

    # ---- pytorch ----
    xt = _t(-4.0)
    z = 2 * xt + 2 + xt
    q = z.relu() + z * xt
    h = (z * z).relu()
    yt = h + q + q * xt
    yt.backward()

    assert abs(y_ours.data - yt.item()) < TOL          # forward value
    assert abs(x_ours.grad - xt.grad.item()) < TOL     # backward gradient


def test_more_ops() -> None:
    """Exercise +, -, *, /, **, unary neg and relu over two variables."""
    # ---- our engine ----
    a = Value(-4.0)
    b = Value(2.0)
    c = a + b
    d = a * b + b ** 3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + (b + a).relu()
    d = d + 3 * d + (b - a).relu()
    e = c - d
    f = e ** 2
    g = f / 2.0
    g = g + 10.0 / f
    g.backward()
    a_ours, b_ours, g_ours = a, b, g

    # ---- pytorch ----
    at, bt = _t(-4.0), _t(2.0)
    c = at + bt
    d = at * bt + bt ** 3
    c = c + c + 1
    c = c + 1 + c + (-at)
    d = d + d * 2 + (bt + at).relu()
    d = d + 3 * d + (bt - at).relu()
    e = c - d
    f = e ** 2
    gt = f / 2.0
    gt = gt + 10.0 / f
    gt.backward()

    assert abs(g_ours.data - gt.item()) < TOL
    assert abs(a_ours.grad - at.grad.item()) < TOL
    assert abs(b_ours.grad - bt.grad.item()) < TOL


def test_transcendental_and_division() -> None:
    """exp, log, tanh, division and a Value**Value power together."""
    # ---- our engine ----
    a = Value(0.7)
    b = Value(1.4)
    out = (a * b).exp() + (a + b).log() - (a / b).tanh() + a ** b
    out.backward()
    a_ours, b_ours, out_ours = a, b, out

    # ---- pytorch ----
    at, bt = _t(0.7), _t(1.4)
    outt = (at * bt).exp() + (at + bt).log() - (at / bt).tanh() + at ** bt
    outt.backward()

    assert abs(out_ours.data - outt.item()) < TOL
    assert abs(a_ours.grad - at.grad.item()) < TOL
    assert abs(b_ours.grad - bt.grad.item()) < TOL


def test_sigmoid_matches_torch() -> None:
    """Our tanh-based sigmoid must match torch.sigmoid in value and gradient."""
    x = Value(0.9)
    y = x.sigmoid()
    y.backward()

    xt = _t(0.9)
    yt = torch.sigmoid(xt)
    yt.backward()

    assert abs(y.data - yt.item()) < TOL
    assert abs(x.grad - xt.grad.item()) < TOL


def test_adam_matches_torch() -> None:
    """Our from-scratch Adam should track torch.optim.Adam step for step.

    Minimize f(p) = (p - 3)^2 from p = 0 and compare the parameter trajectory.
    """
    from optim import Adam

    p = Value(0.0)
    opt = Adam([p], lr=0.1)

    pt = torch.tensor([0.0], dtype=torch.double, requires_grad=True)
    opt_t = torch.optim.Adam([pt], lr=0.1)

    for _ in range(60):
        # our step
        opt.zero_grad()
        loss = (p - 3.0) ** 2
        loss.backward()
        opt.step()
        # torch step
        opt_t.zero_grad()
        loss_t = (pt - 3.0) ** 2
        loss_t.backward()
        opt_t.step()

        assert abs(p.data - pt.item()) < 1e-9  # the real proof: step-for-step match

    # Coarse sanity check only: Adam oscillates within ~lr of the optimum, so we
    # just confirm it moved decisively from p=0 toward the minimum at p=3.
    assert abs(p.data - 3.0) < 0.3
