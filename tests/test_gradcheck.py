"""Finite-difference gradient checks -- the core correctness proof.

For every operation we compare the gradient produced by reverse-mode autodiff
against a *numerical* gradient estimated with central finite differences:

    f'(x) ~= ( f(x + h) - f(x - h) ) / (2h)        (error O(h^2))

If our hand-derived local derivatives and the chain-rule plumbing are correct,
the analytic gradient must match this numerical estimate to within a small
tolerance. This is exactly how production autodiff frameworks are tested
(``torch.autograd.gradcheck``), implemented here from scratch.
"""
from __future__ import annotations

import math
from typing import Callable, List, Sequence

import pytest

from engine import Value
from nn import MLP

# Tolerances: central differences with h=1e-6 are accurate to ~1e-9, so a
# relative tolerance of 1e-5 (with a small absolute floor) is comfortable.
H = 1e-6
REL_TOL = 1e-5
ABS_TOL = 1e-7


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


# --------------------------------------------------------------------------- #
# Single-variable operations                                                  #
# --------------------------------------------------------------------------- #
def numeric_derivative(fn: Callable[[Value], Value], x0: float, h: float = H) -> float:
    """Central-difference estimate of d/dx fn(x) at x0."""
    return (fn(Value(x0 + h)).data - fn(Value(x0 - h)).data) / (2 * h)


def analytic_derivative(fn: Callable[[Value], Value], x0: float) -> float:
    """Reverse-mode gradient of fn at x0."""
    x = Value(x0)
    fn(x).backward()
    return x.grad


# (name, fn, sample points). Points avoid non-differentiable spots (relu's kink
# at 0) and respect domains (log/sqrt need x > 0).
UNARY_CASES = [
    ("add_const", lambda v: v + 3.0, [-2.0, 0.0, 1.5, 4.0]),
    ("radd_const", lambda v: 3.0 + v, [-2.0, 0.0, 1.5]),
    ("sub_const", lambda v: v - 1.25, [-2.0, 0.0, 3.0]),
    ("rsub_const", lambda v: 5.0 - v, [-2.0, 0.0, 3.0]),
    ("mul_const", lambda v: v * -2.0, [-2.0, 0.0, 1.5]),
    ("affine", lambda v: 3.0 * v - 1.0, [-2.0, 0.0, 1.5]),
    ("neg", lambda v: -v, [-2.0, 0.5, 3.0]),
    ("square", lambda v: v ** 2, [-2.0, -0.3, 1.5, 4.0]),
    ("cube", lambda v: v ** 3, [-2.0, -0.3, 1.5]),
    ("pow_half", lambda v: v ** 0.5, [0.2, 1.0, 4.0]),          # x > 0
    ("reciprocal", lambda v: 1.0 / v, [-2.0, -0.5, 0.5, 3.0]),  # x != 0
    ("div_const", lambda v: v / 4.0, [-2.0, 0.5, 3.0]),
    ("const_pow", lambda v: 2.0 ** v, [-1.5, 0.0, 2.0]),        # c ** x
    ("exp", lambda v: v.exp(), [-2.0, -0.5, 0.0, 1.3, 2.0]),
    ("log", lambda v: v.log(), [0.1, 0.5, 1.0, 3.0]),           # x > 0
    ("tanh", lambda v: v.tanh(), [-2.0, -0.5, 0.0, 0.7, 2.0]),
    ("relu_pos", lambda v: v.relu(), [0.3, 1.0, 2.5]),          # x > 0 branch
    ("relu_neg", lambda v: v.relu(), [-2.0, -0.5]),             # x < 0 branch
    ("sigmoid", lambda v: v.sigmoid(), [-2.0, -0.5, 0.0, 1.0]),
    ("composite", lambda v: (v.exp() + 1.0).log(), [-1.0, 0.0, 2.0]),  # softplus
]

# Flatten to one (id, fn, point) per check for granular reporting.
UNARY_PARAMS = [
    pytest.param(fn, pt, id=f"{name}@{pt}")
    for name, fn, pts in UNARY_CASES
    for pt in pts
]


@pytest.mark.parametrize("fn,x0", UNARY_PARAMS)
def test_unary_gradients(fn: Callable[[Value], Value], x0: float) -> None:
    assert _close(analytic_derivative(fn, x0), numeric_derivative(fn, x0))


# --------------------------------------------------------------------------- #
# Multi-variable / composite expressions                                      #
# --------------------------------------------------------------------------- #
def numeric_grad(fn: Callable[[List[Value]], Value], xs: Sequence[float], h: float = H) -> List[float]:
    """Per-coordinate central-difference gradient of fn at xs."""
    grads: List[float] = []
    for i in range(len(xs)):
        up = [Value(x) for x in xs]
        dn = [Value(x) for x in xs]
        up[i] = Value(xs[i] + h)
        dn[i] = Value(xs[i] - h)
        grads.append((fn(up).data - fn(dn).data) / (2 * h))
    return grads


def analytic_grad(fn: Callable[[List[Value]], Value], xs: Sequence[float]) -> List[float]:
    vs = [Value(x) for x in xs]
    fn(vs).backward()
    return [v.grad for v in vs]


MULTI_CASES = [
    ("add", lambda v: v[0] + v[1], [1.3, -2.1]),
    ("sub", lambda v: v[0] - v[1], [1.3, -2.1]),
    ("mul", lambda v: v[0] * v[1], [1.3, -2.1]),
    ("div", lambda v: v[0] / v[1], [1.3, -2.1]),
    ("pow_value", lambda v: v[0] ** v[1], [1.7, 2.3]),  # base > 0 for d/d(exp)
    ("dot_plus_bias", lambda v: v[0] * v[1] + v[2], [2.0, -3.0, 0.5]),
    ("neuron_tanh", lambda v: (v[0] * v[1] + v[2]).tanh(), [0.5, -1.5, 0.3]),
    ("squared_error", lambda v: (v[0] - v[1]) ** 2, [2.4, -0.8]),
    # Reuse a variable several times -- this exercises gradient *accumulation*
    # (the `+=` in each _backward). dL/dx0 = x1 + 1 here.
    ("reuse", lambda v: v[0] * v[1] + v[0], [1.1, 2.2]),
    ("reuse_square", lambda v: v[0] * v[0], [3.3]),       # dL/dx = 2x
    ("logistic", lambda v: 1.0 / (1.0 + (-(v[0] * v[1])).exp()), [0.6, -1.1]),
    ("mixed", lambda v: (v[0] * v[1]).exp() + (v[0] + v[1]).log() - (v[0] / v[1]).tanh(), [0.7, 1.4]),
]

MULTI_PARAMS = [pytest.param(fn, xs, id=name) for name, fn, xs in MULTI_CASES]


@pytest.mark.parametrize("fn,xs", MULTI_PARAMS)
def test_multivariable_gradients(fn: Callable[[List[Value]], Value], xs: List[float]) -> None:
    analytic = analytic_grad(fn, xs)
    numeric = numeric_grad(fn, xs)
    for g_a, g_n in zip(analytic, numeric):
        assert _close(g_a, g_n), f"analytic={g_a} numeric={g_n}"


# --------------------------------------------------------------------------- #
# End-to-end: gradient-check a whole MLP                                       #
# --------------------------------------------------------------------------- #
def test_mlp_endtoend_gradcheck() -> None:
    """Differentiate a full network loss and finite-difference every parameter.

    This proves backprop is correct end-to-end, not just per-op: the same chain
    rule must thread through every weight and bias of a multi-layer network.
    """
    import random

    rng = random.Random(1)
    model = MLP(3, [4, 4, 1], hidden_nonlin="tanh", rng=rng)
    x = [0.5, -1.0, 2.0]
    target = 0.3

    def loss_value() -> Value:
        out = model(x)
        return (out - target) ** 2

    # Analytic gradients via one backward pass.
    model.zero_grad()
    loss_value().backward()
    analytic = [p.grad for p in model.parameters()]

    # Numerical gradient: nudge each parameter's .data and re-evaluate the loss.
    h = 1e-6
    for i, p in enumerate(model.parameters()):
        original = p.data
        p.data = original + h
        loss_plus = loss_value().data
        p.data = original - h
        loss_minus = loss_value().data
        p.data = original
        numeric = (loss_plus - loss_minus) / (2 * h)
        assert _close(analytic[i], numeric), f"param {i}: analytic={analytic[i]} numeric={numeric}"
