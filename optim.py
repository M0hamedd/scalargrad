"""optim.py -- gradient-based optimizers implemented from scratch.

Both optimizers operate on a flat list of :class:`engine.Value` parameters.
After a backward pass has populated each parameter's ``.grad``, calling
:meth:`Optimizer.step` updates each parameter's ``.data`` in place. They mirror
the semantics of ``torch.optim.SGD`` and ``torch.optim.Adam`` (with L2
``weight_decay`` folded into the gradient), so results can be cross-checked.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from engine import Value


class Optimizer:
    """Base class holding the parameter list and the shared ``zero_grad``."""

    def __init__(self, params: Sequence[Value]) -> None:
        # Materialize to a list: parameters() returns a fresh generator/list and
        # the optimizer must hold the *same* Value objects across steps.
        self.params: List[Value] = list(params)

    def zero_grad(self) -> None:
        """Reset all parameter gradients to zero."""
        for p in self.params:
            p.grad = 0.0

    def step(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and weight decay.

    The update for parameter ``p`` with gradient ``g`` is::

        g  <- g + weight_decay * p                  # L2 regularization
        v  <- momentum * v + g                      # velocity (if momentum > 0)
        p  <- p - lr * v

    Args:
        params: Iterable of :class:`Value` parameters to optimize.
        lr: Learning rate.
        momentum: Heavy-ball momentum coefficient in ``[0, 1)``. ``0`` disables it.
        weight_decay: L2 penalty coefficient added to the gradient.
    """

    def __init__(
        self,
        params: Sequence[Value],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity: List[float] = [0.0 for _ in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay:
                g += self.weight_decay * p.data
            if self.momentum:
                self.velocity[i] = self.momentum * self.velocity[i] + g
                g = self.velocity[i]
            p.data -= self.lr * g


class Adam(Optimizer):
    """Adam: adaptive moment estimation (Kingma & Ba, 2015).

    Adam keeps two exponential moving averages per parameter: ``m`` of the
    gradient (1st moment) and ``v`` of its square (2nd moment). Because both are
    initialized at zero they are biased toward zero early on, so each is
    bias-corrected before use. The update is::

        g    <- g + weight_decay * p
        m    <- b1 * m + (1 - b1) * g
        v    <- b2 * v + (1 - b2) * g^2
        m^   <- m / (1 - b1^t)                       # bias correction
        v^   <- v / (1 - b2^t)
        p    <- p - lr * m^ / (sqrt(v^) + eps)

    Dividing by ``sqrt(v^)`` gives each parameter its own effective step size,
    which is what makes Adam robust to badly-scaled gradients.

    Args:
        params: Iterable of :class:`Value` parameters to optimize.
        lr: Learning rate (step size).
        betas: Decay rates ``(b1, b2)`` for the 1st and 2nd moment estimates.
        eps: Small constant added to the denominator for numerical stability.
        weight_decay: L2 penalty coefficient added to the gradient.
    """

    def __init__(
        self,
        params: Sequence[Value],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m: List[float] = [0.0 for _ in self.params]  # 1st moment
        self.v: List[float] = [0.0 for _ in self.params]  # 2nd moment
        self.t: int = 0                                    # timestep

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay:
                g += self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
