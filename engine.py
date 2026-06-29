"""engine.py -- a tiny reverse-mode automatic differentiation engine.

This module implements :class:`Value`, a scalar node in a dynamically-built
computational graph. Every arithmetic operation on ``Value`` objects creates a
new node that remembers

1. the operands it was computed from (its *children*), and
2. a closure that knows how to push gradients from the output back to those
   operands -- the operation's *local derivative*.

Calling :meth:`Value.backward` on any node runs reverse-mode autodiff (a.k.a.
backpropagation): it walks the graph once in reverse topological order, applying
the chain rule at every node.

No external libraries are used for the gradient logic -- only Python's ``math``.

Example:
    >>> from engine import Value
    >>> a = Value(2.0)
    >>> b = Value(-3.0)
    >>> c = Value(10.0)
    >>> L = a * b + c
    >>> L.backward()
    >>> a.grad, b.grad, c.grad   # dL/da = b, dL/db = a, dL/dc = 1
    (-3.0, 2.0, 1.0)
"""
from __future__ import annotations

import math
from typing import Callable, Set, Tuple, Union

Number = Union[int, float]


class Value:
    """A scalar value and its node in the autograd graph.

    A ``Value`` wraps a single number and participates in a computational graph.
    Operators (``+ - * / ** -`` and the methods :meth:`exp`, :meth:`log`,
    :meth:`tanh`, :meth:`relu`, :meth:`sigmoid`) return new ``Value`` nodes whose
    ``_backward`` closures encode the local derivative of that operation. The
    public entry point is :meth:`backward`.

    Identity semantics are deliberately left at Python's default: ``Value`` is
    hashed and compared *by object identity* so that nodes can live in the
    ``set`` used during the topological sort. (We never override ``__eq__``.)

    Attributes:
        data: The scalar value held by this node, stored as a ``float``.
        grad: The partial derivative ``d(output)/d(self)`` accumulated during a
            backward pass. It stays ``0.0`` until a gradient flows into the node.
    """

    __slots__ = ("data", "grad", "_backward", "_prev", "_op", "label")

    def __init__(
        self,
        data: Number,
        _children: Tuple["Value", ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0
        # Closure that propagates this node's gradient to its children. The
        # default no-op is correct for leaves, which have no children.
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Value"] = set(_children)
        self._op: str = _op       # symbol of the op that produced this node
        self.label: str = label   # optional human-readable name (used by viz.py)

    # ------------------------------------------------------------------ #
    # Binary operators                                                   #
    # ------------------------------------------------------------------ #
    def __add__(self, other: Union["Value", Number]) -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # out = self + other  ->  d(out)/d(self) = d(out)/d(other) = 1.
            # The chain rule multiplies the local derivative by out.grad, and we
            # *accumulate* (+=) because a node may feed into several parents.
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Union["Value", Number]) -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # out = self * other -> d(out)/d(self) = other, d(out)/d(other) = self.
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other: Union["Value", Number]) -> "Value":
        """Raise to a power.

        The common case is a *constant* exponent ``a ** k`` with derivative
        ``k * a ** (k - 1)``. For completeness a ``Value`` exponent is also
        supported using the general rule

            d/da (a ** b) = b * a ** (b - 1)
            d/db (a ** b) = a ** b * ln(a)        (valid only for a > 0).
        """
        if isinstance(other, Value):
            out = Value(self.data ** other.data, (self, other), "**")

            def _backward() -> None:
                self.grad += (other.data * self.data ** (other.data - 1)) * out.grad
                if self.data > 0.0:  # ln is defined only for a positive base
                    other.grad += (out.data * math.log(self.data)) * out.grad

            out._backward = _backward
            return out

        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward() -> None:
            self.grad += (other * self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Union["Value", Number]) -> "Value":
        # a / b is expressed as a * b**-1 so it reuses __mul__ and __pow__.
        return self * other ** -1

    def __sub__(self, other: Union["Value", Number]) -> "Value":
        return self + (-other)

    # ------------------------------------------------------------------ #
    # Unary operators                                                    #
    # ------------------------------------------------------------------ #
    def __neg__(self) -> "Value":
        return self * -1

    # ------------------------------------------------------------------ #
    # Reflected operators -- enable ``2 + x``, ``2 * x``, ``2 - x`` ...   #
    # ------------------------------------------------------------------ #
    def __radd__(self, other: Number) -> "Value":  # other + self
        return self + other

    def __rmul__(self, other: Number) -> "Value":  # other * self
        return self * other

    def __rsub__(self, other: Number) -> "Value":  # other - self
        return (-self) + other

    def __rtruediv__(self, other: Number) -> "Value":  # other / self
        return other * self ** -1

    def __rpow__(self, other: Number) -> "Value":  # other ** self
        other = other if isinstance(other, Value) else Value(other)
        return other ** self

    # ------------------------------------------------------------------ #
    # Nonlinearities / transcendental functions                          #
    # ------------------------------------------------------------------ #
    def exp(self) -> "Value":
        """Element-wise exponential ``e ** x``."""
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            # d/dx e^x = e^x, which is exactly out.data.
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> "Value":
        """Natural logarithm ``ln(x)``. Domain: ``data > 0``."""
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            # d/dx ln(x) = 1 / x.
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        """Hyperbolic tangent, a smooth squashing nonlinearity in (-1, 1)."""
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d/dx tanh(x) = 1 - tanh(x)^2.
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        """Rectified linear unit ``max(0, x)``."""
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward() -> None:
            # d/dx relu(x) = 1 if x > 0 else 0 (sub-gradient 0 chosen at x = 0).
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> "Value":
        """Logistic sigmoid ``1 / (1 + e^-x)``.

        Implemented via ``tanh`` for numerical stability,
        ``sigmoid(x) = 0.5 * (1 + tanh(x / 2))``. Because it is composed from
        primitives, it differentiates through the graph automatically -- no
        dedicated backward closure is required.
        """
        return (self * 0.5).tanh() * 0.5 + 0.5

    # ------------------------------------------------------------------ #
    # Reverse-mode autodiff                                              #
    # ------------------------------------------------------------------ #
    def backward(self) -> None:
        """Run backpropagation from this node, filling ``.grad`` on every node.

        The algorithm has three steps:

        1. **Topological sort.** A depth-first traversal builds an ordering in
           which every node appears *after* all of its children. This guarantees
           that when we later process a node, every parent that contributes to
           its gradient has already been processed.
        2. **Seed.** Set ``self.grad = 1`` because ``d(self)/d(self) = 1``.
        3. **Reverse pass.** Walk the ordering in reverse, calling each node's
           ``_backward`` so its gradient flows into its children via the chain
           rule. Gradients accumulate, correctly summing the contributions of
           nodes used more than once.

        Note:
            ``.grad`` accumulates, so zero the gradients (see
            :meth:`nn.Module.zero_grad`) between independent backward passes.
            The traversal is recursive; extremely deep graphs may need a raised
            ``sys.setrecursionlimit`` (see the README's "Limitations").
        """
        topo: list[Value] = []
        visited: Set[Value] = set()

        def build_topo(node: "Value") -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)  # appended only after all children -> post-order

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    # ------------------------------------------------------------------ #
    # Dunder niceties                                                    #
    # ------------------------------------------------------------------ #
    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"
