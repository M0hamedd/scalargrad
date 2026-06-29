"""nn.py -- a minimal neural-network library built on the autograd engine.

Everything here is just bookkeeping around :class:`engine.Value`. A
:class:`Neuron` holds a list of weight ``Value`` s and a bias ``Value`` and
computes ``activation(w . x + b)``. A :class:`Layer` is a list of neurons, and an
:class:`MLP` is a list of layers. Because every parameter is a ``Value``, the
forward pass automatically records the computational graph, and a single
``loss.backward()`` differentiates the whole network.

The :class:`Module` base class provides :meth:`Module.parameters` (used by the
optimizers) and :meth:`Module.zero_grad`.
"""
from __future__ import annotations

import random
from typing import List, Literal, Optional, Sequence, Union

from engine import Value

Nonlinearity = Literal["tanh", "relu", "linear"]
# A network input may be raw numbers or upstream Values.
InputVec = Sequence[Union[Value, float, int]]


class Module:
    """Base class for objects that own trainable :class:`Value` parameters."""

    def parameters(self) -> List[Value]:
        """Return a flat list of this module's trainable parameters."""
        return []

    def zero_grad(self) -> None:
        """Reset every parameter's gradient to zero.

        Call this before each ``backward`` pass; gradients *accumulate* in the
        engine, so without zeroing they would sum across optimization steps.
        """
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """A single neuron computing ``f(w . x + b)``.

    Args:
        nin: Number of inputs (fan-in).
        nonlin: Activation -- ``"tanh"``, ``"relu"`` or ``"linear"``.
        rng: Optional :class:`random.Random` for reproducible initialization;
            defaults to the global :mod:`random` module.
    """

    def __init__(
        self,
        nin: int,
        nonlin: Nonlinearity = "tanh",
        rng: Optional[random.Random] = None,
    ) -> None:
        generator = rng if rng is not None else random
        # Fan-in scaled uniform init keeps pre-activations ~O(1) so tanh/relu
        # start in their responsive region rather than saturated.
        scale = nin ** -0.5 if nin > 0 else 1.0
        self.w: List[Value] = [Value(generator.uniform(-1.0, 1.0) * scale) for _ in range(nin)]
        self.b: Value = Value(0.0)
        self.nonlin: Nonlinearity = nonlin

    def __call__(self, x: InputVec) -> Value:
        # w . x + b, accumulated starting from the bias so the sum stays a Value.
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.nonlin == "tanh":
            return act.tanh()
        if self.nonlin == "relu":
            return act.relu()
        if self.nonlin == "linear":
            return act
        raise ValueError(f"unknown nonlinearity: {self.nonlin!r}")

    def parameters(self) -> List[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"{self.nonlin.capitalize()}Neuron(nin={len(self.w)})"


class Layer(Module):
    """A fully-connected layer: ``nout`` independent neurons over the same input."""

    def __init__(
        self,
        nin: int,
        nout: int,
        nonlin: Nonlinearity = "tanh",
        rng: Optional[random.Random] = None,
    ) -> None:
        self.neurons: List[Neuron] = [Neuron(nin, nonlin, rng) for _ in range(nout)]

    def __call__(self, x: InputVec) -> Union[Value, List[Value]]:
        out = [n(x) for n in self.neurons]
        # Collapse a width-1 layer to a scalar for ergonomic single-output nets.
        return out[0] if len(out) == 1 else out

    def parameters(self) -> List[Value]:
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self) -> str:
        return f"Layer(of [{', '.join(repr(n) for n in self.neurons)}])"


class MLP(Module):
    """A multi-layer perceptron.

    Args:
        nin: Number of inputs.
        nouts: Width of each layer, e.g. ``[16, 16, 1]`` for two hidden layers of
            width 16 and a scalar output.
        hidden_nonlin: Activation for the hidden layers.
        out_nonlin: Activation for the final layer. Defaults to ``"linear"`` so a
            loss function (e.g. sigmoid + cross-entropy, or hinge) can be applied
            to the raw logit.
        rng: Optional :class:`random.Random` for reproducible initialization.
    """

    def __init__(
        self,
        nin: int,
        nouts: Sequence[int],
        hidden_nonlin: Nonlinearity = "tanh",
        out_nonlin: Nonlinearity = "linear",
        rng: Optional[random.Random] = None,
    ) -> None:
        sizes = [nin] + list(nouts)
        self.layers: List[Layer] = []
        for i in range(len(nouts)):
            is_last = i == len(nouts) - 1
            nonlin = out_nonlin if is_last else hidden_nonlin
            self.layers.append(Layer(sizes[i], sizes[i + 1], nonlin, rng))

    def __call__(self, x: InputVec) -> Union[Value, List[Value]]:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP(of [{', '.join(repr(layer) for layer in self.layers)}])"
