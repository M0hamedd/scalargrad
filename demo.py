"""demo.py -- train an MLP on the two-moons dataset with our autograd engine.

Run ``python demo.py``. It will:

1. generate a noisy two-moons dataset (numpy is used *only* for data + plotting),
2. train an :class:`nn.MLP` binary classifier with our from-scratch
   :class:`optim.Adam`, using a numerically stable binary-cross-entropy loss,
3. print the training loss/accuracy going down, and
4. save a loss curve and a decision-boundary plot to ``images/``.

The gradient logic lives entirely in :mod:`engine`; numpy never touches it.
"""
from __future__ import annotations

import math
import os
import random
import sys
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend: render straight to files
import matplotlib.pyplot as plt
import numpy as np

from engine import Value
from nn import MLP
from optim import Adam

# Deep graphs (full-batch loss over many points + L2 over all params) make the
# recursive topological sort in Value.backward go fairly deep; give it room.
sys.setrecursionlimit(100_000)

IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")

# ---- Hyperparameters (tweak freely) --------------------------------------- #
SEED = 42
N_SAMPLES = 150
NOISE = 0.15
HIDDEN = [16, 16]
EPOCHS = 60
LEARNING_RATE = 0.05
L2 = 1e-4


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #
def make_moons(n_samples: int, noise: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate the classic two interleaving half-circles ("moons").

    Reimplemented here (rather than importing scikit-learn) to keep dependencies
    minimal. Returns ``X`` of shape ``(n_samples, 2)`` and labels ``y`` in {0, 1}.
    """
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out

    theta_out = np.linspace(0, np.pi, n_out)
    outer = np.stack([np.cos(theta_out), np.sin(theta_out)], axis=1)

    theta_in = np.linspace(0, np.pi, n_in)
    inner = np.stack([1.0 - np.cos(theta_in), 0.5 - np.sin(theta_in)], axis=1)

    X = np.vstack([outer, inner])
    X += rng.normal(scale=noise, size=X.shape)
    y = np.concatenate([np.zeros(n_out), np.ones(n_in)]).astype(int)
    return X, y


def standardize(X: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance per feature -- helps optimization converge."""
    return (X - X.mean(axis=0)) / X.std(axis=0)


# --------------------------------------------------------------------------- #
# Loss                                                                        #
# --------------------------------------------------------------------------- #
def bce_with_logits(logit: Value, target: float) -> Value:
    """Numerically stable binary cross-entropy directly from a logit.

    Using the identity ``BCE(z, y) = softplus(z) - y * z`` avoids forming a
    probability and then taking its log (which would risk ``log(0)``). Here
    ``softplus(z) = log(1 + e^z)`` is always >= 0, so the log is always defined.
    For the moderate logits in this demo, ``e^z`` never overflows.
    """
    softplus = (1.0 + logit.exp()).log()
    return softplus - target * logit


def total_loss(model: MLP, X: np.ndarray, y: np.ndarray) -> Value:
    """Mean BCE over the dataset plus an L2 penalty on the weights."""
    data_loss = sum(
        (bce_with_logits(model([float(xi[0]), float(xi[1])]), float(yi)) for xi, yi in zip(X, y)),
        Value(0.0),
    )
    data_loss = data_loss * (1.0 / len(y))
    reg = sum((p * p for p in model.parameters()), Value(0.0))
    return data_loss + L2 * reg


def accuracy(model: MLP, X: np.ndarray, y: np.ndarray) -> float:
    """Fraction correctly classified (logit > 0  <=>  P(class 1) > 0.5)."""
    correct = 0
    for xi, yi in zip(X, y):
        logit = model([float(xi[0]), float(xi[1])]).data
        correct += int((logit > 0.0) == bool(yi))
    return correct / len(y)


# --------------------------------------------------------------------------- #
# Plotting                                                                     #
# --------------------------------------------------------------------------- #
def plot_loss_curve(losses: List[float], path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(losses) + 1), losses, color="#2563eb", lw=2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (BCE + L2)")
    ax.set_title("Training loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_decision_boundary(model: MLP, X: np.ndarray, y: np.ndarray, path: str, res: int = 60) -> None:
    pad = 0.5
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, res), np.linspace(y_min, y_max, res))

    # Forward every grid point through the net; convert logit -> probability.
    probs = np.empty(xx.shape)
    for i in range(res):
        for j in range(res):
            logit = model([float(xx[i, j]), float(yy[i, j])]).data
            probs[i, j] = 1.0 / (1.0 + math.exp(-logit))

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.75)
    ax.contour(xx, yy, probs, levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#b91c1c", s=22, edgecolors="k", linewidths=0.4, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#1d4ed8", s=22, edgecolors="k", linewidths=0.4, label="class 1")
    ax.set_xlabel("x1 (standardized)")
    ax.set_ylabel("x2 (standardized)")
    ax.set_title("Learned decision boundary")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Training                                                                     #
# --------------------------------------------------------------------------- #
def main() -> None:
    os.makedirs(IMAGES_DIR, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)

    X, y = make_moons(N_SAMPLES, NOISE, SEED)
    X = standardize(X)

    rng = random.Random(SEED)
    model = MLP(2, HIDDEN + [1], hidden_nonlin="tanh", rng=rng)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"Model: {model}")
    print(f"Parameters: {len(model.parameters())}\n")

    losses: List[float] = []
    for epoch in range(1, EPOCHS + 1):
        loss = total_loss(model, X, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.data)
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:3d} | loss {loss.data:.4f} | accuracy {accuracy(model, X, y):.3f}")

    print(f"\nFinal accuracy: {accuracy(model, X, y):.3f}")

    loss_path = os.path.join(IMAGES_DIR, "loss_curve.png")
    boundary_path = os.path.join(IMAGES_DIR, "decision_boundary.png")
    plot_loss_curve(losses, loss_path)
    plot_decision_boundary(model, X, y, boundary_path)
    print(f"Saved {os.path.relpath(loss_path)}")
    print(f"Saved {os.path.relpath(boundary_path)}")


if __name__ == "__main__":
    main()
