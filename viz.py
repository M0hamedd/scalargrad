"""viz.py -- render a Value's computational graph as an image with Graphviz.

Given any :class:`engine.Value`, :func:`render_graph` walks its graph and draws
each node as a record showing the stored ``data`` and (after a backward pass) its
``grad``. Operations are drawn as small ellipses between the value nodes, so the
picture reads left-to-right as "inputs -> operations -> output".

Requires the ``graphviz`` Python package *and* the Graphviz system binaries (the
``dot`` executable). See the README for install instructions.

Run ``python viz.py`` to render the README's worked example to
``images/graph_example.png``.
"""
from __future__ import annotations

from typing import Set, Tuple

from graphviz import Digraph

from engine import Value

Edge = Tuple[Value, Value]


def trace(root: Value) -> Tuple[Set[Value], Set[Edge]]:
    """Return all (nodes, edges) reachable from ``root`` by following children.

    Each edge is a ``(child, parent)`` pair, i.e. it points in the *forward*
    direction of computation.
    """
    nodes: Set[Value] = set()
    edges: Set[Edge] = set()

    def build(v: Value) -> None:
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges


def draw_dot(root: Value, *, rankdir: str = "LR", fmt: str = "svg") -> Digraph:
    """Build a :class:`graphviz.Digraph` of the graph rooted at ``root``.

    Args:
        root: The output node whose graph should be drawn.
        rankdir: Layout direction, ``"LR"`` (left-to-right) or ``"TB"`` (top-down).
        fmt: Output format passed to Graphviz, e.g. ``"png"`` or ``"svg"``.

    Returns:
        A ``Digraph`` you can ``.render(...)`` or display inline in a notebook.
    """
    if rankdir not in ("LR", "TB"):
        raise ValueError("rankdir must be 'LR' or 'TB'")

    dot = Digraph(format=fmt, graph_attr={"rankdir": rankdir})
    nodes, edges = trace(root)

    for n in nodes:
        uid = str(id(n))
        # A record node showing the value's label (if any), data and grad.
        if n.label:
            label = f"{{ {n.label} | data {n.data:.4f} | grad {n.grad:.4f} }}"
        else:
            label = f"{{ data {n.data:.4f} | grad {n.grad:.4f} }}"
        dot.node(name=uid, label=label, shape="record")
        if n._op:
            # Draw the operation that produced n as its own little node.
            dot.node(name=uid + n._op, label=n._op)
            dot.edge(uid + n._op, uid)

    for child, parent in edges:
        # Connect each child value to the parent's operation node.
        dot.edge(str(id(child)), str(id(parent)) + parent._op)

    return dot


def render_graph(
    root: Value,
    filename: str = "graph",
    directory: str = "images",
    fmt: str = "png",
    rankdir: str = "LR",
    cleanup: bool = True,
) -> str:
    """Render ``root``'s graph to an image file and return its path.

    Args:
        root: The output node to draw.
        filename: Output file name without extension.
        directory: Directory to write into (created if missing).
        fmt: Image format, e.g. ``"png"`` or ``"svg"``.
        rankdir: Layout direction, ``"LR"`` or ``"TB"``.
        cleanup: If true, delete the intermediate Graphviz source file.

    Raises:
        RuntimeError: If the Graphviz ``dot`` executable is not installed.
    """
    dot = draw_dot(root, rankdir=rankdir, fmt=fmt)
    try:
        return dot.render(filename=filename, directory=directory, cleanup=cleanup)
    except Exception as exc:  # graphviz.ExecutableNotFound and friends
        raise RuntimeError(
            "Failed to render graph. Is the Graphviz *system* binary installed "
            "and on PATH? The 'graphviz' pip package is only a wrapper around the "
            "'dot' executable. Install it from https://graphviz.org/download/ "
            "(e.g. `winget install Graphviz.Graphviz`, `brew install graphviz`, "
            "or `apt-get install graphviz`)."
        ) from exc


if __name__ == "__main__":
    # Render the README's worked example: L = (a * b + c) * f.
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    f = Value(-2.0, label="f")
    e = a * b
    e.label = "e"
    d = e + c
    d.label = "d"
    L = d * f
    L.label = "L"
    L.backward()
    out_path = render_graph(L, filename="graph_example", fmt="png")
    print(f"Wrote computational-graph image to {out_path}")
