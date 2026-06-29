# scalargrad

A reverse-mode **automatic differentiation engine** and a small **neural-network
library**, built from scratch in pure Python to make backpropagation completely
transparent.

Every number is a node in a computational graph. Every operation records how to
push gradients backward through itself. Calling `.backward()` on any expression
runs the same algorithm that trains every modern neural network — and here you
can read all of it in ~200 lines of dependency-free Python.

```python
from engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
L = a * b + c          # build the graph
L.backward()           # reverse-mode autodiff
print(a.grad, b.grad)  # dL/da = b = -3.0,  dL/db = a = 2.0
```

> **No autodiff/ML libraries are used for the gradient logic** — only Python's
> `math`. `numpy` appears solely for the demo's data and plotting; `torch`
> appears solely in the test suite as an independent correctness oracle.

---

## Highlights

- **`engine.py`** — a scalar `Value` type implementing reverse-mode autodiff:
  `+ - * / ** ` and unary negation, plus `exp`, `log`, `tanh`, `relu` (and a
  bonus stable `sigmoid`), each with its own local derivative. Full operator
  overloading including the reflected forms (`2 * x`, `2 ** x`, `1 / x`).
- **`nn.py`** — `Neuron`, `Layer`, `MLP` built on `Value`, with `parameters()`
  and `zero_grad()`.
- **`optim.py`** — `SGD` (with momentum + weight decay) and **`Adam`**, both
  implemented from scratch.
- **`viz.py`** — render the computational graph of *any* expression to an image
  with Graphviz, annotated with each node's value **and** gradient.
- **`tests/`** — for **every** operation, the analytic gradient is checked
  against a **numerical finite-difference** gradient. A second suite cross-checks
  composite expressions (and the Adam optimizer) against **PyTorch**.
- **`demo.py`** — trains an MLP to classify the two-moons dataset, prints the
  loss going down, and saves a loss curve and a decision-boundary plot.

---

## Quickstart

```bash
# 1. (optional) create a virtual environment
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate

# 2. install runtime deps (the engine itself needs none of these)
pip install -r requirements.txt

# 3. train the demo classifier -> writes images/loss_curve.png + images/decision_boundary.png
python demo.py

# 4. render a computational graph -> writes images/graph_example.png
python viz.py

# 5. run the correctness suite (gradient checks). Add torch for the oracle tests:
pip install -r requirements-dev.txt
pytest -q
```

`viz.py` needs the **Graphviz system binary** (the `dot` executable) in addition
to the `graphviz` pip package:
`winget install Graphviz.Graphviz` (Windows) ·
`brew install graphviz` (macOS) · `apt-get install graphviz` (Debian/Ubuntu).

---

## Repository layout

```
scalargrad/
├── engine.py                  # the autograd core: the Value class + backward()
├── nn.py                      # Neuron / Layer / MLP
├── optim.py                   # SGD and Adam
├── viz.py                     # Graphviz computational-graph renderer
├── demo.py                    # two-moons training demo (+ plots)
├── tests/
│   ├── test_gradcheck.py      # analytic vs. finite-difference gradients
│   └── test_pytorch_oracle.py # analytic vs. PyTorch (dev-only)
├── images/                    # generated figures (committed for the README)
├── requirements.txt           # numpy, matplotlib, graphviz  (demo + viz only)
├── requirements-dev.txt       # pytest, torch                (tests only)
└── README.md
```

---

## How reverse-mode autodiff works

### 1. The computational graph

Any expression decomposes into a **directed acyclic graph** of elementary
operations. Leaves are inputs and parameters; internal nodes are intermediate
results; the root is the output (for training, the scalar loss). Edges point in
the direction of computation, from operands to result.

When you write `L = a * b + c`, Python's operator overloading builds that graph
node by node. Each `Value` stores its `data`, the set of children it was computed
from (`_prev`), the operation that produced it (`_op`), and — crucially — a
closure `_backward` that knows the operation's **local derivative**.

### 2. Local derivatives

Each elementary operation has a known derivative with respect to each input. This
is the entire "calculus" content of the engine:

| operation | forward | local derivative(s) |
|-----------|---------|---------------------|
| `a + b`   | $a + b$ | $\partial/\partial a = 1,\quad \partial/\partial b = 1$ |
| `a * b`   | $a \cdot b$ | $\partial/\partial a = b,\quad \partial/\partial b = a$ |
| `a ** k`  | $a^{k}$ | $k\,a^{k-1}$ |
| `-a`      | $-a$ | $-1$ |
| `a.exp()` | $e^{a}$ | $e^{a}$ |
| `a.log()` | $\ln a$ | $1/a$ |
| `a.tanh()`| $\tanh a$ | $1 - \tanh^{2} a$ |
| `a.relu()`| $\max(0, a)$ | $1$ if $a > 0$ else $0$ |

In code, each operation wires up its derivative as a closure (here, multiply):

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")
    def _backward():
        self.grad  += other.data * out.grad   # d(out)/d(self)  = other
        other.grad += self.data  * out.grad   # d(out)/d(other) = self
    out._backward = _backward
    return out
```

### 3. The chain rule (and why we accumulate)

The chain rule says that to differentiate a composition, you multiply derivatives
along the path: $\frac{dL}{dx} = \frac{dL}{dg}\frac{dg}{dx}$. In a graph a node
$v$ can influence the output $L$ through **several** parents, so the *multivariate*
chain rule **sums** over all of them:

$$\frac{\partial L}{\partial v} \;=\; \sum_{p \,\in\, \text{parents}(v)} \frac{\partial L}{\partial p}\,\cdot\,\frac{\partial p}{\partial v}.$$

That sum is exactly why every `_backward` uses `+=` instead of `=`: each parent,
when processed, *adds* its contribution into the child's `grad`. A node reused
twice (e.g. `x * x`) correctly receives both contributions.

### 4. Why reverse topological order

We seed the output with $\partial L/\partial L = 1$ and then want $\partial
L/\partial v$ for every node. Looking at the sum above, to compute a child's
gradient we first need the gradients of **all its parents**. A **topological
sort** orders the graph so that every node comes after its children; walking it
**in reverse** therefore visits every parent before its children — exactly the
order that makes the chain-rule sum available when we need it.

```python
def backward(self):
    topo, visited = [], set()
    def build_topo(node):
        if node not in visited:
            visited.add(node)
            for child in node._prev:
                build_topo(child)
            topo.append(node)          # node added after its children (post-order)
    build_topo(self)

    self.grad = 1.0                    # seed: dL/dL = 1
    for node in reversed(topo):        # parents before children
        node._backward()               # push each node's grad to its children
```

**Why reverse mode at all?** Forward-mode AD propagates derivatives input→output,
computing $\partial(\text{everything})/\partial(\text{one input})$ per pass — so a
gradient with respect to $n$ inputs costs $n$ passes. Reverse mode propagates
output→input, computing $\partial(\text{one output})/\partial(\text{everything})$
in a **single** pass. Neural nets have one scalar loss and *millions* of
parameters ($n$ enormous), so reverse mode — one backward pass at roughly the cost
of the forward pass — is the only practical choice. Backpropagation *is*
reverse-mode autodiff.

---

## A fully worked example

Take

$$e = a\cdot b,\qquad d = e + c,\qquad L = d \cdot f,$$

with $a=2,\; b=-3,\; c=10,\; f=-2$.

**Forward pass.** $e = (2)(-3) = -6$, then $d = -6 + 10 = 4$, then
$L = (4)(-2) = -8$.

**Backward pass, by hand.** Seed $\dfrac{\partial L}{\partial L} = 1$ and apply the
local derivatives, walking backward:

$$L = d\cdot f \;\Rightarrow\; \frac{\partial L}{\partial d} = f = -2,\qquad \frac{\partial L}{\partial f} = d = 4$$

$$d = e + c \;\Rightarrow\; \frac{\partial L}{\partial e} = \frac{\partial L}{\partial d}\cdot 1 = -2,\qquad \frac{\partial L}{\partial c} = \frac{\partial L}{\partial d}\cdot 1 = -2$$

$$e = a\cdot b \;\Rightarrow\; \frac{\partial L}{\partial a} = \frac{\partial L}{\partial e}\cdot b = (-2)(-3) = 6,\qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial e}\cdot a = (-2)(2) = -4$$

**Matching code output.**

```python
from engine import Value

a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
e = a * b
d = e + c
L = d * f
L.backward()

# a.grad =  6.0   b.grad = -4.0   c.grad = -2.0
# f.grad =  4.0   e.grad = -2.0   d.grad = -2.0   (L = -8.0)
```

Every gradient matches the hand derivation. Rendering the same graph with
`viz.py` shows each node's `data` and `grad` (run `python viz.py`):

![Computational graph of the worked example](images/graph_example.png)

Read it left-to-right: inputs `a, b` flow into `*` to make `e`; `e` and `c` flow
into `+` to make `d`; `d` and `f` flow into `*` to make the output `L`. The
gradients shown were filled in by a single `L.backward()`.

---

## The neural-network library

With a working `Value`, a neural net is just bookkeeping — there is no separate
backprop code, because the loss is *itself* a `Value` whose `.backward()`
differentiates the entire network:

```python
from nn import MLP
from optim import Adam

model = MLP(2, [16, 16, 1], hidden_nonlin="tanh")   # 2 inputs -> 16 -> 16 -> 1 logit
opt = Adam(model.parameters(), lr=0.05)

logit = model([x1, x2])        # forward pass records the graph
loss  = bce_with_logits(logit, target)
opt.zero_grad()
loss.backward()                # gradients flow into every weight & bias
opt.step()                     # update parameters in place
```

- **`Neuron`** holds weight `Value`s and a bias `Value`, computes
  $f(\mathbf{w}\cdot\mathbf{x} + b)$ with a `tanh`/`relu`/`linear` activation, and
  uses fan-in-scaled initialization so activations start in their responsive
  region.
- **`Layer`** is a list of neurons over a shared input.
- **`MLP`** chains layers (hidden layers nonlinear, output linear by default so a
  loss such as sigmoid-cross-entropy or hinge can be applied to the raw logit).

### Optimizers

**SGD** with optional momentum and L2 weight decay:

$$v \leftarrow \mu\,v + g,\qquad \theta \leftarrow \theta - \eta\,v.$$

**Adam** keeps bias-corrected first and second moment estimates of the gradient,
giving every parameter its own adaptive step size:

$$m \leftarrow \beta_1 m + (1-\beta_1)g,\qquad v \leftarrow \beta_2 v + (1-\beta_2)g^2,$$

$$\hat m = \frac{m}{1-\beta_1^{t}},\qquad \hat v = \frac{v}{1-\beta_2^{t}},\qquad \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}.$$

The implementation matches `torch.optim.Adam` **step for step to ~1e-9** (see the
oracle test).

---

## The demo: classifying two moons

`python demo.py` builds a noisy two-moons dataset (generated with numpy, *not*
scikit-learn), standardizes it, and trains a `MLP(2, [16, 16, 1])` with Adam and a
numerically stable binary-cross-entropy loss. Typical output:

```
epoch   1 | loss 0.6364 | accuracy 0.880
epoch  20 | loss 0.2029 | accuracy 0.953
epoch  40 | loss 0.0285 | accuracy 1.000
epoch  60 | loss 0.0194 | accuracy 1.000

Final accuracy: 1.000
```

| training loss | learned decision boundary |
|:---:|:---:|
| ![loss curve](images/loss_curve.png) | ![decision boundary](images/decision_boundary.png) |

The loss falls smoothly to convergence and the network carves out the
characteristic curved boundary that separates the two interleaving moons —
something a linear classifier cannot do.

---

## Testing: how we *prove* the gradients are correct

Correctness is the whole point, so it is checked two independent ways.

### Finite-difference gradient checking (`test_gradcheck.py`)

The definition of a derivative gives a model-free way to estimate any gradient:
nudge an input by a tiny $h$ and measure how the output changes. The **central
difference**

$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}\qquad(\text{error } \mathcal{O}(h^2))$$

is accurate to roughly $10^{-9}$ at $h=10^{-6}$. For **every** operation — and for
composite expressions, gradient *accumulation* (reused variables), and a **whole
MLP** — the test asserts that the analytic gradient from `.backward()` matches
this numerical estimate. This is precisely how `torch.autograd.gradcheck` works,
reimplemented here from scratch.

### PyTorch oracle (`test_pytorch_oracle.py`)

As a second, independent check, the same expressions are built with `torch`
tensors; both engines run `.backward()`; the forward values and input gradients
must agree to ~$10^{-6}$. PyTorch is a **dev-only** dependency, imported lazily so
the suite skips these tests cleanly when it is absent — the engine never depends
on it.

```bash
pytest -q          # 80+ gradient checks + the PyTorch oracle
```

---

## Limitations

- **Scalar, not tensor.** Each number is its own Python object, so this is
  pedagogically clear but slow — fine for the demo, not for real workloads. See
  *Extensions* below.
- **Recursive topological sort.** Very deep graphs can hit Python's recursion
  limit; `demo.py` raises it with `sys.setrecursionlimit`. An explicit stack would
  remove the limit at some cost to readability.
- **No graph reuse / `no_grad` mode.** Every forward pass builds a fresh graph,
  even at inference time.

---

## Extensions: vectorizing to tensors

The graph machinery here is already the hard part; turning this into a minimal
PyTorch would change the *payloads*, not the algorithm:

- **Wrap an array, not a scalar.** Let `Value.data` and `Value.grad` be numpy
  arrays of identical shape. `backward()`, the topological sort, and the `+=`
  accumulation are **completely unchanged**.
- **Backward = vector-Jacobian products.** Each op's closure becomes an array
  operation instead of a scalar multiply. For a matmul $C = A B$:
  $\;\bar A = \bar C\,B^{\mathsf T}$ and $\bar B = A^{\mathsf T}\bar C$, where
  $\bar X$ denotes $\partial L/\partial X$.
- **Broadcasting.** When an operand is broadcast during the forward pass, its
  gradient must be **summed back** over the broadcast axes so shapes match — the
  one genuinely new piece of bookkeeping.
- **Batching & layers.** A `Linear` layer becomes a single `X @ W + b`; an entire
  minibatch flows through in one graph, replacing the per-scalar loops here and
  recovering orders-of-magnitude speedups.

The conceptual leap from this repo to that one is small precisely *because*
reverse-mode autodiff doesn't care whether a node holds a number or a tensor.

---

## Acknowledgements

The scalar `Value` API is inspired by Andrej Karpathy's
[micrograd](https://github.com/karpathy/micrograd); this project extends the idea
with the Adam optimizer, the Graphviz visualizer, an exhaustive
finite-difference gradient-checking suite, the PyTorch oracle, and a from-scratch
training demo, all documented here.

## License

[MIT](LICENSE).
