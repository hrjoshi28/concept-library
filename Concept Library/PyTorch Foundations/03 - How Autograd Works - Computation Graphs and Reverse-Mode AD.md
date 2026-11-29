---
title: "03. How Autograd Works — Computation Graphs and Reverse-Mode AD"
aliases:
  - How Autograd Works — Computation Graphs and Reverse-Mode AD
  - Computation Graphs and Reverse-Mode AD
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - autograd
  - reverse-mode-ad
  - micrograd
  - sgd
description: Demystify PyTorch autograd by tracing dynamic DAGs, leaf vs non-leaf tensors, reverse topological sort, += accumulation on Diamond DAGs, a pure-Python Scalar engine, and raw autograd SGD.
publish: true
---

> [!abstract] Central idea
> PyTorch's autograd engine is not symbolic algebra — it is a **dynamic tape** built on three simple invariants: every op records a **DAG node** (`grad_fn`) pointing to its inputs; `.backward()` visits nodes in **reverse topological order**; and every edge **accumulates (`+=`, never `=`)** local derivatives into its parents' `.grad` slots. Once you write those 40 lines yourself, every PyTorch gradient rule becomes transparent.
>
> **You will be able to:** trace `requires_grad`, `grad_fn`, and `is_leaf` on any expression (and avoid the silent non-leaf trap); explain why Diamond DAGs require reverse topological sort and `+=` accumulation; build a pure-Python reverse-mode `Scalar` engine verified against PyTorch; and train linear regression from NumPy arrays using only raw `loss.backward()`, `torch.no_grad()`, and `.grad.zero_()`.

## Why this matters

In NumPy, computing gradients meant hand-deriving every Jacobian and wiring the backward pass manually. In PyTorch, you write only the forward math, call `loss.backward()`, and gradients appear automatically on your parameters.

### Why Reverse-Mode AD — and its physical memory price

Deep learning optimization has an extreme shape asymmetry: a network maps **$P$ parameters** (millions to billions of inputs) down to **$1$ scalar loss** $\mathcal{L} \in \mathbb{R}$.
- Finite differences or **forward-mode AD** compute the sensitivity to *one* input direction per pass — requiring **$O(P)$ forward passes** per step (impossible when $P = 10^9$!).
- **Reverse-mode AD** propagates derivatives backward from the single scalar output, computing **all $P$ parameter gradients in $O(1)$ backward pass** (we formalize this forward-mode vs reverse-mode — JVP vs VJP — duality in [Chapter 15](15%20-%20Forward-Mode%20vs%20Reverse-Mode%20AD%20and%20torch.func.md)).
- **The inescapable physical price:** to evaluate local derivatives during that reverse pass (e.g. `other.data` for `a * b`, or `x` for `x**2`), autograd must **retain intermediate forward activations in memory** until `.backward()` runs. That single constraint drives half of PyTorch systems engineering: `_version` mutation guards and eager graph freeing ([Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md)), VRAM-saving micro-batch accumulation ([Chapter 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md)), and the activation VRAM wall & checkpointing ([Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)).

Treating `.backward()` as a black box works right up until your first real bug: `.grad` unexpectedly returns `None`, gradients double every step because you forgot to zero them, or a model with residual branches fails a gradient check. Every one of those surprises vanishes the moment you see the exact graph algorithm running under the hood.

## Reading PyTorch's live computation graph

Create two scalar tensors with `requires_grad=True` and compute a tiny expression:

```python
import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)

e = a * b + c                # 2*(-3) + 10 = 4.0
f = torch.relu(e) ** 2       # 4.0**2 = 16.0

print("a.is_leaf, a.grad_fn:", a.is_leaf, a.grad_fn)  # True None
print("e.is_leaf, e.grad_fn:", e.is_leaf, type(e.grad_fn).__name__)  # False AddBackward0
print("f.is_leaf, f.grad_fn:", f.is_leaf, type(f.grad_fn).__name__)  # False PowBackward0

f.backward()
print("a.grad, b.grad, c.grad:", a.grad.item(), b.grad.item(), c.grad.item())
# -24.0 16.0 8.0
print("e.grad (non-leaf!)    :", e.grad)  # None
```

Look closely at what PyTorch just recorded and returned:
- **`a`, `b`, `c` are leaf tensors** (`is_leaf == True`, `grad_fn is None`): you created them directly rather than as outputs of differentiable operations.
- **`e` and `f` are non-leaf tensors** (`is_leaf == False`): each carries a **`grad_fn`** pointing backward to the operation that created it (`AddBackward0`, `PowBackward0`).
- **Only leaf tensors populate `.grad` by default!** PyTorch frees non-leaf gradients like `e.grad` immediately during `.backward()` to save memory. (If you ever want to inspect an intermediate tensor's gradient during debugging, call `e.retain_grad()` *before* `f.backward()`.)

### The silent non-leaf trap at tensor creation

This single one-liner breaks more beginners than almost any other PyTorch mistake:

```python
import torch

# TRAP 1: casting dtype AFTER requires_grad=True makes w a NON-LEAF!
w_cast = torch.zeros((3, 1), dtype=torch.float64, requires_grad=True).float()
print("w_cast.is_leaf :", w_cast.is_leaf, "grad_fn:", type(w_cast.grad_fn).__name__)
# w_cast.is_leaf : False grad_fn: ToCopyBackward0

# TRAP 2: scaling a random init AFTER requires_grad=True ALSO makes w a NON-LEAF!
w_scale = torch.randn((3, 1), requires_grad=True) * 0.01
print("w_scale.is_leaf:", w_scale.is_leaf, "grad_fn:", type(w_scale.grad_fn).__name__)
# w_scale.is_leaf: False grad_fn: MulBackward0

# SAFE: pass dtype= directly into the constructor (or enable grad AFTER scaling)!
w_good = torch.zeros((3, 1), dtype=torch.float32, requires_grad=True)
w_init = (torch.randn((3, 1), dtype=torch.float32) * 0.01).requires_grad_(True)
print("w_good.is_leaf :", w_good.is_leaf, "w_init.is_leaf:", w_init.is_leaf)
# w_good.is_leaf : True w_init.is_leaf: True
```

Whenever a tensor must hold `.grad`, pass `dtype=` (and `device=`) **directly into the constructor** alongside `requires_grad=True` — never tack on `.float()` or `* 0.01` afterward!

## Inside reverse-mode AD: Diamond DAGs and three invariants

Now look at a graph where one variable feeds into **multiple branches** (just like skip connections, shared weights, or `h = x * y + x`):

$$
h = x \cdot y + x, \qquad z = h^2 + x^3 + \text{ReLU}(h + x)
$$

Notice that $x$ reaches $z$ along **four different paths** (directly through $x^3$, directly through $\text{ReLU}(h + x)$, and through $h$ into both $h^2$ and $\text{ReLU}(h + x)$). That shape is called a **Diamond DAG**.

![Forward computation graph recording grad_fn nodes and reverse-topological backward pass accumulating gradients with += on a Diamond DAG.](../Media/PyTorch/autograd-dag-flow.svg)

Reverse-mode automatic differentiation handles *any* DAG — chains, trees, diamonds, or self-reuse like `x + x` — using exactly **three invariants**:

1. **Forward pass records the DAG:** Every operation produces a new node storing its parent references (`_prev`) and a tiny local backward closure knowing the chain-rule derivative of *that single op*.
2. **Reverse topological sort:** Before running any backward closure, post-order DFS orders all ancestor nodes into `topo` so every child appears *after* all of its parents. Iterating `reversed(topo)` guarantees a node's `.grad` has received **every downstream path** before it pushes gradients further upstream.
3. **Accumulate (`+=`), never overwrite (`=`):** By the multivariate chain rule, when node $x$ feeds multiple downstream nodes $u$, its total gradient is the **sum** over all outgoing edges:

$$
\frac{\partial \mathcal{L}}{\partial x} = \sum_{\text{edge } x \to u} \frac{\partial \mathcal{L}}{\partial u}\,\frac{\partial u}{\partial x}
\quad\Longrightarrow\quad
\texttt{parent.grad += local\_deriv * out.grad}
$$

Step through the exact Diamond DAG below — toggle between **Correct `+=` Accumulate** and **Buggy `=` Overwrite** to watch why overwriting silently destroys gradients on shared branches:

<iframe class="note-explorer pytorch-autograd-lab" title="Reverse-mode autograd Diamond DAG lab" src="../Media/PyTorch/autograd-dag-lab.htm#dag-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the autograd DAG lab](../Media/PyTorch/autograd-dag-lab.htm#dag-only)

## Building a working autograd engine in 45 lines of pure Python

Inspired by Karpathy's *Micrograd* and CMU 10-714's *Needle*, let's build a complete reverse-mode `Scalar` engine from scratch with **zero PyTorch calls**, then cross-check it directly against real `torch.autograd` on three tough cases:
1. The Diamond DAG `h = x * y + x; z = h * h + x**3 + (h + x).relu()`
2. Self-reuse plus negative and fractional powers: `(u + u) * (u ** -1) + (u ** 0.5) * u`
3. The ReLU kink at `0.0`: PyTorch's convention sets **$\text{ReLU}'(0) = 0.0$** (strict `self.data > 0`, not `>=`)!

```python
import torch

class Scalar:
    def __init__(self, data: float, _children=()):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)

    def __add__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        out = Scalar(self.data + other.data, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        out = Scalar(self.data * other.data, (self, other))

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, power: float):
        out = Scalar(self.data ** power, (self,))

        def _backward():
            # Works for positive, negative (-1), and fractional (0.5) powers!
            self.grad += (power * (self.data ** (power - 1))) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Scalar(self.data if self.data > 0 else 0.0, (self,))

        def _backward():
            # Matches PyTorch's subgradient convention: ReLU'(0.0) == 0.0
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build_topo(parent)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

# 1. Verify Diamond DAG against real PyTorch autograd
x, y = Scalar(3.0), Scalar(-2.0)
h = x * y + x
z = (h * h) + (x ** 3) + (h + x).relu()
z.backward()

tx, ty = torch.tensor(3.0, requires_grad=True), torch.tensor(-2.0, requires_grad=True)
th = tx * ty + tx
tz = (th * th) + (tx ** 3) + torch.relu(th + tx)
tz.backward()

print(f"Diamond DAG  | Scalar: dx={x.grad:.2f}, dy={y.grad:.2f} | PyTorch: dx={tx.grad.item():.2f}, dy={ty.grad.item():.2f}")
# Diamond DAG  | Scalar: dx=33.00, dy=-18.00 | PyTorch: dx=33.00, dy=-18.00

# 2. Verify self-reuse (u + u) and negative/fractional powers (u**-1, u**0.5)
u = Scalar(4.0)
v = (u + u) * (u ** -1) + (u ** 0.5) * u
v.backward()

tu = torch.tensor(4.0, requires_grad=True)
tv = (tu + tu) * (tu ** -1) + (tu ** 0.5) * tu
tv.backward()
print(f"Self-reuse   | Scalar: du={u.grad:.2f} | PyTorch: du={tu.grad.item():.2f}")
# Self-reuse   | Scalar: du=3.00 | PyTorch: du=3.00

# 3. Verify ReLU(0.0) boundary
r0 = Scalar(0.0)
r0.relu().backward()
print("ReLU'(0.0)   :", r0.grad)  # 0.0
```

Pause and admire why `u + u` worked without any special case: even though `out._prev = set((u, u))` stores `u` only once for topological sorting, inside `_backward()` both `self` and `other` point to `u`, so `self.grad += out.grad` followed by `other.grad += out.grad` adds `out.grad` twice — giving `2 * out.grad`!

## Raw autograd SGD: training linear regression without shortcuts

Now put Chapters 01–03 together into the classic 15-line PyTorch ritual: fitting linear regression $\hat{y} = Xw + b$ from raw NumPy arrays using **only** `requires_grad=True`, `loss.backward()`, and manual weight updates.

Before looking at the code, notice **two subtleties** in updating weights `w` and `b` after `loss.backward()`:

1. **You MUST wrap weight updates in `with torch.no_grad():`:**
   - Writing `w -= lr * w.grad` *outside* `no_grad()` crashes immediately (`RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`).
   - Writing `w = w - lr * w.grad` *outside* `no_grad()` does **not** crash on step 1, yet silently turns `w` into a **non-leaf** tensor whose `.grad` becomes `None` on step 2!
   - Inside `with torch.no_grad():`, PyTorch pauses graph recording so `w -= lr * w.grad` mutates the leaf weight cleanly in-place while keeping `w.is_leaf == True`. *(We dissect `no_grad()` and in-place rules thoroughly in [Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md).)*
2. **You MUST zero `.grad` every step AND detach on return:**
   - Because PyTorch accumulates gradients with `+=` by design, calling `loss.backward()` a second time *adds* step 2's gradient on top of step 1's unless you run `w.grad.zero_()` and `b.grad.zero_()`.
   - Record `float(loss.item())` (plain Python `float`, not the live `loss` tensor!) and return `(w.detach(), b.detach(), loss_history)` so callers receive clean inference tensors with `requires_grad == False`.

```python
import numpy as np
import torch

def fit_linear_autograd(X_np, y_np, steps: int = 50, lr: float = 0.1):
    # 1. Clean NumPy -> float32 bridge (works for float64 inputs without mutating them!)
    X = torch.as_tensor(X_np, dtype=torch.float32)
    y = torch.as_tensor(y_np, dtype=torch.float32)

    # 2. Leaf parameters: set dtype= and requires_grad=True at construction!
    w = torch.zeros((X.shape[1], 1), dtype=torch.float32, requires_grad=True)
    b = torch.zeros((1,), dtype=torch.float32, requires_grad=True)
    loss_history = []

    for _ in range(steps):
        pred = X @ w + b
        loss = ((pred - y) ** 2).mean()
        loss.backward()

        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()

        loss_history.append(float(loss.item()))

    return w.detach(), b.detach(), loss_history

rng = np.random.default_rng(0)
X_np = rng.standard_normal((60, 3))  # float64 NumPy default!
y_np = X_np @ np.array([[2.0], [-1.5], [0.75]]) + 0.5

w, b, hist = fit_linear_autograd(X_np, y_np, steps=50, lr=0.1)
print("w       :", [round(v, 3) for v in w.squeeze().tolist()])  # [2.0, -1.498, 0.751]
print("b       :", round(b.item(), 3))                          # 0.499
print("loss    :", f"{hist[0]:.3f} -> {hist[-1]:.6f}")          # 6.992 -> 0.000003
print("detached:", not w.requires_grad, not b.requires_grad)    # True True
```

Everything you will later automate with high-level modules and optimizers is built directly on top of those exact 15 lines.

## Check your understanding

> [!question] Exercise 1 — Trace the Diamond DAG by hand
> Let $x = 2.0$, $h = x^2$, and $z = h + 3x$. What are $h$, $z$, and $\frac{\partial z}{\partial x}$? What wrong value would a buggy `Scalar` engine using `=` instead of `+=` produce if the `h` branch runs before the `3x` branch?

> [!example]- Reveal answer
> - $h = 2^2 = 4.0$, $z = 4.0 + 6.0 = 10.0$.
> - True derivative: $\frac{\partial z}{\partial x} = \frac{\partial z}{\partial h}\frac{\partial h}{\partial x} + 3 = 1 \cdot (2x) + 3 = 4 + 3 = 7.0$.
> - With buggy `=` overwrite, the `h` branch writes `x.grad = 4.0`, and then the `3x` branch **overwrites** it with `x.grad = 3.0` (or vice versa), losing the other branch completely!

> [!question] Exercise 2 — Why does `.grad` accumulate across two `.backward()` calls?
> Suppose `x = torch.tensor(3.0, requires_grad=True)`. You run `(x * x).backward()` and then `(2 * x).backward()` without zeroing `x.grad`. What is `x.grad`?

> [!example]- Reveal answer
> **`8.0`!** The first backward adds $2x = 6.0$ into `x.grad`; the second backward adds $2.0$ on top (`6.0 + 2.0 = 8.0`). PyTorch accumulates `.grad` by design — which is also what makes micro-batch gradient accumulation possible in [Chapter 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md).

> [!question] Exercise 3 — Spot the non-leaf parameter bug
> Why does this snippet print `None` instead of a gradient?
> ```python
> w = torch.randn(4, 1, requires_grad=True) * 0.01
> loss = (w ** 2).sum()
> loss.backward()
> print(w.grad)
> ```

> [!example]- Reveal answer
> Multiplying by `0.01` creates a **non-leaf** tensor (`grad_fn = MulBackward0`), so PyTorch discards `w.grad` during `.backward()`. Fix it by scaling before enabling gradients — e.g. `w = (torch.randn(4, 1) * 0.01).requires_grad_(True)` — so `w.is_leaf` is `True`.

> [!question] Exercise 4 — Why does `w = w - lr * w.grad` outside `no_grad()` fail on step 2?
> Trace `w.is_leaf` and `w.grad` on step 1 and step 2 if you forget `with torch.no_grad():` and write `w = w - lr * w.grad`.

> [!example]- Reveal answer
> On step 1, `w` starts as a leaf, so `loss.backward()` computes `w.grad`. Then `w = w - lr * w.grad` (with grad tracking ON) creates a brand-new **non-leaf** tensor (`SubBackward0`) holding a reference to step 1's graph! On step 2, `loss.backward()` discards gradients on non-leaf `w`, so `w.grad` is **`None`** and `lr * w.grad` crashes with `TypeError`.

## Key takeaways

> [!summary] Mental model capsule
> - Every differentiable PyTorch op attaches a `grad_fn` node linking outputs to inputs; only **leaf** tensors (`is_leaf == True`, created directly with `requires_grad=True`) retain `.grad` after `.backward()`.
> - Reverse-mode AD needs just three invariants: record the DAG forward, walk ancestors in **reverse topological order**, and **accumulate (`+=`)** local derivatives so Diamond DAGs and self-reuse (`x + x`) sum every path.
> - Pass `dtype=` and `requires_grad=True` directly to the constructor — post-hoc casts (`.float()`) or scalings (`* 0.01`) turn parameters into non-leaves.
> - In raw autograd SGD, wrap `w -= lr * w.grad` and `w.grad.zero_()` inside `with torch.no_grad():`, log `float(loss.item())`, and return `w.detach()`.

---

[← Previous: 02. Under the Hood — Storage, Strides, Views, and Contiguity](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md) · [↑ Course Roadmap](index.md) · [Next: 04. Autograd Safety — In-Place Mutations, Version Counters, and Grad Modes →](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md)
