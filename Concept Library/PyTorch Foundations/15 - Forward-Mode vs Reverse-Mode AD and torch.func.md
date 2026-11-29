---
title: "15. Forward-Mode vs Reverse-Mode AD and torch.func"
aliases:
  - Forward-Mode vs Reverse-Mode AD and torch.func
  - Forward-Mode vs Reverse-Mode AD
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - autograd
  - jvp
  - vjp
  - torch-func
  - vmap
description: Discover the exact mathematical reason deep learning chooses reverse-mode AD (and pays activation VRAM for it), contrast forward-mode JVP column sweeps against reverse-mode VJP row sweeps, and compose jacfwd, jacrev, functional_call, and vmap(grad) with torch.func.
publish: true
---

> [!abstract] Central idea
> Why does deep learning burn gigabytes of VRAM saving forward activations ([Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)) instead of computing derivatives on the fly during the forward pass? Because every differentiable map $f: \mathbb{R}^n \to \mathbb{R}^m$ has an $m \times n$ Jacobian: **forward-mode AD (JVP)** sweeps **1 column per pass ($O(n)$)** while **reverse-mode AD (VJP)** sweeps **1 row per pass ($O(m)$)**. With $n = 10^9$ weights and $m = 1$ scalar loss, reverse-mode is **$10^9\times$ cheaper** — and saving activations is the inevitable physical price.
>
> **You will be able to:** derive when forward-mode (JVP) beats reverse-mode (VJP) from the shape of the Jacobian, verify `jvp` vs `vjp` and `jacfwd` vs `jacrev` on tall vs wide functions in `torch.func`, and compose `functional_call` + `vmap(grad(...))` to compute exact per-sample gradients in one loop-free pass.

## The driving paradox: why pay VRAM to save activations?

Back in [Chapter 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md) and [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md), we accepted a painful memory tax: reverse-mode autograd must keep intermediate forward tensors alive in VRAM until `.backward()` finishes, forcing us into activation checkpointing just to fit large batches.

Ask the first-principles question: **can't we differentiate *forward* alongside each layer and throw every activation away immediately?**

Yes — that algorithm exists, and it is called **forward-mode automatic differentiation**. To see why deep learning almost never uses it for training (and *when* you actually want it!), look at the chain rule through the lens of the **$m \times n$ Jacobian matrix** $J_{ij} = \frac{\partial y_i}{\partial x_j}$ of a composition $f = f_L \circ \cdots \circ f_2 \circ f_1 : \mathbb{R}^n \to \mathbb{R}^m$:

$$J = J_L \, J_{L-1} \cdots J_2 \, J_1$$

Matrix multiplication is associative, so you have exactly **two** ways to contract that chain without materializing huge intermediate Jacobian matrices:

1. **Forward-Mode AD — Jacobian-Vector Product (JVP, $J v$):**
   Multiply from **right to left**: $J_L (\cdots (J_2 (J_1 v)))$. You carry a single tangent vector $\dot{x} = v \in \mathbb{R}^n$ forward alongside the primal value $x$ as a dual pair $(x, \dot{x})$.
   - **Memory:** **$O(1)$ activation tape** — each layer immediately frees its input once it updates $(x, \dot{x})$!
   - **Compute per pass:** Evaluating $J e_j$ (setting $v = e_j$, a one-hot basis vector) computes **one column of $J$** in 1 forward pass. Building the full Jacobian costs **$n$ passes ($O(n)$)**.

2. **Reverse-Mode AD — Vector-Jacobian Product (VJP, $v^T J$):**
   Multiply from **left to right**: $((v^T J_L) J_{L-1} \cdots) J_1$. Because $J_k$ depends on layer $k$'s forward input $x_{k-1}$, you **must** run forward first and save activations on a tape so backward can walk from layer $L$ down to layer $1$.
   - **Memory:** **$O(L)$ saved activations** (Bucket 4 in [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)!).
   - **Compute per pass:** Evaluating $e_i^T J$ computes **one row of $J$** in 1 backward pass. Building the full Jacobian costs **$m$ passes ($O(m)$)**.

Now plug in the dimensions of neural network training:
- **Inputs (parameters):** $n = 10^9$ (or $7 \times 10^{10}$ for a 70B LLM!).
- **Outputs (scalar loss):** $m = 1$.

The Jacobian is an absurdly wide **$1 \times 10^9$ row vector**. Reverse-mode grabs that entire row in **$m = 1$ backward pass**; forward-mode would need **$n = 10^9$ separate forward passes**! Conversely, flip the geometry to a **tall Jacobian** ($n \ll m$, e.g., differentiating a 10,000-pixel physics simulation with respect to 3 control parameters) — now forward-mode finishes in **3 zero-tape passes** while reverse-mode needs **10,000**!

![Forward-mode JVP column sweeps versus reverse-mode VJP row sweeps on an m-by-n Jacobian matrix.](../Media/PyTorch/jvp-vs-vjp-duality.svg)

---

## Pure functional transforms: `torch.func` (and why statelessness unlocks composition)

Classic PyTorch autograd (`loss.backward()`) is **stateful**: it mutates `p.grad` in-place on shared `nn.Parameter` tensors. That design is ergonomic for standard SGD, but it creates a hard wall the moment you try to compose transforms:
- Want **per-sample gradients** across a batch of `B = 64` examples (for differential privacy / DP-SGD, influence functions, or gradient variance)? Standard `loss.backward()` averages them into a single `.grad` tensor before you ever see them — forcing a slow 64-iteration Python loop!
- Want exact **forward-mode Jacobians (`jacfwd`)**, **reverse-mode Jacobians (`jacrev`)**, or **second-order Hessian-vector products**? Stateful `.backward()` cannot nest cleanly.

**`torch.func`** solves this by exposing differentiation and vectorization as **pure higher-order functions** (`f -> transformed_f`) — running directly on PyTorch's `c10::Dispatcher` ([Chapter 14](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md)) via composable `Batched` (`vmap`) and `Grad` (`grad`/`jvp`) dispatch keys! It is the **exact same timeless functional-transform paradigm** that powers **JAX** (`jax.vmap(jax.grad(...))`, `jax.jvp`, `jax.jacfwd`).

### 1. Proving JVP (columns) vs VJP (rows) and `jacfwd` vs `jacrev`

Watch `jvp`, `vjp`, `jacfwd`, and `jacrev` live on both a **tall** map ($n = 2 \to m = 6$, where forward-mode sweeps only 2 columns) and a **wide** map ($n = 6 \to m = 2$, where reverse-mode sweeps only 2 rows):

```python
import torch
from torch.func import jacfwd, jacrev, jvp, vjp

torch.manual_seed(0)

# Tall map: R^2 -> R^6  (m=6 rows, n=2 cols -> jacfwd needs only 2 JVP passes vs 6 VJP passes!)
W_tall = torch.randn(6, 2)
def f_tall(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(W_tall @ x) + 0.1 * (W_tall @ x).pow(2)

# Wide map: R^6 -> R^2  (m=2 rows, n=6 cols -> jacrev needs only 2 VJP passes vs 6 JVP passes!)
W_wide = torch.randn(2, 6)
def f_wide(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(W_wide @ x) + 0.2 * (W_wide @ x)

x2 = torch.randn(2)
x6 = torch.randn(6)

# 1. Exact Jacobian equality on both tall and wide functions
J_tall_fwd, J_tall_rev = jacfwd(f_tall)(x2), jacrev(f_tall)(x2)
J_wide_fwd, J_wide_rev = jacfwd(f_wide)(x6), jacrev(f_wide)(x6)

assert torch.allclose(J_tall_fwd, J_tall_rev, atol=1e-6)
assert torch.allclose(J_wide_fwd, J_wide_rev, atol=1e-6)
print(f"Tall Jacobian shape: {tuple(J_tall_fwd.shape)} (jacfwd=2 passes, jacrev=6 passes) — exact match!")
print(f"Wide Jacobian shape: {tuple(J_wide_fwd.shape)} (jacrev=2 passes, jacfwd=6 passes) — exact match!")

# 2. Prove JVP extracts a single COLUMN (J @ e_1) and VJP extracts a single ROW (e_0^T @ J)
e_col1 = torch.tensor([0.0, 1.0])
_, jvp_col1 = jvp(f_tall, (x2,), (e_col1,))
assert torch.allclose(jvp_col1, J_tall_fwd[:, 1], atol=1e-6)

_, vjp_fn = vjp(f_wide, x6)
e_row0 = torch.tensor([1.0, 0.0])
(vjp_row0,) = vjp_fn(e_row0)
assert torch.allclose(vjp_row0, J_wide_rev[0, :], atol=1e-6)
print("Verified: JVP(e_1) == J[:, 1] (column sweep) and VJP(e_0) == J[0, :] (row sweep)!")
```

Notice how `jacfwd` and `jacrev` are literally just **`vmap(jvp)`** over the $n$ columns of $I_n$ and **`vmap(vjp)`** over the $m$ rows of $I_m$! Every concept snaps together into one algebra.

---

### 2. Zero-loop per-sample gradients with `functional_call` + `vmap(grad)`

How do you apply pure functional transforms to an existing stateful `nn.Module` without rewriting your model? Use **`torch.func.functional_call(model, params_dict, (x,))`**, which temporarily binds a pure parameter dictionary into the module for a single stateless call — then wrap `grad` inside **`vmap`**!

Look at how **`vmap(grad(compute_loss), in_dims=(None, 0, 0))`** computes exact per-sample gradients for a batch of `B = 16` examples in **one vectorized kernel launch** — with `in_dims=(None, 0, 0)` broadcasting the shared `params` dictionary while mapping across axis `0` of `(xb, yb)`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

torch.manual_seed(42)

model = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))
params = dict(model.named_parameters())  # pure dict[str, Tensor] — no in-place .grad state!

B = 16
xb = torch.randn(B, 8)
yb = torch.randint(0, 4, (B,))

def sample_loss(params_dict, x_single: torch.Tensor, y_single: torch.Tensor) -> torch.Tensor:
    logits = functional_call(model, params_dict, (x_single.unsqueeze(0),))
    return F.cross_entropy(logits, y_single.unsqueeze(0))

# Vectorize grad across the batch dimension (dim 0 of xb and yb, broadcast params with None)
per_sample_grads = vmap(grad(sample_loss), in_dims=(None, 0, 0))(params, xb, yb)

# Verify bit-for-bit parity against a slow explicit Python loop!
for name, g_batch in per_sample_grads.items():
    assert g_batch.shape == (B, *params[name].shape)

for i in range(B):
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(xb[i : i + 1]), yb[i : i + 1]).backward()
    for name, p in model.named_parameters():
        assert torch.allclose(per_sample_grads[name][i], p.grad, atol=1e-5)

# Bonus payoff: mean of per-sample gradients == standard mini-batch gradient!
model.zero_grad(set_to_none=True)
F.cross_entropy(model(xb), yb).backward()
max_err = max(
    (per_sample_grads[name].mean(dim=0) - p.grad).abs().max().item()
    for name, p in model.named_parameters()
)
print("Per-sample grad shape (layer 0 weight):", tuple(per_sample_grads["0.weight"].shape))
print(f"Mean(per-sample) vs standard batch grad max diff: {max_err:.2e}")
```

Look at that shape: `per_sample_grads["0.weight"]` has shape **`(16, 16, 8)`** — all 16 individual sample gradients computed simultaneously with zero Python loops! From there, **DP-SGD** (per-sample gradient clipping before averaging) is two lines of pure tensor math.

> [!note]- Unfold: Composing further — $O(1)$ Hessian-vector products & the JAX Rosetta Stone
> **Forward-over-reverse Hessian-vector products ($H v$):** How do you multiply a $10^9 \times 10^9$ Hessian $H = \nabla^2 f(x)$ by a vector $v$ without storing $10^{18}$ entries? Compose **forward-mode `jvp` over reverse-mode `grad`** — costing roughly **2× one gradient pass** and zero $n \times n$ matrix!
> ```python
> import torch
> from torch.func import grad, jvp
>
> def f(x: torch.Tensor) -> torch.Tensor:
>     return (x.pow(3)).sum()  # grad = 3 x^2, Hessian = diag(6 x)
>
> x = torch.tensor([1.0, 2.0, 3.0])
> v = torch.tensor([10.0, 10.0, 10.0])
> grad_x, hvp = jvp(grad(f), (x,), (v,))
> assert torch.allclose(hvp, 6.0 * x * v)
> print("Exact O(1) HvP via jvp(grad(f)):", hvp.tolist())  # [60.0, 120.0, 180.0]
> ```
>
> **Timeless Transfer — PyTorch `torch.func` ↔ JAX Rosetta Stone:**
>
> | Transform | PyTorch (`torch.func`) | JAX (`jax`) | Mental model |
> | --- | --- | --- | --- |
> | Reverse-mode gradient | `grad(f)` | `jax.grad(f)` | 1 VJP row pass ($m=1$) |
> | Forward-mode directional deriv | `jvp(f, (x,), (v,))` | `jax.jvp(f, (x,), (v,))` | 1 JVP column pass, zero tape |
> | Vectorized batching | `vmap(f, in_dims=...)` | `jax.vmap(f, in_axes=...)` | Push batch axis into batched kernels |
> | Full Jacobian | `jacfwd(f)` / `jacrev(f)` | `jax.jacfwd(f)` / `jax.jacrev(f)` | `vmap` over columns ($n$) or rows ($m$) |
> | Compile fused graph | `torch.compile(f)` | `jax.jit(f)` | Whole-graph tracing + kernel fusion |

---

## Check your understanding

Predict each answer before unfolding the reveal.

> [!question] Exercise 1 — Choose `jacfwd` or `jacrev` from the Jacobian shape
> For each function below, pick **`jacfwd`** or **`jacrev`** and state the exact number of AD passes required by both:
> 1. A scalar loss $L(\theta): \mathbb{R}^{50{,}000} \to \mathbb{R}^{1}$
> 2. A differentiable ray-marcher $R(p): \mathbb{R}^{4} \to \mathbb{R}^{4{,}096}$ (4 camera parameters → 4,096 rendered pixels)
> 3. A square transformation $T(z): \mathbb{R}^{64} \to \mathbb{R}^{64}$ (hint: think about memory, not just pass count!)

> [!example]- Reveal answer
> 1. **`jacrev` (or `grad`):** **`1` VJP pass** vs `50,000` JVP passes ($m = 1 \ll n = 50{,}000$).
> 2. **`jacfwd`:** **`4` JVP passes** vs `4,096` VJP passes ($n = 4 \ll m = 4{,}096$), plus zero saved activation tape!
> 3. **Both take `64` passes — prefer `jacfwd`!** When $n \approx m$, forward-mode wins on memory and simplicity because it does not need to store intermediate activations on a backward tape.

> [!question] Exercise 2 — Why `in_dims=(None, 0, 0)` in `vmap(grad(sample_loss))`?
> Suppose you mistakenly passed `in_dims=(0, 0, 0)` to `vmap(grad(sample_loss), in_dims=(0, 0, 0))(params, xb, yb)` where `params` is a single shared model's parameter dict and `xb` has shape `(16, 8)`. What goes wrong?

> [!example]- Reveal answer
> `in_dims=0` tells `vmap` to slice **axis 0 of every tensor inside `params`** into 16 chunks — expecting `params` to be an ensemble of 16 separate models with leading dimension `16`! It will immediately fail with a batch-size mismatch (e.g., `0.weight` has shape `(16, 8)` while `0.bias` might have shape `(16,)` or `(4,)` whose dim-0 doesn't match `B=16`, or slice output channels instead of models). Passing `None` broadcasts the single shared `params` dict across all `B` samples. *(Conversely, passing `in_dims=(0, None, None)` is how you train an **ensemble of $K$ independent models** in parallel on the same batch!)*

> [!question] Exercise 3 — The BatchNorm trap inside `vmap(grad)`
> Why does `vmap(grad(sample_loss))` work cleanly on a Transformer using **`RMSNorm`** or **`LayerNorm`**, yet break (or require `BatchNorm` replacement) on a classic CNN using **`nn.BatchNorm2d`** with running stats?

> [!example]- Reveal answer
> Two reasons: (1) mathematically, `BatchNorm` couples sample $i$'s output to every other sample $j \neq i$ in the batch via cross-sample batch mean/variance — so "per-sample gradient" is not even independent across samples; (2) functionally, `BatchNorm` performs **in-place buffer updates** on `running_mean` / `running_var`, which violates `vmap`'s pure-functional requirement across batched inputs. `RMSNorm`, `LayerNorm`, and `GroupNorm` normalize strictly **within each single sample** with zero cross-sample state — another reason modern Transformers are effortlessly composable!

---

## Key takeaways

> [!summary] Mental model capsule
> - **Jacobian geometry dictates AD mode:** for $f: \mathbb{R}^n \to \mathbb{R}^m$, **forward-mode (JVP, $J v$)** sweeps 1 column per pass ($O(n)$, zero tape) while **reverse-mode (VJP, $v^T J$)** sweeps 1 row per pass ($O(m)$, saved activation tape).
> - **Why deep learning saves activations:** training has $n \gg m = 1$, so reverse-mode is $n\times$ faster; activation VRAM ([Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)) is the unavoidable physical cost of choosing $O(m)$ over $O(n)$.
> - **Pure functions unlock arbitrary composition:** `torch.func` (`jvp`, `vjp`, `jacfwd`, `jacrev`, `grad`, `vmap`, `functional_call`) turns differentiation and batching into composable transforms on top of PyTorch's Dispatcher — solving loop-free per-sample gradients and $O(1)$ Hessian-vector products with the exact same mental model as JAX.

---

[← Previous: 14. PyTorch Architecture, the Dispatcher, and Production Debugging](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md) · [↑ Course Roadmap](index.md) · [Next: 16. Distributed Collectives and Scaling Beyond One GPU →](16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md)
