---
title: "06. Custom Autograd Functions, Gradcheck, and TorchDispatchMode"
aliases:
  - Custom Autograd Functions, Gradcheck, and TorchDispatchMode
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - autograd
  - rmsnorm
  - gradcheck
  - dispatch
description: Extend PyTorch autograd with analytical torch.autograd.Function kernels like RMSNorm, prove backward correctness with float64 gradcheck, and audit live tensor ops with TorchDispatchMode.
publish: true
---

> [!abstract] Central idea
> **PyTorch's engine is extensible at two levels: autograd nodes and operator dispatch.** Subclassing `torch.autograd.Function` lets you replace a chain of eager ops with one analytical backward pass (verified numerically by float64 `gradcheck`), while `TorchDispatchMode` intercepts every low-level ATen operator to audit op counts and peak intermediate tensor allocations live.
>
> **You will be able to:** write custom `torch.autograd.Function` subclasses with `ctx.save_for_backward` and `ctx.needs_input_grad`, derive and implement an analytical 2D/3D `RMSNormFunction`, verify any custom backward with double-precision `torch.autograd.gradcheck`, wrap it into an `nn.Module` matching `nn.RMSNorm`, and build a `TorchDispatchMode` op and peak-tensor auditor.

## Why this matters

Normally, PyTorch builds the backward graph automatically from small primitive ops (`pow`, `mean`, `rsqrt`, `mul`). That convenience has two limits:
1. **Custom math or fused kernels**: sometimes a backward formula simplifies dramatically on paper, saves far fewer intermediate tensors than eager autograd would stash, or wraps a non-PyTorch / fused kernel whose derivative PyTorch cannot infer automatically.
2. **Observability below `nn.Module`**: Chapter 05's forward and backward hooks only fire at `nn.Module` boundaries. When you want to verify *which* primitive ops ran inside a function — or prove that no giant intermediate tensor was silently allocated — you need a hook at the **operator dispatch** layer.

Both levers sit on one single vertical axis inside PyTorch's execution stack (which we unpack end-to-end in [Chapter 14](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md)):

```text
Python tensor call  (e.g. CustomRMSNorm(x))
  │
  ▼  1. Autograd layer    ← intercept here with `torch.autograd.Function` (custom forward / backward)
  ▼  2. ATen Dispatcher   ← intercept here with `TorchDispatchMode` (audit every primitive ATen op)
  ▼  3. Hardware kernel   (CPU / CUDA / MPS execution)
```

This chapter teaches both levers: `torch.autograd.Function` (plus `gradcheck` to prove your derivatives are bug-free) and `TorchDispatchMode`.

## Anatomy of `torch.autograd.Function`

A custom autograd node is a class inheriting from `torch.autograd.Function` with two **`@staticmethod`** methods:
- **`forward(ctx, *args)`**: computes the forward output using raw tensor ops (PyTorch disables autograd tracking inside `forward` automatically) and stashes only the minimal tensors needed for the backward pass via **`ctx.save_for_backward(...)`**. Non-tensor metadata (like a float `eps` or an integer `dim`) goes on ordinary `ctx` attributes (e.g., `ctx.eps = eps`).
- **`backward(ctx, *grad_outputs)`**: receives the upstream gradient(s) $\frac{\partial L}{\partial y}$ and returns a tuple with **one entry per input to `forward`**, in the exact same order. Any non-tensor input — or any tensor with `not ctx.needs_input_grad[i]` — gets **`None`**.

Crucially, you **never** call `MyFn.forward(...)` directly; you call **`MyFn.apply(...)`**, which creates `ctx`, runs `forward`, and attaches `MyFnBackward` as `output.grad_fn`.

Let's warm up with a tiny custom op — a scaled cubic $y = \text{scale} \cdot x^3$ with a non-tensor float argument `scale`:

```python
import torch


class ScaledCube(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.scale = scale  # Plain Python float goes on ctx, NOT save_for_backward!
        return scale * x.pow(3)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        (x,) = ctx.saved_tensors
        dx = grad_output * (3.0 * ctx.scale * x.pow(2)) if ctx.needs_input_grad[0] else None
        # Must return 2 entries matching (x, scale): None for non-tensor `scale`
        return dx, None


x = torch.tensor([1.0, 2.0, -3.0], requires_grad=True)
y = ScaledCube.apply(x, 0.5)
print("y:      ", y)          # tensor([  0.5000,   4.0000, -13.5000], grad_fn=<ScaledCubeBackward>)
print("grad_fn:", y.grad_fn)  # <torch.autograd.function.ScaledCubeBackward object at ...>

y.sum().backward()
print("x.grad: ", x.grad)     # 1.5 * x^2 = tensor([ 1.5000,  6.0000, 13.5000])
```

Four rules to lock into muscle memory:
1. **Always use `ctx.save_for_backward(...)` for tensors** — never `ctx.x = x`. Using `save_for_backward` hooks into PyTorch's version-counter checks (Chapter 04), memory-management hooks, and automatic cycle cleanup after `.backward()`.
2. **Never pass non-tensors into `ctx.save_for_backward(...)`** — store Python floats, ints, or bools as plain attributes like `ctx.eps = eps`.
3. **Match the input arity 1-to-1 in `backward()`** — if `forward(ctx, x, weight, eps)` takes 3 inputs after `ctx`, `backward` must return a 3-tuple `(dx, dw, None)`.
4. **Check `ctx.needs_input_grad`** — when a caller freezes a weight (`weight.requires_grad = False`), skipping the `dw` computation saves real work.

## Analytical RMSNorm: forward, derivation, and implementation

Modern LLMs (Llama, Mistral, Gemma, Qwen) replaced LayerNorm with **RMSNorm** (*Root Mean Square Normalization*), which drops mean-centering and bias terms to normalize solely by root-mean-square magnitude along the last dimension $D$. Why? Empirical scaling showed that **re-scaling variance** delivers almost all of LayerNorm's optimization stability, so dropping mean subtraction removes an entire reduction pass over memory for free.

For an input vector $x \in \mathbb{R}^D$, learnable scale $w \in \mathbb{R}^D$, and small constant $\varepsilon > 0$:

$$r = \left(\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \varepsilon\right)^{-1/2}, \qquad \hat{x} = x \cdot r, \qquad y = \hat{x} \odot w$$

Notice how PyTorch's **`torch.rsqrt(v)`** computes $v^{-1/2}$ directly in one fast op instead of `1.0 / torch.sqrt(v)`.

### Deriving the analytical backward pass (VJP)

Given upstream gradient $g_y = \frac{\partial L}{\partial y}$ (same shape as $x$, e.g. `(N, D)` or `(B, T, D)`), we need both $\frac{\partial L}{\partial w}$ and $\frac{\partial L}{\partial x}$:

1. **Weight gradient $dw$**: Since $y_{\dots, j} = \hat{x}_{\dots, j} \cdot w_j$ broadcasts $w$ across **every leading dimension** (`0, 1, ..., ndim - 2`), reverse-mode AD sums those broadcast contributions back down to shape `(D,)`:
   $$dw = \sum_{\text{all leading dims}} \left(g_y \odot \hat{x}\right)$$
   In code, `reduce_dims = tuple(range(grad_output.ndim - 1))` handles 2D `(N, D)`, 3D `(B, T, D)`, or 4D inputs without hardcoding `dim=0`!

2. **Input gradient $dx$**: First define the gradient entering the normalized vector $\hat{x}$:
   $$g = \frac{\partial L}{\partial \hat{x}} = g_y \odot w$$
   Now remember that $\hat{x}_k = x_k \cdot r(x)$ depends on $x_j$ through **two paths**:
   - **Direct path** ($k = j$): $\frac{\partial (x_j r)}{\partial x_j}\big|_{\text{direct}} = r$, contributing $g_j \cdot r$.
   - **Indirect path through $r$** (every $k = 1 \dots D$ couples to $x_j$):
     $$\frac{\partial r}{\partial x_j} = -\frac{1}{2}\left(\frac{1}{D}\sum_{i=1}^D x_i^2 + \varepsilon\right)^{-3/2} \cdot \frac{2 x_j}{D} = -\frac{1}{D} r^3 x_j = -\frac{1}{D} r^2 \hat{x}_j$$
     Multiplying by $\sum_{k=1}^D g_k x_k$ and substituting $x_k = \hat{x}_k / r$:
     $$\sum_{k=1}^D g_k x_k \cdot \left(-\frac{1}{D} r^2 \hat{x}_j\right) = -r \cdot \hat{x}_j \cdot \left(\frac{1}{D} \sum_{k=1}^D g_k \hat{x}_k\right)$$
   Combine both paths and factor out $r$:
   $$dx = r \cdot \Big(g - \hat{x} \cdot \text{mean}_{-1}(g \odot \hat{x})\Big)$$

Look how astonishingly clean that formula is — and why a custom autograd node pays off:
- Eager autograd on `x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight` builds ~6 separate `grad_fn` nodes (`Pow`, `Mean`, `Add`, `Rsqrt`, `Mul`, `Mul`) saving intermediate squares, means, and inputs. Our custom `RMSNormFunction` collapses all 6 into **one** autograd node saving only three tensors: `ctx.save_for_backward(x_hat, weight, r)` (we don't even need to save the original `x`!).
- Every single operation is element-wise or a reduction along `dim=-1` with `keepdim=True` — zero Python loops, works identically on 2D, 3D, and non-contiguous tensors, and preserves `float32` / `float64` dtypes automatically!

```python
import torch
import torch.nn as nn


class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_hat = x * r
        ctx.save_for_backward(x_hat, weight, r)
        return x_hat * weight

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x_hat, weight, r = ctx.saved_tensors
        dx = dw = None

        if ctx.needs_input_grad[0]:
            g = grad_output * weight
            dx = r * (g - x_hat * (g * x_hat).mean(dim=-1, keepdim=True))

        if ctx.needs_input_grad[1]:
            if grad_output.ndim > 1:
                reduce_dims = tuple(range(grad_output.ndim - 1))
                dw = (grad_output * x_hat).sum(dim=reduce_dims)
            else:
                dw = grad_output * x_hat

        return dx, dw, None


class CustomRMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return RMSNormFunction.apply(x, self.weight, self.eps)


# Cross-check against PyTorch's built-in nn.RMSNorm on a non-contiguous 3D tensor
torch.manual_seed(0)
base = torch.randn(2, 5, 4, requires_grad=True)
x_noncontig = base.transpose(1, 2)  # shape (2, 4, 5), non-contiguous!
assert not x_noncontig.is_contiguous()

custom = CustomRMSNorm(5, eps=1e-5)
builtin = nn.RMSNorm(5, eps=1e-5)
with torch.no_grad():
    custom.weight.copy_(torch.randn(5))
    builtin.weight.copy_(custom.weight)

# Compare forward + backward on identical inputs
x1 = x_noncontig.detach().clone().requires_grad_(True)
x2 = x_noncontig.detach().clone().requires_grad_(True)
upstream = torch.randn_like(x1)

y1 = custom(x1)
y2 = builtin(x2)
# Passing an explicit upstream tensor computes the vector-Jacobian product (VJP) for non-scalar outputs
y1.backward(upstream)
y2.backward(upstream)

print("forward matches nn.RMSNorm:", torch.allclose(y1, y2, atol=1e-6))
print("dx matches nn.RMSNorm:     ", torch.allclose(x1.grad, x2.grad, atol=1e-6))
print("dw matches nn.RMSNorm:     ", torch.allclose(custom.weight.grad, builtin.weight.grad, atol=1e-6))
# forward matches nn.RMSNorm: True
# dx matches nn.RMSNorm:      True
# dw matches nn.RMSNorm:      True
```

Notice the `grad_output.ndim > 1` guard in `dw`: even a 1D input `(D,)` works cleanly without passing an empty tuple `()` to `.sum(dim=...)` (which in PyTorch sums *all* dimensions rather than none!).

## Proving backward correctness with `torch.autograd.gradcheck`

How do you verify a brand-new analytical derivative when there is *no* built-in reference layer to compare against?

PyTorch ships **`torch.autograd.gradcheck`**, which perturbs every single scalar element of every input with central finite differences:

$$\frac{\partial f}{\partial x_i} \approx \frac{f(x + \delta e_i) - f(x - \delta e_i)}{2\delta}$$

and compares the full numerical Jacobian against the analytical Jacobian produced by your `backward()` method!

> [!warning] Always run `gradcheck` in `torch.float64`!
> `gradcheck` uses tiny perturbations like $\delta = 10^{-6}$. In `float32` (~7 decimal digits of precision), subtracting $f(x + 10^{-6}) - f(x - 10^{-6})$ loses nearly all significant digits to catastrophic cancellation, causing false failures even on mathematically exact derivatives. Cast inputs and weights to **`dtype=torch.float64`** before calling `gradcheck`.

Let's verify our analytical RMSNorm backward across 2D, 3D, and custom `eps`, then flip one boolean (`include_radial=False`) to drop the indirect coupling term through $r$ and watch `gradcheck` catch the bug red-handed:

```python
import torch
from torch.autograd import gradcheck


class RMSNormCheck(torch.autograd.Function):
    """Self-contained RMSNorm harness to test exact vs buggy (no radial term) backward."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, include_radial: bool = True):
        r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_hat = x * r
        ctx.save_for_backward(x_hat, weight, r)
        ctx.include_radial = include_radial
        return x_hat * weight

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_hat, weight, r = ctx.saved_tensors
        g = grad_output * weight
        # Dropping the `- x_hat * mean(g * x_hat)` term treats r as constant (BUG!)
        dx = r * (g - x_hat * (g * x_hat).mean(dim=-1, keepdim=True)) if ctx.include_radial else r * g
        dw = (grad_output * x_hat).sum(dim=tuple(range(grad_output.ndim - 1))) if grad_output.ndim > 1 else grad_output * x_hat
        return dx, dw, None, None


torch.manual_seed(0)

# 1. Exact backward passes float64 gradcheck on both 2D and 3D inputs (custom eps=1e-2)
x2d = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
w2d = torch.randn(6, dtype=torch.float64, requires_grad=True)
print("2D gradcheck:", gradcheck(RMSNormCheck.apply, (x2d, w2d, 1e-6, True)))  # True

x3d = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
w3d = torch.randn(5, dtype=torch.float64, requires_grad=True)
print("3D gradcheck (eps=1e-2):", gradcheck(RMSNormCheck.apply, (x3d, w3d, 1e-2, True)))  # True

# 2. Drop the indirect coupling term (include_radial=False) -> caught immediately!
try:
    gradcheck(RMSNormCheck.apply, (x2d, w2d, 1e-6, False))
except Exception as err:
    print("BuggyRMSNorm caught:", str(err).splitlines()[0])
# BuggyRMSNorm caught: Jacobian mismatch for output 0 with respect to input 0,
```

That single `gradcheck` call catches sign errors, missing factor-of-$1/D$ errors, broken reduction dims, and forgotten indirect paths in milliseconds.

## Live op and memory auditing with `TorchDispatchMode`

Now look one level deeper into PyTorch's architecture. Every Python operation on a tensor (`x + y`, `x.pow(2)`, `x @ w`, `torch.exp(s)`) passes through PyTorch's **dispatcher**, which resolves it to a canonical low-level ATen operator like `aten.pow.Tensor_Scalar`, `aten.mean.dim`, or `aten.mm.default`.

**`torch.utils._python_dispatch.TorchDispatchMode`** is a Python context manager that lets you sit directly inside that dispatcher! Inside a `with MyAuditor():` block, **every single ATen op** calls your `__torch_dispatch__(self, func, types, args=(), kwargs=None)` method before returning to Python.

Why is this so powerful?
- You can **count** exact primitive ops without altering a single line of user code.
- You can **measure the peak intermediate tensor size** (`peak_numel`) allocated anywhere inside a function — catching accidental $O(N^2)$ materializations immediately!
- You can **forbid or flag** specific ops (for example, checking the maximum length of the last dimension passed to `aten.exp`).

Here is a reusable `OpAndMemoryAuditor` built on `TorchDispatchMode`:

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _iter_tensors(obj):
    """Yield every torch.Tensor nested inside return values (tensor, tuple, list)."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)


class OpAndMemoryAuditor(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.op_names: list[str] = []
        self.peak_numel: int = 0
        self.peak_op: str = ""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func.__name__
        self.op_names.append(name)

        for t in _iter_tensors(out):
            n = t.numel()
            if n > self.peak_numel:
                self.peak_numel = n
                self.peak_op = f"{name} -> shape {tuple(t.shape)}"

        return out


# Compare pairwise distances: naive 3D broadcast (N, N, D) vs factored matmul (N, N)
torch.manual_seed(0)
N, D = 64, 32
X = torch.randn(N, D)

with OpAndMemoryAuditor() as audit_naive:
    # Allocates a giant (64, 64, 32) = 131,072-element intermediate tensor!
    d2_naive = (X[:, None, :] - X[None, :, :]).pow(2).sum(dim=-1)

with OpAndMemoryAuditor() as audit_factored:
    # Uses ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a @ b^T -> peak is only (64, 64) = 4,096!
    sq = X.pow(2).sum(dim=-1, keepdim=True)
    d2_factored = (sq + sq.T - 2.0 * (X @ X.T)).clamp_min(0.0)

print("max diff:        ", (d2_naive - d2_factored).abs().max().item() < 1e-4)
print(f"naive    -> ops: {len(audit_naive.op_names)}, peak_numel: {audit_naive.peak_numel} ({audit_naive.peak_op})")
print(f"factored -> ops: {len(audit_factored.op_names)}, peak_numel: {audit_factored.peak_numel} ({audit_factored.peak_op})")
# max diff:         True
# naive    -> ops: 5, peak_numel: 131072 (sub.Tensor -> shape (64, 64, 32))
# factored -> ops: 9, peak_numel: 4096 (add.Tensor -> shape (64, 64))
```

Look at that result: **32× smaller peak intermediate tensor** (`4,096` vs `131,072` elements), proven directly from live ATen dispatch with zero modifications to either implementation! We will bring this exact `TorchDispatchMode` auditing pattern back in Stage III to prove that tiled algorithms never materialize quadratic intermediate matrices.

> [!tip] Watch for recursion inside `__torch_dispatch__`
> Inside `__torch_dispatch__`, `self` is temporarily disabled when you call `func(*args, **kwargs)`, so calling `func` executes the real op without infinite recursion. Keep your bookkeeping inside `__torch_dispatch__` in pure Python (`t.numel()`, `t.shape`, `func.__name__`) rather than launching new tensor ops inside the hook.

## Common pitfalls

### Pitfall 1: Calling `MyFunction.forward(...)` instead of `MyFunction.apply(...)`

Calling `RMSNormFunction.forward(ctx, ...)` directly bypasses autograd completely: no `grad_fn` is attached and `backward()` will never run. Always invoke `RMSNormFunction.apply(...)`.

### Pitfall 2: Hardcoding `dim=0` in `backward()` reductions

A custom layer tested only on 2D `(N, D)` inputs will silently fail or return the wrong shape on 3D `(B, T, D)` sequence batches if `backward()` writes `.sum(dim=0)`. Always compute `tuple(range(grad_output.ndim - 1))` when reducing across all leading batch/sequence dimensions.

### Pitfall 3: Running `gradcheck` on `float32` or at non-smooth kinks

Running `gradcheck` on `float32` triggers false failures from floating-point roundoff. Likewise, evaluating `gradcheck` right on a non-differentiable corner (like `x == 0.0` for `ReLU` or `abs`) makes left and right finite differences disagree. Always use random `float64` tensors away from kinks.

## Check your understanding

Predict each answer before opening the reveal.

> [!question] Exercise 1 — Return tuple arity in `backward()`
> A custom function has signature:
> ```python
> @staticmethod
> def forward(ctx, x: torch.Tensor, scale: torch.Tensor, eps: float, training: bool):
> ```
> How many elements must `backward(ctx, grad_output)` return, and which positions MUST be `None`?

> [!example]- Reveal answer
> `backward` must return a **4-tuple** `(dx, dscale, None, None)` — one entry for each argument after `ctx`. Positions 2 (`eps`) and 3 (`training`) are non-tensor Python values and MUST be `None`. (Additionally, position 0 or 1 may be `None` if `ctx.needs_input_grad[i]` is `False`.)

> [!question] Exercise 2 — Why `ctx.save_for_backward(x_hat, weight, r)` instead of `ctx.x_hat = x_hat`?
> Both lines let `backward()` read `x_hat` later. Give two reasons why `ctx.x_hat = x_hat` is a dangerous anti-pattern.

> [!example]- Reveal answer
> 1. **Silent memory leaks**: storing a tensor directly on `ctx` (especially if it aliases the output) can create reference cycles between `ctx` and `grad_fn` that prevent garbage collection.
> 2. **Bypassed safety checks**: `ctx.save_for_backward` registers the tensors with PyTorch's `_version` counter tracker (catching illegal in-place mutations from Chapter 04) and saved-tensor hooks.

> [!question] Exercise 3 — Missing term in RMSNorm backward
> In `RMSNormFunction.backward`, suppose you accidentally wrote `dx = r * g` (forgetting `- x_hat * (g * x_hat).mean(dim=-1, keepdim=True)`). What happens when you test `RMSNormFunction.apply` with `x` of shape `(4, 6)` and `weight = torch.ones(6)` where `g = grad_output * weight` is parallel to `x_hat`?

> [!example]- Reveal answer
> Along the direction of `x_hat` (rescaling `x` by a positive constant $c$), RMSNorm is nearly **scale-invariant** (exact when $\varepsilon = 0$: $\text{RMSNorm}(c x) = \text{RMSNorm}(x)$), so when `g = grad_output * weight` is parallel to `x_hat`, the true input gradient is $dx \approx 0$! The term `- x_hat * (g * x_hat).mean(-1, keepdim=True)` is precisely the projection that subtracts the radial component along `x_hat`. Dropping it leaves a large radial gradient `r * g` that `gradcheck` rejects immediately.

> [!question] Exercise 4 — Module hooks vs `TorchDispatchMode`
> You are handed a black-box Python function `mystery_attention(q, k, v)` (not an `nn.Module` — just a function calling tensor ops). You want to verify that it never allocates any intermediate tensor with more than `10_000` elements. Can `register_forward_hook` help? What should you use instead?

> [!example]- Reveal answer
> `register_forward_hook` cannot help — it only attaches to `nn.Module` instances and only sees module inputs/outputs, not intermediate ops inside a plain function. Wrap the call in a **`TorchDispatchMode`** context manager whose `__torch_dispatch__` inspects `t.numel()` on every ATen operator's output!

## Key takeaways

> [!summary] Mental model capsule
> - Subclass `torch.autograd.Function` with `@staticmethod forward(ctx, ...)` and `@staticmethod backward(ctx, grad_output)`, and always invoke it via `MyFn.apply(...)`.
> - Save tensors with `ctx.save_for_backward(...)` (never `ctx.t = t`), store non-tensor metadata on `ctx`, check `ctx.needs_input_grad`, and return a tuple matching `forward`'s input count 1-to-1 (`None` for non-tensors).
> - Analytical RMSNorm uses `r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)`, `x_hat = x * r`, `dx = r * (g - x_hat * (g * x_hat).mean(dim=-1, keepdim=True))`, and `dw = (grad_output * x_hat).sum(dim=tuple(range(grad_output.ndim - 1)))` — zero loops, 2D/3D/non-contiguous safe, matching `nn.RMSNorm`.
> - Always verify custom autograd functions with **`torch.autograd.gradcheck`** using **`torch.float64`** tensors.
> - Subclass **`TorchDispatchMode`** (`__torch_dispatch__`) to intercept every low-level ATen op and audit operator counts, shapes, and peak intermediate allocations without touching model code.

---

[← Previous: 05. nn.Module, Parameters, Buffers, and Model Lifecycle](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md) · [↑ Course Roadmap](index.md) · [Next: 07. Losses, Optimizers, and the Canonical Training Loop →](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md)
