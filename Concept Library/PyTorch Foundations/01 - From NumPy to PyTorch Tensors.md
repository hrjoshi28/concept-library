---
title: "01. From NumPy to PyTorch Tensors"
aliases:
  - From NumPy to PyTorch Tensors
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - tensors
  - numpy-bridge
  - broadcasting
  - tensor-puzzles
description: Bridge your NumPy fluency cleanly into PyTorch float32 tensors, zero-copy conversions, dim/keepdim and device hygiene, and restricted-primitive tensor puzzles.
publish: true
---

> [!abstract] Central idea
> A `torch.Tensor` speaks the exact same coordinate grammar as a NumPy `ndarray` — shapes, axes, slicing, broadcasting, masking, and `@` — while shifting three defaults for deep learning: **`float32` precision**, **explicit `.device` placement**, and **`dim`/`keepdim` parameter names**. Once you internalize that bridge, you can express complex array algorithms from a handful of pure tensor primitives with zero Python loops.
>
> **You will be able to:** inspect a `torch.Tensor`'s six header attributes; bridge NumPy arrays into `float32` PyTorch tensors cleanly without silent dtype bugs or unwanted aliasing; translate NumPy APIs into idiomatic PyTorch (`dim`, `keepdim`, `.to(...)`, `masked_fill`); and solve restricted-primitive tensor puzzles (`triu`, `diag`, `cumsum`) preserving both `dtype` and `device`.

## Why this matters

If you have completed [NumPy Foundations](../Tensor%20Foundations/index.md), you already know roughly 80% of PyTorch's tensor surface. You do not need to relearn what a `(B, T, D)` tensor means or how right-to-left broadcasting aligns shapes.

The 20% that differs is **not** arbitrary API renaming — it is forced by a shift in **hardware constraints**:

- **NumPy** was designed for precision-first scientific computing in a single CPU RAM space: it defaults to 8-byte `float64`, silently upcasts mixed `float32 @ float64` operations, and has no notion of separate hardware memory pools.
- **PyTorch** was designed for **bandwidth-bound parallel accelerators** training models with millions to billions of parameters. On modern GPUs, moving weights across memory is the primary bottleneck: `float64` doubles memory footprint, halves effective memory bandwidth, and slashes Tensor Core throughput by an order of magnitude. And because accelerator VRAM is physically separate from CPU RAM ([Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)), every tensor must track where its bytes live.

Those physical constraints directly explain the three habits that trip up NumPy users on day one:

1. **Why `float32` is the default — and why `@` refuses silent `float64` upcasting:** PyTorch treats mixed `float32 @ float64` matmuls as an error so a stray NumPy `float64` array can never silently double your VRAM and wreck throughput.
2. **Why `torch.from_numpy(arr)` shares memory:** Copying gigabytes of preprocessed NumPy arrays across RAM wastes time and memory, so PyTorch bridges CPU buffers zero-copy by default — meaning mutating one mutates the other unless you cast or copy explicitly.
3. **Why `.to(x.dtype)` and `device=x.device` are non-negotiable:** Hardcoding `.float()` or bare `torch.arange(n)` assumes CPU `float32`, breaking the moment a function hits `float64` gradient checks or an accelerator.

Internalizing those three hardware rails in Chapter 01 sets up clean, bug-free PyTorch code for the entire rest of the track.

## The `Tensor` ID card: six attributes to inspect

In NumPy, you checked five header attributes (`ndim`, `shape`, `size`, `dtype`, `itemsize`). In PyTorch, check **six** — two are methods (`numel()` and `element_size()`), and one is new (`device`):

```python
import torch

grid = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

print("ndim        :", grid.ndim)            # 2
print("shape       :", tuple(grid.shape))    # (2, 3)
print("numel       :", grid.numel())         # 6
print("dtype       :", grid.dtype)           # torch.float32
print("element_size:", grid.element_size())  # 4
print("device      :", grid.device)          # cpu
```

Compare NumPy and PyTorch side by side:

| Concept | NumPy (`ndarray`) | PyTorch (`Tensor`) | Key difference |
| --- | --- | --- | --- |
| Number of axes | `a.ndim` | `t.ndim` | Identical |
| Axis lengths | `a.shape` | `t.shape` (or `t.size()`) | `torch.Size` is a `tuple` subclass |
| Total elements | `a.size` | `t.numel()` | In PyTorch, `.size()` is shape, `.numel()` is element count |
| Default float `dtype` | `float64` (8 bytes) | `float32` (4 bytes) | Deep learning halves memory bandwidth & doubles throughput |
| Bytes per element | `a.itemsize` | `t.element_size()` | Method in PyTorch |
| Physical memory location | Always CPU RAM | `t.device` (default `cpu`) | Tracks whether memory sits on CPU or an accelerator ([Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)) |
| Axis argument in ops | `axis=`, `keepdims=` | `dim=`, `keepdim=` | Singular `keepdim` in PyTorch! |

> [!tip] Quick vocabulary habit
> Whenever you convert a mental NumPy snippet into PyTorch, run this three-word check: **`size → numel()`, `axis → dim`, `keepdims → keepdim`**.

## Bridging NumPy and PyTorch: `from_numpy`, `as_tensor`, and `tensor`

PyTorch gives you three ways to turn a NumPy array into a `torch.Tensor`. They differ sharply on **copying** and **dtype conversion**:

```python
import numpy as np
import torch

# NumPy defaults to float64!
x_np = np.array([1.0, 2.0, 3.0])              # dtype=float64

t_from = torch.from_numpy(x_np)               # zero-copy view, stays float64!
t_as64 = torch.as_tensor(x_np)                # zero-copy view if same dtype/device
t_as32 = torch.as_tensor(x_np, dtype=torch.float32)  # converts cleanly to float32 (copies)
t_copy = torch.tensor(x_np, dtype=torch.float32)     # ALWAYS copies

print("from_numpy:", t_from.dtype)            # torch.float64
print("as_tensor :", t_as32.dtype)            # torch.float32

# Mutating x_np mutates t_from and t_as64, but NOT t_as32 or t_copy:
x_np[0] = 99.0
print("t_from[0] :", t_from[0].item())        # 99.0  (shared memory!)
print("t_as64[0] :", t_as64[0].item())        # 99.0  (shared memory!)
print("t_as32[0] :", t_as32[0].item())        # 1.0   (copied during float64->float32 cast)
```

Look closely at what happens when `x_np` is **already** `float32`:

```python
import numpy as np
import torch

x_f32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
t_view = torch.as_tensor(x_f32, dtype=torch.float32)  # zero-copy!
x_f32[1] = -7.0
print("t_view:", t_view.tolist())  # [1.0, -7.0, 3.0]
```

And moving back from a CPU tensor to NumPy is equally direct — `t.numpy()` returns a **zero-copy** NumPy view sharing the same CPU memory:

```python
import torch

t = torch.tensor([10.0, 20.0, 30.0])
arr = t.numpy()
t[0] = 42.0
print("arr:", arr)  # [42. 20. 30.]
```

Use this decision rule when crossing the NumPy boundary:

| Function | Memory behavior | When to use it |
| --- | --- | --- |
| `torch.as_tensor(x, dtype=torch.float32)` | Zero-copy when `x` is already a CPU `float32` array/tensor; copies cleanly when casting from `float64` or Python lists | **Default choice** for ingesting data into PyTorch (`float32` hygiene + zero waste when already `float32`) |
| `torch.from_numpy(arr)` | Strictly zero-copy; preserves `arr.dtype` verbatim | When you explicitly want to share memory with a NumPy buffer of matching dtype |
| `torch.tensor(x, dtype=...)` | **Always** allocates a brand-new copy | When you will mutate the tensor in-place and must guarantee caller data is untouched |

## Essential constructors, axes, and masks in PyTorch

Almost every constructor and reduction you used in NumPy (`zeros`, `ones_like`, `arange`, `randn`, `mean`, `unsqueeze`, `cat`, `stack`) has a direct PyTorch twin using `dim=` and `keepdim=`.

> [!note]- Quick NumPy → PyTorch constructor & axis reference
> ```python
> import torch
>
> torch.manual_seed(0)  # reproducible RNG seed
>
> z = torch.zeros((2, 3), dtype=torch.float32)
> o = torch.ones_like(z)                       # matches shape, dtype, AND device!
> r = torch.arange(5)                          # tensor([0, 1, 2, 3, 4]), int64
> m = torch.randn(2, 4)                        # standard normal, float32
>
> # Reductions use dim= and keepdim= (singular!)
> row_means = m.mean(dim=-1, keepdim=True)     # shape (2, 1)
> centered = m - row_means                     # broadcasts (2, 4) - (2, 1)
>
> # Insert / remove singleton axes with None or unsqueeze / squeeze
> v = torch.tensor([10.0, 20.0, 30.0])         # (3,)
> col = v[:, None]                             # (3, 1)  == v.unsqueeze(1)
> row = v[None, :]                             # (1, 3)  == v.unsqueeze(0)
>
> # Combining tensors: cat (existing axis) vs stack (new axis)
> stacked = torch.stack([v, v * 2], dim=0)     # (2, 3)
> catted = torch.cat([v, v * 2], dim=0)        # (6,)
>
> print("centered:", tuple(centered.shape))    # (2, 4)
> print("col/row :", tuple(col.shape), tuple(row.shape))  # (3, 1) (1, 3)
> print("stacked :", tuple(stacked.shape), "catted:", tuple(catted.shape))  # (2, 3) (6,)
> ```

One PyTorch method you will use constantly — especially in attention layers later in this track — is `.masked_fill(mask, value)`. Unlike `torch.where(mask, a, b)`, `.masked_fill` takes a boolean mask and a single scalar fill value and returns a new tensor with `True` positions replaced:

```python
import torch

scores = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
mask = torch.tensor([[False, True, True], [False, False, True]])

masked = scores.masked_fill(mask, float("-inf"))
print(masked)
# tensor([[1., -inf, -inf],
#         [4., 5., -inf]])
```

## Thinking in pure primitives: Tensor Puzzles

A great way to verify that you truly own PyTorch's broadcasting, indexing, and matrix algebra — rather than memorizing helper names — is **Sasha Rush's Tensor Puzzles** discipline: build familiar array operations using **only** `torch.arange`, broadcasting (`[:, None]`, `[None, :]`), comparisons, indexing, and `@` — with **zero Python loops** and **no specialized built-ins** (`torch.triu`, `torch.diag`, `torch.cumsum`, `torch.eye`).

### Puzzle 1 — Upper-triangular boolean mask (no `torch.triu`)

Ask: what coordinate rule defines the upper triangle (including the main diagonal) of an $n \times n$ grid?

Entry $(i, j)$ is on or above the diagonal if and only if **$j \ge i$**. Put row indices $i$ on a column vector `(n, 1)` and column indices $j$ on a row vector `(1, n)`:

```python
import torch

def puzzle_triu_mask(n: int) -> torch.Tensor:
    idx = torch.arange(n)
    return idx[None, :] >= idx[:, None]   # (1, n) >= (n, 1) -> (n, n) bool

print(puzzle_triu_mask(3))
# tensor([[ True,  True,  True],
#         [False,  True,  True],
#         [False, False,  True]])
```

Notice how readable that is: `idx[None, :]` varies along columns ($j$), `idx[:, None]` varies along rows ($i$), and the broadcasted comparison produces `dtype=torch.bool` directly.

### Puzzle 2 — Extract the diagonal of a square matrix (no `torch.diag`)

Given any square `(n, n)` tensor `A` (any float dtype, even transposed), we want elements `(0, 0), (1, 1), ..., (n-1, n-1)`. Paired integer indexing selects them in one line — and notice the two hygiene habits we build right now:

1. Pass **`device=A.device`** when constructing `idx` so it always lives in the same memory space as `A`.
2. Never hardcode a dtype — indexing `A[idx, idx]` automatically preserves `A.dtype` (`float32`, `float64`, anything!).

```python
import torch

def puzzle_diag_extract(A: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(A.shape[0], device=A.device)
    return A[idx, idx]

A = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0],
                  [7.0, 8.0, 9.0]], dtype=torch.float64)

# Works cleanly even on transposed inputs and preserves float64!
diag = puzzle_diag_extract(A.T)
print("diag :", diag.tolist(), "dtype:", diag.dtype)  # [1.0, 5.0, 9.0] torch.float64
```

*(In [Chapter 02](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md), you will also see how to extract the diagonal as a zero-copy view using element strides!)*

### Puzzle 3 — Prefix sum as a matrix-vector product (no `torch.cumsum`)

How can you compute a cumulative sum $\text{out}_i = \sum_{j=0}^{i} x_j$ without loops or `torch.cumsum`?

Write out the equations for a 4-element vector $x = [x_0, x_1, x_2, x_3]^\top$:

$$
\begin{pmatrix}
1 & 0 & 0 & 0 \\
1 & 1 & 0 & 0 \\
1 & 1 & 1 & 0 \\
1 & 1 & 1 & 1
\end{pmatrix}
\begin{pmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \end{pmatrix}
=
\begin{pmatrix}
x_0 \\
x_0 + x_1 \\
x_0 + x_1 + x_2 \\
x_0 + x_1 + x_2 + x_3
\end{pmatrix}
$$

A prefix sum is literally **multiplying $x$ by the lower-triangular all-ones matrix $L$** where $L_{i, j} = \mathbf{1}[i \ge j]$!

Watch the dtype hygiene trap here: casting the boolean mask with `.float()` would hardcode `torch.float32`, which **crashes** on `lower @ x` when `x` is `torch.float64`! Always cast with **`.to(x.dtype)`**:

```python
import torch

def puzzle_cumsum(x: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(x.shape[0], device=x.device)
    lower = (idx[:, None] >= idx[None, :]).to(x.dtype)  # preserves float32 AND float64!
    return lower @ x

x32 = torch.tensor([1.5, -2.0, 4.0, 0.5, 3.0], dtype=torch.float32)
x64 = torch.tensor([1.123456789, -0.5, 2.25, 0.125], dtype=torch.float64)

print("f32:", puzzle_cumsum(x32).tolist(), puzzle_cumsum(x32).dtype)
# [1.5, -0.5, 3.5, 4.0, 7.0] torch.float32
print("f64:", torch.allclose(puzzle_cumsum(x64), torch.cumsum(x64, dim=0), atol=1e-12), puzzle_cumsum(x64).dtype)
# True torch.float64
```

That exact `lower @ x` algebraic move reappears inside causal linear attention and parallel prefix-sum GPU kernels.

## Common traps to avoid

### 1. Mixing NumPy's `float64` default with PyTorch `float32` weights
Unlike NumPy (which silently upcasts `float32 @ float64` to `float64`), PyTorch's `@` (`torch.matmul`) **refuses** mismatched float dtypes:

```python
import numpy as np
import torch

X_np = np.ones((4, 3))                  # NumPy default: float64!
X_bad = torch.from_numpy(X_np)          # still float64
W = torch.ones((3, 2))                  # PyTorch default: float32

try:
    _ = X_bad @ W
except RuntimeError as e:
    print("Crash:", e)
# Crash: expected m1 and m2 to have the same dtype, but got: double != float

X_good = torch.as_tensor(X_np, dtype=torch.float32)
print("Safe :", tuple((X_good @ W).shape), (X_good @ W).dtype)  # (4, 2) torch.float32
```

### 2. Hardcoding `.float()` instead of `.to(x.dtype)`
In PyTorch, `.float()` always means `torch.float32` (whereas `.double()` means `torch.float64`). When writing reusable tensor helpers, `.to(x.dtype)` works for `float32`, `float64`, and half-precision floats alike.

### 3. Forgetting `device=x.device` on helper tensors
Creating `idx = torch.arange(n)` inside a function puts `idx` on CPU. If the caller passes a tensor `x` living on an accelerator, `x[idx, idx]` or `lower @ x` immediately raises a cross-device error. Writing `torch.arange(n, device=x.device)` costs nothing on CPU and future-proofs every function you write.

## Check your understanding

> [!question] Exercise 1 — Predict the dtype and sharing behavior
> Given `a = np.array([1.0, 2.0, 3.0])` (default NumPy dtype), predict `.dtype` and whether mutating `a[0] = 9.0` changes each tensor:
> 1. `t1 = torch.from_numpy(a)`
> 2. `t2 = torch.as_tensor(a, dtype=torch.float32)`
> 3. `t3 = torch.as_tensor(a.astype(np.float32), dtype=torch.float32)`

> [!example]- Reveal answer
> 1. `t1`: `torch.float64`, **changes** (`t1[0]` becomes `9.0`) because `from_numpy` shares memory with `a`.
> 2. `t2`: `torch.float32`, **does not change** (`t2[0]` stays `1.0`) because casting `float64 → float32` forced a copy into a new buffer.
> 3. `t3`: `torch.float32`, **does not change** when `a` is mutated — `a.astype(np.float32)` already created a fresh temporary NumPy array, and `t3` shares memory with that temporary array, not with `a`.

> [!question] Exercise 2 — Strictly-upper causal mask without `torch.triu`
> Using only `torch.arange` and broadcasting, write a one-line expression for an `(n, n)` `torch.bool` mask that is `True` strictly **above** the main diagonal ($j > i$) — the exact mask used to block future tokens in causal attention.

> [!example]- Reveal answer
> ```python
> idx = torch.arange(n)
> mask = idx[None, :] > idx[:, None]  # (1, n) > (n, 1) -> (n, n) bool
> ```
> At row $i$ and column $j$, `mask[i, j]` is `True` whenever key position $j$ lies strictly in the future of query position $i$ ($j > i$).

> [!question] Exercise 3 — Reverse cumulative sum without loops
> Modify `puzzle_cumsum(x)` so `out[i] = x[i] + x[i+1] + ... + x[n-1]` (suffix sum) using one broadcasted matrix-vector product.

> [!example]- Reveal answer
> ```python
> idx = torch.arange(x.shape[0], device=x.device)
> upper = (idx[None, :] >= idx[:, None]).to(x.dtype)
> suffix_sum = upper @ x
> ```
> Row $i$ of `upper` has `1`s at every column $j \ge i$, so `(upper @ x)[i]` sums `x[i:]` while preserving `x.dtype` and `x.device`.

> [!question] Exercise 4 — Spot the silent bug
> What fails if you pass `x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)` to:
> ```python
> def bad_cumsum(x):
>     idx = torch.arange(x.shape[0])
>     return (idx[:, None] >= idx[None, :]).float() @ x
> ```

> [!example]- Reveal answer
> `.float()` casts the triangular matrix to `torch.float32`, while `x` is `torch.float64`. PyTorch's `@` rejects mixed float dtypes with `RuntimeError: expected m1 and m2 to have the same dtype`. Replacing `.float()` with `.to(x.dtype)` (and passing `device=x.device` to `torch.arange`) fixes both dtype and device bugs.

## Key takeaways

> [!summary] Mental model capsule
> - A `torch.Tensor` carries a 6-field ID card: `ndim`, `shape`, `numel()`, `dtype` (defaults to `float32`), `element_size()`, and `device`.
> - Translate NumPy habits with three renames: `size → numel()`, `axis → dim`, `keepdims → keepdim`.
> - Use `torch.as_tensor(arr, dtype=torch.float32)` as your default NumPy bridge so `float64` NumPy arrays convert cleanly without mutating caller buffers or crashing `float32` matmuls.
> - Always write `device=x.device` on newly created index tensors and `.to(x.dtype)` (never hardcoded `.float()`) on masks so every helper works across dtypes and devices.
> - Broadcasting `idx[:, None]` against `idx[None, :]` synthesizes any 2D structural mask (`>=`, `>`, `==`) in one line, and `L @ x` turns prefix sums into pure linear algebra.

---

[↑ Course Roadmap](index.md) · [Next: 02. Under the Hood — Storage, Strides, Views, and Contiguity →](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md)
