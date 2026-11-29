---
title: "02. Under the Hood — Storage, Strides, Views, and Contiguity"
aliases:
  - Under the Hood — Storage, Strides, Views, and Contiguity
  - Storage, Strides, Views, and Contiguity
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - storage
  - strides
  - views
  - contiguity
  - internals
description: Trace Edward Yang's Tensor-to-UntypedStorage architecture, element strides vs NumPy byte strides, storage offsets, zero-stride expand(), and view() vs reshape().
publish: true
---

> [!abstract] Central idea
> Every PyTorch `Tensor` is a tiny metadata header — `(sizes, strides, storage_offset)` — pointing into a flat 1D **`UntypedStorage`** buffer. Unlike NumPy (which measures strides in **bytes**), PyTorch measures `stride()` and `storage_offset()` in **elements**. Mastering that single indirection lets you predict `is_contiguous()`, storage sharing, `.view()` crashes, and zero-copy `.expand()` before running a line of code.
>
> **You will be able to:** compute the exact flat index of any coordinate from `storage_offset()` and `stride()`; predict `is_contiguous()`, `shares_storage`, and `storage_offset()` across `.T`, slicing, `.contiguous()`, `.expand()`, and `.clone()`; choose confidently between `.view()`, `.reshape()`, and `.contiguous()`; and use zero-stride `.expand()` safely without overlapping-write bugs.

## Why this matters

Sooner or later, every PyTorch programmer hits this cryptic error right in the middle of a Transformer attention layer:

```text
RuntimeError: view size is not compatible with input tensor's size and stride
(at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```

That message stops feeling mysterious the moment you see **Edward Yang's canonical PyTorch Internals split**: a `Tensor` does *not* own a 2D or 4D grid in RAM. It is a **lightweight view descriptor** pointing into a flat 1D `UntypedStorage` array of bytes. Operations like `.T`, `.transpose()`, `.permute()`, slicing, and `.expand()` never move a single number — they just create a new header with different `sizes`, `strides`, and `storage_offset` pointing at the exact same storage.

## Tensor Header → `UntypedStorage` (elements, not bytes!)

Start with a contiguous `(4, 6)` matrix of `float32` numbers (`0` through `23`):

```python
import torch

x = torch.arange(24, dtype=torch.float32).reshape(4, 6)

print("shape         :", tuple(x.shape))                # (4, 6)
print("stride        :", x.stride())                    # (6, 1)  <-- ELEMENTS, not bytes!
print("storage_offset:", x.storage_offset())            # 0       <-- ELEMENTS!
print("is_contiguous :", x.is_contiguous())             # True
print("storage bytes :", x.untyped_storage().nbytes())  # 96      (24 * 4 bytes)
```

In [NumPy Chapter 12](../Tensor%20Foundations/12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md), a `(4, 6)` `float32` array had `.strides == (24, 4)` **bytes**. In PyTorch, `x.stride()` divides out `element_size()` and reports **`(6, 1)` elements**:
- Stepping `+1` along axis `0` (down one row) jumps **`6` elements** in `UntypedStorage`.
- Stepping `+1` along axis `1` (right one column) jumps **`1` element** in `UntypedStorage`.

So for *any* 2D tensor with `storage_offset` $o$ and element strides $(s_0, s_1)$, coordinate $(i, j)$ maps to flat element index:

$$
\text{flat\_idx}(i, j) = o + i \cdot s_0 + j \cdot s_1
$$

```text
Tensor Header { shape=(4, 6), stride=(6, 1), storage_offset=0 }
                     │
                     ▼
UntypedStorage [ 0, 1, 2, 3, 4, 5, | 6, 7, 8, 9, 10, 11, | 12, ... , 23 ]
                 └── row 0 ──────┘   └── row 1 ────────┘
```

![Edward Yang's PyTorch Tensor header to UntypedStorage architecture comparing contiguous, transposed, sliced, expanded, and cloned tensors.](../Media/PyTorch/tensor-storage-header.svg)

## Tracing the five canonical tensor operations

Now apply five fundamental PyTorch operations to `x = torch.arange(24, dtype=torch.float32).reshape(4, 6)` and inspect three properties on each result:
1. **`is_contiguous()`** — do elements sit densely in C (row-major) order with no gaps, reversals, or zero-strides?
2. **`shares_storage`** — does `t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()`?
3. **`storage_offset()`** — at which flat element index does `t[0, 0]` start?

Explore all five operations interactively below — click any preset and hover cells to watch `flat_idx = offset + i*s0 + j*s1` light up the underlying 1D `UntypedStorage` buffer:

<iframe class="note-explorer pytorch-storage-lab" title="PyTorch storage, strides, and contiguity lab" src="../Media/PyTorch/storage-strides-lab.htm#storage-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the storage & strides lab](../Media/PyTorch/storage-strides-lab.htm#storage-only)

Now verify every single prediction in PyTorch:

```python
import torch

x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
base_ptr = x.untyped_storage().data_ptr()

cases = [
    ("x.T",                    x.T),
    ("x[1:, 2:]",              x[1:, 2:]),
    ("x.T.contiguous()",       x.T.contiguous()),
    ("x[:, :1].expand(4, 6)",  x[:, :1].expand(4, 6)),
    ("x.clone()",              x.clone()),
]

for name, t in cases:
    shared = t.untyped_storage().data_ptr() == base_ptr
    print(f"{name:22s} | shape={str(tuple(t.shape)):6s} | stride={str(t.stride()):6s} "
          f"| offset={t.storage_offset():2d} | contig={str(t.is_contiguous()):5s} | shared={shared}")
# x.T                    | shape=(6, 4) | stride=(1, 6) | offset= 0 | contig=False | shared=True
# x[1:, 2:]              | shape=(3, 4) | stride=(6, 1) | offset= 8 | contig=False | shared=True
# x.T.contiguous()       | shape=(6, 4) | stride=(4, 1) | offset= 0 | contig=True  | shared=False
# x[:, :1].expand(4, 6)  | shape=(4, 6) | stride=(6, 0) | offset= 0 | contig=False | shared=True
# x.clone()              | shape=(4, 6) | stride=(6, 1) | offset= 0 | contig=True  | shared=False
```

Walk through *why* each row behaves the way it does — this table is worth memorizing:

| Expression | `is_contiguous` | `shares_storage` | `storage_offset` | `stride()` | Physical mechanism |
| --- | --- | --- | --- | --- | --- |
| **`x.T`** | `False` | `True` | `0` | `(1, 6)` | Swaps `shape` and `stride` in O(1). Last-dim stride is `6 != 1`, so non-contiguous. |
| **`x[1:, 2:]`** | `False` | `True` | `8` | `(6, 1)` | Starts at `(row 1, col 2)` → `1*6 + 2 = 8`. Shape is `(3, 4)` but row stride is still `6` (skips 2 elements per row) → non-contiguous! |
| **`x.T.contiguous()`** | `True` | `False` | `0` | `(4, 1)` | Because `x.T` is non-contiguous, `.contiguous()` allocates fresh dense C-order storage. |
| **`x[:, :1].expand(4, 6)`** | `False` | `True` | `0` | `(6, 0)` | **Zero-stride broadcast!** Column stride becomes `0`: zero bytes copied, shares `x`'s storage, non-contiguous. |
| **`x.clone()`** | `True` | `False` | `0` | `(6, 1)` | Always allocates a fresh independent buffer; defaults to `memory_format=torch.preserve_format` (contiguous here because `x` is contiguous, whereas `x.T.clone().is_contiguous()` is `False`!). |

### Two subtle details about `.contiguous()` and contiguous slices

1. **`.contiguous()` is a zero-copy no-op if the tensor is *already* contiguous!** Calling `x.contiguous()` returns `x` itself (`shares_storage == True`). Only when `is_contiguous()` is `False` does it allocate a fresh buffer.
2. **Row-only slices ARE contiguous!** `x[2:, :]` has `shape=(2, 6)`, `stride=(6, 1)`, and `storage_offset=12` — there are no gaps between elements, so `is_contiguous()` is **`True`** even though `storage_offset` is non-zero!

```python
import torch

x = torch.arange(24, dtype=torch.float32).reshape(4, 6)

same = x.contiguous()
row_slice = x[2:, :]

print("x.contiguous() shares:", same.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())  # True
print("x[2:, :] offset/contig:", row_slice.storage_offset(), row_slice.is_contiguous())               # 12 True
```

## Exact contiguity rule: when is `is_contiguous()` True?

For a tensor of shape $(d_0, d_1, \dots, d_{k-1})$, C-contiguous (row-major) layout means scanning the last axis first visits adjacent elements in storage without gaps:
- The last axis with $d_i > 1$ has stride `1`.
- Moving right-to-left, each dimension $i$ with $d_i > 1$ has stride equal to the product of all sizes to its right:

$$
s_i = \prod_{j = i + 1}^{k - 1} d_j
$$

*(Singleton dimensions with $d_i == 1$ can have any stride because their only valid index is `0` — they never step!)*

Check `x[1:, 2:]` against that rule: its shape is `(3, 4)`, so C-contiguous stride would have to be `(4, 1)`. Its actual stride is `(6, 1)` (`6 != 4`), so `is_contiguous()` is `False`.

The same stride-reordering rule generalizes beyond 2D `.T`: calling **`x.permute(*dims)`** reorders all axes of an N-D tensor into any tuple order in O(1) by permuting `shape` and `stride` identically (for example, `x.permute(0, 2, 1)` swaps the last two axes of a 3D tensor without copying memory, producing a non-contiguous view).

## `.view()` vs `.reshape()` — and why `.view()` crashes

Both `.view(...)` and `.reshape(...)` reinterpret a tensor's shape without changing the logical sequence of elements, but they make **opposite contracts** about copying:

- **`.view(new_shape)` guarantees ZERO-COPY.** Because each axis in a `Tensor` header holds **only one constant stride**, merging non-contiguous axes into one axis is algebraically impossible whenever stepping through the merged axis requires different jumps (e.g., flattening transposed `x.T` with stride `(1, 6)` jumps `+6` within a row and `-17` across rows!). `.view()` refuses to allocate new memory and raises `RuntimeError` immediately.
- **`.reshape(new_shape)` guarantees SUCCESS.** It returns a zero-copy view whenever possible (just like `.view()`), and silently allocates a `.contiguous()` copy only when the strides cannot support a view.

```python
import torch

x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
xt = x.T  # shape (6, 4), stride (1, 6), non-contiguous!

try:
    _ = xt.view(-1)
except RuntimeError as e:
    print("view crashed:", str(e).splitlines()[0])
# view crashed: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.

r = xt.reshape(-1)
v = xt.contiguous().view(-1)
print("reshape matches:", torch.equal(r, v))  # True
print("reshape shared :", r.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())  # False (had to copy)
```

**Engineering rule of thumb:**
- Use **`.reshape(...)`** in everyday code when you simply want the target shape and don't care whether a rare copy happens.
- Use **`.view(...)`** (or `.contiguous().view(...)`) in performance-critical kernels when you *want* PyTorch to scream if an accidental non-contiguous copy would otherwise sneak in.

## Zero-stride `.expand()` vs `.repeat()` — and the overlapping-write trap

In modern LLMs (for example, expanding KV heads in Grouped-Query Attention in [Chapter 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md)), you often need to broadcast a size-1 dimension to size $k$:

- **`.expand(...)`** sets the broadcasted axis's **stride to `0`** — **zero memory allocated**, O(1) instant!
- **`.repeat(...)`** physically copies the numbers into a brand-new contiguous buffer (`k×` RAM!).

```python
import torch

col = torch.tensor([[10.0], [20.0], [30.0]])  # shape (3, 1), stride (1, 1)

exp = col.expand(3, 4)   # zero-copy view!
rep = col.repeat(1, 4)   # allocates fresh 12-element buffer!

print("expand stride:", exp.stride(), "shares:", exp.untyped_storage().data_ptr() == col.untyped_storage().data_ptr())
# expand stride: (1, 0) shares: True
print("repeat stride:", rep.stride(), "shares:", rep.untyped_storage().data_ptr() == col.untyped_storage().data_ptr())
# repeat stride: (4, 1) shares: False
```

**Why you must NEVER mutate an `.expand()` view in-place:** because `exp.stride() == (1, 0)`, every column in row `0` (`exp[0, 0]`, `exp[0, 1]`, `exp[0, 2]`, `exp[0, 3]`) points to the **exact same float** in `UntypedStorage`! Writing to `exp` in-place either fails with an overlapping-memory `RuntimeError` or silently corrupts every aliased position. If you need to mutate after expanding, call `.clone()` first.

```python
import torch

col = torch.tensor([[10.0], [20.0], [30.0]])
exp = col.expand(3, 4)

try:
    exp += 1.0
except RuntimeError as e:
    print("Blocked:", e)
# Blocked: unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation.
```

> [!important] Forward causal link to Autograd ([Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md))
> Keep this shared-`UntypedStorage` model in your back pocket: once autograd begins saving tensors for `.backward()`, mutating **any** zero-copy view (`.T`, slice, or `.detach()`) modifies the underlying storage and bumps the base tensor's `_version` counter too — causing silent-looking view edits to crash `.backward()` later!

> [!example]- Unfold: Bonus zero-copy diagonal with `as_strided`
> Remember Puzzle 2 from Chapter 01 (extracting the diagonal of an $n \times n$ matrix)? Moving from `(i, i)` to `(i+1, i+1)` advances `+1` row and `+1` column, which is **`A.stride(0) + A.stride(1)` elements** in `UntypedStorage`!
> ```python
> import torch
>
> A = torch.arange(16, dtype=torch.float32).reshape(4, 4)
> diag_view = A.as_strided(size=(4,), stride=(A.stride(0) + A.stride(1),))
> print("diag  :", diag_view.tolist())  # [0.0, 5.0, 10.0, 15.0]
> print("shares:", diag_view.untyped_storage().data_ptr() == A.untyped_storage().data_ptr())  # True
> ```
> Use `as_strided` with care: it performs no bounds checking against the logical shape, and if you pass a non-contiguous slice with a non-zero `storage_offset()`, you must forward `storage_offset=A.storage_offset()` explicitly!

## Check your understanding

> [!question] Exercise 1 — Predict all three internals fields
> Given `x = torch.arange(20, dtype=torch.float32).reshape(4, 5)` (shape `(4, 5)`, stride `(5, 1)`, offset `0`), predict `is_contiguous()`, `shares_storage`, `storage_offset()`, and `stride()` for:
> 1. `a = x[2:, 1:]`
> 2. `b = x[2:, :]`
> 3. `c = x[:, :1].expand(4, 5)`
> 4. `d = x.T.contiguous()`

> [!example]- Reveal answer
> 1. `a = x[2:, 1:]`: `is_contiguous=False`, `shares_storage=True`, `storage_offset=11` (`2*5 + 1`), `stride=(5, 1)` (shape `(2, 4)` needs row stride `4`, not `5`).
> 2. `b = x[2:, :]`: `is_contiguous=True`, `shares_storage=True`, `storage_offset=10` (`2*5 + 0`), `stride=(5, 1)` (no gaps between elements!).
> 3. `c = x[:, :1].expand(4, 5)`: `is_contiguous=False`, `shares_storage=True`, `storage_offset=0`, `stride=(5, 0)`.
> 4. `d = x.T.contiguous()`: `is_contiguous=True`, `shares_storage=False`, `storage_offset=0`, `stride=(4, 1)` (new C-order buffer for shape `(5, 4)`).

> [!question] Exercise 2 — Why does `x.permute(0, 2, 1).view(2, 12)` crash?
> Suppose `x = torch.randn(2, 3, 4)`. What is `x.permute(0, 2, 1).stride()`, and how do you flatten the last two axes cleanly?

> [!example]- Reveal answer
> `x` has shape `(2, 3, 4)` and stride `(12, 4, 1)`. After `.permute(0, 2, 1)`, the shape is `(2, 4, 3)` and the stride is `(12, 1, 4)` — non-contiguous because the last two axes are swapped! Calling `.view(2, 12)` crashes because `.view()` refuses to copy. Use `x.permute(0, 2, 1).reshape(2, 12)` or `x.permute(0, 2, 1).contiguous().view(2, 12)`.

> [!question] Exercise 3 — Element stride vs NumPy byte stride
> For `t = torch.zeros((3, 5), dtype=torch.float64)` (`element_size() == 8`), what is `t.stride()` in PyTorch vs `t.numpy().strides` in NumPy?

> [!example]- Reveal answer
> In PyTorch, `t.stride()` is **`(5, 1)`** (elements). In NumPy, `t.numpy().strides` is **`(40, 8)`** (bytes: `5 * 8 = 40`, `1 * 8 = 8`).

> [!question] Exercise 4 — `.contiguous()` on a contiguous tensor
> If `y = x.contiguous()` where `x = torch.arange(6).reshape(2, 3)`, and you then execute `y[0, 0] = 999`, what is `x[0, 0]`?

> [!example]- Reveal answer
> **`999`!** Because `x` was *already* contiguous, `x.contiguous()` returned a no-op view sharing the exact same `UntypedStorage`. Use `.clone()` whenever you need an independent copy.

## Key takeaways

> [!summary] Mental model capsule
> - A PyTorch `Tensor` is a metadata header `(shape, stride, storage_offset)` over a flat 1D `UntypedStorage` buffer; coordinate $(i, j)$ lives at flat element `storage_offset + i*stride[0] + j*stride[1]`.
> - **Elements, not bytes:** PyTorch's `stride()` and `storage_offset()` count *elements* (unlike NumPy's byte strides).
> - `.T`, slicing, and `.expand()` are O(1) zero-copy views sharing storage; `.expand()` achieves zero-copy broadcasting by setting `stride = 0` (never mutate it in-place!).
> - `.contiguous()` allocates new storage **only** if `is_contiguous()` is `False`; `.clone()` **always** allocates a fresh copy.
> - `.view()` guarantees zero-copy and throws on incompatible strides; `.reshape()` returns a view when possible and copies when required.

---

[← Previous: 01. From NumPy to PyTorch Tensors](01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md) · [↑ Course Roadmap](index.md) · [Next: 03. How Autograd Works — Computation Graphs and Reverse-Mode AD →](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md)
