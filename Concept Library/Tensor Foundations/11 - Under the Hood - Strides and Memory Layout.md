---
title: "11. Under the Hood — Strides and Memory Layout"
aliases:
  - Under the Hood — Strides and Memory Layout
  - Strides and Memory Layout
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - strides
  - memory-layout
description: Connect logical array shapes to physical 1D byte buffers via strides, contiguity, zero-copy views, and reshape copy semantics.
publish: true
---

> [!abstract] Central idea
> **Shape is logical; strides are physical.** Every `ndarray` maps a coordinate `(i_0, i_1, ...)` into a flat 1D byte buffer via $\text{offset} = i_0 s_0 + i_1 s_1 + \dots$, making slicing, reversing, transposing, and broadcasting O(1) metadata edits with zero bytes copied.
>
> **You will be able to:** compute the byte offset of any coordinate from `.strides`, explain how views (including negative-stride reverses and zero-stride broadcasts) share memory, predict when `reshape` silently copies, and read C vs Fortran contiguity flags.

## Why this matters

Back in Chapters 03, 05, and 06, we stated three striking facts without proving how NumPy pulls them off: basic slices share memory, `.T` returns a view instantly, and broadcasting reuses values without tiling inputs. All three come from a single two-line data structure inside every `ndarray`: a **1D byte buffer** plus a tuple of **strides**.

## From 2D coordinates to 1D bytes

Create a tiny `(2, 3)` matrix of 32-bit integers (`itemsize == 4` bytes per element):

```python
import numpy as np

a = np.arange(6, dtype=np.int32).reshape(2, 3)
# [[0, 1, 2],
#  [3, 4, 5]]

print(a.shape, a.itemsize, a.strides)  # (2, 3) 4 (12, 4)
```

In RAM, there is no 2D grid — just 24 consecutive bytes holding six `int32` values:

```text
Byte offset:   0    4    8   12   16   20
Buffer value: [ 0 |  1 |  2 |  3 |  4 |  5 ]
Coordinate:  (0,0)(0,1)(0,2)(1,0)(1,1)(1,2)
```

`a.strides == (12, 4)` tells NumPy how many **bytes** to jump when you add `1` to each coordinate:
- Advancing `1` along axis `0` (next row) skips 3 `int32` cells → `3 × 4 = 12` bytes.
- Advancing `1` along axis `1` (next column) skips 1 `int32` cell → `1 × 4 = 4` bytes.

So for *any* coordinate `(i, j)` in a 2D array with strides `(s0, s1)`:

$$
\text{byte offset}(i, j) = i \cdot s_0 + j \cdot s_1
$$

Trace `a[1, 2]`: $1 \times 12 + 2 \times 4 = 20$ bytes. Dividing by `itemsize = 4` lands on element `5` in the buffer!

## Four O(1) zero-copy metadata views

Because NumPy computes addresses with that single dot product, changing `.shape`, `.strides`, and the starting pointer creates entirely new views **without copying a single byte**:

```python
import numpy as np

a = np.arange(6, dtype=np.int32).reshape(2, 3)

t = a.T                                  # transpose: swap shape & strides
s = a[:, ::2]                            # step slice: double column stride
r = a[:, ::-1]                           # reverse: negative column stride!

v = np.array([10, 20, 30], dtype=np.int32)
b = np.broadcast_to(v, (2, 3))           # broadcast: ZERO row stride!

print("original :", a.shape, a.strides)  # (2, 3) (12, 4)
print("transpose:", t.shape, t.strides)  # (3, 2) (4, 12)
print("step     :", s.shape, s.strides)  # (2, 2) (12, 8)
print("reverse  :", r.shape, r.strides)  # (2, 3) (12, -4)
print("broadcast:", b.shape, b.strides)  # (2, 3) (0, 4)
print("writeable:", b.flags['WRITEABLE'])  # False
```

Trace one coordinate in each view to see the physical mechanism:

| View | Shape | Strides (bytes) | Trace one coordinate | Shares memory? |
| --- | --- | --- | --- | --- |
| `a` | `(2, 3)` | `(12, 4)` | `a[1, 2]` → `1*12 + 2*4 = 20` → `5` | — |
| `a.T` | `(3, 2)` | `(4, 12)` | `a.T[0, 1]` → `0*4 + 1*12 = 12` → `3` | `True` |
| `a[:, ::2]` | `(2, 2)` | `(12, 8)` | `s[1, 1]` → `1*12 + 1*8 = 20` → `5` | `True` |
| `a[:, ::-1]` | `(2, 3)` | `(12, -4)` | starts at byte `8` (`2`), steps `-4` per column → `[2, 1, 0]` | `True` |
| `broadcast_to(v, (2, 3))` | `(2, 3)` | `(0, 4)` | `b[1, 2]` → `1*0 + 2*4 = 8` → `30` (same byte as `b[0, 2]`!) | `True` (read-only) |

Look at that last row: **a stride of `0` is literally how Chapter 06 broadcasting works under the hood.** Adding `1` to the row index adds `0` bytes, so every row reads the exact same memory. NumPy marks `b` read-only (`WRITEABLE == False`) so writing to `b[0, 0]` cannot accidentally overwrite `b[1, 0]`.

Switch between **Original**, **Transpose**, **Every second column**, and **Reshape (3, 2)** below and click cells to watch the exact byte offset highlight the unchanged 1D `int32` buffer:

<iframe class="note-explorer tensor-lab" title="Memory strides laboratory" src="../Media/NumPy/tensor-lab.htm#strides-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the strides lab](../Media/NumPy/tensor-lab.htm#strides-only)

## Contiguity, memory order, and when `reshape` must copy

Two memory orders dominate numerical computing:

- **C-order (row-major, NumPy default):** the **last** axis varies fastest in memory (`strides[-1] == itemsize`). `a.flags['C_CONTIGUOUS']` is `True`.
- **Fortran-order (column-major, `order='F'`):** the **first** axis varies fastest (`strides[0] == itemsize`). `a.T` is **not** C-contiguous — it is F-contiguous!

```python
import numpy as np

a = np.arange(6, dtype=np.int32).reshape(2, 3)
f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32, order='F')

print("a   C / F:", a.flags['C_CONTIGUOUS'], a.flags['F_CONTIGUOUS'])      # True False
print("a.T C / F:", a.T.flags['C_CONTIGUOUS'], a.T.flags['F_CONTIGUOUS'])  # False True
print("f   C / F:", f.flags['C_CONTIGUOUS'], f.flags['F_CONTIGUOUS'], f.strides)  # False True (4, 8)
```

This directly explains the mystery from Chapter 05: **when does `reshape` return a view versus a copy?**

```python
import numpy as np

a = np.arange(6, dtype=np.int32).reshape(2, 3)

r_view = a.reshape(3, 2)       # C-order stream [0,1,2,3,4,5] -> strides (8, 4)
r_copy = a.T.reshape(6)        # C-order stream of a.T is [0,3,1,4,2,5] -> non-uniform jumps!

print("a.reshape(3, 2) shares memory:", np.shares_memory(a, r_view))   # True
print("a.T.reshape(6)  shares memory:", np.shares_memory(a, r_copy))   # False

# Explicitly make a C-contiguous copy only if needed (no-op if already C-contiguous):
c_safe = np.ascontiguousarray(a.T)
print("ascontiguousarray C-contig:", c_safe.flags['C_CONTIGUOUS'], c_safe.strides)  # True (8, 4)
```

Trace *why* `a.T.reshape(6)` had to copy: reading `a.T` in C-order visits values `[0, 3, 1, 4, 2, 5]`, whose byte offsets in `a`'s buffer are `[0, 12, 4, 16, 8, 20]` — jumps of `+12, -8, +12, -8, +12`. A 1D array has only **one** stride, so no single constant step can walk those offsets. NumPy has no choice but to allocate a fresh contiguous buffer and copy the elements into it.

**Cache-locality intuition:** CPUs fetch RAM in contiguous cache lines (typically 64 bytes). Scanning along the axis with the **smallest stride** (columns in C-order, rows in F-order) uses every byte fetched into cache; stepping across huge strides jumps across cache lines and runs dramatically slower on large arrays.

## Master View vs Copy Reference (Chapters 01–11)

| Operation | Example | View or Copy? | Why |
| --- | --- | --- | --- |
| Basic slice / step / reverse | `a[1:3]`, `a[:, ::2]`, `a[:, ::-1]` | **View** | Constant stride + offset edit |
| Transpose / swapaxes | `a.T`, `a.swapaxes(-1, -2)` | **View** | Permutes `.shape` and `.strides` |
| `np.broadcast_to` | `np.broadcast_to(v, (2, 3))` | **View (read-only)** | Inserts `0` strides |
| `a.reshape(...)` | `a.reshape(3, 2)` vs `a.T.reshape(6)` | **View if stride-compatible, else Copy** | Needs uniform byte steps for new C-order |
| `a.ravel()` | `a.ravel()` vs `a.T.ravel()` | **View if contiguous, else Copy** | Same stride rule as `reshape(-1)` |
| `a.flatten()` | `a.flatten()` | **Always Copy** | Explicitly allocates a new 1D buffer |
| `a.astype(...)` | `a.astype(np.float64)` | **Copy** (by default) | Changes byte width / binary format |
| Boolean extraction | `X[valid]` | **Always Copy** | Irregular selection cannot use constant strides |
| Fancy integer indexing | `A[rows, cols]`, `a[[0, 2]]` | **Always Copy** | Arbitrary / repeated coordinates |
| Ufuncs, arithmetic, `@` | `a + b`, `np.exp(a)`, `A @ B` | **New Array** (unless `out=` given) | Computes new values into fresh storage |
| `concatenate` / `stack` | `np.concatenate([a, b])` | **Always Copy** | Merges separate buffers into one |

## Common pitfalls

1. **Assuming `reshape` or `ravel` never copies:** Calling `.T.reshape(-1)` on a 2 GB matrix silently allocates a second 2 GB array. Check `np.shares_memory(orig, res)` whenever memory budget is tight.
2. **Trying to write into a `broadcast_to` view:** `b[0, 0] = 99` raises `ValueError: assignment destination is read-only`. Call `.copy()` if you genuinely need an independent writable buffer.
3. **Confusing `a.reshape(3, 2)` with `a.T`:** Both produce shape `(3, 2)`, yet `a.reshape(3, 2)` keeps strides `(8, 4)` (re-chunking the flat buffer into rows `[0, 1], [2, 3], [4, 5]`), whereas `a.T` swaps strides to `(4, 12)` (rows `[0, 3], [1, 4], [2, 5]`).

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — Predict strides for a 3D `float64` tensor
> Let `B = np.zeros((3, 4, 5), dtype=np.float64)` (`itemsize == 8`). What is `B.strides`, and what is `B.swapaxes(0, 2).strides`?

> [!example]- Reveal answer
> `B.strides` is `(160, 40, 8)`: axis 2 steps 1 element (`8` bytes), axis 1 steps 5 elements (`5 × 8 = 40` bytes), and axis 0 steps `4 × 5 = 20` elements (`20 × 8 = 160` bytes). `B.swapaxes(0, 2)` swaps axes `0` and `2` in O(1), giving shape `(5, 4, 3)` and strides `(8, 40, 160)`.

> [!question] Exercise 2 — Negative + stepped stride trace
> On `a = np.arange(6, dtype=np.int32).reshape(2, 3)`, let `w = a[::-1, ::2]`. Predict `w.shape`, `w.strides`, and the value at `w[1, 1]`.

> [!example]- Reveal answer
> `w.shape == (2, 2)` and `w.strides == (-12, 8)`. Reversing axis 0 flips the row stride from `+12` to `-12` (row `0` is original row `1`, and row `1` is original row `0`); stepping by `2` doubles the column stride to `8` (columns `0` and `2`). So `w[1, 1]` reads `a[0, 2] == 2`.

> [!question] Exercise 3 — Will it copy?
> On `a = np.arange(6, dtype=np.int32).reshape(2, 3)`, predict `np.shares_memory(a, x)` for:
> 1. `x = a.ravel()`
> 2. `x = a.T.ravel()`
> 3. `x = a.T.ravel(order='F')`

> [!example]- Reveal answer
> 1. `True` — `a` is C-contiguous, so `ravel()` returns a 1D view with stride `(4,)`.
> 2. `False` — `a.T` is not C-contiguous, so default C-order `ravel()` must copy.
> 3. `True` — `a.T` *is* Fortran-contiguous! Walking `a.T` in column-major order reads `[0, 1, 2, 3, 4, 5]` with constant stride `(4,)`, so no copy is needed.

## Key takeaways

> [!summary] Mental model capsule
> - Every `ndarray` addresses a 1D byte buffer via $\text{offset} = \sum_k i_k s_k$; **shape** is logical, **strides** are physical.
> - Basic slicing, transposing, reversing (negative stride), and `broadcast_to` (zero stride) are O(1) zero-copy metadata edits.
> - `reshape` and `ravel` return views **only** when the requested traversal can be expressed with constant strides; otherwise they silently allocate a copy.
> - C-order puts the smallest stride last (row-major); Fortran-order puts it first (column-major). Verify sharing explicitly with `np.shares_memory`.

---

[← Previous: 10. Linear Algebra and Tensor Contractions](10%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md) · [↑ Course Roadmap](index.md) · [Next: 12. Capstone — Putting All Fundamentals Together →](12%20-%20Capstone%20-%20Putting%20All%20Fundamentals%20Together.md)
