---
title: "12. Under the Hood — Strides and Memory Layout"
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
description: Connect logical array shapes to physical 1D byte buffers via strides, contiguity, zero-copy views, overlapping sliding windows, and reshape copy semantics.
publish: true
---

> [!abstract] Central idea
> **Shape is logical; strides are physical.** Every `ndarray` maps a coordinate `(i_0, i_1, ...)` into a flat 1D byte buffer via $\text{offset} = i_0 s_0 + i_1 s_1 + \dots$, making slicing, reversing, transposing, broadcasting, and overlapping sliding windows O(1) metadata edits with zero bytes copied.
>
> **You will be able to:** compute the byte offset of any coordinate from `.strides`, build zero-copy 1D and 2D overlapping views with `sliding_window_view` (and avoid the non-contiguous `as_strided` pitfall), predict when `reshape` silently copies, and read C vs Fortran contiguity flags.

## Why this matters

Back in Chapters 03, 05, and 06, we stated three striking facts without proving how NumPy pulls them off: basic slices share memory, `.T` returns a view instantly, and broadcasting reuses values without tiling inputs. All three — plus zero-copy 2D convolution patches — come from a single two-line data structure inside every `ndarray`: a **1D byte buffer** plus a tuple of **strides**.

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

## Overlapping zero-copy views: `sliding_window_view` and `as_strided`

Zero strides let two coordinates point to the exact same element. **Repeated strides** let *sliding windows* overlap in memory with zero copies!

### 1D rolling windows

Suppose `x` has shape `(N,)` and stride `(s,)`. If we give a 2D view shape `(N - W + 1, W)` and strides `(s, s)`, then coordinate `(i, j)` lands at byte offset:

$$
i \cdot s + j \cdot s = (i + j) \cdot s \quad \Longleftrightarrow \quad x[i + j]
$$

`np.lib.stride_tricks.sliding_window_view` builds this exact view safely with full bounds checking:

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

x = np.arange(6, dtype=np.int32)               # shape (6,), strides (4,)
w = sliding_window_view(x, window_shape=3)     # shape (4, 3), strides (4, 4)

print("shape   :", w.shape)                    # (4, 3)  == (N - W + 1, W)
print("strides :", w.strides)                  # (4, 4)  == (s, s)
print("shares  :", np.shares_memory(x, w))     # True
print("windows :\n", w)
# [[0 1 2]
#  [1 2 3]
#  [2 3 4]
#  [3 4 5]]
print("rolling mean:", w.mean(axis=-1))        # [1. 2. 3. 4.]
```

### 2D image patches + Chapter 11 `np.tensordot`

The exact same idea works in 2D: `sliding_window_view(img, (kH, kW))` produces a 4D view of shape `(H_out, W_out, kH, kW)` with strides `(s0, s1, s0, s1)` — zero pixels copied! Pairing it directly with [Chapter 11](11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md)'s `np.tensordot` gives a clean, zero-copy 2D cross-correlation:

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

img = np.arange(1, 21, dtype=np.float64).reshape(4, 5)
kernel = np.array([[1., 0., -1.],
                   [1., 0., -1.],
                   [1., 0., -1.]])             # (3, 3) vertical edge detector

patches = sliding_window_view(img, kernel.shape)  # (2, 3, 3, 3)
print("patches shape  :", patches.shape)          # (2, 3, 3, 3)
print("patches strides:", patches.strides)        # (40, 8, 40, 8) == (s0, s1, s0, s1)
print("shares memory  :", np.shares_memory(img, patches))  # True

# Chapter 11 contraction over the two kernel axes (2, 3) vs (0, 1):
conv = np.tensordot(patches, kernel, axes=([2, 3], [0, 1]))  # (2, 3)
print("conv:\n", conv)
# [[-6. -6. -6.]
#  [-6. -6. -6.]]
print("top-left check:", (img[0:3, 0:3] * kernel).sum() == conv[0, 0])  # True
```

### Under the hood: `as_strided` and its critical pitfalls

Internally, `sliding_window_view` uses `np.lib.stride_tricks.as_strided(x, shape=..., strides=..., writeable=False)`. Understanding `as_strided` demystifies stride tricks — and exposes two dangerous bugs you must never write:

> [!warning] CRITICAL PITFALL: Always use `x.strides[0]`, NEVER `x.itemsize`, on strided inputs!
> Suppose `sub = base[::2]` is a stepped slice of `base = np.arange(10, dtype=np.int32)`. Its element width is still `sub.itemsize == 4`, **but its physical step between adjacent elements is `sub.strides[0] == 8`!** Passing `sub.itemsize` to `as_strided` silently reads the *skipped* bytes from `base` without raising any error:
>
> ```python
> import numpy as np
> from numpy.lib.stride_tricks import as_strided, sliding_window_view
>
> base = np.arange(10, dtype=np.int32)
> sub  = base[::2]                             # [0, 2, 4, 6, 8], itemsize=4, strides=(8,)
>
> # BUG: using sub.itemsize (4) reads skipped elements [1, 3] from base!
> wrong = as_strided(sub, shape=(3, 3), strides=(sub.itemsize, sub.itemsize), writeable=False)
>
> # RIGHT: use sub.strides[0] (8) — or just call sliding_window_view(sub, 3)!
> right = as_strided(sub, shape=(3, 3), strides=(sub.strides[0], sub.strides[0]), writeable=False)
> safe  = sliding_window_view(sub, 3)
>
> print("WRONG (itemsize):\n", wrong)          # [[0 1 2], [1 2 3], [2 3 4]]  <-- corrupted!
> print("RIGHT (strides) :\n", right)          # [[0 2 4], [2 4 6], [4 6 8]]
> print("matches safe    :", np.array_equal(right, safe))  # True
> ```
>
> **Why overlapping views must stay read-only (`writeable=False`):** In `right`, `right[0, 1]` and `right[1, 0]` point to the exact same byte address (`sub[1] == 2`). Writing into one window silently mutates neighboring windows (and `base`!), producing order-dependent aliasing bugs. Even worse, `as_strided` performs **zero bounds checking** — a single typo in `shape` or `strides` reads past the buffer into unowned memory or crashes Python. Always prefer `sliding_window_view`, and if you ever drop down to `as_strided`, always pass `writeable=False` and derive strides from `x.strides`.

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

By contrast, merging two adjacent axes `(a, b)` into `(a * b)` is a **zero-copy view** whenever the exact stride relation **$s_0 = b \cdot s_1$** holds. On `A = np.arange(24, dtype=np.int64).reshape(3, 4, 2)` (`b = 4`, `A.strides == (64, 16, 8)`), $s_0 = 64 = 4 \times 16 = b \cdot s_1$, so the byte offset factors cleanly into a single constant stride:

$$
i \cdot 64 + j \cdot 16 = (i \cdot 4 + j) \cdot 16 = k \cdot s_1
$$

```python
import numpy as np

A = np.arange(24, dtype=np.int64).reshape(3, 4, 2)
R = A.reshape(12, 2)
print(A.strides, R.strides)             # (64, 16, 8) (16, 8) -> s0 == 4 * s1
print(np.shares_memory(A, R))           # True (zero bytes moved!)
```

**Cache-locality intuition:** CPUs fetch RAM in contiguous cache lines (typically 64 bytes). Scanning along the axis with the **smallest stride** (columns in C-order, rows in F-order) uses every byte fetched into cache; stepping across huge strides jumps across cache lines and runs dramatically slower on large arrays.

## Master View vs Copy Reference (Chapters 01–12)

| Operation | Example | View or Copy? | Why |
| --- | --- | --- | --- |
| Basic slice / step / reverse | `a[1:3]`, `a[:, ::2]`, `a[:, ::-1]` | **View** | Constant stride + offset edit |
| Transpose / swapaxes | `a.T`, `a.swapaxes(-1, -2)` | **View** | Permutes `.shape` and `.strides` |
| `np.broadcast_to` | `np.broadcast_to(v, (2, 3))` | **View (read-only)** | Inserts `0` strides |
| `sliding_window_view` / `as_strided` | `sliding_window_view(img, (3, 3))` | **View** (keep read-only) | Reuses existing strides for overlapping windows |
| `np.asarray` | `np.asarray(a, dtype=a.dtype)` | **View if already matching `ndarray` & dtype, else Copy** | Avoids copy when buffer & dtype already match |
| `a.reshape(...)` | `a.reshape(3, 2)` vs `a.T.reshape(6)` | **View if stride-compatible, else Copy** | Needs uniform byte steps for new C-order |
| `a.ravel()` | `a.ravel()` vs `a.T.ravel()` | **View if contiguous, else Copy** | Same stride rule as `reshape(-1)` |
| `a.flatten()` | `a.flatten()` | **Always Copy** | Explicitly allocates a new 1D buffer |
| `a.astype(...)` | `a.astype(np.float64)` | **Copy** (by default) | Changes byte width / binary format |
| Boolean extraction | `X[valid]` | **Always Copy** | Irregular selection cannot use constant strides |
| Fancy integer indexing | `A[rows, cols]`, `a[[0, 2]]` | **Always Copy** | Arbitrary / repeated coordinates |
| `np.sort` / `np.take_along_axis` | `np.sort(a)`, `np.take_along_axis(a, idx, axis=1)` | **Always Copy** | Reorders or gathers arbitrary per-slice positions (`a.sort()` sorts in place) |
| `np.pad` | `np.pad(img, 1, mode='constant')` | **Always Copy** | Allocates a larger buffer with border elements |
| Ufuncs, arithmetic, `@` | `a + b`, `np.exp(a)`, `A @ B` | **New Array** (unless `out=` given) | Computes new values into fresh storage |
| `concatenate` / `stack` | `np.concatenate([a, b])` | **Always Copy** | Merges separate buffers into one |

## Common pitfalls

1. **Assuming `reshape` or `ravel` never copies:** Calling `.T.reshape(-1)` on a 2 GB matrix silently allocates a second 2 GB array. Check `np.shares_memory(orig, res)` whenever memory budget is tight.
2. **Trying to write into a `broadcast_to` view:** `b[0, 0] = 99` raises `ValueError: assignment destination is read-only`. Call `.copy()` if you genuinely need an independent writable buffer.
3. **Using `x.itemsize` or `writeable=True` in `as_strided`:** On a non-contiguous slice like `base[::2]`, `itemsize` silently reads skipped elements, and mutating overlapping windows corrupts shared elements. Prefer `sliding_window_view`, or derive strides strictly from `x.strides` with `writeable=False`.
4. **Confusing `a.reshape(3, 2)` with `a.T`:** Both produce shape `(3, 2)`, yet `a.reshape(3, 2)` keeps strides `(8, 4)` (re-chunking the flat buffer into rows `[0, 1], [2, 3], [4, 5]`), whereas `a.T` swaps strides to `(4, 12)` (rows `[0, 3], [1, 4], [2, 5]`).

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

> [!question] Exercise 4 — `sliding_window_view` on a stepped slice
> Let `base = np.arange(12, dtype=np.float64)` (`itemsize == 8`) and `sub = base[::2]` (length `6`). If `w = np.lib.stride_tricks.sliding_window_view(sub, 4)`, what are `w.shape`, `w.strides`, and `w[1, 2]`?

> [!example]- Reveal answer
> `sub` has strides `(16,)` (skipping 2 `float64`s = 16 bytes per step) and values `[0., 2., 4., 6., 8., 10.]`. Therefore `w.shape == (6 - 4 + 1, 4) == (3, 4)`, `w.strides == (16, 16)`, and `w[1, 2]` reads `sub[1 + 2] == sub[3] == 6.0` (with zero bytes copied).

## Key takeaways

> [!summary] Mental model capsule
> - Every `ndarray` addresses a 1D byte buffer via $\text{offset} = \sum_k i_k s_k$; **shape** is logical, **strides** are physical.
> - Basic slicing, transposing, reversing (negative stride), `broadcast_to` (zero stride), and `sliding_window_view` (repeated stride) are O(1) zero-copy metadata edits.
> - Combine `sliding_window_view(img, (kH, kW))` with `np.tensordot(..., axes=([2, 3], [0, 1]))` for clean, zero-copy 2D cross-correlation.
> - Prefer `sliding_window_view` over raw `as_strided`; if you must use `as_strided`, always derive strides from `x.strides` (never `x.itemsize`) and keep `writeable=False`.
> - `reshape` and `ravel` return views **only** when the requested traversal can be expressed with constant strides; otherwise they silently allocate a copy. Verify sharing explicitly with `np.shares_memory`.

---

[← Previous: 11. Linear Algebra and Tensor Contractions](11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md) · [↑ Course Roadmap](index.md) · [Next: 13. Capstone — Putting All Fundamentals Together →](13%20-%20Capstone%20-%20Putting%20All%20Fundamentals%20Together.md)
