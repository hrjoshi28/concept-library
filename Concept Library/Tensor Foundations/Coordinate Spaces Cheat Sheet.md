---
title: "Coordinate Spaces Cheat Sheet"
aliases:
  - NumPy Coordinate Spaces Cheat Sheet
  - NumPy Shape Derivation Reference
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - indexing
  - broadcasting
  - reference
description: One-glance coordinate-space desk reference unifying basic slicing, broadcasting, boolean masking, fancy indexing, reshaping, and 4D shape derivation.
publish: true
---

> [!abstract] Unifying mantra
> *Indexing is sampling. Broadcasting is coordinate alignment. Boolean masking is enumeration. Reshaping is re-addressing.*
>
> Treat a tensor $A$ of shape $(a, b, c)$ as a function on a discrete coordinate space, $A : [0, a) \times [0, b) \times [0, c) \to \text{values}$. Derive every output shape in seconds by asking **4 Diagnostic Questions**:
>
> 1. **Which axes are sampled vs preserved?** Scalar fixes & drops an axis; `:` preserves it; `None` inserts a size-1 axis without consuming one; an integer array replaces its axis with its own shape; a boolean mask consumes its covered axes.
> 2. **Do advanced index shapes broadcast?** Multiple integer index arrays jointly define one coordinate field via right-to-left broadcasting — they are **never** concatenated (`(3, 1)` and `(1, 4)` $\to (3, 4)$).
> 3. **Are advanced indices adjacent or separated?** Adjacent integer arrays place their broadcast shape *in place*; separated by a slice, `...`, or `None`, their broadcast shape jumps to the **front**.
> 4. **Is this a view or a copy?** Basic slicing, `None`, `squeeze`, and `transpose` return zero-copy views; `reshape`/`ravel` view when strides allow; integer/boolean advanced indexing and `flatten()` always copy on read.

---

## Interactive coordinate-space & 4D shape predictor

Switch between paired diagonal gathers, Cartesian grids, boolean masks, the `mask.astype(int)` trap, and adjacent vs. non-adjacent 4D fancy indexing — enable **Quiz Mode** to predict the shape and view/copy badge before revealing:

<iframe class="note-explorer numpy-coord-lab" title="Interactive NumPy coordinate spaces and 4D shape predictor lab" src="../Media/NumPy/coordinate-spaces-lab.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the coordinate spaces & 4D shape lab](../Media/NumPy/coordinate-spaces-lab.htm)

---

## Visual reference maps

![Coordinate spaces map: paired diagonal vs Cartesian grid indexing, the 3-stage boolean mask pipeline, and zero-copy reshape re-addressing.](../Media/NumPy/coordinate-spaces-map.svg)

![Singleton axis insertion x[:, None] vs x[None, :] and the 2D-to-1D C-order coordinate bijection.](../Media/NumPy/c-order-readdressing.svg)

---

## 4D `(a, b, c, d)` shape-derivation lookup table

Assume `X` is a C-contiguous 4D array with concrete shape `(a, b, c, d) = (5, 6, 7, 8)`, scalar `i = 1`, valid integer arrays `I, J, K` with broadcast shape `(p, q) = (2, 3)`, and standalone boolean masks `M1 (5,)`, `M2 (5, 6)`, `M3 (5, 6, 7)`, `M4 (5, 6, 7, 8)` with `n_true` `True` entries (concrete example counts: `3, 7, 11, 19`).

| # | Expression | General shape | Concrete shape on `(5, 6, 7, 8)` | Memory | Chapter |
| --- | --- | --- | --- | --- | --- |
| 1 | `X[i]` | `(b, c, d)` | `(6, 7, 8)` | **View** (drops axis 0) | [Ch 03](03%20-%20Indexing,%20Slicing,%20and%20Views%20vs%20Copies.md) |
| 2 | `X[[i]]` | `(1, b, c, d)` | `(1, 6, 7, 8)` | **Copy** (1D fancy index) | [Ch 09](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) |
| 3 | `X[:, None]` | `(a, 1, b, c, d)` | `(5, 1, 6, 7, 8)` | **View** (inserts singleton) | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md) |
| 4 | `X[I]`, `I.shape == (p, q)` | `(p, q, b, c, d)` | `(2, 3, 6, 7, 8)` | **Copy** | [Ch 09](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) |
| 5 | `X[I, J]`, bcast `(p, q)` | `(p, q, c, d)` | `(2, 3, 7, 8)` | **Copy** | [Ch 06](06%20-%20Broadcasting.md), [Ch 09](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) |
| 6 | `X[I, J, K]`, bcast `(p, q)` | `(p, q, d)` | `(2, 3, 8)` | **Copy** | [Ch 06](06%20-%20Broadcasting.md), [Ch 09](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) |
| 7 | `X[M1]`, bool `(a,)` | `(n_true, b, c, d)` | `(3, 6, 7, 8)` | **Copy** | [Ch 08](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) |
| 8 | `X[M2]`, bool `(a, b)` | `(n_true, c, d)` | `(7, 7, 8)` | **Copy** | [Ch 08](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) |
| 9 | `X[M3]`, bool `(a, b, c)` | `(n_true, d)` | `(11, 8)` | **Copy** | [Ch 08](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) |
| 10 | `X[M4]`, bool `(a, b, c, d)` | `(n_true,)` | `(19,)` | **Copy** | [Ch 08](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) |
| 11 | `X.reshape(a * b, c, d)` | `(ab, c, d)` | `(30, 7, 8)` | **View** (if C-contiguous) | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md), [Ch 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) |
| 12 | `X.reshape(a, -1, d)` | `(a, bc, d)` (nonempty) | `(5, 42, 8)` | **View** (if C-contiguous) | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md), [Ch 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) |
| 13 | `X.transpose(0, 2, 1, 3)` | `(a, c, b, d)` | `(5, 7, 6, 8)` | **View** (reordered strides) | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md), [Ch 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) |

> [!warning] Trap 1 — Non-adjacent advanced indices jump to the front
> With `X.shape == (5, 6, 7, 8)` and integer arrays `I, J` both of shape `(2, 3)`:
> ```python
> X[:, I, J, :].shape   # (5, 2, 3, 8)  <- adjacent: (2, 3) stays in place between 5 and 8
> X[:, I, :, J].shape   # (2, 3, 5, 7)  <- separated by ':': (2, 3) jumps to axis 0!
> ```
> Whenever two advanced indices are separated by a slice (`:`), ellipsis (`...`), or `None`, NumPy has no unambiguous single insertion slot — so it moves the broadcast advanced-index shape to the **very front** of the output.

> [!warning] Trap 2 — Boolean mask vs. integer array (`mask.astype(int)`)
> A boolean array is a **predicate** (`A[mask] == A[np.nonzero(mask)]`), not an address table. Casting a `(3, 4)` mask to `int` turns `True`/`False` into integer row addresses `1` and `0` on **axis 0 only**:
> ```python
> A = np.arange(24).reshape(3, 4, 2)
> mask = np.array([[True, False, True, False],
>                  [False, True, False, False],
>                  [True, False, False, True]])   # (3, 4), n_true == 5
>
> A[mask].shape                # (5, 2)         <- bool: consumes axes 0 & 1, enumerates True coords
> A[mask.astype(int)].shape    # (3, 4, 4, 2)   <- int: replaces axis 0 with (3, 4), keeps (4, 2)!
> ```
> Also remember: standalone boolean masks must match their covered leading dimensions **exactly** — a `(3, 1)` boolean mask does not broadcast to `(3, 4)`.

---

## Preserving elements, merging axes & zero-copy strides

### Preserves all elements?

For `A` of shape `(a, b, c)` and `S` of shape `(a, 1, c)` (there is no basic indexing token that merges non-singleton dimensions — use `reshape`):

| Operation | Input $\to$ Output | Preserves all elements? | Memory | Chapter |
| --- | --- | --- | --- | --- |
| `A[:, None]` | `(a, b, c)` $\to$ `(a, 1, b, c)` | **Yes** (inserts size-1 axis) | View | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md) |
| `A[:, 0, :]` | `(a, b, c)` $\to$ `(a, c)` | **Only if $b = 1$** (else drops $b - 1$ slices) | View | [Ch 03](03%20-%20Indexing,%20Slicing,%20and%20Views%20vs%20Copies.md) |
| `S.squeeze(axis=1)` | `(a, 1, c)` $\to$ `(a, c)` | **Yes** (exact inverse of `None`) | View | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md) |
| `A.reshape(-1, c)` | `(a, b, c)` $\to$ `(ab, c)` | **Yes** (re-addresses in C order) | View if C-contiguous, else Copy | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md), [Ch 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) |
| `A.sum(axis=1)` | `(a, b, c)` $\to$ `(a, c)` | **No** (aggregates across axis 1) | New array | [Ch 07](07%20-%20Reductions,%20Axis,%20and%20Keepdims.md) |

### Three equivalent ways to merge leading axes

Under C-order (row-major) re-addressing, every `(i, j)` pair maps bijectively to linear index $k = i b + j$ with inverse $i = \lfloor k / b \rfloor$, $j = k \bmod b$, so $R[k, \ell] = A[\lfloor k / b \rfloor, k \bmod b, \ell]$:

```python
import numpy as np

A = np.arange(24, dtype=np.int64).reshape(3, 4, 2)
a, b, c = A.shape

# 1. Reshape — preferred: O(1) zero-copy view when C-contiguous
R_reshape = A.reshape(a * b, c)                     # (12, 2), shares_memory == True

# 2. Integer indexing via unravel_index (or k // b, k % b) — explicit bijection, allocates copy
k = np.arange(a * b)
R_unravel = A[np.unravel_index(k, (a, b))]          # (12, 2), shares_memory == False

# 3. Boolean indexing with an all-True mask — enumerates every (i, j) pair, allocates copy
R_bool = A[np.ones((a, b), dtype=bool)]             # (12, 2), shares_memory == False

assert np.array_equal(R_reshape, R_unravel) and np.array_equal(R_reshape, R_bool)
```

### Algebraic zero-copy stride rule (`s0 == b * s1`)

For an ordinary strided 3D array, $\text{address}(i, j, \ell) = \text{base} + i s_0 + j s_1 + \ell s_2$. Merging axes `0` and `1` into one linear axis $k = i b + j$ succeeds as a **zero-copy view** if and only if $s_0 = b \cdot s_1$:

$$i s_0 + j s_1 = i (b s_1) + j s_1 = (i b + j) s_1 = k s_1$$

- **Zero-copy case (`A` C-contiguous `int64`, shape `(3, 4, 2)`):** `A.strides == (64, 16, 8)` satisfies $64 = 4 \times 16$, so $i \cdot 64 + j \cdot 16 = (4i + j) \cdot 16$. `A.reshape(12, 2)` simply drops `64` to give strides `(16, 8)` with `np.shares_memory(A, R_reshape) == True`.
- **Forced-copy case (`AT = A.transpose(1, 0, 2)`, shape `(4, 3, 2)`):** `AT.strides == (16, 64, 8)` violates $s_0 = b s_1$ ($16 \ne 3 \times 64$), so `AT.reshape(12, 2)` cannot write the offset as $k \cdot s'$ and must allocate a copy (`np.shares_memory(A, AT.reshape(12, 2)) == False`). See [Ch 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md).

---

## Rapid-fire active-recall shape drills

Reset to `A = np.arange(24).reshape(3, 4, 2)` (`a = 3, b = 4, c = 2`). For each drill, predict **both** the exact output shape and whether it is a **View** or a **Copy** before opening the reveal.

> [!question] Drill 1
> What is the shape and memory behavior of `A[:, None, :, 0]`?

> [!example]- Reveal answer
> **Shape:** `(3, 1, 4)` · **Memory:** **View**
>
> **Why:** Preserve axis 0 (`3`), insert a singleton axis (`1`) without consuming an original axis, preserve axis 1 (`4`), and fix axis 2 at `0` (dropping length `2`). Only basic slicing and `None` are used, so it is a zero-copy view.

> [!question] Drill 2
> What is the shape and memory behavior of `A[np.array([[0, 2], [1, 0]])]`?

> [!example]- Reveal answer
> **Shape:** `(2, 2, 4, 2)` · **Memory:** **Copy**
>
> **Why:** A single integer array of shape `(2, 2)` indexes axis 0, replacing axis 0 (`3`) with `(2, 2)` while keeping the remaining trailing axes `(4, 2)` intact. Advanced integer indexing always copies on read.

> [!question] Drill 3
> What is the shape and memory behavior of `A[np.arange(3)[:, None], np.arange(4)]`?

> [!example]- Reveal answer
> **Shape:** `(3, 4, 2)` · **Memory:** **Copy** (values equal `A`, new buffer)
>
> **Why:** The two adjacent integer index arrays have shapes `(3, 1)` and `(4,)`. Right-to-left broadcasting aligns `(4,)` as `(1, 4)`, yielding joint coordinate field `(3, 4)` across axes 0 and 1, followed by preserved axis 2 (`2`).

> [!question] Drill 4
> What is the shape and memory behavior of `A[A[:, :, 0] > 10]`?

> [!example]- Reveal answer
> **Shape:** `(6, 2)` · **Memory:** **Copy**
>
> **Why:** `A[:, :, 0]` has shape `(3, 4)` and holds the even values `0, 2, 4, ..., 22`. Exactly **6** entries (`12, 14, 16, 18, 20, 22`) satisfy `> 10`, so the `(3, 4)` boolean mask consumes axes 0 and 1 and enumerates 6 length-`2` vectors.

> [!question] Drill 5
> What is the shape and memory behavior of `A.reshape(-1, 4)`?

> [!example]- Reveal answer
> **Shape:** `(6, 4)` · **Memory:** **View** (since `A` is C-contiguous)
>
> **Why:** `24 / 4 = 6`, so `-1` resolves to `6`. All 24 elements are preserved in C order, **but** notice that this re-chunks across the original length-`2` last axis — pairing adjacent 2-vectors into length-`4` rows.

> [!question] Drill 6
> What is the shape and memory behavior of `A[:, 1:2, :].squeeze(1)`?

> [!example]- Reveal answer
> **Shape:** `(3, 2)` · **Memory:** **View**
>
> **Why:** The slice `1:2` retains axis 1 with size `1` (`(3, 1, 2)`), discarding columns `0, 2, 3`; `.squeeze(1)` then removes that size-1 axis to yield `(3, 2)` — identical in shape and memory behavior to `A[:, 1, :]`.

> [!question] Drill 7
> What is the shape and memory behavior of `A[np.ones((3, 4), dtype=int)]`?

> [!example]- Reveal answer
> **Shape:** `(3, 4, 4, 2)` · **Memory:** **Copy**
>
> **Why:** Because `dtype=int` (not `bool`), this is an integer index array filled with `1`s indexing **axis 0 only** — every cell retrieves `A[1]` of shape `(4, 2)`, replacing axis 0 with `(3, 4)` to give `(3, 4, 4, 2)`. With `dtype=bool` instead, it enumerates all 12 `(i, j)` pairs and returns `(12, 2)`.

---

[↑ NumPy Foundations Roadmap](index.md) · [Ch 09: Fancy Indexing →](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) · [Ch 13: Capstone →](13%20-%20Capstone%20-%20Putting%20All%20Fundamentals%20Together.md)
