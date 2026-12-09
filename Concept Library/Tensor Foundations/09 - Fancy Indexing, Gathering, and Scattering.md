---
title: "09. Fancy Indexing, Gathering, and Scattering"
aliases:
  - Fancy Indexing, Gathering, and Scattering
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - indexing
  - gather-scatter
description: Gather arbitrary coordinates with broadcasting integer index arrays, avoid copy and empty-sequence traps, and accumulate duplicate-index writes safely.
publish: true
---

> [!abstract] Central idea
> Integer index arrays act as coordinate lookup tables that broadcast against each other: matching shapes perform **paired** lookup, while orthogonal singleton axes build a **Cartesian grid**. Fancy reads always return copies, and duplicate-index writes require unbuffered scatter (`np.add.at` or `np.bincount`).
>
> **You will be able to:** predict the shape and values of paired, slice-plus-fancy, and Cartesian gathers; extract one token per sequence safely even when sequences are empty; and accumulate duplicate-index updates without losing counts.

## Why this matters

Basic slicing (Chapter 03) only selects evenly spaced ranges, and Boolean masking (Chapter 08) only says "keep or drop." Neither can reorder elements, repeat entries, or look up a *different* column in each row — such as grabbing each sequence's last valid token or each example's true class score. **Fancy indexing** (also called integer array indexing) lets you pass arrays of coordinates directly.

## 1D fancy indexing: output shape follows the index

Start with a four-element vector and pass an integer array of positions:

```python
import numpy as np

a = np.array([10, 20, 30, 40])
idx = np.array([2, 0, 2])

picked = a[idx]        # (3,) -> array([30, 10, 30])
grid_idx = np.array([[3, 1], [0, 0]])
grid = a[grid_idx]     # (2, 2) -> array([[40, 20], [10, 10]])
```

Trace one cell: `grid[0, 1]` looks up `grid_idx[0, 1] == 1`, then reads `a[1] == 20`. Notice three things basic slicing could never do:

- **Reordering** (`2` before `0`),
- **Repetition** (position `2` or `0` read twice), and
- **Shape control**: for a 1D array `a`, `a[idx]` always takes the exact shape of `idx`.

## Embedding lookup and N-D coordinate fields

When a single integer index array `idx` of shape `(p, q)` indexes axis `0` of an N-D array, NumPy **replaces axis `0` with `idx.shape`** and keeps every trailing axis intact:

$$
(V, d)\text{ indexed by }(p, q) \longrightarrow (p, q, d), \qquad (a, b, c)\text{ indexed by }(p, q) \longrightarrow (p, q, b, c)
$$

This is the exact mechanism behind neural-network **embedding lookup**: a token table `W` of shape `(V, d)` indexed by a batch of token IDs `idx` of shape `(B, T)` yields `(B, T, d)` where `R[b, t, :] = W[idx[b, t], :]`.

```python
import numpy as np

W = np.arange(15).reshape(5, 3)         # (V=5, d=3) embedding table
idx = np.array([[0, 2], [4, 1]])        # (B=2, T=2) token IDs

print(W[2].shape)                       # (3,)      — scalar index drops axis 0
print(W[[2]].shape)                     # (1, 3)    — 1-element fancy index keeps a length-1 axis
print(W[idx].shape)                     # (2, 2, 3) — replaces axis 0 with (2, 2)
print(W[idx][0, 1], W[idx[0, 1]])       # [6 7 8] [6 7 8]

# Contrast: if W_1d has shape (c,), each index retrieves a SCALAR, not a vector:
W_1d = np.arange(5)
print(W_1d[idx].shape)                  # (2, 2) == idx.shape
```

That contrast explains why an embedding table must have shape `(vocabulary_size, embedding_width)` rather than `(vocabulary_size,)` — indexing a 1D array always returns scalars with shape `idx.shape`.

The same rule scales when **two (or more) N-D integer index arrays** index leading axes simultaneously: both arrays jointly describe **one** shared coordinate field of their broadcast shape `(p, q)` — their shapes are **broadcast together, not concatenated**:

```python
import numpy as np

A = np.arange(24).reshape(3, 4, 2)      # (a=3, b=4, c=2)
I = np.array([[0, 2], [1, 0]])          # (2, 2)
J = np.array([[1, 3], [0, 2]])          # (2, 2)

print(A[I, J].shape)                    # (2, 2, 2) -> (p, q, c), NOT (2, 2, 2, 2, 2)
print(A[I, J, 0].shape)                 # (2, 2)    -> trailing scalar fixes axis 2
print(A[I, J].reshape(-1, 2).shape)     # (4, 2)

# Identity check: broadcasting (3, 1) and (1, 4) covers the full (3, 4) coordinate space
I_full = np.arange(3)[:, None]          # (3, 1)
J_full = np.arange(4)[None, :]          # (1, 4)
print(A[I_full, J_full].shape)          # (3, 4, 2)
print(np.array_equal(A[I_full, J_full], A))  # True
```

## 2D gathering: paired vs slice + fancy vs Cartesian

In 2D, passing two integer index arrays trips up almost every learner until they see all three patterns side by side on a **3-row** matrix with a strict subset of rows.

```python
import numpy as np

A = np.arange(12).reshape(3, 4)
# [[ 0,  1,  2,  3],
#  [ 4,  5,  6,  7],
#  [ 8,  9, 10, 11]]

rows = np.array([0, 2])
cols = np.array([1, 3])

paired = A[rows, cols]                    # (2,)   -> array([ 1, 11])
slice_fancy = A[:, cols]                  # (3, 2) -> array([[ 1,  3], [ 5,  7], [ 9, 11]])
cartesian = A[rows[:, None], cols[None, :]]  # (2, 2) -> array([[ 1,  3], [ 9, 11]])
cartesian_ix = A[np.ix_(rows, cols)]      # (2, 2) -> identical to cartesian
```

Why do those three expressions have completely different shapes `(2,)`, `(3, 2)`, and `(2, 2)`? **Because integer index arrays broadcast against each other using the exact Chapter 06 rule:**

| Pattern | Index shapes | Broadcasted coordinate shape | Coordinates read | Output shape |
| --- | --- | --- | --- | --- |
| `A[rows, cols]` (paired) | `(2,)` and `(2,)` | `(2,)` | `(0, 1)`, `(2, 3)` | `(2,)` |
| `A[:, cols]` (slice + fancy) | full slice `3` and `(2,)` | row slice stays `3`, col index `(2,)` | cols `1, 3` for all 3 rows | `(3, 2)` |
| `A[rows[:, None], cols[None, :]]` (Cartesian) | `(2, 1)` and `(1, 2)` | `(2, 2)` | `(0, 1)`, `(0, 3)`, `(2, 1)`, `(2, 3)` | `(2, 2)` |

Trace one coordinate in each:

- **Paired:** `paired[k]` reads `A[rows[k], cols[k]]`. So `paired[1]` reads `A[2, 3] == 11`.
- **Slice + fancy:** `slice_fancy[i, j]` reads `A[i, cols[j]]`. All three rows survive because `:` is a slice, not a subset.
- **Cartesian:** `cartesian[i, j]` reads `A[rows[i], cols[j]]`. So `cartesian[1, 0]` reads `A[rows[1], cols[0]] == A[2, 1] == 9`. `np.ix_(rows, cols)` is a convenient helper that builds `(rows[:, None], cols[None, :])` for you.

Toggle between **Paired**, **Sliced (:)**, and **Cartesian** on this exact `(3, 4)` grid to see which cells light up:

<iframe class="note-explorer tensor-lab" title="Fancy indexing laboratory" src="../Media/NumPy/tensor-lab.htm#index-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the indexing lab](../Media/NumPy/tensor-lab.htm#index-only)

## 3D gathering: trailing axes survive

Now bring our `(B, T, D)` token batch from Chapter 08. Sequence 0 has 2 valid tokens (last valid slot `1`); sequence 1 has 1 valid token (last valid slot `0`).

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])  # (2, 3, 2) = (B, T, D)
lengths = np.array([2, 1])

rows = np.arange(X.shape[0])   # array([0, 1])
last_slot = lengths - 1        # array([1, 0])

last_tokens = X[rows, last_slot]
# (2, 2) -> array([[6., 8.],
#                  [5., 1.]])
```

Trace `last_tokens[0]`: `rows[0] == 0` and `last_slot[0] == 1`, so NumPy selects `X[0, 1, :] == [6., 8.]`. Because we indexed axes `0` and `1` with matching `(2,)` arrays and left axis `2` untouched, the `(B, T)` pair collapses to one selection axis of length `2` while the trailing feature axis `D` survives intact → `(2, 2)`.

![Coordinate spaces map: paired diagonal vs Cartesian grid indexing, the 3-stage boolean mask pipeline, and zero-copy reshape re-addressing.](../Media/NumPy/coordinate-spaces-map.svg)

## Unifying boolean masks, fancy indexing, and reshaping

Now that you have seen reshaping (Chapter 05), `np.unravel_index` (Chapter 07), boolean masking & `np.nonzero` (Chapter 08), and fancy indexing (this chapter), notice how all three selection/layout mechanisms fit into **one** coordinate-space picture:

1. **Boolean masking is `np.nonzero` + paired fancy indexing.** For a boolean mask matching the leading axes of `A`, NumPy enumerates the `True` coordinates in C-order via `np.nonzero(mask)` (equivalently 1-arg `np.where(mask)`) and gathers those exact paired coordinates:

```python
import numpy as np

A = np.arange(24).reshape(3, 4, 2)
mask = np.array([
    [True,  False, True,  False],
    [False, True,  False, False],
    [True,  False, False, True],
])                                      # shape (3, 4), 5 True entries

I, J = np.nonzero(mask)                 # I=[0,0,1,2,2], J=[0,2,1,0,3]
print(A[mask].shape, A[I, J].shape)     # (5, 2) (5, 2)
print(np.array_equal(A[mask], A[np.nonzero(mask)]))  # True

# Boundary masks: all-True enumerates every leading coordinate; all-False returns 0 rows
print(A[np.ones((3, 4), dtype=bool)].shape)   # (12, 2)
print(A[np.zeros((3, 4), dtype=bool)].shape)  # (0, 2)
```

2. **Three equivalent ways to merge the first two axes.** Comparing them exposes the difference between **re-addressing** (`reshape`, zero-copy view when contiguous) and **sampling** (integer or boolean indexing, always a copy):

```python
import numpy as np

A = np.arange(24).reshape(3, 4, 2)
a, b, c = A.shape

# 1. Reshape (preferred): re-addresses coordinates with zero data copies
R_view = A.reshape(a * b, c)

# 2. Integer fancy indexing: explicitly builds C-order coordinates (Chapter 05 & 07)
k = np.arange(a * b)
R_int = A[k // b, k % b]
R_unravel = A[np.unravel_index(k, (a, b))]

# 3. Boolean masking: enumerates every leading (i, j) pair in row-major order
R_bool = A[np.ones((a, b), dtype=bool)]

assert np.array_equal(R_view, R_int)
assert np.array_equal(R_view, R_unravel)
assert np.array_equal(R_view, R_bool)

print(
    np.shares_memory(A, R_view),        # True  (zero-copy view)
    np.shares_memory(A, R_int),         # False (fancy indexing copies)
    np.shares_memory(A, R_bool),        # False (boolean masking copies)
)
```

All three produce bit-identical arrays in the exact same order, yet only `reshape` avoids copying data and allocating index arrays. Whenever every element is preserved and only the coordinate system changes, prefer `reshape`, `transpose`, or `squeeze`.

## Copy semantics: fancy reads always copy

Contrast basic slicing (Chapter 03) with fancy indexing:

```python
import numpy as np

a = np.array([10, 20, 30, 40])
sub_slice = a[1:3]         # view
sub_fancy = a[[0, 2]]      # copy!

print(np.shares_memory(a, sub_slice))  # True
print(np.shares_memory(a, sub_fancy))  # False

sub_fancy[0] = 999
print(a)                               # array([10, 20, 30, 40]) — unchanged

a[[0, 2]] = 999            # direct assignment DOES mutate a in place
print(a)                   # array([999,  20, 999,  40])
```

Arbitrary index lists can jump around or repeat cells, so NumPy cannot represent the result as a simple window into `a`. Reading with fancy indexing **always allocates a new copy**. Writing directly to `a[idx] = ...` still modifies `a` in place — which brings us to two classic traps.

## Common pitfalls

### Pitfall 1: Eager gather on empty sequences

Suppose sequence 0 is empty (`lengths = np.array([0, 1])`). It is tempting to guard the gather with `np.where`:

```python
# BUGGY: Python evaluates X[all_rows, lengths - 1] BEFORE np.where runs!
# lengths - 1 is [-1, 0].
# - When T > 0, index -1 silently reads the last padding slot (NaN/inf!).
# - When T == 0, index -1 immediately crashes with IndexError!
```

> [!warning] Never hide an invalid index inside `np.where`
> Python always evaluates every argument of `np.where(cond, x, y)` *before* calling `np.where`. An out-of-bounds index inside `x` crashes even where `cond` is `False`.

The safe pattern is **filter first, then gather and scatter into a pre-allocated zero buffer**:

```python
import numpy as np

def gather_last_valid(X, lengths):
    B, T, D = X.shape
    rows = np.flatnonzero(lengths > 0)
    last_valid = np.zeros((B, D), dtype=X.dtype)
    last_valid[rows] = X[rows, lengths[rows] - 1]
    return last_valid

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])
print(gather_last_valid(X, np.array([0, 1])))
# [[0. 0.]
#  [5. 1.]]

X_empty = np.empty((2, 0, 2), dtype=np.float64)
print(gather_last_valid(X_empty, np.array([0, 0])))
# [[0. 0.]
#  [0. 0.]]
```

When `lengths` is `[0, 1]`, `rows` is `array([1])`, so NumPy only ever indexes valid row `1` at slot `0`. When `T == 0`, `rows` is empty (`array([], dtype=int64)`), so the gather reads zero elements and never touches out-of-bounds `-1`.

### Pitfall 2: Duplicate-index scatter-add (`bins[idx] += 1`)

Suppose you want to count how many times each bin index appears in `idx = np.array([1, 1, 3])`:

```python
import numpy as np

idx = np.array([1, 1, 3])

# BUGGY: buffered read-modify-write loses duplicate updates!
bins_bad = np.zeros(4)
bins_bad[idx] += 1
print(bins_bad)  # [0. 1. 0. 1.]  <-- bin 1 got 1 instead of 2!

# FIX 1: unbuffered in-place scatter-add (works for any dimensions & weights)
bins_at = np.zeros(4)
np.add.at(bins_at, idx, 1)
print(bins_at)   # [0. 2. 0. 1.]

# FIX 2: np.bincount (fastest for 1D nonnegative integer bins)
bins_bc = np.bincount(idx, minlength=4)
print(bins_bc)   # [0 2 0 1]

# Weighted scatter-add with bincount:
weights = np.array([2.5, 1.5, 4.0])
weighted = np.bincount(idx, weights=weights, minlength=4)
print(weighted)  # [0. 4. 0. 4.]
```

Why did `bins_bad[idx] += 1` lose an update? Because NumPy first gathers `[bins[1], bins[1], bins[3]]` (reading `[0., 0., 0.]` *before* any write occurs), adds `1` to each (`[1., 1., 1.]`), and writes `1.` back to `bins[1]` twice. `np.add.at` applies each addition unbuffered one index at a time; `np.bincount` runs a tight C loop for 1D nonnegative integer bin IDs (and accepts `weights=` for weighted sums).

### Pitfall 3: Boolean mask vs 0/1 integer array (`mask.astype(int)`)

A `(3, 4)` array means two completely different things inside `A[...]` depending on its `dtype`:
- If `dtype == bool`, NumPy treats it as a **predicate** over the first two axes `(3, 4)` and packs the `n_true` matching vectors → shape `(n_true, 2)`.
- If `dtype == int`, NumPy treats every `0` and `1` as an **integer row index into axis `0` only**, replacing axis `0` with `(3, 4)` and keeping the remaining `(4, 2)` → shape `(3, 4, 4, 2)`!

```python
import numpy as np

A = np.arange(24).reshape(3, 4, 2)
mask = np.array([
    [True,  False, True,  False],
    [False, True,  False, False],
    [True,  False, False, True],
])                                      # shape (3, 4), dtype bool

print(A[mask].shape)                    # (5, 2)       — boolean predicate over axes (0, 1)
print(A[mask.astype(int)].shape)        # (3, 4, 4, 2) — integer index array on axis 0 ONLY!
```

Always check `.dtype == bool` when building a mask from `np.ones` or `np.zeros` (`dtype=bool`, never default `float64` or `int`).

### Pitfall 4: Non-adjacent advanced indices jump to the front

When advanced integer index arrays sit **next to each other**, NumPy inserts their broadcast shape right where they appear. When advanced arrays are **separated** by a slice (`:`), ellipsis (`...`), or `None`, there is no single in-place slot for their joint broadcast shape — so NumPy moves the broadcast dimensions to the **very front** of the output shape!

```python
import numpy as np

X = np.zeros((5, 6, 7, 8))
I = np.zeros((2, 3), dtype=int)         # valid indices for axis 1
J = np.zeros((2, 3), dtype=int)         # valid indices for axis 2 or 3

# Adjacent advanced indices (axes 1 & 2): broadcast shape (2, 3) stays in place
print(X[:, I, J, :].shape)              # (5, 2, 3, 8)

# Separated by slice `:` (axes 1 & 3): broadcast shape (2, 3) JUMPS to the front!
print(X[:, I, :, J].shape)              # (2, 3, 5, 7)
```

For complex mixed indexing combining slices and non-adjacent fancy arrays, always inspect `.shape` explicitly (or transpose the indexed axes together first) rather than assuming the leading-axis rule holds.

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — Three shapes from one matrix
> Let `M = np.arange(12).reshape(4, 3)`, `r = np.array([0, 3])`, and `c = np.array([1, 2])`. Predict the **shape** and **values** of:
> 1. `M[r, c]`
> 2. `M[:, c]`
> 3. `M[np.ix_(r, c)]`

> [!example]- Reveal answer
> 1. `M[r, c]` → shape `(2,)`, `array([1, 11])`. Paired lookup reads `M[0, 1] = 1` and `M[3, 2] = 11`.
> 2. `M[:, c]` → shape `(4, 2)`, `array([[1, 2], [4, 5], [7, 8], [10, 11]])`. The slice `:` keeps all 4 rows and pulls columns `1` and `2` from each.
> 3. `M[np.ix_(r, c)]` → shape `(2, 2)`, `array([[1, 2], [10, 11]])`. `np.ix_` reshapes `r` to `(2, 1)` and `c` to `(1, 2)`, forming the Cartesian product of rows `{0, 3}` and columns `{1, 2}`.

> [!question] Exercise 2 — Weighted scatter into 2D rows
> Suppose `totals = np.zeros((3, 2))`, `row_ids = np.array([2, 0, 2])`, and `updates = np.array([[1., 2.], [5., 6.], [3., 4.]])`. Why does `totals[row_ids] += updates` give the wrong row `2`, and what one-line call fixes it?

> [!example]- Reveal answer
> `totals[row_ids] += updates` reads row `2` twice before writing, so the second update `[3., 4.]` overwrites `[1., 2.]` instead of adding to it, leaving row `2` as `[3., 4.]`. Use `np.add.at(totals, row_ids, updates)` so both updates accumulate in place, giving row `2` = `[4., 6.]`. (`np.bincount` only handles 1D arrays, whereas `np.add.at` works cleanly on 2D+ targets.)

> [!question] Exercise 3 — Copy vs in-place write
> Given `x = np.array([10, 20, 30, 40])`, what does `x` contain after running `y = x[[1, 3]]; y[0] = 0; x[[0, 2]] = -1`?

> [!example]- Reveal answer
> `array([-1, 20, -1, 40])`. `y = x[[1, 3]]` is a **copy**, so mutating `y[0]` does not affect `x`. By contrast, `x[[0, 2]] = -1` writes directly into `x` at positions `0` and `2`.

## Key takeaways

> [!summary] Mental model capsule
> - Integer index arrays broadcast against each other: equal shapes give **paired** coordinates; orthogonal singletons (`rows[:, None], cols[None, :]` or `np.ix_`) give a **Cartesian grid**.
> - Unindexed trailing axes survive untouched (e.g., `X[rows, last_slot]` on `(B, T, D)` yields `(len(rows), D)`).
> - Fancy indexing reads **always return a copy** (`np.shares_memory == False`).
> - Filter valid rows with `np.flatnonzero` *before* gathering — never rely on `np.where` to prevent invalid indices from being evaluated.
> - Whenever destination indices can repeat, replace `arr[idx] += val` with `np.add.at(arr, idx, val)` (or `np.bincount` for 1D nonnegative integer bins).

---

[← Previous: 08. Boolean Masking, np.where, and Safe Computation](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) · [↑ Course Roadmap](index.md) · [Next: 10. Sorting, Partitioning, Searching, and Unique Values →](10%20-%20Sorting,%20Partitioning,%20Searching,%20and%20Unique%20Values.md)
