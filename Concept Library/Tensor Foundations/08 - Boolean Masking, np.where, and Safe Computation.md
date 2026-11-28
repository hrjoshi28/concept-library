---
title: "08. Boolean Masking, np.where, and Safe Computation"
aliases:
  - Boolean Masking, np.where, and Safe Computation
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - masking
description: Represent validity as a Boolean mask and choose between extraction, conditional replacement, and masked reductions without NaN or dtype bugs.
publish: true
---

> [!abstract] Central idea
> **Validity is a Boolean array, not a sentinel number.** One mask supports three distinct operations — pick the one whose output shape matches your question: **extract** (`X[m]`), **conditional select** (`np.where`), or **masked reduction** (`sum(..., where=...)`).
>
> **You will be able to:** construct 1D and broadcast 2D validity masks, choose between extraction, `np.where`, and masked reductions by their output shape and broadcasting rules, divide safely over variable lengths while preserving dtype, and avoid the `0 * NaN` and uninitialized `where=` traps.

## Why this matters

In Chapter 07, plain `X.sum(axis=1)` broke on our padded token batch because Sequence 0's padding slot held `[NaN, inf]` and Sequence 1's padding slots held ordinary numbers `[7., 3.]` and `[9., 1.]`. You cannot tell valid data from padding by peeking at the numbers — validity must live in a separate **Boolean mask**.

Once you hold a Boolean mask, the key design choice is what shape you want back: a compact list of only the valid items, the same full grid with invalid cells replaced, or one reduced summary per sequence.

## 1D masks: building, counting, and extracting

From Chapter 04, element-wise comparisons produce `bool` arrays, and `&`, `|`, `~` combine them (always wrap each comparison in parentheses!):

```python
import numpy as np

x = np.array([-3.0, 2.0, 8.0, 15.0, 4.0])
mask = (x > 0) & (x < 10)        # [False  True  True False  True]

# Counting and locating True positions
print(mask.sum())                # 3  (True counts as 1, False as 0)
print(np.count_nonzero(mask))    # 3  (explicitly counts True entries)
print(np.flatnonzero(mask))      # [1 2 4] (1D integer positions where True)

# Boolean extraction: keeps only True positions (ALWAYS returns a copy!)
selected = x[mask]               # [2. 8. 4.], shape (3,)
print(selected)
print(np.shares_memory(x, selected))  # False (copy, never a view)
```

Notice `np.flatnonzero(mask)`: it returns the 1D integer coordinates where a condition is `True`. We will use those integer coordinates directly for fancy indexing in Chapter 09.

## Building a 2D token mask with broadcasting

Now bring back our running 3D token batch `X` of shape `(B=2, T=3, D=2)` — 2 sequences, 3 token slots, 2 features per token — alongside `lengths = np.array([2, 1])`:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])                                # shape (2, 3, 2)
lengths = np.array([2, 1])        # shape (2,)

# Slot t in sequence b is valid iff t < lengths[b]
slots = np.arange(X.shape[1])     # [0, 1, 2], shape (3,)
valid = slots[None, :] < lengths[:, None]   # (1, 3) < (2, 1) -> (2, 3)

print(valid)
# [[ True  True False]
#  [ True False False]]
print(valid.sum())                # 3 total valid tokens
```

Trace one cell of `valid`: at `[1, 1]`, we compare `slots[1] < lengths[1]`, which is `1 < 1` → `False`. Sequence 1 has only one valid token (slot 0), even though slots 1 and 2 contain ordinary finite numbers `[7., 3.]` and `[9., 1.]`.

## One mask, three operations

We have `X` of shape `(2, 3, 2)` and `valid` of shape `(2, 3)`. Play with the interactive explorer below — try changing sequence lengths (including `0`) and switching between the three modes before reading the code.

<iframe class="note-explorer mask-explorer" title="NumPy token mask explorer" src="../Media/NumPy/mask-explorer.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the token mask explorer](../Media/NumPy/mask-explorer.htm)

Here are all three operations side by side in Python:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])
lengths = np.array([2, 1])
valid = np.arange(X.shape[1])[None, :] < lengths[:, None]   # (2, 3)

# 1. Extract: pack all valid token vectors -> shape (3, 2)
extracted = X[valid]
print("extracted:", extracted.shape, "\n", extracted)
# extracted: (3, 2)
# [[2. 4.]
#  [6. 8.]
#  [5. 1.]]

# 2. Conditional replace: keep full grid, zero out padding -> shape (2, 3, 2)
replaced = np.where(valid[..., None], X, 0.0)
print("replaced:", replaced.shape, "\n", replaced)
# replaced: (2, 3, 2)
# [[[2. 4.]
#   [6. 8.]
#   [0. 0.]]
#  [[5. 1.]
#   [0. 0.]
#   [0. 0.]]]

# 3. Masked reduction: sum only valid tokens per sequence -> shape (2, 2)
summed = X.sum(axis=1, where=valid[..., None])
print("summed:", summed.shape, "\n", summed)
# summed: (2, 2)
# [[8. 12.]
#  [5.  1.]]

# Masked max needs initial=-np.inf so empty sequences don't crash!
maxed = np.max(X, axis=1, where=valid[..., None], initial=-np.inf)
print("maxed:", maxed.shape, "\n", maxed)
# maxed: (2, 2)
# [[6. 8.]
#  [5. 1.]]
```

![The same token mask produces a compact list, a fixed-size grid, or one sum vector per sequence.](../Media/NumPy/mask-operations.svg)

Look closely at the **crucial difference in how each operation treats the mask's shape**:

1. **Extract (`X[valid]`) does NOT broadcast.**
   `valid` has shape `(2, 3)`, matching the leading two axes `(B, T)` of `X`. NumPy replaces those matched leading axes with **one** packed selection axis of length `valid.sum()` (`3`), and the trailing feature axis `D` (`2`) survives → `(3, 2)`. Sequence boundaries vanish, and the result is always a **copy**.
   If you try `X[valid[..., None]]`, you pass a `(2, 3, 1)` mask to a `(2, 3, 2)` array — NumPy raises `IndexError` because Boolean indexing checks that axis `2` matches (`1 != 2`) and **never broadcasts**.
2. **Conditional select (`np.where(cond, a, b)`) DOES broadcast.**
   `valid[..., None]` has shape `(2, 3, 1)`, which broadcasts against `X` `(2, 3, 2)` and scalar `0.0` `()` to produce `(2, 3, 2)`. Every coordinate `(b, t, d)` picks `X[b, t, d]` if `valid[b, t]` is `True`, else `0.0`.
3. **Masked reduction (`X.sum(axis=1, where=valid[..., None])`) DOES broadcast.**
   `valid[..., None]` `(2, 3, 1)` broadcasts across features `D`, so only valid tokens contribute to each sequence's sum (or max). For `np.max` / `np.min` with `where=`, NumPy **requires** `initial=` (e.g., `initial=-np.inf`) in case an entire sequence has zero `True` entries.

### In-place masked assignment

When you already own a mutable array and want to overwrite invalid positions directly without allocating a second full tensor, assign through the negated mask `~valid`:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])
valid = np.arange(3)[None, :] < np.array([2, 1])[:, None]

out = X.copy()
out[~valid] = 0.0                # modifies out in place; ~valid matches (B, T)
print(out[0, 2], out[1, 1])      # [0. 0.] [0. 0.]
```

Just like extraction, masked assignment matches the leading axes `(B, T)` without broadcasting the mask itself, while the right-hand side (`0.0`) broadcasts across the trailing `D` axis.

### Quick reference: which mask form broadcasts?

| Mask form | What it controls | Output shape on `(B, T, D)` | Mask broadcasts? |
| --- | --- | --- | --- |
| `X[valid]` | Which token vectors to extract (copy) | `(valid.sum(), D)` | **No** |
| `out[~valid] = 0.0` | Which token vectors to overwrite in place | `(B, T, D)` (in place) | **No** |
| `np.where(valid[..., None], X, 0.0)` | Which value to choose per cell | `(B, T, D)` | **Yes** |
| `X.sum(axis=1, where=valid[..., None])` | Which cells enter the reduction | `(B, D)` | **Yes** |
| `np.divide(a, b, where=m, out=out)` *(see Pitfall 2 below)* | Which cells are computed and written | shape of `out` | **Yes** |

### Building a causal upper-triangular mask

Alongside sequence-length masks, another ubiquitous 2D mask is a **causal mask** (used in autoregressive sequence models), where position `i` may only look at positions `j <= i` and must ignore future positions `j > i`. Combine Chapter 02's `np.triu(..., k=1)` with `np.where` to mask future scores to `-np.inf`:

```python
import numpy as np

T = 4
scores = np.arange(16, dtype=np.float64).reshape(T, T)

# Strict upper triangle (k=1): True where j > i (future positions)
future = np.triu(np.ones((T, T), dtype=bool), k=1)
causal_scores = np.where(future, -np.inf, scores)

print(future)
# [[False  True  True  True]
#  [False False  True  True]
#  [False False False  True]
#  [False False False False]]
print(causal_scores)
# [[  0. -inf -inf -inf]
#  [  4.   5. -inf -inf]
#  [  8.   9.  10. -inf]
#  [ 12.  13.  14.  15.]]
```

Setting masked logits to `-np.inf` ensures that `np.exp(-np.inf)` evaluates cleanly to `0.0` (giving future positions zero weight in softmax), while keeping every allowed cell `j <= i` untouched.

### 1-arg `np.where` vs 3-arg `np.where` (plus `nonzero` and `argwhere`)

`np.where` has **two completely different call forms** — never confuse them:
- **3-arg `np.where(cond, a, b)`** chooses **values** cell by cell and returns an array of the broadcast grid shape.
- **1-arg `np.where(cond)`** (exact alias for **`np.nonzero(cond)`**) returns a **tuple of 1D coordinate arrays** — one per axis — listing every position where `cond` is `True`.
- **`np.argwhere(cond)`** stacks those same coordinates into a single `(K, ndim)` 2D array (one coordinate tuple per row), convenient for inspecting or iterating over matches.

```python
import numpy as np

grid = np.array([[10, -2,  5],
                 [-1,  8, -4]])       # shape (2, 3)
pos = grid > 0

# 3-arg np.where: pick values, preserve (2, 3) grid shape
clipped = np.where(pos, grid, 0)      # [[10, 0, 5], [0, 8, 0]]

# 1-arg np.where / np.nonzero: return (row_coords, col_coords) tuple
rows, cols = np.where(pos)            # identical to np.nonzero(pos)
print("rows:", rows, "cols:", cols)   # rows: [0 0 1] cols: [0 2 1]

# np.argwhere: stack coordinates as (K, ndim) rows
coords = np.argwhere(pos)
print(coords)
# [[0 0]
#  [0 2]
#  [1 1]]
```

*(In Chapter 09, we will pass coordinate tuples like `(rows, cols)` straight into `grid[rows, cols]` for multi-dimensional fancy indexing.)*

### Multi-branch conditions: `np.select`

When you have **three or more branches** (`if / elif / elif / else`), nesting multiple `np.where` calls gets hard to read. Use **`np.select(condlist, choicelist, default=...)`** instead — NumPy checks conditions in order and picks the **first** matching choice, falling back to `default` when none match:

```python
import numpy as np

x = np.array([-5.0, 2.0, 10.0, 25.0])
out = np.select(
    condlist=[x < 0.0, x < 10.0, x < 20.0],
    choicelist=[0.0, x * 0.5, x],
    default=20.0,
)
print(out)   # [ 0.  1. 10. 20.]
```

Notice that `2.0` satisfies both `x < 10.0` and `x < 20.0`, and `np.select` cleanly takes the **first** match (`x * 0.5 = 1.0`).

## Safe division for variable sequence lengths

Now turn our masked sum `(B, D)` into a **masked mean** `(B, D)` — safely handling **both** empty sequences (`length == 0`) **and** `float32` precision:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
], dtype=np.float32)
lengths = np.array([2, 0])         # Sequence 1 is EMPTY!

valid = np.arange(X.shape[1])[None, :] < lengths[:, None]
summed = X.sum(axis=1, where=valid[..., None])       # [[8., 12.], [0., 0.]], float32

denom = np.maximum(lengths, 1)[:, None].astype(X.dtype)  # [[2.], [1.]], float32
mean_pooled = summed / denom

print(mean_pooled)
# [[4. 6.]
#  [0. 0.]]
print(mean_pooled.dtype)           # float32
```

Two quiet safeguards make this production-ready:
1. **`np.maximum(lengths, 1)[:, None]`** anchors one denominator to each sequence row (avoiding the square-matrix axis bug when `B == D`) and turns length `0` into `1`, so an empty sequence computes `0.0 / 1.0 = 0.0` instead of `0.0 / 0.0 = NaN`.
2. **`.astype(X.dtype)`** preserves `X`'s floating-point dtype! In NumPy 2.x, dividing a `float32` array by an `int64` array (`lengths`) silently promotes the output to `float64`. Casting `denom` to `X.dtype` keeps `float32` inputs in `float32` and `float64` inputs in `float64`.

## Common pitfalls

### Pitfall 1: Multiplying by a 0/1 mask destroys your result on `NaN` / `inf`

A classic shortcut is writing `X * valid[..., None]` instead of `np.where` or `where=`. Watch it fail immediately when padding contains `NaN` or `inf`:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])
valid = np.arange(3)[None, :] < np.array([2, 1])[:, None]

# BROKEN: 0.0 * NaN = NaN, and 0.0 * inf = NaN (also emits RuntimeWarning)!
broken = (X * valid[..., None]).sum(axis=1)
print("broken:\n", broken)
# [[nan nan]
#  [ 5.  1.]]

# SAFE: excludes padding NaN/inf with zero warnings, yet preserves valid NaNs!
safe = X.sum(axis=1, where=valid[..., None])
print("safe:\n", safe)
# [[ 8. 12.]
#  [ 5.  1.]]
```

> [!warning] Never zero out `NaN` or `inf` by multiplying by `0`
> Remember Chapter 04: under IEEE-754 arithmetic, `0.0 * np.nan` is `nan` and `0.0 * np.inf` is `nan`. Using `np.where(valid[..., None], X, 0.0)` or `where=valid[..., None]` skips the padding cell completely — so padding `NaN`/`inf` never contaminates your result, while a genuine `NaN` inside a **valid** token still propagates so you catch real data corruption!

### Pitfall 2: Ufunc `where=` without `out=` leaves garbage memory

Universal functions like `np.divide` also accept `where=`, meaning "only compute and write into positions where the mask is `True`." If you omit `out=`, NumPy allocates an **uninitialized** output buffer (like `np.empty`), leaving the `False` positions filled with arbitrary memory garbage!

```python
import numpy as np

a = np.array([10.0, 20.0, 30.0])
b = np.array([ 2.0,  0.0,  5.0])

# ALWAYS pre-allocate out= when passing where= to a ufunc!
safe_div = np.divide(a, b, out=np.zeros_like(a), where=(b != 0))
print(safe_div)                  # [5. 0. 6.]
```

Without `out=np.zeros_like(a)`, entry `1` could contain any random floating-point bit pattern that happened to sit in RAM. With `out=np.zeros_like(a)`, entry `1` is guaranteed to be `0.0`, and no division-by-zero warning is raised.

## Check your understanding

Predict each answer before opening the reveal.

> [!question] Exercise 1 — Shapes under an empty sequence
> Using the `(2, 3, 2)` batch `X` above, suppose `lengths = np.array([0, 1])` (Sequence 0 is empty, Sequence 1 has 1 valid token).
> 1. What is `X[valid].shape`?
> 2. What is `X.sum(axis=1, where=valid[..., None]).shape`, and what is its row `0`?

> [!example]- Reveal answer
> 1. `X[valid].shape` is **`(1, 2)`** — only 1 token in the whole batch is valid, and sequence boundaries are gone.
> 2. `X.sum(axis=1, where=valid[..., None]).shape` is **`(2, 2)`**, and row `0` is **`[0., 0.]`** (the additive identity for an empty sequence). Every sequence still owns its own row!

> [!question] Exercise 2 — Why does `X[valid[..., None]]` fail?
> `X` has shape `(2, 3, 2)` and `valid` has shape `(2, 3)`. Why does `np.where(valid[..., None], X, 0.0)` succeed while `X[valid[..., None]]` raises `IndexError`?

> [!example]- Reveal answer
> `np.where` **broadcasts** its condition `(2, 3, 1)` against `X` `(2, 3, 2)`. Boolean indexing `X[mask]` does **not** broadcast — every axis present in `mask` must match the corresponding axis of `X` exactly, and axis `2` has length `1 != 2`. Use `X[valid]` so `valid` matches the leading `(2, 3)` axes and lets the trailing feature axis survive.

> [!question] Exercise 3 — Masked max pooling with empty-sequence fallback
> Write 2 lines of NumPy using `X` `(B, T, D)`, `lengths` `(B,)`, and `valid` `(B, T)` to compute each sequence's **maximum** valid feature vector of shape `(B, D)`, returning `0.0` for any empty sequence (where `lengths == 0`). Make sure valid all-negative sequences still keep their true negative maximum!

> [!example]- Reveal answer
> ```python
> pooled = np.max(X, axis=1, where=valid[..., None], initial=-np.inf)
> pooled = np.where(lengths[:, None] > 0, pooled, 0.0)
> ```
> Why `-np.inf` instead of `0.0` as `initial=`? If a valid sequence has only negative features (say `[-5., -2.]`), `initial=0.0` would wrongly clamp the max to `0.0`! Using `initial=-np.inf` gives the exact max for every nonempty sequence, and `np.where` turns only empty sequences (`lengths == 0`) into `0.0`.

## Key takeaways

> [!summary] Mental model capsule
> - Represent validity with a separate Boolean mask (e.g., `np.arange(T)[None, :] < lengths[:, None]` or causal `np.triu(np.ones((T, T), dtype=bool), k=1)`), never by overloading magic numbers.
> - Pick the mask operation by desired shape: `X[valid]` packs valid items into a copy (no mask broadcast); 3-arg `np.where(cond, a, b)` (or multi-branch `np.select`) keeps the full grid (broadcasts); `X.sum(..., where=...)` collapses an axis over valid cells only (broadcasts).
> - Distinguish 3-arg `np.where(cond, a, b)` (select values) from 1-arg `np.where(cond)` / `np.nonzero(cond)` (tuple of coordinate arrays) and `np.argwhere(cond)` (`(K, ndim)` coordinate rows).
> - Never use `X * valid` when invalid cells can contain `NaN` or `inf` (`0.0 * NaN == NaN`, `0.0 * inf == NaN`).
> - For variable-length means, divide by `np.maximum(lengths, 1)[:, None].astype(X.dtype)` to stay safe on empty sequences and preserve `float32`/`float64` dtypes.
> - Always pass `out=` when using `where=` on a ufunc like `np.divide`, or `False` entries contain uninitialized memory.

---

[← Previous: 07. Reductions, Axis, and Keepdims](07%20-%20Reductions,%20Axis,%20and%20Keepdims.md) · [↑ Course Roadmap](index.md) · [Next: 09. Fancy Indexing, Gathering, and Scattering →](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md)
