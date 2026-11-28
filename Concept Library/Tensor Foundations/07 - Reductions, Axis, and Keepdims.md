---
title: "07. Reductions, Axis, and Keepdims"
aliases:
  - Reductions, Axis, and Keepdims
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - reductions
description: Collapse chosen axes with reductions, preserve broadcast alignment with keepdims, and handle empty arrays and NaN propagation safely.
publish: true
---

> [!abstract] Central idea
> A reduction holds the surviving coordinates fixed and **collapses the named `axis` away**. Passing `keepdims=True` keeps that axis at length `1`, making the result immediately broadcast-ready against the original array.
>
> **You will be able to:** pick the right `axis` by naming the output coordinates first, combine reductions with `keepdims=True` and broadcasting for normalization, predict `argmax`/`argmin` and `cumsum`, and handle empty arrays and `NaN` values safely.

## Why this matters

In Chapter 06, we subtracted a pre-computed per-sequence baseline `mu` from a 3D batch `X`. In practice, nobody hands you `mu` — you compute it from `X` itself. You also compute totals per row, averages per feature column, maximums per token, and whether *any* or *all* entries satisfy a condition.

Every one of those operations is a **reduction**: it folds one or more axes down to a summary value. The secret to never mixing up `axis=0` and `axis=1` again is to stop thinking about "moving across" or "moving down" and start asking **which axis disappears**.

## Core reductions on a 1D and 2D array

Start with a small `(2, 3)` score table — 2 students (rows, axis `0`), 3 exams (columns, axis `1`):

```python
import numpy as np

scores = np.array([[2.0, 4.0, 6.0],
                   [1.0, 5.0, 9.0]])   # shape (2, 3)

# axis=None (the default): collapses ALL axes into a 0D scalar
print(scores.sum())    # 27.0
print(scores.mean())   # 4.5
print(scores.min())    # 1.0
print(scores.max())    # 9.0
print(scores.prod())   # 2160.0
print(scores.var())    # 6.916666666666667
print(scores.std())    # 2.6299556396765835
```

> [!note] Population (`ddof=0`) vs sample (`ddof=1`) variance and standard deviation
> By default, NumPy's `var()` and `std()` use **`ddof=0`** (population formula, dividing by $N$), whereas statistics textbooks and pandas often default to **`ddof=1`** (sample formula with Bessel's correction, dividing by $N - 1$). Pass `ddof=1` explicitly whenever you want the unbiased sample estimate:
> ```python
> import numpy as np
>
> x = np.array([2.0, 4.0, 6.0])
> print(x.var())          # 2.6666666666666665  (ddof=0: divides by N = 3)
> print(x.var(ddof=1))    # 4.0                 (ddof=1: divides by N - 1 = 2)
> print(x.std(ddof=1))    # 2.0
> ```

Boolean arrays have two essential reductions of their own — `any` and `all`:

```python
import numpy as np

flags = np.array([[True, False, True],
                  [True,  True, True]])   # shape (2, 3)

print(flags.any())            # True  — at least one True anywhere
print(flags.all())            # False — not every entry is True
print(flags.all(axis=1))      # [False  True] — per row
```

Notice the distinction from Chapter 04: `np.maximum(a, b)` compares **two** arrays element-by-element and keeps their shape, whereas `a.max()` (or `np.max(a)`) collapses **one** array along an axis.

## The `axis` mental model: name what survives

Passing `axis=k` tells NumPy: **"collapse axis `k`, and keep every other axis."**

```python
import numpy as np

scores = np.array([[2.0, 4.0, 6.0],
                   [1.0, 5.0, 9.0]])   # shape (2, 3): (students, exams)

# Collapse axis 0 (students) -> one sum per exam: shape (3,)
per_exam = scores.sum(axis=0)
print(per_exam, per_exam.shape)        # [ 3.  9. 15.] (3,)

# Collapse axis 1 (exams) -> one sum per student: shape (2,)
per_student = scores.sum(axis=1)
print(per_student, per_student.shape)  # [12. 15.] (2,)
```

Trace one concrete value of each:
- `per_exam[2]` holds exam `2` fixed and sums over student `0` and student `1`: `scores[0, 2] + scores[1, 2] = 6.0 + 9.0 = 15.0`.
- `per_student[0]` holds student `0` fixed and sums over exams `0, 1, 2`: `2.0 + 4.0 + 6.0 = 12.0`.

```text
scores (2, 3)            axis=0 collapses rows        axis=1 collapses cols
┌───┬───┬───┐            ─────────────────────►       ─────────────────────►
│ 2 │ 4 │ 6 │                                         ┌────┐
├───┼───┼───┤            ┌───┬───┬────┐               │ 12 │  shape (2,)
│ 1 │ 5 │ 9 │            │ 3 │ 9 │ 15 │  shape (3,)   ├────┤
└───┴───┴───┘            └───┴───┴────┘               │ 15 │
                                                      └────┘
```

### Negative axes and tuples of axes on 3D tensors

Now scale the exact same habit to a 3D batch `X` of shape `(B, T, D)` — **batch**, **token**, **feature**. Write down the **target output coordinate** first, then check which axis is missing:

| Expression on `X` of shape `(B, T, D)` | Output shape | Surviving coordinates | What one output cell means |
| --- | --- | --- | --- |
| `X.sum(axis=0)` | `(T, D)` | `(t, d)` | One slot and feature, summed across sequences |
| `X.sum(axis=1)` | `(B, D)` | `(b, d)` | One sequence and feature, summed across tokens |
| `X.sum(axis=2)` or `X.sum(axis=-1)` | `(B, T)` | `(b, t)` | One token, summed across its features |
| `X.sum(axis=(0, 1))` | `(D,)` | `(d,)` | One feature, summed across all batches and tokens |

```python
import numpy as np

X = np.arange(12, dtype=np.float64).reshape(2, 3, 2)  # (B=2, T=3, D=2)

print(X.sum(axis=1).shape)       # (2, 2) — token axis collapsed
print(X.sum(axis=-1).shape)      # (2, 3) — feature (last) axis collapsed
print(X.sum(axis=(0, 1)).shape)  # (2,)   — both batch and token collapsed
```

Using `axis=-1` for the last axis is a great habit: it always means "the feature axis" whether your array is 2D `(T, D)` or 3D `(B, T, D)`.

### Interactive check: trace a 3D reduction

Open the lab below, which uses our `(2, 3, 2)` token batch `X` (where Batch 0 Slot 2 contains padding `[NaN, ∞]`). It starts with **Valid tokens only** unchecked so you see plain `X.sum(axis=...)` (including `NaN`/`∞` propagation). Switch between `axis = 0, 1, 2` and toggle `keepdims` to watch how the output shape changes — then toggle **Valid tokens only** on for a preview of the masked reductions we will build cleanly in Chapter 08!

<iframe class="note-explorer tensor-lab" title="Reduction axis laboratory" src="../Media/NumPy/tensor-lab.htm#reduce-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the reduction lab](../Media/NumPy/tensor-lab.htm#reduce-only)

## `argmin`, `argmax`, `unravel_index`, `cumsum`, and `diff`

Four close cousins of reductions show up constantly:

1. **`argmin` / `argmax`** return the **position** (integer index) of the smallest or largest value rather than the value itself.
   - With `axis=None` (default), NumPy flattens the array in C-order and returns a **single flat index**!
   - With `axis=k`, it returns the index **along axis `k`**, collapsing axis `k` just like `min`/`max`.
2. **`np.unravel_index(flat_idx, shape)`** converts a flat C-order index from `argmax()` / `argmin()` straight back into multi-dimensional `(row, col, ...)` coordinates.
3. **`cumsum`** computes a running (cumulative) total along an axis, so it **preserves the array's shape** when `axis` is given.
4. **`np.diff`** computes adjacent differences `a[i + 1] - a[i]` along an axis, shrinking that axis's length by `1`.

```python
import numpy as np

scores = np.array([[2, 9, 6],
                   [8, 5, 7]])        # shape (2, 3)

flat_idx = scores.argmax()            # 1 (flat C-order index of 9)
row, col = np.unravel_index(flat_idx, scores.shape)
print(flat_idx, (int(row), int(col)), scores[row, col])  # 1 (0, 1) 9

print(scores.argmax(axis=0))          # [1 0 1] (which row wins each col)
print(scores.argmax(axis=1))          # [1 0]   (which col wins each row)
print(scores.argmin(axis=1))          # [0 1]   (which col is smallest in each row)

print(scores.cumsum(axis=1))          # shape (2, 3) — running row totals
# [[ 2 11 17]
#  [ 8 13 20]]

print(np.diff(scores, axis=1))        # shape (2, 2) — adjacent column differences
# [[ 7 -3]
#  [-3  2]]
```

Trace `scores.argmax(axis=1)`: row 0 is `[2, 9, 6]` (max at column `1`), row 1 is `[8, 5, 7]` (max at column `0`), so the result is `[1, 0]`. And when you need the global winner's `(row, col)` coordinates instead of its flat index `1`, `np.unravel_index(flat_idx, scores.shape)` hands back `(0, 1)` directly.

### Order-statistic reductions: `np.median` and `np.percentile`

Unlike `mean`, **`np.median`** and **`np.percentile`** summarize an array by rank order (making them robust to extreme outliers), and they follow the exact same `axis=` and `keepdims=` rules:

```python
import numpy as np

# Note the extreme outlier 100.0 in column 0
data = np.array([[ 1.0, 10.0],
                 [ 2.0, 20.0],
                 [ 3.0, 30.0],
                 [100.0, 40.0]])             # shape (4, 2)

print(np.median(data, axis=0))               # [ 2.5 25. ] — unaffected by 100.0
print(np.percentile(data, [25, 50, 75], axis=0))
# [[ 1.75 17.5 ]
#  [ 2.5  25.  ]
#  [27.25 32.5 ]]
```

## `keepdims=True`: the bridge back to broadcasting

Very often, the reason you reduce an array is to **subtract or divide that summary back into the original array** — centering rows, normalizing features, or shifting logits before `np.exp`.

Look what happens if you forget `keepdims=True` on a `(2, 3)` table:

```python
import numpy as np

X = np.array([[2.0, 4.0, 6.0],
              [1.0, 5.0, 9.0]])          # (2, 3)

row_means_flat = X.mean(axis=1)          # (2,)   -> [4., 5.]
# X - row_means_flat -> ValueError! (2, 3) and (2,) cannot broadcast!

row_means = X.mean(axis=1, keepdims=True)  # (2, 1) -> [[4.], [5.]]
centered = X - row_means                   # (2, 3) - (2, 1) -> (2, 3)
print(centered)
# [[-2.  0.  2.]
#  [-4.  0.  4.]]
```

On a `(2, 3)` array, NumPy catches the missing `keepdims=True` with a `ValueError`. On a **square `(2, 2)` array**, forgetting `keepdims=True` triggers Chapter 06's silent axis bug — subtracting each row's mean from the **columns** instead of the rows!

Passing `keepdims=True` keeps the reduced axis at length `1`, so the summary **always** aligns with the exact axis it came from:

```python
import numpy as np

# 1. Per-feature (column) z-score on a (N=3, D=2) table
data = np.array([[10.0, 100.0],
                 [20.0, 200.0],
                 [30.0, 300.0]])         # (3, 2)
mean = data.mean(axis=0, keepdims=True)  # (1, 2)
std = data.std(axis=0, keepdims=True)    # (1, 2)
z = (data - mean) / std                  # (3, 2)
print(np.round(z, 3))
# [[-1.225 -1.225]
#  [ 0.     0.   ]
#  [ 1.225  1.225]]

# 2. Per-token max-shift on a (B=2, T=2, D=3) logit tensor (softmax building block)
logits = np.array([[[1.0, 3.0, 2.0],
                    [4.0, 0.0, 2.0]],
                   [[5.0, 2.0, 5.0],
                    [0.0, 1.0, 3.0]]])   # (2, 2, 3)
shifted = logits - logits.max(axis=-1, keepdims=True)  # (2, 2, 3) - (2, 2, 1)
print(shifted.shape)                     # (2, 2, 3)
print(shifted[0, 0])                     # [-2.  0. -1.]
```

Look how clean that second pattern is: `logits.max(axis=-1, keepdims=True)` has shape `(2, 2, 1)`, so every token subtracts its own maximum feature value — guaranteeing every entry of `shifted` is `<= 0` before calling `np.exp(shifted)`!

## Common pitfalls

### Pitfall 1: Empty reductions and `initial=`

What is the sum, product, or maximum of an **empty** array?

```python
import numpy as np

empty = np.array([], dtype=np.float64)

print(empty.sum())                        # 0.0  (additive identity)
print(empty.prod())                       # 1.0  (multiplicative identity)
print(empty.max(initial=-np.inf))         # -inf (explicit identity)

# empty.max() without initial= raises:
# ValueError: zero-size array to reduction operation maximum which has no identity
```

- `sum` has a natural neutral element (`0`), and `prod` has one (`1`), so NumPy returns them cleanly on empty slices.
- `max` and `min` have **no finite identity**, so `empty.max()` crashes with `ValueError` unless you supply `initial=-np.inf` (for `max`) or `initial=np.inf` (for `min`).

### Pitfall 2: `NaN` propagation — and why `nanmean` is not always the answer

Just as `1.0 + np.nan` is `nan` (Chapter 04), any standard reduction touching even a single `NaN` returns `NaN`:

```python
import numpy as np

row = np.array([2.0, 6.0, np.nan])
print(row.sum(), row.mean())              # nan nan
print(np.nansum(row), np.nanmean(row))    # 8.0 4.0
```

> [!warning] Don't blindly reach for `np.nansum` / `np.nanmean`
> `np.nanmean` skips **every** `NaN` indiscriminately. That is fine when `NaN` genuinely means "missing sensor reading." But in padded batches (like our token batch `X` in the lab above), `NaN` might appear in **padding** *or* as a real bug inside a **valid** token — and padding might also contain ordinary numbers like `7.0` or `np.inf`! Silently skipping `NaN` conflates those two cases. In **Chapter 08**, we will separate validity from values completely using Boolean masks.

## Check your understanding

Predict each answer before opening the reveal.

> [!question] Exercise 1 — Choose `axis` and `keepdims`
> `X` is an unpadded 3D tensor of shape `(B, T, D)`. You want to subtract each token's own mean feature value from that token's features:
> ```python
> Y = X - X.mean(axis=___, keepdims=___)
> ```
> Fill in both blanks and state the shape of `X.mean(...)`.

> [!example]- Reveal answer
> `X - X.mean(axis=-1, keepdims=True)` (or `axis=2`). Each token `(b, t)` needs one average across its features `d`, so the feature axis `2` (`-1`) disappears. With `keepdims=True`, the mean has shape `(B, T, 1)`, which broadcasts safely along `D` without risking a silent axis bug when `T == D`.

> [!question] Exercise 2 — `argmax` with and without `axis`
> Let `A = np.array([[4, 1, 7], [9, 2, 3]])` (shape `(2, 3)`). Predict:
> 1. `A.argmax()`
> 2. `A.argmax(axis=0)`
> 3. `A.argmax(axis=1)`

> [!example]- Reveal answer
> 1. **`3`** — with `axis=None`, `A` is flattened in C-order to `[4, 1, 7, 9, 2, 3]`, and `9` sits at flat index `3`.
> 2. **`array([1, 1, 0])`** — comparing rows within each column: col 0 max is `9` (row `1`), col 1 max is `2` (row `1`), col 2 max is `7` (row `0`).
> 3. **`array([2, 0])`** — comparing columns within each row: row 0 max is `7` (col `2`), row 1 max is `9` (col `0`).

> [!question] Exercise 3 — Predict the surviving axes
> `T` has shape `(4, 5, 6)`. What are the shapes of:
> 1. `T.sum(axis=(0, 2))`
> 2. `T.sum(axis=(0, 2), keepdims=True)`
> 3. `T.cumsum(axis=1)`

> [!example]- Reveal answer
> 1. **`(5,)`** — axes `0` and `2` collapse, leaving only axis `1`.
> 2. **`(1, 5, 1)`** — axes `0` and `2` stay as length-`1` singleton dimensions.
> 3. **`(4, 5, 6)`** — `cumsum` is a running scan along axis `1`, so it preserves the full input shape.

## Key takeaways

> [!summary] Mental model capsule
> - Write the desired output coordinates first; whichever axis is missing is the `axis=` you pass to the reduction.
> - `axis=None` collapses everything to a scalar; `axis=-1` collapses the last axis; a tuple like `axis=(0, 1)` collapses multiple axes at once.
> - Pass `keepdims=True` whenever a reduction result will be broadcast back against the input array (centering, z-score, max-shift).
> - Remember `var`/`std` default to population (`ddof=0`); pass `ddof=1` for sample variance/std. Use `np.median` / `np.percentile` for outlier-robust order statistics.
> - `argmin`/`argmax` return a flat C-order index when `axis=None` — convert it back to coordinates with `np.unravel_index(idx, arr.shape)`. `cumsum` keeps shape while `np.diff` shrinks the chosen axis by `1`.
> - `min`/`max` on empty arrays require an explicit identity via `initial=` (`-np.inf` / `np.inf`), and standard reductions propagate `NaN`.

---

[← Previous: 06. Broadcasting](06%20-%20Broadcasting.md) · [↑ Course Roadmap](index.md) · [Next: 08. Boolean Masking, np.where, and Safe Computation →](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md)
