---
title: "03. Indexing, Slicing, and Views vs Copies"
aliases:
  - Indexing, Slicing, and Views vs Copies
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - indexing
  - slicing
  - views
description: Master 1D, 2D, and 3D indexing, step slicing, axis-dropping vs axis-keeping, ellipsis, and why NumPy slices are live views into shared memory.
publish: true
---

> [!abstract] Central idea
> Inside square brackets, **an integer fixes one coordinate and drops its axis**, while **a slice keeps its axis**. Even more importantly: **a basic slice returns a view into the original memory buffer, not a copy.**
>
> **You will be able to:** read any coordinate in a 1D, 2D, or 3D array; predict the exact shape after mixing integers, slices, and `...`; and prevent accidental mutation bugs using `.copy()` and `np.shares_memory()`.

## Why this matters

In Python, slicing a list (`sub = my_list[1:4]`) makes a brand-new list — editing `sub[0]` never touches `my_list`. NumPy does the **exact opposite** by default: slicing an array creates a lightweight **view** sharing the exact same underlying bytes. That makes slicing instantaneous even on gigabyte arrays, but it will silently corrupt your data if you forget it!

Let's build indexing from 1D to 3D first, and then lock in the view-vs-copy rule.

## 1D indexing and slicing

Indexing a 1D array works just like Python lists, with `0`-based positive indices from the left and negative indices from the right (`-1` is the last element):

```python
import numpy as np

a = np.array([10, 20, 30, 40, 50, 60])

a[0]       # np.int64(10)  -> first element (0D scalar)
a[-1]      # np.int64(60)  -> last element
a[1:4]     # array([20, 30, 40])         -> start=1 included, stop=4 excluded
a[:3]      # array([10, 20, 30])         -> from the beginning up to 3
a[3:]      # array([40, 50, 60])         -> from 3 to the end
a[::2]     # array([10, 30, 50])         -> every 2nd element (step=2)
a[::-1]    # array([60, 50, 40, 30, 20, 10]) -> reversed (step=-1)
```

Remember the slice syntax **`start:stop:step`**: `start` is included, `stop` is excluded, and `step` is how many positions to jump each time.

## 2D indexing: always use a single tuple `A[row, col]`

With a 2D array, pass one coordinate per axis separated by a comma:

```python
import numpy as np

A = np.array([
    [10, 11, 12, 13],
    [20, 21, 22, 23],
    [30, 31, 32, 33],
])
# shape: (3, 4) -> axis 0 = row, axis 1 = column

A[1, 2]       # np.int64(22)  -> row 1, column 2 (0D scalar)
A[1, :]       # array([20, 21, 22, 23]) -> row 1, all columns; shape (4,)
A[:, 2]       # array([12, 22, 32])     -> all rows, column 2; shape (3,)
A[0:2, 1:3]   # array([[11, 12],
              #        [21, 22]])       -> top-left 2x2 sub-block; shape (2, 2)
```

> [!tip] Prefer `A[1, 2]` over `A[1][2]`
> Both read `22`, but `A[1][2]` first builds an intermediate 1D row view `A[1]` and then indexes it a second time. Worse, `A[:][2]` does **not** select column 2 — it takes all rows and then picks row 2! Single-tuple indexing `A[row, col]` is cleaner, faster, and works cleanly with slices on any axis.

## 3D coordinates: naming axes and dropping vs keeping them

Now step up to 3D. Suppose we have a tiny batch of two token sequences, padded to three slots each, where every token has two numeric features:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])
# shape: (2, 3, 2)
```

*(Sequence 0 only has 2 real tokens, so slot 2 holds placeholder padding values `NaN` and `∞` — we will examine what `NaN` and `∞` mean in Chapter 04. For now, focus purely on locating cells by their coordinates!)*

Name the three axes before writing any index:

| Axis | Symbol | Length | What one coordinate picks |
| --- | --- | ---: | --- |
| `0` | `B` | `2` | Which sequence (batch item) |
| `1` | `T` | `3` | Which token slot within that sequence |
| `2` | `D` | `2` | Which feature within that token |

With those names in mind, `X[0, 1, 0]` reads straight off the page: **sequence 0, token slot 1, feature 0 → `6.0`**.

Use the interactive lab below to change one coordinate at a time and watch which cell lights up:

<iframe class="note-explorer tensor-lab" title="Tensor coordinates lab" src="../Media/NumPy/tensor-lab.htm#coords-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the coordinates lab](../Media/NumPy/tensor-lab.htm#coords-only)

### The golden shape rule: integers drop axes, slices keep axes
Compare these four expressions on `X` of shape `(2, 3, 2)`:

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [0., 0.]],
    [[5., 1.], [7., 3.], [9., 1.]],
])

X[0]        # shape (3, 2)    -> integer 0 fixes B and DROPS axis 0
X[0:1]      # shape (1, 3, 2) -> slice 0:1 keeps axis 0 at length 1!
X[:, :, 0]  # shape (2, 3)    -> integer 0 fixes D and DROPS axis 2
X[..., 0]   # shape (2, 3)    -> exact shorthand for X[:, :, 0]
```

Look closely at the **ellipsis `...`**: it automatically expands into however many full `:` slices are needed to fill the remaining axes. On a 3D array, `X[..., 0]` means `X[:, :, 0]`. On a 5D array, `X[..., 0]` means `X[:, :, :, :, 0]`. (You can use at most one `...` per indexing expression.)

## Views vs copies: why slices share memory

This is the single most important memory habit in all of NumPy: **basic slicing returns a view, not a copy.** Modifying a slice modifies the original array right through the window.

```python
import numpy as np

original = np.array([10, 20, 30, 40, 50])
view = original[1:4]           # array([20, 30, 40]) — shares memory!

np.shares_memory(original, view)  # True

view[0] = 999
original                       # array([ 10, 999,  30,  40,  50])  <-- changed!
```

Visualize why: `view` does not duplicate `[20, 30, 40]`. It simply points into the middle of `original`'s buffer:

```text
original buffer:  [ 10 |  20 |  30 |  40 |  50 ]
                         ▲     ▲     ▲
view points here:        └─────┴─────┘   (same bytes!)
```

When you want an **independent array** that you can safely edit without touching the original, call **`.copy()`**:

```python
import numpy as np

original = np.array([10, 20, 30, 40, 50])
independent = original[1:4].copy()

np.shares_memory(original, independent)  # False

independent[0] = 999
original                                 # array([10, 20, 30, 40, 50])  <-- untouched!
```

### Shifted-slice neighbor stencils

Because basic slices are zero-copy views, you can align every element with its left, right, up, or down neighbors simply by shifting the slice endpoints — no loops and no intermediate copies of the grid!

In 1D, the central difference `x[i + 1] - x[i - 1]` for every interior position `i` lines up `x[2:]` (right neighbors) against `x[:-2]` (left neighbors):

```python
import numpy as np

x = np.array([10, 12, 15, 21, 30])   # shape (5,)
right_nbr = x[2:]                    # array([15, 21, 30]), shape (3,) — view
left_nbr = x[:-2]                    # array([10, 12, 15]), shape (3,) — view

central_diff = right_nbr - left_nbr  # array([ 5,  9, 15]), shape (3,)
np.shares_memory(x, right_nbr)       # True
```

The exact same idea scales to 2D grids (such as image filters or cellular automata). Every interior cell `Z[1:-1, 1:-1]` aligns cleanly with its four cardinal neighbors, and writing into a fresh `np.zeros_like(Z)` avoids overwriting `Z` while its neighbors are still being read:

```python
import numpy as np

Z = np.array([
    [0,  1,  2, 0],
    [1, 10, 20, 1],
    [2, 30, 40, 2],
    [0,  1,  2, 0],
])                                   # shape (4, 4)

out = np.zeros_like(Z)               # fresh buffer so Z stays untouched
out[1:-1, 1:-1] = (
    Z[:-2,  1:-1]                    # up neighbors,    shape (2, 2)
    + Z[2:,   1:-1]                  # down neighbors,  shape (2, 2)
    + Z[1:-1, :-2]                   # left neighbors,  shape (2, 2)
    + Z[1:-1, 2:]                    # right neighbors, shape (2, 2)
)
# out[1:-1, 1:-1] -> array([[52, 53],
#                           [53, 54]])
```

Trace `out[1, 1]` (the cell originally holding `10`): up `1` + down `30` + left `1` + right `20` = `52`. All four neighbor slices are zero-copy views into `Z` of matching shape `(2, 2)`.

## Common pitfalls

### 1. Assuming slices behave like Python lists
If you write `backup = data[:, 0]` thinking you saved a safe snapshot of column 0, and later mutate `data`, **`backup` changes too**! Always write `backup = data[:, 0].copy()` when snapshotting data.

### 2. Dropping an axis by accident with integer indexing
Picking a single row with `A[0]` drops the shape from `(3, 4)` to `(4,)`. If downstream code expects a 2D matrix of shape `(1, 4)`, use a length-1 slice `A[0:1]` (or `A[0:1, :]`) instead.

### 3. Chaining `A[0:2][1]` instead of `A[0:2, 1]`
`A[0:2, 1]` selects **column 1** from rows 0 and 1 (shape `(2,)`). `A[0:2][1]` slices rows 0–1 and then picks **row 1** (shape `(4,)` — a completely different slice!). Always keep all axis indices inside one pair of brackets.

## Check your understanding

> [!question] Exercise 1 — Predict shapes before running
> Let `M` have shape `(4, 5, 6)`. Predict the shape of each expression:
> 1. `M[2]`
> 2. `M[2:3]`
> 3. `M[:, ::2, -1]`
> 4. `M[..., 1:4]`

> [!example]- Reveal answer
> 1. `M[2]` → `(5, 6)`: integer on axis 0 drops it; trailing axes default to `:`.
> 2. `M[2:3]` → `(1, 5, 6)`: slice keeps axis 0 at length 1.
> 3. `M[:, ::2, -1]` → `(4, 3)`: axis 0 keeps 4; axis 1 takes indices `0, 2, 4` (length 3); integer `-1` drops axis 2.
> 4. `M[..., 1:4]` → `(4, 5, 3)`: `...` expands to `:, :`, and `1:4` keeps axis 2 at length 3.

> [!question] Exercise 2 — Trace a view mutation
> Predict what `a` contains after running this code:
> ```python
> a = np.array([[1, 2, 3], [4, 5, 6]])
> b = a[:, ::-1]
> b[0, 0] = 99
> ```

> [!example]- Reveal answer
> `a` becomes `array([[1, 2, 99], [4, 5, 6]])`!
> `b = a[:, ::-1]` is a **view** with columns reversed, so `b[0, 0]` points to the same memory cell as `a[0, 2]` (originally `3`). Assigning `99` overwrites `a[0, 2]`.

> [!question] Exercise 3 — Reverse only the rows
> Given `G = np.array([[10, 20], [30, 40], [50, 60]])`, write one slicing expression that reverses the **row order** (giving `[[50, 60], [30, 40], [10, 20]]`) without reversing the columns. Does your result share memory with `G`?

> [!example]- Reveal answer
> `G[::-1, :]` (or simply `G[::-1]`). Yes — `np.shares_memory(G, G[::-1])` is `True`, because reversing with step `-1` is a basic slice and returns a view.

## Key takeaways

> [!summary] Mental model capsule
> - Always index multi-dimensional arrays inside one bracket tuple: `A[row, col]`, never chained `A[row][col]`.
> - **Integer index → fixes coordinate and drops axis.** **Slice (`start:stop:step`) → keeps axis.**
> - Ellipsis `...` fills in as many `:` slices as needed to reach the remaining axes.
> - Basic slicing returns a **view** sharing the original buffer; call `.copy()` whenever you need independent data, and check sharing with `np.shares_memory(a, b)`.
> - Shifted slices (e.g., `x[2:] - x[:-2]` or 2D interior stencils into `np.zeros_like(Z)`) align neighboring elements with zero copies.

---

[← Previous: 02. Creating Arrays and Data Types](02%20-%20Creating%20Arrays%20and%20Data%20Types.md) · [↑ Course Roadmap](index.md) · [Next: 04. Element-Wise Operations and Ufuncs →](04%20-%20Element-Wise%20Operations%20and%20Ufuncs.md)
