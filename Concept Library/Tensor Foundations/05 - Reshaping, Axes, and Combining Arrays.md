---
title: "05. Reshaping, Axes, and Combining Arrays"
aliases:
  - Reshaping, Axes, and Combining Arrays
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - reshaping
  - axes
description: Re-chunk shapes with reshape, insert and remove singleton axes, reorder dimensions with transpose, and combine arrays with concatenate and stack.
publish: true
---

> [!abstract] Central idea
> Reshaping re-chunks the same row-major stream of numbers into a new grid; transposing swaps axis labels; inserting or squeezing length-1 axes changes rank without moving data; `concatenate` extends an existing axis while `stack` invents a new one.
>
> **You will be able to:** reshape arrays safely using C-order reasoning, tell `reshape` apart from `transpose` by tracing one coordinate, insert and remove singleton axes without breaking batch dimensions, and choose between `concatenate` and `stack`.

## Why this matters

So far, every array kept the exact shape it was born with. In real work, data almost never arrives in the shape an algorithm expects: a flat sensor reading needs to become a table of rows and columns, two separate batches need to be joined into one, or a 1D vector needs to become a 2D column before it can align with a matrix.

Before we align arrays of different shapes in Chapter 06, we need complete control over an array's **geometry** — how many axes it has, what order they appear in, and how separate arrays fit together.

## Re-chunking a stream with `reshape`

Start with six numbers in a flat 1D vector:

```python
import numpy as np

flat = np.arange(6)
print(flat)                  # [0 1 2 3 4 5]
print(flat.shape)            # (6,)

grid = flat.reshape(2, 3)
print(grid)
# [[0 1 2]
#  [3 4 5]]
print(grid.shape)            # (2, 3)
```

Notice how the numbers landed in `grid`: row 0 took `[0, 1, 2]`, then row 1 took `[3, 4, 5]`. NumPy walks elements in **C-order (row-major order)** — the **rightmost axis varies fastest**. Reading `grid` in C-order visits `(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)`, which is the exact original stream `[0, 1, 2, 3, 4, 5]`.

```text
flat (6,)        :  0   1   2   3   4   5
                    └───┬───┘   └───┬───┘
grid (2, 3)      :    row 0       row 1
                   [0, 1, 2]   [3, 4, 5]
```

The total number of elements (`.size`) cannot change when you reshape. A 6-element array can become `(2, 3)`, `(3, 2)`, `(1, 6)`, `(6, 1)`, or `(2, 1, 3)`, never `(2, 4)`.

When you know every dimension except one, pass `-1` and let NumPy solve for the missing length:

```python
import numpy as np

flat = np.arange(12)
a = flat.reshape(3, -1)      # (3, 4) — NumPy computes 12 // 3 = 4
b = flat.reshape(-1, 2, 3)   # (2, 2, 3) — NumPy computes 12 // 6 = 2

print(a.shape, b.shape)      # (3, 4) (2, 2, 3)
```

You can use `-1` at most once per `reshape` call, and the total size must be evenly divisible by the remaining dimensions.

### Merging axes and the C-order coordinate bijection

Reshaping does not select or discard any elements — it **re-addresses** the exact same elements under a new coordinate system. When you merge the first two axes of a 3D array `A` of shape `(a, b, c)` into `(a * b, c)`, C-order (rightmost coordinate changes fastest) defines an exact one-to-one mapping between every 2D pair `(i, j)` and its linear index `k`:

$$
k = i \cdot b + j, \qquad i = k \mathbin{//} b, \qquad j = k \bmod b, \qquad R[k, \ell] = A[k \mathbin{//} b,\; k \bmod b,\; \ell]
$$

```python
import numpy as np

A = np.arange(24).reshape(3, 4, 2)       # a=3, b=4, c=2
a, b, c = A.shape

R = A.reshape(a * b, c)                  # (12, 2) — merge axes 0 and 1
R_infer = A.reshape(-1, c)               # (12, 2) — infer first axis
R_lead = A.reshape(a * b, *A.shape[2:])  # (12, 2) — merge ONLY first two axes, keep any trailing axes
R_trail = A.reshape(a, b * c)            # (3, 8)  — merge last two axes

# Verify the bijection: (i=2, j=3) <-> k = 2 * 4 + 3 = 11
k = 11
print(R[k], A[k // b, k % b])            # [22 23] [22 23]
print(R.shape, R_infer.shape, R_lead.shape, R_trail.shape)
# (12, 2) (12, 2) (12, 2) (3, 8)
```

Using `A.reshape(a * b, *A.shape[2:])` is a clean habit whenever you want to merge the leading two axes while preserving any number of trailing feature axes untouched. Note also that `A.reshape(a * b, 1)` is only valid when `c == 1` — reshaping can never change `.size`.

![Singleton axis insertion x[:, None] vs x[None, :] and the 2D-to-1D C-order coordinate bijection.](../Media/NumPy/c-order-readdressing.svg)

### Going back to 1D: `ravel()` vs `flatten()`

To collapse any multi-dimensional array back into a 1D stream in C-order, NumPy gives you two methods with the same output values but different memory behavior:

```python
import numpy as np

grid = np.arange(6).reshape(2, 3)

r = grid.ravel()             # [0 1 2 3 4 5], shape (6,)
f = grid.flatten()           # [0 1 2 3 4 5], shape (6,)

print(np.shares_memory(grid, r))  # True  (view when possible)
print(np.shares_memory(grid, f))  # False (always a fresh copy)
```

- **`ravel()`** returns a **view** whenever the layout allows it, avoiding an unnecessary copy. Remember Chapter 03: mutating `r[0] = 99` will mutate `grid[0, 0]`!
- **`flatten()`** **always** allocates a brand-new copy. Use it when you plan to edit the 1D result without touching the original.

> [!tip] View or copy?
> On a freshly created contiguous array, `reshape` usually returns a **view** (`np.shares_memory(flat, grid)` is `True`). In Chapter 12 we will unpack the exact memory rules that determine when `reshape` can be a view and when it must copy.

## Adding and removing length-1 axes

In Chapter 01, we noticed that `(3,)`, `(1, 3)`, and `(3, 1)` hold the same three numbers with three different ranks. Adding or removing a **length-1 (singleton) axis** changes `.ndim` without changing `.size` or moving any values.

### Inserting a singleton axis with `None` (`np.newaxis`)

Placing `None` inside square brackets inserts a new axis of length `1` at that exact slot. (`np.newaxis` is literally an alias for `None` — `np.newaxis is None` is `True`.)

> [!note] Why `None` rather than `1`?
> `reshape` describes axis **sizes**, whereas indexing describes axis **operations**. Inside square brackets, integer `1` already means *"select coordinate `1` and drop that axis."* `None` (identical to `np.newaxis`) is the explicit instruction to **insert** a size-1 axis without consuming any existing axis.

```python
import numpy as np

v = np.array([10, 20, 30])   # shape (3,)

row = v[None, :]             # shape (1, 3) -> [[10, 20, 30]]
col = v[:, None]             # shape (3, 1) -> [[10], [20], [30]]

print(row.shape, col.shape)  # (1, 3) (3, 1)
print(np.newaxis is None)    # True
print(np.shares_memory(v, col))  # True (zero-copy view)

# Four equivalent ways to turn (4,) into (4, 1)
x = np.arange(4)
print(x[:, None].shape, x[:, np.newaxis].shape, x.reshape(-1, 1).shape, np.expand_dims(x, 1).shape)
# (4, 1) (4, 1) (4, 1) (4, 1)
```

Read basic indexing with `None` and `...` from left to right on a 3D array `A` of shape `(a, b, c)`:

| Syntax | Output shape from `(a, b, c)` | Axis operation |
| --- | --- | --- |
| `A[None, ...]` | `(1, a, b, c)` | Insert first axis |
| `A[:, None]` | `(a, 1, b, c)` | Insert at axis `1` (trailing axes default to `:`) |
| `A[:, :, None, :]` | `(a, b, 1, c)` | Insert at axis `2` |
| `A[..., None]` | `(a, b, c, 1)` | Insert last axis |
| `A[None, :, None]` | `(1, a, 1, b, c)` | Insert two axes |

You can also insert a singleton axis programmatically with `np.expand_dims(a, axis=...)`, which is especially clean when the target axis comes from a variable:

```python
import numpy as np

v = np.array([10, 20, 30])            # (3,)
print(np.expand_dims(v, axis=0).shape)   # (1, 3)
print(np.expand_dims(v, axis=1).shape)   # (3, 1)
print(np.expand_dims(v, axis=-1).shape)  # (3, 1) — trailing axis
```

In Chapter 06, inserting singleton axes like `v[None, :]` and `v[:, None]` will be our main tool for aligning shapes cleanly in broadcasting.

### Removing a singleton axis with `np.squeeze`

`np.squeeze` does the inverse: it drops axes of length `1`.

```python
import numpy as np

# Imagine a batch of size B=1, one extra singleton slot, and D=3 features
x = np.array([[[10, 20, 30]]])   # shape (1, 1, 3)

safe = np.squeeze(x, axis=1)     # shape (1, 3) — drops ONLY axis 1
risky = np.squeeze(x)            # shape (3,)   — drops ALL length-1 axes!

print(safe.shape, risky.shape)   # (1, 3) (3,)
```

> [!warning] Always pass `axis=` to `np.squeeze`
> Calling `np.squeeze(x)` with no `axis` argument removes **every** axis whose length happens to be `1`. If your code runs on a batch of 32 items `(32, 1, 3)`, `squeeze()` yields `(32, 3)`. The day a single-item batch `(1, 1, 3)` arrives in production, `squeeze()` silently collapses it to `(3,)` and breaks downstream code! Specify `np.squeeze(x, axis=1)` explicitly.

### Lowering rank without losing data

There is no basic-indexing token that merges non-singleton dimensions the way `None` inserts them. Compare four ways rank changes — and whether every element survives:

| Operation | Input → Output | Preserves all elements? |
| --- | --- | --- |
| `A[:, None]` | `(a, b, c) → (a, 1, b, c)` | **Yes** (inserts size-1 axis) |
| `A[:, 0, :]` | `(a, b, c) → (a, c)` | **Only if `b == 1`** (otherwise discards `b - 1` slices) |
| `S.squeeze(axis=1)` | `(a, 1, c) → (a, c)` | **Yes** (inverse of inserting a size-1 axis) |
| `A.reshape(-1, c)` | `(a, b, c) → (a*b, c)` | **Yes** (re-addresses coordinates in C-order) |

## Reordering axes: `.T`, `transpose`, and `swapaxes`

Sometimes the axes you already have are in the wrong order. For a 2D matrix, `.T` swaps rows and columns:

```python
import numpy as np

a = np.arange(6).reshape(2, 3)
# [[0 1 2]
#  [3 4 5]]

t = a.T
print(t)
# [[0 3]
#  [1 4]
#  [2 5]]
print(t.shape)                   # (3, 2)
print(np.shares_memory(a, t))    # True (zero-copy view)
```

Trace one coordinate: `t[0, 1]` reads `a[1, 0]`, which is `3`. In general, for a 2D transpose:

$$
a^\top[i, j] = a[j, i]
$$

For 3D (or higher) arrays, `.T` reverses **all** axes (`(B, T, D) -> (D, T, B)`), which is rarely what you want. Instead, name the exact new axis order with `np.transpose(X, axes=...)` or swap just two axes with `np.swapaxes(X, axis1, axis2)`:

```python
import numpy as np

# Shape (B=2, T=3, D=4): batch, token, feature
X = np.arange(24).reshape(2, 3, 4)

# Keep batch on axis 0; swap token (1) and feature (2) -> (B=2, D=4, T=3)
Y = np.transpose(X, axes=(0, 2, 1))
Z = np.swapaxes(X, 1, 2)

print(Y.shape, Z.shape)          # (2, 4, 3) (2, 4, 3)
print(X[1, 2, 3], Y[1, 3, 2])    # 23 23
```

Check the coordinate trace on that last line: in `Y = np.transpose(X, axes=(0, 2, 1))`, output coordinate `(b, d, t) = (1, 3, 2)` reads `X[1, 2, 3] = 23`. Naming the axes makes every transpose easy to verify in your head.

### Merging nonadjacent axes: `transpose` first, then `reshape`

Because `reshape` merges **adjacent** axes in C-order, merging nonadjacent axes — such as turning `(a, b, c)` into `(a * c, b)` — requires moving the axes next to each other with `transpose` **before** calling `reshape`:

```python
import numpy as np

A = np.arange(24).reshape(3, 4, 2)       # (a=3, b=4, c=2)
a, b, c = A.shape

# Move axis 2 next to axis 0 -> (a, c, b), then merge (a, c) -> (a*c, b)
M = A.transpose(0, 2, 1).reshape(a * c, b)
print(M.shape)                           # (6, 4)
# Trace: row k = i*c + l = 2*2 + 1 = 5, col j = 3 reads A[2, 3, 1] = 23
print(M[5, 3], A[2, 3, 1])               # 23 23
```

### 4D axis patterns: split-then-transpose and `NHWC` → `NCHW`

Two 4D axis patterns appear constantly in deep learning and vision code:

1. **Split-then-transpose (multi-head layout):** Given `X` of shape `(B, T, D)` where `D = H * dk` packs `H` attention heads of size `dk`, you **first** `reshape` to split `D` into `(H, dk)`, and **then** `transpose` to move `H` before `T`. Never try `X.reshape(B, H, T, dk)` directly — that scrambles tokens and heads across C-order!
2. **Image channel layout (`NHWC` → `NCHW`):** Many datasets store images as `(N, H, W, C)` (channels last), while neural-network layers often expect `(N, C, H, W)` (channels first) via `transpose(0, 3, 1, 2)`.

```python
import numpy as np

# 1. Split-then-transpose: (B=2, T=3, D=8) -> (B=2, H=2, T=3, dk=4)
B, T, H, dk = 2, 3, 2, 4
X = np.arange(B * T * H * dk).reshape(B, T, H * dk)   # (2, 3, 8)

X_heads = X.reshape(B, T, H, dk).transpose(0, 2, 1, 3) # (2, 2, 3, 4)
print(X_heads.shape)                                   # (2, 2, 3, 4)
# Trace: batch 1, head 1, token 2, dim 3 -> feature index 1*4 + 3 = 7
print(X_heads[1, 1, 2, 3], X[1, 2, 7])                 # 47 47

# 2. Image layout: NHWC (N=4, H=28, W=28, C=3) -> NCHW (N=4, C=3, H=28, W=28)
imgs_nhwc = np.zeros((4, 28, 28, 3), dtype=np.float32)
imgs_nchw = imgs_nhwc.transpose(0, 3, 1, 2)
print(imgs_nchw.shape)                                 # (4, 3, 28, 28)
print(np.shares_memory(imgs_nhwc, imgs_nchw))          # True (zero-copy view)
```

## Combining and splitting arrays

Now suppose you have **two** arrays and want to join them into one. NumPy has two fundamental combining verbs, and their difference comes down to a single question: **do you want to extend an existing axis, or create a brand-new axis?**

### `np.concatenate` vs `np.stack`

Start with two `(2, 2)` matrices:

```python
import numpy as np

p = np.array([[1, 2],
              [3, 4]])    # (2, 2)
q = np.array([[5, 6],
              [7, 8]])    # (2, 2)

# concatenate: joins along an EXISTING axis (ndim stays 2)
cat_rows = np.concatenate([p, q], axis=0)   # (4, 2)
cat_cols = np.concatenate([p, q], axis=1)   # (2, 4)

# stack: creates a NEW axis (ndim becomes 3)
stk_0 = np.stack([p, q], axis=0)            # (2, 2, 2)
stk_1 = np.stack([p, q], axis=1)            # (2, 2, 2)

print(cat_rows.shape, cat_cols.shape)       # (4, 2) (2, 4)
print(stk_0.shape, stk_1.shape)             # (2, 2, 2) (2, 2, 2)
```

Look closely at what happened to the values:

| Operation | Result shape | Rank change | What `result[0]` is |
| --- | --- | --- | --- |
| `np.concatenate([p, q], axis=0)` | `(4, 2)` | `2 -> 2` | `[1, 2]` (first row of `p`) |
| `np.concatenate([p, q], axis=1)` | `(2, 4)` | `2 -> 2` | `[1, 2, 5, 6]` (row 0 of `p` then row 0 of `q`) |
| `np.stack([p, q], axis=0)` | `(2, 2, 2)` | `2 -> 3` | All of `p` (`[[1, 2], [3, 4]]`) |
| `np.stack([p, q], axis=1)` | `(2, 2, 2)` | `2 -> 3` | `[[1, 2], [5, 6]]` (row 0 of `p` paired with row 0 of `q`) |

Two rules keep these straight:
- **`np.concatenate([a, b], axis=k)`**: all inputs must match on every axis *except* `k`. The output keeps the same `ndim`, and axis `k` grows to the sum of the input lengths along `k`.
- **`np.stack([a, b], axis=k)`**: all inputs must have the **exact same shape**. The output gains a new axis at position `k` whose length is the number of arrays you stacked.

### Convenient shorthands: `vstack` and `hstack`

For quick row-wise or column-wise joining of 1D and 2D arrays, `np.vstack` (vertical, stack rows) and `np.hstack` (horizontal, join columns) save typing:

```python
import numpy as np

u = np.array([1, 2, 3])
w = np.array([4, 5, 6])

print(np.vstack([u, w]).shape)  # (2, 3) — promotes 1D vectors into 2 rows
print(np.hstack([u, w]).shape)  # (6,)   — joins 1D vectors end-to-end

p = np.array([[1, 2], [3, 4]])
q = np.array([[5, 6], [7, 8]])
print(np.vstack([p, q]).shape)  # (4, 2) — same as concatenate(..., axis=0)
print(np.hstack([p, q]).shape)  # (2, 4) — same as concatenate(..., axis=1)
```

Notice that combining arrays **always creates a new array** in memory — NumPy has to copy the separate buffers into one contiguous block.

### Splitting arrays: `np.split` vs `np.array_split`

To slice an array into a Python list of sub-arrays along an axis, use `np.split` or `np.array_split`:

```python
import numpy as np

row = np.arange(6)

# Equal parts (must divide evenly)
parts = np.split(row, 3)
print([p.tolist() for p in parts])       # [[0, 1], [2, 3], [4, 5]]

# Explicit cut indices: [:2], [2:5], [5:]
cuts = np.split(row, [2, 5])
print([p.tolist() for p in cuts])        # [[0, 1], [2, 3, 4], [5]]

# Uneven parts: np.split(np.arange(5), 3) raises ValueError; array_split handles it
uneven = np.array_split(np.arange(5), 3)
print([p.tolist() for p in uneven])      # [[0, 1], [2, 3], [4]]
```

Pass `axis=` to split a 2D or 3D array along a chosen axis (for example, `np.split(grid, 2, axis=0)` splits rows). Like basic slicing, split results are **views** of the original array.

### Repeating and padding arrays: `np.tile`, `np.repeat`, and `np.pad`

When you genuinely need duplicated values or border padding in a fresh array, three tools cover almost every case:

- **`np.tile(a, reps)`** repeats the **entire array** as a block pattern (`[1, 2, 3]` → `[1, 2, 3, 1, 2, 3]`).
- **`np.repeat(a, repeats, axis=...)`** repeats **each individual element** (or slice along `axis`) in place (`[1, 2, 3]` → `[1, 1, 2, 2, 3, 3]`).
- **`np.pad(a, pad_width, mode=...)`** adds borders around an array using `mode="constant"` (default zeros), `mode="edge"` (replicates border values), or `mode="reflect"` (mirrors interior values across the border).

```python
import numpy as np

v = np.array([1, 2, 3])
print(np.tile(v, 2))               # [1 2 3 1 2 3] — whole-array tiling
print(np.repeat(v, 2))             # [1 1 2 2 3 3] — element-wise repetition

# 2D: tile takes a tuple of reps per axis; repeat takes axis=
M = np.array([[1, 2], [3, 4]])
print(np.tile(M, (2, 1)).shape)    # (4, 2) — rows: [1,2], [3,4], [1,2], [3,4]
print(np.repeat(M, 2, axis=0))
# [[1 2]
#  [1 2]
#  [3 4]
#  [3 4]]

# Padding borders in 1D and 2D (always allocates a fresh copy)
a = np.array([10, 20, 30])
print(np.pad(a, (1, 2), mode="constant", constant_values=0))  # [ 0 10 20 30  0  0]
print(np.pad(a, 2, mode="edge"))                              # [10 10 10 20 30 30 30]
print(np.pad(a, 2, mode="reflect"))                           # [30 20 10 20 30 20 10]

padded_2d = np.pad(M, pad_width=((1, 1), (1, 1)), mode="constant", constant_values=0)
print(padded_2d.shape)                                        # (4, 4)
```

All three (`tile`, `repeat`, and `pad`) allocate a **new copy** in memory. *(In Chapter 06, we will see when broadcasting lets you avoid `np.tile` altogether!)*

## Common pitfalls

### Pitfall 1: Confusing `reshape` with `transpose`

This is one of the most expensive silent bugs in tensor code. Both `a.reshape(3, 2)` and `a.T` turn a `(2, 3)` matrix into a `(3, 2)` matrix, so shape assertions pass either way — yet they produce **completely different matrices**:

```python
import numpy as np

a = np.arange(6).reshape(2, 3)
# [[0 1 2]
#  [3 4 5]]

reshaped = a.reshape(3, 2)
transposed = a.T

print("reshape(3, 2):\n", reshaped)
# [[0 1]
#  [2 3]
#  [4 5]]

print("transpose (.T):\n", transposed)
# [[0 3]
#  [1 4]
#  [2 5]]

print(reshaped[0, 1], transposed[0, 1])  # 1 3
```

- `reshape(3, 2)` pours the C-order stream `[0, 1, 2, 3, 4, 5]` into 3 rows of 2, so `reshaped[0, 1] == 1`.
- `a.T` swaps row and column coordinates, so `transposed[0, 1] == a[1, 0] == 3`.

**Rule of thumb:** If you want to **change which axis means what** (e.g., turn `(rows, cols)` into `(cols, rows)` or `(B, T, D)` into `(B, D, T)`), you want **`transpose` / `swapaxes`**, never `reshape`. Use `reshape` only to split or merge adjacent axes in C-order. Always trace one off-diagonal coordinate like `[0, 1]`.

### Pitfall 2: Mixing up `concatenate` and `stack`

Suppose you have three `(4, 5)` images and want a batch of shape `(3, 4, 5)`:

```python
import numpy as np

imgs = [np.zeros((4, 5)), np.ones((4, 5)), np.full((4, 5), 2.0)]

wrong = np.concatenate(imgs, axis=0)  # (12, 5) — glued rows into one tall image!
right = np.stack(imgs, axis=0)        # (3, 4, 5) — created a new batch axis

print(wrong.shape, right.shape)       # (12, 5) (3, 4, 5)
```

If you need a new axis (like building a batch from individual samples), use `stack`. If the batch axis already exists and you are appending more samples to it, use `concatenate`.

## Check your understanding

Predict each answer on paper before opening the reveal.

> [!question] Exercise 1 — Trace `reshape` vs `transpose`
> Let `M = np.arange(1, 9).reshape(2, 4)`.
> 1. What is `M.reshape(4, 2)[1, 0]`?
> 2. What is `M.T[1, 0]`?

> [!example]- Reveal answer
> 1. `M.reshape(4, 2)[1, 0]` is **`3`**. `M` in C-order is `[1, 2, 3, 4, 5, 6, 7, 8]`, so reshaping to `(4, 2)` gives rows `[1, 2]`, `[3, 4]`, `[5, 6]`, `[7, 8]`. Row 1, col 0 is `3`.
> 2. `M.T[1, 0]` is **`2`**. Transpose swaps coordinates, so `M.T[1, 0]` reads `M[0, 1]`, which is `2`.

> [!question] Exercise 2 — Singleton axes and safe squeezing
> You have a 1D array `w = np.array([10, 20, 30, 40])` of shape `(4,)`.
> 1. Write one expression using `None` that gives `w` shape `(1, 4, 1)`.
> 2. Suppose another array `z` has shape `(1, 4, 1)`. Which call removes **only** the trailing singleton axis so the result has shape `(1, 4)`?

> [!example]- Reveal answer
> 1. `w[None, :, None]` gives shape `(1, 4, 1)` (the original axis sits in the middle, surrounded by two singleton axes).
> 2. `np.squeeze(z, axis=2)` (or `axis=-1`) gives shape `(1, 4)`. Calling `np.squeeze(z)` without `axis=` would drop *both* length-1 axes and return `(4,)`.

> [!question] Exercise 3 — `concatenate` vs `stack`
> Two arrays `A` and `B` each have shape `(2, 3)`. Predict the output shape of:
> 1. `np.concatenate([A, B], axis=1)`
> 2. `np.stack([A, B], axis=1)`
> 3. `np.stack([A, B], axis=-1)`

> [!example]- Reveal answer
> 1. `(2, 6)` — `concatenate` extends the existing axis `1` (`3 + 3 = 6`) and keeps `ndim == 2`.
> 2. `(2, 2, 3)` — `stack` inserts a new axis of length `2` (number of arrays) at position `1`.
> 3. `(2, 3, 2)` — `stack(..., axis=-1)` inserts the new axis of length `2` at the end.

## Key takeaways

> [!summary] Mental model capsule
> - `reshape` preserves the C-order (row-major) stream and re-chunks it into a new shape with the same `.size`; use `-1` to infer one dimension.
> - `ravel()` returns a 1D view when possible; `flatten()` always returns a copy.
> - `None` (`np.newaxis`) and `np.expand_dims` insert length-1 axes with zero data copies; always pass `axis=` to `np.squeeze` so you never drop a batch axis of size 1.
> - `transpose` and `swapaxes` permute axis labels without changing which numbers sit on which axis — never use `reshape` when you mean `transpose` (for 4D heads, split with `reshape` first, then `transpose`).
> - `concatenate` extends an existing axis (same `ndim`); `stack` creates a brand-new axis (`ndim + 1`). `np.tile` repeats the whole array, `np.repeat` repeats each element, and `np.pad` adds borders (all return copies).

---

[← Previous: 04. Element-Wise Operations and Ufuncs](04%20-%20Element-Wise%20Operations%20and%20Ufuncs.md) · [↑ Course Roadmap](index.md) · [Next: 06. Broadcasting →](06%20-%20Broadcasting.md)
