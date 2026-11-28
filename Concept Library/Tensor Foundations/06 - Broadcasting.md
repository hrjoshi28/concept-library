---
title: "06. Broadcasting"
aliases:
  - Broadcasting
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - broadcasting
description: Predict broadcasting shapes from right to left, trace any output coordinate back to its inputs, and avoid silent axis and memory traps.
publish: true
---

> [!abstract] Central idea
> Broadcasting is **coordinate-dependent reuse**. Each operand varies along some output axes and stays constant along every length-1 axis — reading coordinate `0` along that axis without making tiled copies of the input.
>
> **You will be able to:** predict legal broadcast shapes from right to left, trace any output cell back to its exact input coordinates, derive singleton axes backwards from an equation, and spot silent axis and memory-blowup bugs.

## Why this matters

In Chapter 04, element-wise operations paired two arrays of the exact same shape (or one array and a single scalar). Yet real numerical code constantly combines arrays of **different** shapes: adding one bias per feature to every row of a table, scaling every token in a batch by its sequence weight, or computing pairwise differences between two lists of points.

NumPy's **broadcasting** rules let you write those operations directly, without manually tiling inputs or writing Python loops. Once you learn to read shapes from right to left and trace one output coordinate, broadcasting stops feeling like magic and becomes pure arithmetic.

## Building the broadcasting ladder

Let's climb from the simplest case we already saw up to 3D tensors, one rung at a time.

### Step 1: Scalar + 1D vector

```python
import numpy as np

a = np.array([10, 20, 30])   # shape (3,)
out = a + 5                  # shape (3,) -> [15 25 35]
print(out)
```

The scalar `5` has shape `()`. It has no axes of its own, so every output position `j` reads the same scalar `5`.

### Step 2: 2D matrix + 1D row bias

Suppose `grid` has 2 rows and 3 columns, and `bias` has 1 number per column:

```python
import numpy as np

grid = np.array([[1, 2, 3],
                 [4, 5, 6]])    # shape (2, 3)
bias = np.array([10, 20, 30])   # shape (3,)

shifted = grid + bias           # shape (2, 3)
print(shifted)
# [[11 22 33]
#  [14 25 36]]
```

At output coordinate `[1, 2]`, `grid` reads `grid[1, 2] = 6` and `bias` ignores the row coordinate and reads `bias[2] = 30`, giving `36`. The same 3-element `bias` is reused across every row.

### Step 3: 2D outer grid with `None`

Now suppose you have three column values and two row offsets, and you want **all six sums**. Using Chapter 05's singleton axis tool `None`, give `values` a column axis `(1, 3)` and `offsets` a row axis `(2, 1)`:

```python
import numpy as np

values = np.array([1, 2, 3])     # shape (3,)
offsets = np.array([10, 20])     # shape (2,)

result = values[None, :] + offsets[:, None]  # (1, 3) + (2, 1) -> (2, 3)
print(result)
# [[11 12 13]
#  [21 22 23]]
print(result.shape)              # (2, 3)
print(result[1, 2])              # 23
```

Before scrolling further, pick a cell in the interactive grid below and trace which value and which offset produce it.

<iframe class="note-explorer" title="Broadcasting explorer" src="../Media/NumPy/broadcasting-explorer.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the broadcasting explorer](../Media/NumPy/broadcasting-explorer.htm)

> [!example|walkthrough]- Play the walkthrough
> ![[../Media/NumPy/broadcasting-walkthrough.mp4]]

At output coordinate `[i, j]`, `values[None, :]` has length `1` along rows (so it always reads row `0`, column `j`) and `offsets[:, None]` has length `1` along columns (so it always reads row `i`, column `0`):

$$
\mathrm{result}[i, j] = \mathrm{values}[j] + \mathrm{offsets}[i]
$$

So `result[1, 2] = values[2] + offsets[1] = 3 + 20 = 23`.

![Broadcasting diagram. The selected output at row 1, column 2 traces back to value 3 and offset 20, giving 23.](../Media/NumPy/broadcasting.svg)

Notice what NumPy did **not** do: it did not allocate a stretched `(2, 3)` copy of `values` or a stretched `(2, 3)` copy of `offsets`. It read the original 3 values and 2 offsets directly while computing the new `(2, 3)` output array.

## The right-to-left compatibility rule

How does NumPy decide whether **any** two shapes can broadcast, and what shape comes out? Follow three mechanical steps:

1. **Right-align both shapes.** If one array has fewer dimensions, prepend length-`1` axes to its left until both shapes have the same rank.
2. **Compare each aligned pair of dimensions.** A pair `(m, n)` is compatible if and only if **`m == n`** or **one of them is `1`**.
3. **Compute the output dimension.** If `m == n`, keep it. If one is `1`, take the other dimension (even if the other dimension is `0`!).

Let's walk through our `(1, 3)` + `(2, 1)` example and two edge cases:

| Case | Shape A | Shape B | Right-aligned | Compatible? | Output shape |
| --- | --- | --- | --- | --- | --- |
| Row bias | `(2, 3)` | `(3,)` | `(2, 3)` vs `(1, 3)` | Yes (`2` vs `1`, `3` vs `3`) | `(2, 3)` |
| Outer sum | `(1, 3)` | `(2, 1)` | `(1, 3)` vs `(2, 1)` | Yes (`1` vs `2`, `3` vs `1`) | `(2, 3)` |
| Empty axis | `(0, 3)` | `(1, 3)` | `(0, 3)` vs `(1, 3)` | Yes (`0` vs `1`, `3` vs `3`) | `(0, 3)` |
| Mismatch | `(2, 3)` | `(2,)` | `(2, 3)` vs `(1, 2)` | **No** (`3` vs `2` on right!) | `ValueError` |

Verify the empty-axis case and the mismatch error in Python:

```python
import numpy as np

empty_out = np.zeros((0, 3)) + np.ones((1, 3))
print(empty_out.shape)   # (0, 3)

# Incompatible trailing dimensions (3 vs 2):
# np.zeros((2, 3)) + np.ones((2,))
# -> ValueError: operands could not be broadcast together with shapes (2,3) (2,)
```

Notice why `(2, 3) + (2,)` fails: NumPy pads `(2,)` on the **left** to `(1, 2)`, not on the right! If you wanted one offset per row, you must insert the trailing singleton yourself: `(2, 1)`.

## The coordinate-tracing rule (any rank)

Once shapes are right-aligned, you can trace **any** output cell `(i, j, k)` back to its inputs in one sentence:

> Along every axis where an operand has length **`1`**, read coordinate **`0`**. Along every other axis, read the **output coordinate**.

For example, with output coordinate `(b, t, d)`:
- An operand of aligned shape `(B, 1, D)` reads `(b, 0, d)` — it varies with sequence `b` and feature `d`, and is constant across token slots `t`.
- An operand of aligned shape `(1, T, 1)` reads `(0, t, 0)` — it varies only with token position `t`.
- Missing leading axes (like shape `(D,)` right-aligned to `(1, 1, D)`) simply drop out when indexing the original array: it reads `[d]`.

## Step 4: Designing a broadcast backwards on 3D tensors

In real ML and scientific code, **never guess where `None` goes by trial and error**. Start from the equation for one output cell and work backwards.

Suppose `X` is a 3D batch of token embeddings with shape `(B, T, D)` — **batch** `b`, **token slot** `t`, **feature** `d`:

| Quantity | Depends on | Aligned shape | How to align from lower rank |
| --- | --- | --- | --- |
| One weight per sequence | `b` | `(B, 1, 1)` | `w_seq[:, None, None]` from `(B,)` |
| One weight per token | `b, t` | `(B, T, 1)` | `w_tok[:, :, None]` or `w_tok[..., None]` from `(B, T)` |
| Shared position bias | `t` | `(1, T, 1)` | `pos[None, :, None]` (or `pos[:, None]`) from `(T,)` |
| Feature bias | `d` | `(1, 1, D)` | `bias` directly from `(D,)` (leading `1`s are implicit) |
| Per-sequence baseline per feature | `b, d` | `(B, 1, D)` | `mu[:, None, :]` from `(B, D)` |

Let's apply this method to a concrete 3D problem. Suppose you have `X` of shape `(B=2, T=3, D=2)` and you are **given** a baseline array `mu` of shape `(B=2, D=2)` holding one target baseline per sequence and feature. You want:

$$
Y[b, t, d] = X[b, t, d] - \mu[b, d]
$$

Which axis is missing from `mu`? Token slot `t` (axis 1). Insert a singleton at axis 1: `mu[:, None, :]` gives shape `(2, 1, 2)`.

```python
import numpy as np

X = np.arange(12, dtype=np.float64).reshape(2, 3, 2)   # (B=2, T=3, D=2)
mu = np.array([[2.0, 3.0],
               [8.0, 9.0]])                             # (B=2, D=2)

Y = X - mu[:, None, :]                                  # (2, 3, 2) - (2, 1, 2) -> (2, 3, 2)
print(Y.shape)                                          # (2, 3, 2)
print(X[1, 2, 0], mu[1, 0], Y[1, 2, 0])                 # 10.0 8.0 2.0
```

Trace `Y[1, 2, 0]`: `X[1, 2, 0]` is `10.0`; `mu[:, None, :][1, 0, 0]` is `mu[1, 0] = 8.0`; `10.0 - 8.0 = 2.0`. *(In Chapter 07, we will learn how to compute `mu` directly from `X` itself.)*

Practice testing aligned and incompatible shapes in the lab below. Try all five presets, then type your own `(B, T, D)` combinations.

<iframe class="note-explorer tensor-lab" title="Broadcast shape laboratory" src="../Media/NumPy/tensor-lab.htm#broadcast-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the broadcast shape lab](../Media/NumPy/tensor-lab.htm#broadcast-only)

## Common pitfalls

### Pitfall 1: The silent equal-size axis bug

Suppose each **row** of `scores` belongs to one sequence, and `denominators` holds one divisor per sequence (per row). Watch what happens when the matrix happens to be square `(2, 2)`:

```python
import numpy as np

scores = np.array([[12, 18],
                   [ 8, 14]])    # (2, 2): rows = sequences, cols = features
denominators = np.array([2, 4])  # (2,):   one denominator per sequence (row)

wrong = scores / denominators          # aligns (2,) with COLUMNS -> (1, 2)!
right = scores / denominators[:, None] # aligns (2, 1) with ROWS!

print("wrong:\n", wrong)
# [[6.  4.5]
#  [4.  3.5]]
print("right:\n", right)
# [[6.  9. ]
#  [2.  3.5]]
```

> [!warning] Equal lengths hide semantic bugs
> Both `wrong` and `right` run without error and return shape `(2, 2)`! Because `scores` has 2 rows AND 2 columns, NumPy happily right-aligns `(2,)` with the **columns** instead of the rows, dividing column 0 by `2` and column 1 by `4`. Always test with **unequal** dimensions (like `(2, 3)`) AND trace one concrete output cell (`right[0, 1] = 18 / 2 = 9.0`).

### Pitfall 2: Broadcasting is not free in memory

Broadcasting avoids making tiled copies of the **inputs**, so people sometimes assume it uses zero memory. It does **not** — the **output array is still fully allocated in memory**.

Consider computing all pairwise feature differences between two matrices `A` of shape `(1000, 768)` and `B` of shape `(1000, 768)` in `float32`:

```python
import numpy as np

# First verify the 3D shape on a tiny pair of matrices
A_tiny = np.zeros((4, 6), dtype=np.float32)
B_tiny = np.zeros((5, 6), dtype=np.float32)
diff_tiny = A_tiny[:, None, :] - B_tiny[None, :, :]  # (4, 1, 6) - (1, 5, 6)
print(diff_tiny.shape)                                # (4, 5, 6)

# Now check the memory footprint at realistic ML sizes (N=1000, M=1000, D=768)
N, M, D = 1000, 1000, 768
itemsize = A_tiny.itemsize                            # 4 bytes

inputs_mb = (N * D + M * D) * itemsize / 1e6          # 6.144 MB total
diff_gb = (N * M * D) * itemsize / 1e9                # 3.072 GB!

print(f"Inputs: {inputs_mb:.3f} MB | Broadcast diff: {diff_gb:.3f} GB")
# Inputs: 6.144 MB | Broadcast diff: 3.072 GB
```

Two tiny inputs totaling **6.144 MB** explode into a **3.072 GB** intermediate tensor! Before running a multi-axis broadcast on large arrays, always multiply the output shape by `itemsize` to check its footprint. In Chapter 10, we will learn how matrix contraction avoids materializing this `(N, M, D)` intermediate altogether.

## Check your understanding

Predict every answer before opening the reveal.

> [!question] Exercise 1 — Right-to-left shape prediction
> For each pair of shapes, state whether broadcasting succeeds. If it succeeds, give the output shape; if it fails, state which aligned dimensions conflict.
> 1. `(0, 3)` and `(1, 3)`
> 2. `(2, 3)` and `(2,)`
> 3. `(4, 1, 5)` and `(3, 5)`

> [!example]- Reveal answer
> 1. **Succeeds → `(0, 3)`.** On axis 0, `0` and `1` are compatible because one of them is `1`, yielding `0`.
> 2. **Fails (`ValueError`).** Right-aligning gives `(2, 3)` vs `(1, 2)`; the rightmost dimensions `3` and `2` conflict.
> 3. **Succeeds → `(4, 3, 5)`.** Right-aligning gives `(4, 1, 5)` vs `(1, 3, 5)`. Axis 0: `4` vs `1` → `4`; axis 1: `1` vs `3` → `3`; axis 2: `5` vs `5` → `5`.

> [!question] Exercise 2 — Design a 3D broadcast backwards
> `X` has shape `(8, 32, 128)` for `(B, T, D)`.
> 1. `w` has shape `(32,)`, giving one weight per token position shared across all batches. Fill in `Y = X * w[___]` and state its aligned shape.
> 2. `bias` has shape `(8, 128)`, giving one bias per sequence and feature. Fill in `Z = X + bias[___]` and state its aligned shape.

> [!example]- Reveal answer
> 1. `Y = X * w[None, :, None]` gives aligned shape `(1, 32, 1)` — `w` varies only with token position `t`. (`w[:, None]` also works because NumPy prepends the leading `1` automatically, though writing `w[None, :, None]` makes all three axes explicit.)
> 2. `Z = X + bias[:, None, :]` gives aligned shape `(8, 1, 128)` — `bias` depends on `(b, d)` and is constant along token axis `t`.

> [!question] Exercise 3 — Trace one cell
> Suppose `a = np.array([10, 20, 30])` and `b = np.array([1, 2, 3, 4])`, and `M = a[:, None] * b[None, :]`.
> What is `M.shape`, and what is `M[2, 1]`?

> [!example]- Reveal answer
> `M.shape` is **`(3, 4)`** (aligning `(3, 1)` and `(1, 4)`).
> `M[2, 1]` reads `a[2] * b[1] = 30 * 2 = 60`.

## Key takeaways

> [!summary] Mental model capsule
> - Right-align shapes by prepending length-`1` axes to the shorter shape; two aligned dimensions are compatible iff they are equal or one is `1`.
> - A length-`1` axis means "invariant along this output axis — always read coordinate `0`."
> - Design broadcasts backwards from the equation: name the output axes, check which coordinates each operand depends on, insert `None` for the missing axes, and trace one value.
> - Equal axis lengths can hide a wrong broadcast silently — verify with unequal dimensions and trace a cell.
> - Broadcasting avoids copying inputs, **not** allocating the output; always check the output tensor's byte footprint.

---

[← Previous: 05. Reshaping, Axes, and Combining Arrays](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md) · [↑ Course Roadmap](index.md) · [Next: 07. Reductions, Axis, and Keepdims →](07%20-%20Reductions,%20Axis,%20and%20Keepdims.md)
