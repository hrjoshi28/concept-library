---
title: NumPy broadcasting
aliases:
  - Broadcasting
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - broadcasting
  - tensors
description: Predict the output shape of a NumPy operation and trace each result back to the values that produced it.
publish: true
---

> [!abstract] Central idea
> Broadcasting is coordinate-dependent reuse. Each operand varies along some output axes and is constant along others. A singleton axis says: reuse the value at coordinate zero along this axis.
>
> **You will be able to:** predict legal broadcasts, derive operand shapes from an equation, detect semantically wrong broadcasts, and estimate the memory cost of their outputs.

How do three values and two offsets produce six sums? Give the values a **column axis** and the offsets a **row axis**. Each output cell then picks one value from its column and one offset from its row.

```python
import numpy as np

values = np.array([1, 2, 3])
offsets = np.array([10, 20])

result = values[None, :] + offsets[:, None]
```

Before running it, predict the output shape and the value at `result[1, 2]`.

<iframe class="note-explorer" title="Broadcasting explorer" src="../Media/NumPy/broadcasting-explorer.htm" loading="lazy" sandbox="allow-scripts"></iframe>

[Explore the six output cells](../Media/NumPy/broadcasting-explorer.htm)

> [!example|walkthrough]- Play the walkthrough
> ![[../Media/NumPy/broadcasting-walkthrough.mp4]]

## Read the shapes from the right

`None` inserts a length-one axis. `values[None, :]` has shape `(1, 3)` and `offsets[:, None]` has shape `(2, 1)`. Compare their axes from right to left.

| Axis | Values | Offsets | Result |
| --- | ---: | ---: | ---: |
| Columns, rightmost | 3 | 1 | 3 |
| Rows | 1 | 2 | 2 |

Two aligned dimensions work together if they **match** or **one has length one**. When a leading dimension is absent, treat it as length one. If the lengths differ and one is one, use the other length. This also covers empty axes, so `(0, 3)` and `(1, 3)` yield `(0, 3)`. With `(2, 3)` and `(2,)`, the trailing lengths `3` and `2` are incompatible.

## Trace a result back to its inputs

At output coordinate `[i, j]`, the row vector always reads row `0`, and the column vector always reads column `0`. A length-one axis has exactly one coordinate to read.

$$
\mathrm{result}[i,j] = \mathrm{values}[j] + \mathrm{offsets}[i]
$$

So `result[1, 2]` is `3 + 20 = 23`. The full result is:

```text
[[11, 12, 13],
 [21, 22, 23]]
```

![Broadcasting diagram. The selected output at row 1, column 2 traces back to the value 3 and the offset 20, giving 23.](../Media/NumPy/broadcasting.svg)

The grid shows how coordinates are reused. NumPy can read the same input value multiple times without making tiled copies of the inputs. The addition still produces a new result array.

## The general rule: trace any output coordinate

First align all operand ranks by prepending singleton axes. For an output coordinate (i,j,k), an operand of aligned shape (B,1,D) reads (i,0,k). An operand of shape (1,T,1) reads (0,j,0). For each aligned axis, use the output index if the operand's axis is not singleton, or zero if it is. Missing leading axes are ignored when indexing the original operand.

This is why broadcasting is coordinate reuse, not physical stretching. It also explains why matching lengths alone do not guarantee matching meaning.

## Design a broadcast backwards

In real ML code, start with the equation rather than the input shapes. For X shaped (B,T,D):

| Quantity | Depends on | Aligned shape |
| --- | --- | --- |
| One weight per sequence | b | (B,1,1) |
| One weight per token | b,t | (B,T,1) |
| Shared position bias | t | (1,T,1) |
| Feature bias | d | (1,1,D) |
| Sequence mean per feature | b,d | (B,1,D) |

For example, to center each sequence independently (unpadded data):

$$
Y_{b,t,d}=X_{b,t,d}-\mu_{b,d}
$$

```python
mu = X.mean(axis=1)                 # (B,D)
Y = X - mu[:, None, :]             # (B,T,D)
# equivalent: X - X.mean(axis=1, keepdims=True)
```

**Derivation rule:** name the target axes, identify which coordinates each operand depends on, insert singleton axes wherever it is invariant, then verify one output value.

<iframe class="note-explorer tensor-lab" title="Broadcast shape and dependency laboratory" src="../Media/NumPy/tensor-lab.htm#broadcast" loading="lazy" sandbox="allow-scripts"></iframe>

[Open the shape laboratory](../Media/NumPy/tensor-lab.htm#broadcast)

> [!question] Complete the example
> X has shape (8,32,128), and w has shape (32,), one weight per token position shared across batches. Complete `Y = X * w[___]`. What is the aligned shape?

> [!example]- Feedback
> `w[None, :, None]` gives (1,32,1). It varies only with token position. `w[:,None]` also works because the leading singleton is implicit.

## When the wrong axis fits

Suppose each row describes a sequence and you have one denominator per row. Square arrays are a good test because both expressions below return the same shape and different values.

```python
scores = np.array([[12, 18], [8, 14]])
denominators = np.array([2, 4])

scores / denominators          # [[6., 4.5], [4., 3.5]]
scores / denominators[:, None] # [[6., 9. ], [2., 3.5]]
```

The plain vector has shape `(2,)`, so NumPy aligns it with **columns**. Adding the singleton axis gives it shape `(2, 1)` and ties each denominator to a **row**. Name the axes before writing the expression, then check a value as well as the output shape.

## Try it on a token mask

A batch of embeddings `X` has shape `(B, T, D)` for batch, token, and feature. A mask `valid` has shape `(B, T)`, with one Boolean per token. Where should you insert a singleton axis to use the same Boolean for all features of its token?

> [!example]- Reveal the answer
> Add it at the end. `valid[..., None]` has shape `(B, T, 1)`, which aligns with `X` along batch and token and broadcasts along features.
>
> ```python
> masked = np.where(valid[..., None], X, 0)  # (B, T, D)
> ```

## Compose broadcasting and reduction: pairwise distances

Let `A` and `B` be floating-point arrays of shapes `(N, D)` and `(M, D)`. Compute every squared Euclidean distance.

$$
S_{i,j}=\sum_d(A_{i,d}-B_{j,d})^2
$$

A depends on (i,d); B depends on (j,d). Give i and j independent axes.

If the coordinates are integers, convert both arrays to floating point before either recipe, for example with `A.astype(np.float64)` and `B.astype(np.float64)`. The squared distance from 0 to 16 is 256, which a `uint8` array cannot represent. Casting after the arithmetic is too late because subtraction and squaring can already have wrapped.

```text
A[:, None, :]     (N, 1, D)
B[None, :, :]     (1, M, D)
difference        (N, M, D)
sum over d        (N, M)
```

```python
diff = A[:, None, :] - B[None, :, :]
S = (diff ** 2).sum(axis=-1)
```

Broadcasting creates the pairwise interactions; the reduction compresses each feature vector to one distance.

> [!question] Transfer: pairwise dot products
> Derive the aligned shapes for pairwise dot products instead of distances. Which operation changes? Which axis still disappears?

> [!example]- Feedback
> `(A[:,None,:] * B[None,:,:]).sum(axis=-1)` has shape (N,M). It computes the same mathematical operation as `A @ B.T`; the latter avoids materializing the full product tensor.

### Under the hood: broadcasting is not free

For N=M=1000, D=768 and float32, the inputs together occupy about 6.14 MB; just the difference tensor occupies 3.072 GB (decimal units). The squared tensor may introduce another large temporary. Broadcasting avoids tiled operand copies, not the output allocation.

A mathematical reformulation avoids the (N,M,D) intermediate:

$$
\|a-b\|^2=\|a\|^2+\|b\|^2-2a^\top b
$$

```python
a2 = (A ** 2).sum(axis=1)[:, None]
b2 = (B ** 2).sum(axis=1)[None, :]
S = a2 + b2 - 2 * (A @ B.T)
```

For floating-point values, cancellation can reduce accuracy for nearly identical vectors. Clamp tiny negative roundoff if appropriate, or choose a more numerically stable method when accuracy matters.

## Key takeaways — mental model capsule

> [!summary] Broadcasting in one minute
> - Align shapes from the right. Equal dimensions or singleton dimensions are compatible.
> - Singleton means invariant along that output coordinate; read coordinate zero.
> - Work backwards from a desired equation: identify dependencies, insert singleton axes, verify a value.
> - Equal sizes can hide a semantic axis error; test unequal dimensions too.
> - Broadcasting can reuse input storage but still materialize a large output.

## Cold recall and transfer

Close the chapter before answering.
1. X=(3,5,7), bias=(3,7). How do you apply one bias per batch and feature?
2. Will (0,3) and (1,3) broadcast? What shape? What about (2,3) and (2,)?
3. For floating-point arrays of shapes `(4, 6)` and `(9, 6)`, derive a pairwise squared-distance implementation and the largest intermediate shape.

> [!example]- Check your reasoning
> 1. `X + bias[:,None,:]` uses (3,1,7).
> 2. Yes, (0,3); no, the trailing sizes 3 and 2 conflict.
> 3. Expand to (4,1,6) and (1,9,6), subtract, square, sum over the last axis. The difference has shape (4,9,6), result (4,9).

Tomorrow, reconstruct the general coordinate rule from memory. In about a week, use it to derive an attention mask or pairwise similarity without looking. Adjust the spacing based on recall success.

[NumPy broadcasting guide](https://numpy.org/doc/stable/user/basics.broadcasting.html)

[Continue with the NumPy fundamentals guide](NumPy%20Fundamentals.md) to use broadcasting in masked sequence pooling.
