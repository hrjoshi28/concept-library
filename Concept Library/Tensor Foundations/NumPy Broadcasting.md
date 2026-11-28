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

How do three values and two offsets produce six sums? Give the values a **column axis** and the offsets a **row axis**. Each output cell then picks one value from its column and one offset from its row.

```python
import numpy as np

values = np.array([1, 2, 3])
offsets = np.array([10, 20])

result = values[None, :] + offsets[:, None]
```

Before running it, predict the output shape and the value at `result[1, 2]`.

![Broadcasting diagram. The selected output at row 1, column 2 traces back to the value 3 and the offset 20, giving 23.](../Media/NumPy/broadcasting.svg)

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

The grid shows how coordinates are reused. NumPy can read the same input value multiple times without making tiled copies of the inputs. The addition still produces a new result array.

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

[NumPy broadcasting guide](https://numpy.org/doc/stable/user/basics.broadcasting.html)

[Continue with the NumPy fundamentals guide](NumPy%20Fundamentals.md) to use broadcasting in masked sequence pooling.
