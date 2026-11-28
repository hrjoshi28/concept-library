---
title: NumPy — The Grammar of Tensors
aliases:
  - NumPy fundamentals
  - NumPy mental models
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - indexing
  - masking
description: Learn to read NumPy by naming axes and tracing one output coordinate. Build up to masked sequence pooling, then practice in the Coding Gym.
publish: true
---

How do you average the tokens in each sequence when the sequences have different lengths? Start by writing down what one output means. If `Y[b, d]` is feature `d` of sequence `b`, then batch and feature must survive. The token axis is the one to reduce.

That is the habit this guide builds. **Name the axes. Predict the output shape. Trace one output value back to its inputs.** Try that before running each example.

## Name the coordinates

We’ll use the same small batch throughout. An embedding is a vector of features for one token. Padding gives both sequences three slots so they fit in one rectangular array.

```python
import numpy as np

X = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])
lengths = np.array([2, 1])
```

| Axis | Symbol | What one coordinate selects |
| --- | --- | --- |
| 0 | `B` | Which sequence |
| 1 | `T` | Which token slot within that sequence |
| 2 | `D` | Which feature within that token |

`X.shape == (2, 3, 2)`. The shape tells you the lengths. The labels let you read `X[0, 1, 0]` as feature 0 of token 1 in sequence 0. Its value is `6`. The second sequence has only one valid token even though its padding looks like ordinary numbers. **Validity comes from `lengths`.**

First, predict the shapes of these three expressions.

```python
X[0]      # (3, 2)    one sequence, batch axis removed
X[0:1]    # (1, 3, 2) one sequence, batch axis retained
X[..., 0] # (2, 3)    first feature at every token slot
```

An integer fixes one coordinate and removes its axis. A slice leaves an axis to iterate over. The ellipsis `...` supplies the full slices needed to reach the last axis, so here `X[..., 0]` means `X[:, :, 0]`.

## Align a sequence with its token slots

A slot `t` in sequence `b` is valid exactly when `t < lengths[b]`. To evaluate every pair `(b, t)`, put the slots on a column axis and the lengths on a row axis.

```python
slots = np.arange(X.shape[1])
valid = slots[None, :] < lengths[:, None]
# [[ True,  True, False],
#  [ True, False, False]]
```

`None` inserts a length-one axis. Compare the shapes from the right. In `(1, 3)` against `(2, 1)`, each length-one dimension reuses its sole coordinate. The result has shape `(2, 3)`. At coordinate `[1, 1]` the comparison reads slot `1` and length `1`, giving `False`.

This is broadcasting in miniature. Each position in the result specifies which input coordinates to read. The same rule builds pairwise sums and per-feature biases. [Explore broadcasting one cell at a time](NumPy%20Broadcasting.md)

## Choose what the mask should do

You have three valid tokens. What shape should the result have if you **extract** them? What if you **replace** padding with zeros? What if you **sum** the valid tokens within each sequence?

![The same token mask produces a compact list, a fixed-size grid, or one sum vector per sequence.](../Media/NumPy/mask-operations.svg)

<iframe class="note-explorer mask-explorer" title="NumPy token mask explorer" src="../Media/NumPy/mask-explorer.htm" loading="lazy" sandbox="allow-scripts"></iframe>

[Open the token mask explorer](../Media/NumPy/mask-explorer.htm)

```python
extracted = X[valid]                         # (3, 2)
replaced = np.where(valid[..., None], X, 0)  # (2, 3, 2)
summed = X.sum(axis=1, where=valid[..., None]) # (2, 2)
```

- **Extract.** `X[valid]` reads a vector for each true `(b, t)` coordinate. It packs the three vectors into a single selection axis, so batch boundaries disappear.
- **Replace.** `np.where` keeps the batch, token, and feature axes. The mask gains a singleton feature axis, so the same Boolean applies to both features of a token.
- **Reduce.** The masked sum applies that same Boolean to each feature, but collapses just the token axis. Every output `summed[b, d]` has its own group of contributing token slots.

A Boolean index matching the leading axes of an array replaces those axes with one axis of length `valid.sum()`. The trailing axes survive. When you write `X[valid[..., None]]`, you ask Boolean indexing to also index the feature axis, but the mask has length 1 there and the feature axis has length 2. A broadcastable mask is accepted by these `where` operations. A Boolean index needs matching indexed dimensions. [NumPy indexing rules](https://numpy.org/doc/stable/user/basics.indexing.html)

## Reduce the axis you want to lose

Look at the expression for a single output. The summation runs over `t`, so NumPy uses `axis=1`. A norm per token has shape `(B, T)`. The feature axis is the one to reduce.

| Expression on `X` | Output | One result describes |
| --- | --- | --- |
| `X.sum(axis=0)` | `(T, D)` | One token slot and feature, summed across sequences |
| `X.sum(axis=1)` | `(B, D)` | One sequence and feature, summed across slots |
| `X.sum(axis=2)` | `(B, T)` | One token, summed across features |

These plain sums include padding. For pooling, only the masked sum does the intended computation. In particular, multiplying by a Boolean mask is unsafe when padding can contain `NaN` or infinity. IEEE floating-point arithmetic gives `0 * NaN` and `0 * inf` the value `NaN`. Using `nanmean` answers a different question because it also discards NaNs in **valid** tokens.

Now turn the sum into a mean. There is one denominator per **sequence**, so give it shape `(B, 1)` to anchor it to rows.

```python
mean_pooled = summed / np.maximum(lengths, 1)[:, None]
# [[4., 6.],
#  [5., 1.]]
```

An empty sequence contributes a sum of zero. Giving it the denominator 1 returns zero and avoids division by zero. All rows need a defined denominator, so compute the maximum for every length. In a ufunc such as `np.maximum`, `where=` controls which output positions get written. If you pass a mask and omit `out`, false positions can contain uninitialized values. [NumPy ufunc rules](https://numpy.org/doc/stable/reference/ufuncs.html)

The shape is worth checking even when the code runs. Here `B == D`, so dividing by plain `lengths` would silently scale **columns**. If a reduction result needs to broadcast back against its input, `keepdims=True` retains the reduced axis at length one. For example, the mean of a 2D feature matrix along `axis=0` has shape `(1, D)` with `keepdims=True`.

**Practice.** The feature-cleaning challenge asks for a mean per column and a norm per row. Write the output coordinate before choosing either axis. The z-score bug hunt tests whether you can spot the same alignment bug when a square input hides it. [Feature Cleaning & Axis Mastery (local Gym)](http://127.0.0.1:8765/#python-to-numpy/00_axis_masking_warmup) · [Batch Z-Score Bug Hunt (local Gym)](http://127.0.0.1:8765/#python-to-numpy/04_zscore_bug_hunt)

## Gather one token per sequence

For lengths `[2, 1]`, the desired coordinates are `(0, 1)` and `(1, 0)`. Two integer index arrays of shape `(2,)` pair element by element. Compare that with slicing every sequence at both requested token positions.

```python
rows = np.array([0, 1])
last_slot = np.array([1, 0])

X[rows, last_slot]           # (2, 2), [[6., 8.], [5., 1.]]
X[:, last_slot]              # (2, 2, 2), both slots from each sequence
X[rows[:, None], last_slot]  # (2, 2, 2), all row/slot pairs
```

Read those index arrays the same way you read broadcasting operands. Matching shapes create pairs. Orthogonal singleton axes create a grid. In both cases the feature axis is left alone.

For an empty sequence there is no last token. Compute the valid row coordinates **before** indexing. An expression like `np.where(nonempty[:, None], X[rows, lengths - 1], 0)` evaluates the gather first. If `T == 0`, even the placeholder index `-1` is out of bounds.

## Put the pieces together

The full routine has two outputs with the same coordinate space. The mean reduces across valid slots. The last token reads one slot for each nonempty sequence. Try the gym challenge before revealing the implementation. The gym links use a locally running Coding Gym. [Masked Sequence Pooling (local Gym)](http://127.0.0.1:8765/#python-to-numpy/00b_masked_sequence_pooling)

> [!example]- Reveal the worked implementation
>
> ```python
> def masked_sequence_pool(X, lengths):
>     B, T, D = X.shape
>     valid = np.arange(T)[None, :] < lengths[:, None]
>
>     summed = X.sum(axis=1, where=valid[..., None])
>     mean_pooled = summed / np.maximum(lengths, 1)[:, None]
>
>     rows = np.flatnonzero(lengths > 0)
>     last_valid = np.zeros((B, D), dtype=X.dtype)
>     last_valid[rows] = X[rows, lengths[rows] - 1]
>     return mean_pooled, last_valid
> ```
>
> For floating-point embeddings and integer lengths in `[0, T]`, both outputs have shape `(B, D)`. With `T == 0`, the sum has the additive identity zero and the paired gather is empty. The routine preserves valid NaNs, leaves both inputs unmodified, and avoids making a second full-sized tensor to hold masked data.

## Read the memory separately from the shape

So far we’ve asked which coordinates are used. A separate question is where each element lives. An array stores a data buffer and metadata that describes how to address it. The **stride** of an axis is the number of bytes to move when you advance by one along that axis.

```python
a = np.arange(6, dtype=np.int32).reshape(2, 3)
a.strides             # (12, 4)
a.T.strides           # (4, 12)
a.reshape(3, 2)[0, 1] # 1
a.T[0, 1]             # 3
```

Both transformations produce shape `(3, 2)`. Reshape preserves the default C-order traversal of the values while assigning them a new shape. Transpose swaps which axis each coordinate addresses. `a.T[0, 1]` is `a[1, 0]`, 12 bytes from the start.

Basic slices that return arrays are views. Advanced indexing reads such as `X[valid]` return copies. Reshape can return either, depending on whether the requested layout can be described by strides. To check whether two arrays share elements, use `np.shares_memory`. To debug a layout transformation, trace one coordinate before checking for a copy. [NumPy copies and views](https://numpy.org/doc/stable/user/basics.copies.html) · [Predict Strides & Sharing (local Gym)](http://127.0.0.1:8765/#python-to-numpy/01_strides_intuition) · [Tensor Shape Gymnastics (local Gym)](http://127.0.0.1:8765/#python-to-numpy/01b_shape_gymnastics)

## Reconstruct it from memory

1. If `X` has shape `(3, 4, 2)` and lengths are `[0, 2, 1]`, predict `X[valid].shape`, the masked sum’s shape, and the coordinates read for last-token pooling.
2. Given `A.shape == (3, 4)`, which cells do `A[[0, 2], [1, 3]]` and `A[np.ix_([0, 2], [1, 3])]` read?
3. In the original batch, what should happen if a **valid** feature is NaN? What should happen if its sequence is empty?
4. With the same `a` as above, predict the strides of `a[:, ::2]`. Which element of `a` does `a[:, ::2][1, 1]` read?

> [!example]- Check your reasoning
> 1. Three valid tokens give `(3, 2)`. The masked sum also has shape `(3, 2)`, but each row now refers to an original sequence, including the empty one. Last-token pooling reads `(1, 1)` and `(2, 0)`; row 0 stays zero.
> 2. The first expression reads `(0, 1)` and `(2, 3)`. The second also reads `(0, 3)` and `(2, 1)`, giving shape `(2, 2)`.
> 3. A valid NaN propagates to that feature’s mean. Last-token pooling returns it if it belongs to the last valid token. An empty sequence returns two zero vectors.
> 4. The strides are `(12, 8)`. Moving along the sliced column axis advances by two original columns, so the element is `a[1, 2]`, which is `5`.

### Next practice

- **Pairwise distances.** Give each set of points its own axis. Predict the shape before and after summing over features. [Pairwise Distance (local Gym)](http://127.0.0.1:8765/#python-to-numpy/05_pairwise_dist_v1)
- **Scatter-add.** Gathering reads from an index. Scattering writes to one. In binning, two items can target the same output bin, so each update must count. [Vectorized Binning & Scatter-Add (local Gym)](http://127.0.0.1:8765/#python-to-numpy/03b_scatter_searchsorted)
- **Stable softmax.** Use `keepdims=True` so each vector can subtract its own maximum along the class axis. [Stable Softmax & Log-Softmax (local Gym)](http://127.0.0.1:8765/#python-to-numpy/07_stable_softmax)

The practice sequence draws on Nicolas P. Rougier’s [From Python to NumPy](https://www.labri.fr/perso/nrougier/from-python-to-numpy/).
