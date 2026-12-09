---
title: "13. Capstone — Putting All Fundamentals Together"
aliases:
  - Capstone — Putting All Fundamentals Together
  - NumPy Capstone
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - capstone
description: Compose broadcasting, masking, reductions, fancy gathering, sorting, contractions, and strided views into production-safe ML routines and verify mastery across all 13 chapters.
publish: true
---

> [!abstract] Central idea
> Complex ML and scientific array routines are never magic incantations — they are compositions of the exact same primitives: **name axes → align/broadcast → mask → reduce → gather/scatter/rank → contract**, verified for dtype, edge cases, and memory layout.
>
> **You will be able to:** build numerically stable softmax and cross-entropy loss, compute fast pairwise distances and nearest neighbors, write a dtype-safe and edge-case-proof `masked_sequence_pool`, combine strided zero-copy views with contractions and top-k selection, and diagnose new NumPy problems from first principles.

## Why this matters

Every chapter from 01 through 12 introduced one clean mechanism. Real scientific and deep-learning code rarely uses just one at a time — it snaps four or five together in ten lines. Below we build three canonical production routines step by step, tracing every shape, dtype, and edge case back to the chapters where you earned them.

## Capstone 1: Numerically stable softmax and cross-entropy loss

**Goal:** Given raw class logits of shape `(B, C)` (`B` examples, `C` classes) and integer ground-truth labels `targets` of shape `(B,)`, compute class probabilities and mean cross-entropy loss.

**Why naive `np.exp(logits)` breaks (Ch 04):** Large logits overflow `float64` immediately (`np.exp(1000.)` is `inf`, so `inf / inf` becomes `nan`). Shifting every row by its own maximum (`logits - logits.max(axis=-1, keepdims=True)`) leaves the mathematical softmax **identical** while guaranteeing every exponent is $\le 0$:

```python
import numpy as np

# Why naive exp fails:
huge = np.array([1000., 1001., 1002.])
# np.exp(huge) -> [inf, inf, inf] -> inf / inf = nan!

def softmax_cross_entropy(logits, targets):
    # Ch 07 + Ch 06: max per example with keepdims=True -> (B, 1) broadcasts to (B, C)
    shifted = logits - logits.max(axis=-1, keepdims=True)          # (B, C)
    exp_s = np.exp(shifted)                                        # (B, C) in (0, 1]
    sum_exp = exp_s.sum(axis=-1, keepdims=True)                    # (B, 1)
    probs = exp_s / sum_exp                                        # (B, C)

    # Ch 04: log-softmax directly avoids log(0) underflow on tiny probabilities
    log_probs = shifted - np.log(sum_exp)                          # (B, C)

    # Ch 09: paired fancy gather picks each example's true class log-probability
    B = logits.shape[0]
    loss = -log_probs[np.arange(B), targets].mean()                # ()
    return probs, loss

logits = np.array([[1000., 1001., 1002.],
                   [   2.,    0.,   -1.]])
targets = np.array([2, 0])

probs, loss = softmax_cross_entropy(logits, targets)
print("probs:\n", np.round(probs, 4))
# [[0.09   0.2447 0.6652]
#  [0.8438 0.1142 0.042 ]]
print("row sums:", probs.sum(axis=-1))                             # [1. 1.]
print("loss    :", round(float(loss), 4))                          # 0.2887
```

Trace the shape pipeline: `(B, C)` $\xrightarrow{\text{max, keepdims}}$ `(B, 1)` $\xrightarrow{\text{broadcast subtract}}$ `(B, C)` $\xrightarrow{\text{paired gather}}$ `(B,)` $\xrightarrow{\text{mean}}$ `()`.

### Sequence language-model extension: `(B, T, V)` observation space

In a language model (such as a bigram or GPT decoder), every `(batch, time)` position predicts a vector of `V` raw next-token logits. Look how cleanly Chapters 05, 06, and 09 snap together in pure NumPy:

1. **Embedding / logit lookup (Ch 09):** `W[idx]` maps token IDs `idx` of shape `(B, T)` through a `(V, V)` table into `logits` of shape `(B, T, V)`.
2. **Flattening the `(B, T)` observation space (Ch 05):** `logits.reshape(-1, V)` gives `(B * T, V)` and `targets.reshape(-1)` gives `(B * T,)`. Every row `k = b * T + t` stays aligned with its exact target `targets[b, t]` — no information is discarded, and our 2D `softmax_cross_entropy` runs unchanged!
3. **Direct 3D correct-class logit gather (Ch 06 + Ch 09):** Without flattening, broadcast `(B, 1)` and `(1, T)` coordinate grids against `targets` `(B, T)` to pull each position's true-class logit into shape `(B, T)`.

```python
import numpy as np

rng = np.random.default_rng(7)
B, T, V = 2, 3, 65

W = rng.normal(size=(V, V))                               # (V, V) bigram logit table
idx = rng.integers(0, V, size=(B, T))                     # (B, T) input token IDs
targets = rng.integers(0, V, size=(B, T))                 # (B, T) dummy next-token labels

# 1. Embedding lookup: (V, V) indexed by (B, T) -> (B, T, V)
logits = W[idx]                                           # (2, 3, 65)

# 2. Flatten (B, T) into B*T observations for cross-entropy (raw logits, not softmax!)
flat_logits = logits.reshape(-1, V)                       # (6, 65)
flat_targets = targets.reshape(-1)                        # (6,)
shifted = flat_logits - flat_logits.max(axis=-1, keepdims=True)
log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
loss = -log_probs[np.arange(B * T), flat_targets].mean()

# 3. Direct 3D correct-class logit extraction via broadcast + paired fancy indexing
correct_3d = logits[np.arange(B)[:, None], np.arange(T)[None, :], targets]  # (2, 3)
correct_flat = flat_logits[np.arange(B * T), flat_targets]                  # (6,)

print("logits:", logits.shape, "| correct_3d:", correct_3d.shape, "| loss:", round(float(loss), 4))
assert np.allclose(correct_3d.reshape(-1), correct_flat)
```

*(In a real autoregressive language model, `targets` is the input sequence shifted left by one token; the random labels above simply verify the coordinate geometry.)*

> [!tip]- Ecosystem bridge: PyTorch & `einops`
> The exact same coordinate-space rules transfer straight into [PyTorch Foundations](../PyTorch%20Foundations/index.md) and optional libraries like `einops` — watch for three small API differences:
>
> | NumPy idiom | PyTorch / `einops` equivalent | Key difference to remember |
> | --- | --- | --- |
> | `W[idx]` (`(V, V)` by `(B, T)` → `(B, T, V)`) | `nn.Embedding(V, V)(idx)` (equivalent to `W.weight[idx]`) | Same `(B, T, V)` sampling geometry |
> | `logits.reshape(-1, V)` + `targets.reshape(-1)` | `F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))` or `F.cross_entropy(logits.transpose(1, 2), targets)` | Unflattened PyTorch `cross_entropy` expects the class axis `V` at position `1` (`(B, V, T)`), and always takes **raw logits** |
> | `A.reshape(a * b, c)` | PyTorch `t.flatten(0, 1)` · `einops.rearrange(A, 'a b c -> (a b) c')` | PyTorch `t.flatten(start_dim, end_dim)` merges a chosen axis range, whereas NumPy's `ndarray.flatten()` flattens **all** axes into a 1D copy! |
> | `A.transpose(0, 2, 1).reshape(a * c, b)` | `einops.rearrange(A, 'a b c -> (a c) b')` | Explicit named-axis notation for transposing and merging in one step |

## Capstone 2: Fast pairwise Euclidean distances and nearest neighbors

**Goal:** Given `N` query vectors `A` `(N, D)` and `M` database vectors `B` `(M, D)`, find the Euclidean distance matrix `(N, M)` and each query's nearest database index `(N,)`.

**Chapters composed:** Ch 02 (`float64` casting so integer inputs cannot overflow), Ch 11 (`a2 + b2 - 2*(A @ B.T)` avoiding the Ch 06 `O(N·M·D)` temporary), Ch 04 (`np.maximum(..., 0.0)` + `np.sqrt`), and Ch 07 (`argmin(axis=1)`):

```python
import numpy as np

def pairwise_distances(A, B):
    A = np.asarray(A, dtype=np.float64)                            # (N, D)
    B = np.asarray(B, dtype=np.float64)                            # (M, D)
    a2 = (A ** 2).sum(axis=1, keepdims=True)                       # (N, 1)
    b2 = (B ** 2).sum(axis=1, keepdims=True).T                     # (1, M)
    sq_dist = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)           # (N, M)
    return np.sqrt(sq_dist)

def nearest_neighbors(queries, database):
    D_mat = pairwise_distances(queries, database)                  # (N, M)
    return D_mat.argmin(axis=1), D_mat.min(axis=1)                 # (N,), (N,)

queries  = np.array([[0., 0.], [5., 5.], [1., 2.]])                # (3, 2)
database = np.array([[1., 0.], [4., 6.], [1., 2.], [10., 10.]])    # (4, 2)

D_fast  = pairwise_distances(queries, database)
D_naive = np.sqrt(((queries[:, None, :] - database[None, :, :]) ** 2).sum(axis=-1))
nn_idx, nn_dist = nearest_neighbors(queries, database)

print("matches naive:", np.allclose(D_fast, D_naive))              # True
print("nearest idx  :", nn_idx)                                    # [0 1 2]
print("nearest dist :", np.round(nn_dist, 4))                      # [1.     1.4142 0.    ]
```

## Capstone 3: Production-safe `masked_sequence_pool(X, lengths)`

Now we return to the problem that thread-linked Chapters 03, 06, 07, 08, and 09: given a `(B, T, D)` floating-point batch with variable `lengths` in `[0, T]` and arbitrary `NaN`/`inf` padding, return `(mean_pooled, last_valid)`, both of shape `(B, D)` and **matching `X.dtype`**.

```python
import numpy as np

def masked_sequence_pool(X, lengths):
    B, T, D = X.shape
    # Ch 06: broadcast (1, T) < (B, 1) -> (B, T) token validity mask
    valid = np.arange(T)[None, :] < lengths[:, None]

    # Ch 08: masked reduction excludes NaN/inf padding while keeping valid NaNs
    summed = X.sum(axis=1, where=valid[..., None])                 # (B, D)

    # Ch 02 + Ch 08: cast integer denominator to X.dtype so float32 stays float32!
    denom = np.maximum(lengths, 1)[:, None].astype(X.dtype)        # (B, 1)
    mean_pooled = summed / denom                                   # (B, D)

    # Ch 09: filter valid rows BEFORE gathering so empty sequences & T==0 never fail
    rows = np.flatnonzero(lengths > 0)
    last_valid = np.zeros((B, D), dtype=X.dtype)
    last_valid[rows] = X[rows, lengths[rows] - 1]
    return mean_pooled, last_valid

# Verify across float64, float32, empty sequences, and T == 0:
X_base = np.array([
    [[2., 4.], [6., 8.], [np.nan, np.inf]],
    [[5., 1.], [7., 3.], [9., 1.]],
])

for dtype in (np.float64, np.float32):
    X = X_base.astype(dtype)

    # 1. Standard variable-length batch
    mean_p, last_v = masked_sequence_pool(X, np.array([2, 1]))
    assert mean_p.dtype == last_v.dtype == dtype
    assert np.allclose(mean_p, [[4., 6.], [5., 1.]])
    assert np.allclose(last_v, [[6., 8.], [5., 1.]])

    # 2. Empty sequence (lengths = [0, 1]) -> row 0 returns zeros cleanly
    mean_0, last_0 = masked_sequence_pool(X, np.array([0, 1]))
    assert mean_0.dtype == last_0.dtype == dtype
    assert np.allclose(mean_0, [[0., 0.], [5., 1.]])
    assert np.allclose(last_0, [[0., 0.], [5., 1.]])

    # 3. Zero token slots (T == 0) -> no IndexError, exact shape & dtype
    X_t0 = np.empty((2, 0, 2), dtype=dtype)
    mean_t0, last_t0 = masked_sequence_pool(X_t0, np.array([0, 0]))
    assert mean_t0.shape == last_t0.shape == (2, 2)
    assert mean_t0.dtype == last_t0.dtype == dtype
    assert np.all(mean_t0 == 0) and np.all(last_t0 == 0)

print("All dtype & edge-case checks passed!")
```

Notice the subtle Chapter 02 precision trap we prevented: in NumPy 2.x, dividing a `float32` array by an `int64` array (`summed / np.maximum(lengths, 1)[:, None]`) promotes `mean_pooled` to `float64`, while `last_valid` stays `float32`. Explicitly casting `denom` with `.astype(X.dtype)` keeps both outputs consistent with `X.dtype`.

## Explore all five mental models together

The full 5-tab tensor lab is now unlocked — switch freely across **Coordinates**, **Broadcast**, **Reduction**, **Indexing**, and **Strides** to test any mental model before writing code:

<iframe class="note-explorer tensor-lab" title="Full tensor reasoning lab" src="../Media/NumPy/tensor-lab.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the full tensor lab](../Media/NumPy/tensor-lab.htm)

## One-page mental model cheat sheet

Need a rapid-fire 4D `(a, b, c, d)` shape-derivation lookup table, the 4-question diagnostic rubric, and active-recall shape drills all on one page? Keep the [**Coordinate Spaces Cheat Sheet**](Coordinate%20Spaces%20Cheat%20Sheet.md) open alongside your code.

| Question | NumPy Pattern | View or Copy? | Chapter |
| --- | --- | --- | --- |
| Inspect geometry & byte size | `.ndim`, `.shape`, `.size`, `.dtype`, `.nbytes` | Metadata | [Ch 01](01%20-%20Why%20NumPy%20and%20the%20ndarray.md), [Ch 02](02%20-%20Creating%20Arrays%20and%20Data%20Types.md) |
| Allocate arrays & reproducible RNG | `zeros`, `arange`, `linspace`, `default_rng(42)` | New array | [Ch 02](02%20-%20Creating%20Arrays%20and%20Data%20Types.md) |
| Select slices / drop vs keep axis | `X[0]` vs `X[0:1]`, `X[..., 0]`, `.copy()` | **View** (`.copy()` copies) | [Ch 03](03%20-%20Indexing,%20Slicing,%20and%20Views%20vs%20Copies.md) |
| Transform cells & check `NaN`/`inf` | `+`, `*`, `&`, `\|`, `~`, `np.exp`, `np.isfinite` | New array | [Ch 04](04%20-%20Element-Wise%20Operations%20and%20Ufuncs.md) |
| Re-chunk, add singletons, swap axes | `reshape`, `a[:, None]`, `swapaxes`, `concatenate`/`stack` | View (except copy cases & concat) | [Ch 05](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md) |
| Align different ranks without tiling | `values[None, :] + offsets[:, None]` | Output allocated; inputs zero-copy | [Ch 06](06%20-%20Broadcasting.md) |
| Collapse axes & align back | `sum`/`mean`/`max(axis=..., keepdims=True, initial=...)` | New array | [Ch 07](07%20-%20Reductions,%20Axis,%20and%20Keepdims.md) |
| Extract, replace, or reduce valid items | `X[valid]`, `np.where(m, X, 0)`, `sum(..., where=m)` | Copy / New array | [Ch 08](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) |
| Gather pairs/grids & scatter-add | `A[rows, cols]`, `A[np.ix_(r, c)]`, `np.add.at`, `bincount` | **Copy** on read; in-place scatter | [Ch 09](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) |
| Sort, top-k partition, search & unique | `sort`, `argsort`, `argpartition`, `take_along_axis`, `searchsorted`, `unique` | Copy / New array | [Ch 10](10%20-%20Sorting,%20Partitioning,%20Searching,%20and%20Unique%20Values.md) |
| Contract axes, plans, solves & thin SVD | `@`, `einsum`/`einsum_path`, `tensordot`, `linalg.solve`, thin `linalg.svd` | New array | [Ch 11](11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md) |
| Reason about physical RAM & overlapping views | `.strides`, `flags['C_CONTIGUOUS']`, `shares_memory`, `sliding_window_view`, `as_strided` | Metadata / **View** | [Ch 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) |

## Mastery self-test

Solve all five challenges on paper or in a blank script **before** revealing the answers.

> [!question] Challenge 1 — Masked max pooling (edge cases + dtype)
> Implement `masked_max_pool(X, lengths)` for floating-point `X` of shape `(B, T, D)` where valid features may be **all negative**, padding may contain `NaN`/`inf`, empty sequences (`lengths[b] == 0`) must return `0`, and the output dtype must equal `X.dtype`.

> [!example]- Reveal answer
> ```python
> import numpy as np
>
> def masked_max_pool(X, lengths):
>     valid = np.arange(X.shape[1])[None, :] < lengths[:, None]
>     pooled = np.max(X, axis=1, where=valid[..., None], initial=-np.inf)
>     zero = X.dtype.type(0)
>     return np.where(lengths[:, None] > 0, pooled, zero)
> ```
> **Why:** The reduction identity for `max` is `-np.inf`, not `0`, because valid features can all be negative (and `T == 0` or empty rows would otherwise raise `ValueError`). Wrapping `0` as `X.dtype.type(0)` preserves `float32` while replacing only empty rows with zero — valid `NaN`s still propagate.

> [!question] Challenge 2 — Batched cosine similarity
> Given `Q` of shape `(B, T, D)` and `K` of shape `(B, S, D)`, compute the `(B, T, S)` matrix of pairwise cosine similarities $\frac{Q_{b,t} \cdot K_{b,s}}{\|Q_{b,t}\|_2 \|K_{b,s}\|_2}$ safely (handling potential zero-norm vectors with `eps = 1e-12`).

> [!example]- Reveal answer
> ```python
> import numpy as np
>
> def batched_cosine_sim(Q, K, eps=1e-12):
>     q_norm = np.maximum(np.linalg.norm(Q, axis=-1, keepdims=True), eps)  # (B, T, 1)
>     k_norm = np.maximum(np.linalg.norm(K, axis=-1, keepdims=True), eps)  # (B, S, 1)
>     return (Q / q_norm) @ (K / k_norm).swapaxes(-1, -2)                  # (B, T, S)
>     # equivalent: np.einsum('btd,bsd->bts', Q / q_norm, K / k_norm)
> ```
> **Why:** `keepdims=True` makes each norm broadcast directly along `D`, `np.maximum(..., eps)` prevents `0 / 0 = NaN`, and `.swapaxes(-1, -2)` (not `.T`) keeps the batch axis in position 0.

> [!question] Challenge 3 — Duplicate-index weighted binning
> Given `bin_ids = np.array([2, 0, 2, 2, 1])` and `weights = np.array([1.5, 4.0, 2.5, 1.0, 3.0])` across `4` bins (`0..3`), compute the **weighted mean** in each bin (returning `0.0` for empty bins like bin `3`).

> [!example]- Reveal answer
> ```python
> import numpy as np
>
> bin_ids = np.array([2, 0, 2, 2, 1])
> weights = np.array([1.5, 4.0, 2.5, 1.0, 3.0])
>
> sums = np.bincount(bin_ids, weights=weights, minlength=4)   # [4. , 3. , 5. , 0. ]
> counts = np.bincount(bin_ids, minlength=4)                  # [1, 1, 3, 0]
> means = sums / np.maximum(counts, 1)                        # [4.    , 3.    , 1.6667, 0.    ]
> ```
> **Why:** `np.bincount` handles repeated bin IDs safely without losing updates (unlike `sums[bin_ids] += weights`), `minlength=4` guarantees empty bin `3` exists, and `np.maximum(counts, 1)` avoids `0 / 0 = NaN`.

> [!question] Challenge 4 — Stride and memory-sharing prediction
> Let `a = np.arange(12, dtype=np.float64).reshape(3, 4)` (`itemsize == 8`) and `v = a[::-1, ::2]`. Without running Python, predict:
> 1. `v.shape` and `v.strides`
> 2. The value of `v[1, 1]`
> 3. `np.shares_memory(a, v)` and `np.shares_memory(a, v.reshape(6))`

> [!example]- Reveal answer
> 1. `a.strides` is `(32, 8)`. Reversing axis 0 negates `32 → -32`; stepping axis 1 by 2 doubles `8 → 16`. So `v.shape == (3, 2)` and `v.strides == (-32, 16)`.
> 2. Row `1` of `v` is original row `1` (`[4., 5., 6., 7.]`), and column `1` of `v` is original column `2` → `v[1, 1] == 6.0`.
> 3. `np.shares_memory(a, v)` is `True` (basic slice is a view), while `np.shares_memory(a, v.reshape(6))` is `False` (walking `v` in C-order visits offsets with non-uniform jumps `+16, -48, +16, -48, +16`, which cannot be represented by one 1D stride, so `reshape` must copy).

> [!question] Challenge 5 — Zero-copy strided 2D cross-correlation & top-k responses (Ch 10 + Ch 11 + Ch 12)
> Given a downsampled non-contiguous image slice `img = full_img[::2, ::2]` of shape `(H, W)` and a kernel `K` of shape `(kH, kW)`:
> 1. Compute the valid 2D cross-correlation `resp` of shape `(H - kH + 1, W - kW + 1)` using `sliding_window_view` and `np.tensordot` without copying `img` or its patches.
> 2. Explain why calling raw `as_strided` with `img.itemsize` instead of `img.strides` would silently produce wrong numbers here.
> 3. Find the `(row, col)` coordinates of the top-`m` largest responses in `resp` in `O(n + m log m)` time using `np.argpartition` (sorted descending).

> [!example]- Reveal answer
> ```python
> import numpy as np
> from numpy.lib.stride_tricks import sliding_window_view
>
> def strided_conv2d_topk(img, kernel, m):
>     # Ch 12: zero-copy (H_out, W_out, kH, kW) view respecting img.strides!
>     patches = sliding_window_view(img, kernel.shape)
>     assert np.shares_memory(img, patches)
>
>     # Ch 11: contract kernel axes (2, 3) with (0, 1) -> (H_out, W_out)
>     resp = np.tensordot(patches, kernel, axes=([2, 3], [0, 1]))
>
>     # Ch 10: O(n) argpartition on flattened view + sort only the top-m winners
>     flat = resp.ravel()
>     top_idx = np.argpartition(flat, -m)[-m:]
>     top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
>     coords = np.column_stack(np.unravel_index(top_idx, resp.shape))
>     return resp, coords, flat[top_idx]
>
> rng = np.random.default_rng(0)
> full_img = rng.normal(size=(12, 14))
> img = full_img[::2, ::2]                      # (6, 7) non-contiguous view!
> kernel = np.ones((3, 3))
> resp, coords, vals = strided_conv2d_topk(img, kernel, m=3)
> print(resp.shape, coords.shape, vals.shape)   # (4, 5) (3, 2) (3,)
> ```
> **Why:** Because `img = full_img[::2, ::2]` is non-contiguous (`img.strides == (224, 16)` while `img.itemsize == 8`), raw `as_strided` built from `img.itemsize` would step into the skipped odd rows and columns of `full_img`. `sliding_window_view` automatically reuses `img.strides` with zero copies, `np.tensordot` fuses the 2D patch-kernel contraction, and `np.argpartition` finds the top-`m` peaks without sorting the entire response map.

**Spaced recall:** Close the notes and rebuild the workflow from memory today. Tomorrow, code `masked_max_pool` and `softmax_cross_entropy` from a blank file without looking; one week later, derive a new routine — such as masked attention (`scores` masked with `-np.inf` before softmax) or thin-SVD PCA — purely by naming axes first.

## Key takeaways

> [!summary] Mental model capsule
> - Every NumPy routine starts the same way: **name the axes → write the target output coordinate → trace one cell**.
> - Choose operations by output geometry: **broadcast** to align, **mask** (`extract` / `where` / `where=`) to control participation, **reduce** (`keepdims=True`) to collapse, **gather/scatter/rank** (`flatnonzero`, `add.at`, `argpartition`, `take_along_axis`), **contract** (`@`, `einsum` with `optimize=True`, `tensordot`, thin `svd`), and **view** (`sliding_window_view`).
> - Always test four invariants on production array code: **unequal axis sizes**, **dtype preservation** (`float32` vs `float64`), **empty/padding edge cases** (`lengths == 0`, `T == 0`, `NaN`/`inf`), and **peak intermediate memory & strided views**.

Now that you can express any array algorithm cleanly in NumPy, [Chapter 14](14%20-%20Beyond%20NumPy%20-%20From%20Array%20Kernels%20to%20ML%20Compilers.md) zooms out to show how Numba, JAX, `torch.compile`, and Triton turn the exact same math into fused, hardware-aware ML compilers.

---

[← Previous: 12. Under the Hood — Strides and Memory Layout](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) · [↑ Course Roadmap](index.md) · [Next: 14. Beyond NumPy — From Array Kernels to ML Compilers →](14%20-%20Beyond%20NumPy%20-%20From%20Array%20Kernels%20to%20ML%20Compilers.md)
