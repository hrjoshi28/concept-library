---
title: "10. Sorting, Partitioning, Searching, and Unique Values"
aliases:
  - Sorting, Partitioning, Searching, and Unique Values
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - sorting
  - searching
description: Order arrays with sort and argsort, select top-k in linear time with argpartition, gather and scatter along any axis with take_along_axis and put_along_axis, bucket with searchsorted, and deduplicate with unique.
publish: true
---

> [!abstract] Central idea
> Ordering operations answer two distinct questions: **"what are the sorted values?"** (`sort`, `partition`, `unique`) and **"which positions put them there?"** (`argsort`, `argpartition`, `searchsorted`). On 2D and 3D arrays, pair those per-axis index arrays with **`np.take_along_axis`** and **`np.put_along_axis`** so shapes stay aligned along the chosen axis.
>
> **You will be able to:** sort and rank along any axis without accidental in-place mutation; select top-$k$ items in $O(N)$ time with `np.argpartition`; gather and scatter N-D tensors cleanly with `np.take_along_axis` / `np.put_along_axis`; bucket continuous values with `np.searchsorted` + `np.bincount`; and deduplicate arrays with `np.unique` and `np.isin`.

## Why this matters

In Chapter 07 we found the single largest or smallest entry along an axis with `argmax` and `argmin`, and in Chapter 09 we gathered and scattered arbitrary coordinates with fancy indexing. Real data pipelines quickly ask the next questions:

- How do you keep the **top-$k$** highest-scoring keys in every row of a 3D attention tensor without sorting every element?
- How do you assign 50,000 continuous measurements into sorted bin edges in $O(N \log B)$ time and sum weights per bin with zero Python loops?
- How do you extract the distinct labels in a dataset, count each one, and map values back to compact integer IDs?

All three are **order-based operations** built directly on the axis, masking, and indexing grammar you already know from Chapters 01–09.

## Sorting values vs sorting positions: `np.sort` and `np.argsort`

Start with a 1D array of scores. `np.sort(a)` returns a **sorted copy** of the values, while `np.argsort(a)` returns the **integer indices** that would sort `a` in ascending order:

```python
import numpy as np

scores = np.array([40, 10, 30, 20])

vals = np.sort(scores)        # array([10, 20, 30, 40]) — new copy
order = np.argsort(scores)    # array([1, 3, 2, 0])

print(vals)                   # [10 20 30 40]
print(order)                  # [1 3 2 0]
print(scores[order])          # [10 20 30 40] — identical to vals!
print(np.shares_memory(scores, vals))  # False (always a copy)
```

Why is `np.argsort` often more useful than `np.sort`? Because once you hold `order`, you can apply that exact permutation to **parallel arrays** (such as sorting names or feature rows by score):

```python
import numpy as np

names = np.array(["alice", "bob", "cara", "dan"])
scores = np.array([72, 95, 64, 88])

desc = np.argsort(scores)[::-1]    # descending positions: [1, 3, 0, 2]
print(names[desc])                 # ['bob' 'dan' 'alice' 'cara']
print(scores[desc])                # [95 88 72 64]
```

*(For numeric arrays, `np.argsort(-scores)` also sorts descending; slicing `[::-1]` works on any sortable dtype, though note that reversing reverses tie order too.)*

### Multi-dimensional sorting: `axis=-1` is the default

Unlike reductions (`sum`, `max`) whose default is `axis=None`, **`np.sort` and `np.argsort` default to `axis=-1`** (sorting independently along the last axis — i.e., within each row of a 2D matrix):

```python
import numpy as np

M = np.array([
    [9, 2, 7],
    [4, 8, 1],
])  # shape (2, 3)

print(np.sort(M))               # default axis=-1 -> each row sorted independently
# [[2 7 9]
#  [1 4 8]]

print(np.sort(M, axis=0))       # sort down each column independently
# [[4 2 1]
#  [9 8 7]]

print(np.argsort(M, axis=1))    # per-row winning column positions, shape (2, 3)
# [[1 2 0]
#  [2 0 1]]
```

> [!warning] Out-of-place `np.sort(a)` vs in-place `a.sort()`
> `np.sort(a)` returns a **new sorted array** and leaves `a` untouched. By contrast, the method `a.sort()` sorts **`a` in place and returns `None`**! Writing `sorted_a = a.sort()` assigns `None` to `sorted_a` and mutates `a`. Prefer `np.sort(a)` unless you intentionally want to mutate a buffer in place.

## Linear-time Top-$k$: `np.partition` and `np.argpartition`

Sorting an entire row of length $N$ costs $O(N \log N)$. When you only need the **$k$ largest** (or **$k$ smallest**) entries — for example, top-$k$ attention keys or $k$-nearest neighbors — sorting all $N$ elements wastes work.

**`np.partition(x, kth, axis=-1)`** and **`np.argpartition(x, kth, axis=-1)`** use Introselect to rearrange elements around a single pivot position `kth` in **$O(N)$ linear time**:

- Every element at index `< kth` is **$\le$** the element at `kth`.
- The element at index `kth` sits in its **exact final sorted position**.
- Every element at index `> kth` is **$\ge$** the element at `kth`.
- **Crucial caveat:** Neither the left side nor the right side is guaranteed to be sorted internally!

```python
import numpy as np

x = np.array([30, 10, 50, 20, 40])
k = 2
N = x.shape[0]

# Partition at pivot N - k = 3 so the last k=2 slots hold the 2 largest elements
part_vals = np.partition(x, N - k)
part_idx = np.argpartition(x, N - k)

top2_idx = part_idx[N - k:]     # indices of the 2 largest entries (order NOT guaranteed!)
top2_vals = x[top2_idx]

print("partitioned:", part_vals)
print("top-2 idx  :", top2_idx)
print("top-2 vals :", top2_vals)
assert set(top2_vals.tolist()) == {40, 50}
```

If you *also* need the top-$k$ items in strictly descending order, sort only those $k$ elements afterward — costing $O(N + k \log k)$ instead of $O(N \log N)$:

```python
import numpy as np

x = np.array([30, 10, 50, 20, 40])
k = 2
top_idx = np.argpartition(x, len(x) - k)[len(x) - k:]
top_idx_sorted = top_idx[np.argsort(x[top_idx])[::-1]]

print(top_idx_sorted, x[top_idx_sorted])   # [2 4] [50 40]
```

Always guard `k >= N` before computing `N - k`! When `k >= N`, every element already belongs in the top-$k$ — passing a negative pivot like `N - k` to `argpartition` counts from the right end of the array and silently picks the wrong cutoff.

## Axis-aligned N-D gather and scatter: `take_along_axis` and `put_along_axis`

On a 1D vector, `x[idx]` works immediately. Watch what happens when you try the exact same line on a **2D or 3D array** using `idx` from `np.argsort` or `np.argpartition`:

```python
import numpy as np

X = np.array([
    [9.0, 2.0, 7.0, 5.0],
    [4.0, 8.0, 1.0, 6.0],
])  # shape (2, 4)

# Indices of the top-2 columns in EACH row -> shape (2, 2)
idx = np.argpartition(X, 4 - 2, axis=-1)[:, 2:]   # shape (2, 2)

# WRONG: X[idx] indexes axis 0 (rows!), producing shape (2, 2, 4) — or IndexError if idx >= 2!
# RIGHT: np.take_along_axis gathers along axis=-1, matching idx's shape (2, 2)!
top2 = np.take_along_axis(X, idx, axis=-1)        # shape (2, 2)
print("top2 shape:", top2.shape)                  # (2, 2)
print("row 0 set :", sorted(top2[0].tolist()))    # [7.0, 9.0]
print("row 1 set :", sorted(top2[1].tolist()))    # [6.0, 8.0]
```

Trace one coordinate of `np.take_along_axis(X, idx, axis=-1)` on a 2D array:

$$
\text{out}[i, j] = X[i,\; \text{idx}[i, j]]
$$

And on a 3D array of shape `(B, T, T)`:

$$
\text{out}[b, t, j] = X[b,\; t,\; \text{idx}[b, t, j]]
$$

Every axis **except** `axis` matches coordinate-for-coordinate (or broadcasts if length `1`), while `idx` supplies the lookup coordinate along `axis`.

Its exact inverse for writing values back into an output tensor is **`np.put_along_axis(out, idx, vals, axis=-1)`** (which modifies `out` in place and returns `None`):

| Function | Direction | Returns | Shape rule (when `axis=-1`) |
| --- | --- | --- | --- |
| `np.take_along_axis(arr, idx, axis=-1)` | **Gather** values from `arr` at positions `idx` | New array (copy) | Same leading shape as broadcast `(arr, idx)`, last axis = `idx.shape[-1]` |
| `np.put_along_axis(out, idx, vals, axis=-1)` | **Scatter** `vals` into `out` at positions `idx` | `None` (mutates `out`) | `vals` broadcasts to `idx.shape`; writes into `out` along `axis` |

### Putting it together: 3D Causal Top-$k$ Attention Masking

Here is a complete real-world LLM pattern combining Chapter 02 (`triu`, `full_like`), Chapter 07 (stable max-shift softmax), Chapter 08 (`np.where`), and our new tools (`argpartition`, `take_along_axis`, `put_along_axis`) on a 3D `(B, T, T)` score tensor:

```python
import numpy as np

def causal_topk_attention(scores, k):
    x = np.asarray(scores, dtype=np.float64)
    _, T, _ = x.shape

    # 1. Apply strict upper-triangular causal mask FIRST (future keys j > i -> -inf)
    causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)   # (T, T)
    x = np.where(causal_mask[None, :, :], -np.inf, x)         # (B, T, T)

    # 2. Keep only the top-k keys per query row in O(T) time (guard k >= T!)
    if k < T:
        idx = np.argpartition(x, T - k, axis=-1)[..., T - k:] # (B, T, k)
        vals = np.take_along_axis(x, idx, axis=-1)            # (B, T, k)
        masked = np.full_like(x, -np.inf)                     # (B, T, T)
        np.put_along_axis(masked, idx, vals, axis=-1)
        x = masked

    # 3. Numerically stable softmax along the key axis (exp(-inf) == 0.0)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

scores = np.array([[[ 1.0, 99.0, 99.0],
                    [ 2.0,  5.0, 99.0],
                    [ 3.0,  1.0,  4.0]]])   # shape (1, 3, 3)

weights = causal_topk_attention(scores, k=2)
print(np.round(weights[0], 3))
# [[1.    0.    0.   ]   <- row 0: only col 0 valid (future +99 masked first!)
#  [0.047 0.953 0.   ]   <- row 1: cols {0, 1} kept
#  [0.269 0.    0.731]]  <- row 2: top-2 of {3, 1, 4} are cols 0 and 2!
```

Look closely at **order of operations**: we apply the causal mask **before** `argpartition`. If we ran top-$k$ first, those huge future `+99.0` scores in row `0` would steal both top-2 slots and then get masked to `-np.inf`, leaving row `0` with all `-np.inf` and `NaN` weights! And notice why early rows (`t < k`) work automatically: row `0` has 1 finite value and `T - 1` copies of `-np.inf`, so its top-2 partition simply keeps that finite value plus one `-np.inf`, which becomes `0.0` after `np.exp`.

## Binary search on sorted arrays: `np.searchsorted`

Suppose you have a sorted 1D array of interior bin boundaries `edges` (length $K - 1$) defining $K$ bins, and a large array of `values` to place into those bins. Comparing every value against every edge via broadcasting takes $O(N \cdot K)$ memory and time; **`np.searchsorted(edges, values, side=...)`** runs binary search in C for every value in **$O(N \log K)$ time and $O(N)$ memory**.

The `side` parameter controls what happens when a value lands **exactly on a boundary** `edges[j]`:

| `side` | Exact inequality for bin `b` | Boundary `v == edges[j]` goes to |
| --- | --- | --- |
| `"left"` (default) | `edges[b - 1] < v <= edges[b]` | Bin `j` (left of `edges[j]`) |
| `"right"` | `edges[b - 1] <= v < edges[b]` | Bin `j + 1` (right of `edges[j]`) |

For standard half-open histogram intervals `(-inf, e_0), [e_0, e_1), ..., [e_{K-2}, +inf)`, pass **`side="right"`**:

```python
import numpy as np

edges = np.array([0.0, 10.0, 25.0])                      # 3 edges -> 4 bins (0, 1, 2, 3)
values = np.array([-2.0, 0.0, 5.0, 10.0, 10.0, 30.0])
weights = np.array([1.5, 2.0, 3.0,  4.0,  6.0, 10.0])

bin_idx = np.searchsorted(edges, values, side="right")   # array([0, 1, 1, 2, 2, 3])
print("bin_idx:", bin_idx)

# Feed directly into Chapter 09's scatter-add primitives!
num_bins = len(edges) + 1
counts = np.bincount(bin_idx, minlength=num_bins)
weighted_sums = np.bincount(bin_idx, weights=weights, minlength=num_bins)

print("counts       :", counts)          # [1 2 2 1]
print("weighted_sums:", weighted_sums)   # [ 1.5  5.  10.  10. ]
```

Trace the exact boundary values:
- `v = -2.0 < 0.0` → bin `0`.
- `v = 0.0 == edges[0]` → bin `1` (because `side="right"` puts `[0.0, 10.0)` in bin `1`).
- Both `10.0` values land in bin `2`, and `np.bincount(..., weights=weights)` accumulates `4.0 + 6.0 = 10.0` without losing duplicates (just as we saw in Chapter 09).
- Passing `minlength=len(edges) + 1` guarantees trailing empty bins still appear as `0` (even when `values` is empty!). For 2D+ targets where `bincount` does not apply, pair `bin_idx` with `np.add.at(out, bin_idx, updates)`.

## Deduplication and set membership: `np.unique` and `np.isin`

Two order-based utilities come up constantly when inspecting labels, vocabulary IDs, or categorical features:

### `np.unique`: distinct values, counts, and inverse IDs

`np.unique(arr)` returns the **sorted unique elements** of `arr` (flattening multi-dimensional arrays unless you pass `axis=`). Three optional flags unlock rich summaries in one pass:

```python
import numpy as np

labels = np.array([20, 10, 20, 30, 10, 20])

vals, first_idx, inv, counts = np.unique(
    labels,
    return_index=True,
    return_inverse=True,
    return_counts=True,
)

print("unique vals :", vals)        # [10 20 30] — sorted distinct values
print("first_idx   :", first_idx)   # [1 0 3]    — first position of each value in labels
print("counts      :", counts)      # [2 3 1]    — frequency of each unique value
print("inverse     :", inv)         # [1 0 1 2 0 1] — compact 0..K-1 IDs!
print("reconstruct :", vals[inv])   # [20 10 20 30 10 20] — exact original array!
```

Look closely at `return_inverse=True`: `inv` maps arbitrary category codes like `[20, 10, 30]` to contiguous integer IDs `[0, 1, 2]` — ready for `np.bincount` or fancy indexing — and `vals[inv]` reconstructs the original array identically.

### `np.isin`: vectorized membership testing

To check which elements of an array belong to a set of allowed values, use **`np.isin(element, test_elements)`**. It returns a `bool` mask with the **exact same shape** as `element`:

```python
import numpy as np

token_ids = np.array([[101, 42, 102],
                      [101, 77,   0]])   # shape (2, 3)
special = np.array([0, 101, 102])

is_special = np.isin(token_ids, special)
print(is_special)
# [[ True False  True]
#  [ True False  True]]
print("regular tokens:", token_ids[~is_special])   # [42 77]
```

## Common pitfalls

### Pitfall 1: Treating `argpartition` output as sorted (or forgetting `k >= N`)

`np.argpartition(x, N - k)[..., N - k:]` guarantees you got the exact **set** of the $k$ largest indices, **not** that they appear in descending order. If downstream code expects rank order (e.g., 1st best, then 2nd best), sort the $k$-element slice afterward. And always check `if k < N:` before computing `N - k` so `k >= N` never passes a negative pivot.

### Pitfall 2: Indexing a 2D/3D array with `X[idx]` instead of `np.take_along_axis`

On a 2D matrix `X` of shape `(2, 4)`, `idx = np.argsort(X, axis=1)` has shape `(2, 4)` containing **column indices** `0..3`. Writing `X[idx]` tells NumPy to look up **rows** `0..3` in a 2-row matrix — immediately raising `IndexError` (or, if values happen to be `< 2`, silently returning a 3D `(2, 4, 4)` tensor!). Whenever `idx` came from `argsort` or `argpartition` along `axis`, always use `np.take_along_axis(X, idx, axis=...)`.

### Pitfall 3: Calling `np.searchsorted` on unsorted edges — or picking the wrong `side`

`np.searchsorted` assumes its first argument (`edges`) is sorted in ascending order; on an unsorted array it silently returns nonsense without raising an error. Double-check exact boundary values too: if `edges = [0.0, 10.0]` and you want `[0.0, 10.0)` in bin `1`, you **must** pass `side="right"`, because default `side="left"` sends `0.0` to bin `0`!

## Check your understanding

Predict each answer on paper before opening the reveal.

> [!question] Exercise 1 — Top-2 per row on a 2D matrix
> Let `A = np.array([[3, 9, 1, 7], [8, 2, 6, 4]])` (shape `(2, 4)`), and let `idx = np.argpartition(A, 2, axis=-1)[:, 2:]`.
> 1. What is the shape of `np.take_along_axis(A, idx, axis=-1)`, and which two numbers appear in row `0`?
> 2. Is row `0` guaranteed to be `[9, 7]` rather than `[7, 9]`?
> 3. Why does `A[idx]` fail instead of gathering the top-2 columns?

> [!example]- Reveal answer
> 1. Shape **`(2, 2)`**, and row `0` contains **`7` and `9`** (the two largest entries of `[3, 9, 1, 7]`).
> 2. **No!** `argpartition` only guarantees that every entry at index `>= 2` is $\ge$ the pivot — their relative order inside `idx[:, 2:]` is unspecified (`[7, 9]` and `[9, 7]` are both valid).
> 3. `A[idx]` treats `idx` as indices into **axis 0** (rows of `A`, which has length `2`). Since `idx` holds column indices up to `3`, `A[idx]` raises `IndexError: index 3 is out of bounds for axis 0 with size 2`.

> [!question] Exercise 2 — Exact boundaries and trailing empty bins
> Given `edges = np.array([0.0, 10.0, 20.0])` (4 bins), `values = np.array([-1.0, 0.0, 5.0])`, and `weights = np.array([2.0, 3.0, 5.0])`:
> 1. What does `idx = np.searchsorted(edges, values, side="right")` return?
> 2. What is `np.bincount(idx, weights=weights)` vs `np.bincount(idx, weights=weights, minlength=len(edges) + 1)`? Why does `minlength` matter?

> [!example]- Reveal answer
> 1. `array([0, 1, 1])`: `-1.0 < 0.0` → bin `0`; `0.0 == edges[0]` goes to bin `1` under `side="right"`; `5.0` is in `[0.0, 10.0)` → bin `1`.
> 2. Without `minlength`, `np.bincount(idx, weights=weights)` returns `array([2., 8.])` (length **2**, dropping empty bins `2` and `3`!). With `minlength=len(edges) + 1` (`4`), it returns `array([2., 8., 0., 0.])` (length **4**), preserving every trailing empty bin.

> [!question] Exercise 3 — Deduplicating and mapping category IDs
> Let `cats = np.array([50, 10, 50, 30])`. Predict `vals`, `counts`, `inv`, and `np.isin(cats, [10, 30])` from:
> ```python
> vals, inv, counts = np.unique(cats, return_inverse=True, return_counts=True)
> ```

> [!example]- Reveal answer
> - `vals` → `array([10, 30, 50])` (sorted unique categories)
> - `counts` → `array([1, 1, 2])` (`10` once, `30` once, `50` twice)
> - `inv` → `array([2, 0, 2, 1])` (indices into `vals` such that `vals[inv]` equals `[50, 10, 50, 30]`)
> - `np.isin(cats, [10, 30])` → `array([False, True, False, True])` (same shape `(4,)` as `cats`).

## Key takeaways

> [!summary] Mental model capsule
> - `np.sort` / `np.argsort` default to `axis=-1` and return copies (`a.sort()` mutates in place and returns `None`).
> - `np.argpartition(x, N - k, axis=-1)[..., N - k:]` finds the top-$k$ indices in **$O(N)$ linear time**, without sorting inside the top-$k$ slice; always guard `k >= N`.
> - Pair N-D index outputs from `argsort` / `argpartition` with **`np.take_along_axis`** (gather) and **`np.put_along_axis`** (scatter) — never bare `X[idx]`.
> - `np.searchsorted(edges, values, side="right")` maps values into sorted half-open intervals `[edges[b-1], edges[b])` in $O(N \log K)$, feeding straight into `np.bincount(..., minlength=len(edges) + 1)` or `np.add.at`.
> - `np.unique(..., return_counts=True, return_inverse=True)` deduplicates, counts, and builds compact `0..K-1` IDs in one pass; `np.isin` builds shape-preserving membership masks.

---

[← Previous: 09. Fancy Indexing, Gathering, and Scattering](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) · [↑ Course Roadmap](index.md) · [Next: 11. Linear Algebra and Tensor Contractions →](11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md)
