---
title: "10. Linear Algebra and Tensor Contractions"
aliases:
  - Linear Algebra and Tensor Contractions
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - linear-algebra
  - einsum
description: Master matrix multiplication, batched contractions, np.einsum, essential np.linalg routines, and memory-efficient pairwise distance reformulations.
publish: true
---

> [!abstract] Central idea
> Matrix multiplication (`@`) is a **fused multiply-and-sum over a shared inner axis** (`(M, K) @ (K, N) → (M, N)`). Naming every axis with `np.einsum` generalizes that exact contraction to arbitrary tensors — and replaces gigantic broadcasted intermediates with fast BLAS contractions.
>
> **You will be able to:** distinguish element-wise `*` from contraction `@`, run batched matrix multiplications and `np.einsum` expressions by naming axes, use `np.linalg.norm` and `np.linalg.solve` properly, and rewrite `O(N·M·D)` pairwise distances into `O(N·M)` memory.

## Why this matters

Back in Chapter 06, we noticed a sharp memory cliff: comparing `1,000` vectors of dimension `768` via `A[:, None, :] - B[None, :, :]` materializes a `3.072 GB` temporary tensor just to reduce the feature axis away immediately afterward. Linear algebra contractions fuse the multiplication and summation into a single optimized pass, eliminating that intermediate completely.

## Element-wise `*` vs contraction `@`

On two `2 × 2` matrices, `*` and `@` return the **same shape** but answer completely different questions:

```python
import numpy as np

U = np.array([[1., 2.],
              [3., 4.]])
V = np.array([[10., 20.],
              [30., 40.]])

elem = U * V   # (2, 2) -> [[ 10.,  40.], [ 90., 160.]]  (cell-by-cell)
prod = U @ V   # (2, 2) -> [[ 70., 100.], [150., 220.]]  (multiply & sum)
```

Trace one output cell of `prod = U @ V`:

$$
\mathrm{prod}[1, 0] = \sum_{k=0}^{1} U[1, k] \cdot V[k, 0] = 3 \cdot 10 + 4 \cdot 30 = 150
$$

The inner axis `k` matches in length across both operands and **disappears** from the result. That single rule covers every 1D and 2D form of `@`:

```python
import numpy as np

u = np.array([1., 2., 3.])                        # (3,)
v = np.array([4., 5., 6.])                        # (3,)
A = np.array([[1., 2., 3.], [4., 5., 6.]])        # (2, 3)
B = np.array([[7., 8.], [9., 10.], [11., 12.]])   # (3, 2)

dot = u @ v       # ()     -> 32.0   (1D @ 1D: dot product)
mv  = A @ v       # (2,)   -> [32., 77.]  ((M, K) @ (K,) -> (M,))
mm  = A @ B       # (2, 2) -> [[ 58.,  64.], [139., 154.]]  ((M, K) @ (K, N) -> (M, N))
```

| Expression | Left shape | Right shape | Output shape | Shared axis contracted |
| --- | --- | --- | --- | --- |
| `u @ v` | `(K,)` | `(K,)` | `()` | `K` |
| `A @ v` | `(M, K)` | `(K,)` | `(M,)` | `K` |
| `A @ B` | `(M, K)` | `(K, N)` | `(M, N)` | `K` |

## Batched matrix multiplication

For 3D+ tensors, `@` treats the **last two axes** as matrices and **broadcasts all leading batch axes** (using the Chapter 06 rule):

$$
(B, M, K) \mathbin{@} (B, K, N) \longrightarrow (B, M, N)
$$

Two workhorse ML operations fall straight out of this rule:

```python
import numpy as np

rng = np.random.default_rng(42)

# 1. Batched linear projection: (B, T, D) @ (D, F) -> (B, T, F)
X = rng.normal(size=(2, 3, 4))    # B=2 sequences, T=3 tokens, D=4 features
W = rng.normal(size=(4, 5))       # shared weight matrix (broadcasts across B!)
H = X @ W                         # (2, 3, 5)

# 2. Batched attention scores: (B, T, D) @ (B, D, S) -> (B, T, S)
Q = rng.normal(size=(2, 3, 4))    # queries: (B, T, D)
K = rng.normal(size=(2, 5, 4))    # keys:    (B, S, D)
scores = Q @ K.swapaxes(-1, -2)   # (2, 3, 5)
```

Trace `scores[b, t, s]`: for batch `b`, it takes the dot product between query token `Q[b, t, :]` and key token `K[b, s, :]` over the shared feature axis `D`. Notice we wrote `K.swapaxes(-1, -2)` — not `K.T` — so the batch axis `0` stays in front!

## Naming every axis with `np.einsum`

Throughout this course we have built one habit: **name every axis and write the target output coordinate**. `np.einsum` turns that habit directly into executable code.

In an einsum subscript string `'inputs -> output'`:
- Every letter names an axis.
- Letters appearing in the **output** survive in that exact order.
- Letters appearing on the left but **missing from the output** are multiplied together and summed away.

```python
import numpy as np

u = np.array([1., 2., 3.])
v = np.array([4., 5., 6.])
A = np.array([[1., 2., 3.], [4., 5., 6.]])        # (2, 3)
B = np.array([[7., 8.], [9., 10.], [11., 12.]])   # (3, 2)
X = np.ones((2, 3, 4))                            # (B, T, D)
W = np.ones((4, 5))                               # (D, F)
K = np.ones((2, 5, 4))                            # (B, S, D)

dot    = np.einsum('i,i->', u, v)                 # ()        -> 32.0
mm     = np.einsum('ij,jk->ik', A, B)             # (2, 2)    -> [[58., 64.], [139., 154.]]
proj   = np.einsum('btd,df->btf', X, W)           # (2, 3, 5)
transp = np.einsum('ij->ji', A)                   # (3, 2)    -> A.T
rowsum = np.einsum('ij->i', A)                    # (2,)      -> [6., 15.]
attn   = np.einsum('btd,bsd->bts', X, K)          # (2, 3, 5) -> X @ K.swapaxes(-1, -2)
```

| `np.einsum` expression | Equivalent idiom | Output shape | Meaning |
| --- | --- | --- | --- |
| `'i,i->'` | `u @ v` | `()` | Dot product |
| `'ij,jk->ik'` | `A @ B` | `(M, N)` | Matrix multiply |
| `'btd,df->btf'` | `X @ W` | `(B, T, F)` | Batched linear projection |
| `'ij->ji'` | `A.T` | `(K, M)` | Transpose |
| `'ij->i'` | `A.sum(axis=1)` | `(M,)` | Row sum |
| `'btd,bsd->bts'` | `X @ K.swapaxes(-1, -2)` | `(B, T, S)` | Batched pairwise dot products |

For 3+ operands (like `'ij,jk,kl->il'`), pass `optimize=True` so NumPy chooses the fastest contraction order automatically instead of looping naively.

## Essential `np.linalg`: norms and linear solves

Two `np.linalg` functions show up constantly in ML and scientific computing:

```python
import numpy as np

# 1. L2 vector norm per row (use keepdims=True to unit-normalize)
V = np.array([[3., 4.], [0., 5.]])                # (2, 2)
norms = np.linalg.norm(V, axis=-1, keepdims=True) # (2, 1) -> [[5.], [5.]]
unit_V = V / norms                                # (2, 2) -> [[0.6, 0.8], [0., 1.]]

# 2. Solving A x = b (prefer solve over inv(A) @ b!)
A = np.array([[3., 1.],
              [1., 2.]])
b = np.array([9., 8.])

x = np.linalg.solve(A, b)                         # (2,) -> array([2., 3.])
print(np.allclose(A @ x, b))                      # True
```

*(Note: `np.allclose(a, b)` checks whether two floating-point arrays agree within a small rounding tolerance, avoiding brittle exact `==` checks.)*

**Why `np.linalg.solve(A, b)` beats `np.linalg.inv(A) @ b`:** explicitly inverting `A` performs roughly 3× more floating-point work and amplifies rounding error when `A` is poorly conditioned. `solve` uses direct LU factorization to compute `x` without ever building $A^{-1}$.

## Closing the Chapter 06 memory loop: fast pairwise distances

Recall the pairwise squared Euclidean distance problem from Chapter 06: given `A` `(N, D)` and `B` `(M, D)`, compute

$$
S_{i,j} = \sum_{d=0}^{D-1} (A_{i,d} - B_{j,d})^2 = \|A_i\|^2 + \|B_j\|^2 - 2\, A_i^\top B_j
$$

The broadcast difference `A[:, None, :] - B[None, :, :]` allocates an `(N, M, D)` intermediate — **`3.072 GB`** for `1,000 × 768` `float32` embeddings! The expanded algebraic identity replaces that 3D tensor with a single 2D matrix multiply:

```python
import numpy as np

rng = np.random.default_rng(7)
A = rng.normal(size=(4, 6))   # (N, D)
B = rng.normal(size=(5, 6))   # (M, D)

# Slow / memory-heavy 3D broadcast: intermediate shape (4, 5, 6)
S_naive = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1)

# Fast contraction: largest intermediate is (4, 5) — 768x smaller when D=768!
a2 = (A ** 2).sum(axis=1, keepdims=True)            # (N, 1)
b2 = (B ** 2).sum(axis=1, keepdims=True).T          # (1, M)
S_fast = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0) # (N, M)

print(S_fast.shape, np.allclose(S_naive, S_fast))   # (4, 5) True
```

For `N = M = 1000, D = 768` in `float32`, the peak intermediate drops from **`3.072 GB`** down to **`4 MB`** (`1000 × 1000 × 4` bytes) — a **768× reduction** — while running inside BLAS matrix multiplication.

> [!warning] Numerical cancellation caveat
> Subtracting two nearly equal large numbers (`a2 + b2` and `2 * (A @ B.T)`) can produce tiny negative roundoff for identical or very close vectors, especially in `float32`!
>
> ```python
> import numpy as np
>
> rng = np.random.default_rng(1)
> P = rng.normal(100.0, 1.0, size=(5, 16)).astype(np.float32)
> p2 = (P ** 2).sum(axis=1, keepdims=True)
> raw = p2 + p2.T - 2.0 * (P @ P.T)
> print(raw.min())  # -0.03125  <-- negative squared distance!
> ```
>
> Always clamp with `np.maximum(..., 0.0)` before calling `np.sqrt` so you never get `NaN`. When you need full floating-point precision on very close vectors, prefer `float64` or chunked direct differences.

## Common pitfalls

1. **Calling `.T` on a 3D batch tensor:** For `K` of shape `(2, 5, 4)`, `K.T` reverses **all** axes to `(4, 5, 2)` instead of swapping only the last two to `(2, 4, 5)`. Use `K.swapaxes(-1, -2)` (or `np.einsum('btd,bsd->bts', Q, K)` so you never have to remember which axes to transpose!).
2. **Using `*` when you meant `@` on square matrices:** Both `U * V` and `U @ V` succeed silently with shape `(N, N)`. Always check whether you want cell-by-cell multiplication or a summed inner contraction.
3. **Forgetting to cast integers before squaring:** If `A` and `B` are `uint8` pixel values, `A ** 2` wraps modulo 256 before summing. Cast to `float64` or `float32` *before* arithmetic.

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — Batched `@` shapes
> Let `A` have shape `(4, 10, 6)` and `B` have shape `(1, 6, 8)`. Is `A @ B` legal? If so, what is its output shape, and which axis disappears?

> [!example]- Reveal answer
> **Yes, output shape `(4, 10, 8)`.** The leading batch dimensions `(4,)` and `(1,)` broadcast to `4`, while the last two axes contract `(10, 6) @ (6, 8) → (10, 8)`. The shared inner axis of length `6` disappears.

> [!question] Exercise 2 — Write the `np.einsum` string
> You have embeddings `X` of shape `(B, T, D)` and per-token attention weights `w` of shape `(B, T)`. Write a single `np.einsum` call that computes the weighted sum vector for each sequence: $Y_{b,d} = \sum_t w_{b,t} X_{b,t,d}$. What is `Y.shape`?

> [!example]- Reveal answer
> `Y = np.einsum('bt,btd->bd', w, X)` with shape `(B, D)`. Both `b` and `d` appear on the right so they survive; `t` appears on the left (in both `w` and `X`) and is omitted on the right, so it is multiplied and summed away.

> [!question] Exercise 3 — Spot the 3D transpose bug
> A colleague writes `scores = Q @ K.T` where `Q` has shape `(2, 3, 4)` and `K` has shape `(2, 3, 4)`. What happens — and what is the fix?

> [!example]- Reveal answer
> `K.T` has shape `(4, 3, 2)`. In `Q @ K.T`, the batch axes `2` and `4` are incompatible (and the inner axes `4` vs `3` also mismatch), raising a `ValueError`. Fix it with `Q @ K.swapaxes(-1, -2)` (giving `(2, 3, 3)`) or `np.einsum('btd,bsd->bts', Q, K)`.

## Key takeaways

> [!summary] Mental model capsule
> - `*` multiplies aligned cells; `@` multiplies and sums over a shared inner axis (`(M, K) @ (K, N) → (M, N)`).
> - On 3D+ arrays, `@` broadcasts leading batch axes and contracts the last two — use `.swapaxes(-1, -2)`, never `.T`, to transpose matrices inside a batch.
> - `np.einsum` turns named coordinates directly into code: letters kept on the right survive; letters dropped are summed away.
> - Use `np.linalg.solve(A, b)` instead of `np.linalg.inv(A) @ b` for speed and numerical stability.
> - Expanding $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2 a^\top b$ collapses `O(N·M·D)` pairwise broadcast memory to `O(N·M)`, provided you clamp negative floating-point roundoff with `np.maximum(..., 0.0)`.

---

[← Previous: 09. Fancy Indexing, Gathering, and Scattering](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) · [↑ Course Roadmap](index.md) · [Next: 11. Under the Hood — Strides and Memory Layout →](11%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md)
