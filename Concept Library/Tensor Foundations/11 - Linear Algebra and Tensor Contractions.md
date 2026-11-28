---
title: "11. Linear Algebra and Tensor Contractions"
aliases:
  - Linear Algebra and Tensor Contractions
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - linear-algebra
  - einsum
  - svd
description: Master matrix multiplication, batched contractions, np.einsum and einsum_path, np.tensordot, thin SVD and np.linalg decompositions, and memory-efficient pairwise distance reformulations.
publish: true
---

> [!abstract] Central idea
> Matrix multiplication (`@`) is a **fused multiply-and-sum over a shared inner axis** (`(M, K) @ (K, N) → (M, N)`). Generalizing that contraction with `np.einsum` (with `optimize=True`) and `np.tensordot` eliminates gigantic broadcasted intermediates, while thin matrix decompositions (`np.linalg.svd(..., full_matrices=False)`) factor large data matrices without wasting gigabytes on unused orthogonal bases.
>
> **You will be able to:** distinguish element-wise `*` from contraction `@`, inspect and optimize multi-tensor `np.einsum` contraction plans with `np.einsum_path`, contract arbitrary axis pairs with `np.tensordot`, run thin SVD for PCA and low-rank projection alongside `solve`/`eigh`/`qr`/`lstsq`/`cholesky`, and rewrite `O(N·M·D)` pairwise distances into `O(N·M)` memory.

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

## Contraction order and `np.einsum_path`

With **three or more tensors**, *how* you group pairwise contractions changes the asymptotic FLOP count by orders of magnitude. Consider a batched bilinear score:

$$
S_{b,i,j} = \sum_{p=0}^{P-1} \sum_{q=0}^{Q-1} X_{b,i,p}\, W_{p,q}\, Y_{b,j,q}
$$

- **Naive (`optimize=False`, the default):** NumPy runs a single fused loop over all 5 indices `(b, i, j, p, q)`, costing $O(B \cdot I \cdot J \cdot P \cdot Q)$ multiplications without forming any intermediate.
- **Pairwise factored (`optimize=True` or explicit `@`):** Contract `X` and `W` first into `XW` of shape `(B, I, Q)` ($O(B \cdot I \cdot P \cdot Q)$), then contract `XW` with `Y` into `(B, I, J)` ($O(B \cdot I \cdot J \cdot Q)$). That drops the scaling exponent from **5 to 4** and dispatches directly to BLAS!

Inspect the exact plan with `np.einsum_path`:

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(8, 32, 64))   # (B, I, P)
W = rng.normal(size=(64, 48))      # (P, Q)
Y = rng.normal(size=(8, 40, 48))   # (B, J, Q)

path, info = np.einsum_path('bip,pq,bjq->bij', X, W, Y, optimize=True)
print(path)  # ['einsum_path', (0, 1), (0, 1)]
print(info)
#   Naive FLOP count:      9.437e+07  (scaling: 5)
#   Optimized FLOP count:  2.556e+06  (scaling: 4) -> 36.9x fewer FLOPs!
#   Step 1: pq,bip->biq    Step 2: biq,bjq->bij

res_naive = np.einsum('bip,pq,bjq->bij', X, W, Y, optimize=False)
res_opt   = np.einsum('bip,pq,bjq->bij', X, W, Y, optimize=True)
res_blas  = (X @ W) @ Y.swapaxes(-1, -2)

print(np.allclose(res_naive, res_opt), np.allclose(res_opt, res_blas))  # True True
```

> [!tip] Rule of thumb for multi-tensor contractions
> Whenever an `np.einsum` call takes **3 or more operands**, always pass `optimize=True` (or factor it explicitly into `@` steps). You can even pass a precomputed `path` back into `optimize=path` inside a tight loop to avoid re-running the planner on every iteration.

## General multi-axis contraction with `np.tensordot`

When you want to contract **multiple axes at once** without inventing subscript letters — especially when dimensions are parameterized or already aligned in blocks — reach for `np.tensordot(A, B, axes=(axes_A, axes_B))`.

- `axes=(axes_A, axes_B)` pairs each axis in `axes_A` with the matching-length axis in `axes_B`, multiplies and sums them away, and leaves the remaining axes of `A` followed by the remaining axes of `B`.
- Passing an integer `axes=k` is shorthand for contracting the **last `k` axes** of `A` with the **first `k` axes** of `B` (so `axes=1` on 2D matrices is just `A @ B`).

A classic vision pattern is scoring `(H_out, W_out, kH, kW)` image patches against a `(kH, kW)` filter kernel by contracting both spatial kernel axes at once:

```python
import numpy as np

rng = np.random.default_rng(1)
patches = rng.normal(size=(4, 5, 3, 3))    # (H_out, W_out, kH, kW)
kernel  = np.array([[1., 0., -1.],
                    [2., 0., -2.],
                    [1., 0., -1.]])        # (kH, kW) horizontal Sobel edge filter

# Contract axes (2, 3) of patches with axes (0, 1) of kernel -> (H_out, W_out)
response = np.tensordot(patches, kernel, axes=([2, 3], [0, 1]))
check    = np.einsum('hwij,ij->hw', patches, kernel)

print("response shape:", response.shape)           # (4, 5)
print("matches einsum:", np.allclose(response, check))  # True
```

Notice that `axes=2` gives the exact same `(4, 5)` result here because `(2, 3)` are the last two axes of `patches` and `(0, 1)` are the first two axes of `kernel`. In [Chapter 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md), we will see how `sliding_window_view` produces that `(H_out, W_out, kH, kW)` `patches` tensor from a raw 2D image **without copying a single pixel** — turning this one-liner into a complete zero-copy 2D cross-correlation!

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

## Matrix decompositions — Thin SVD and PCA

Every rectangular matrix $X \in \mathbb{R}^{N \times D}$ factors via **Singular Value Decomposition (SVD)** as $X = U \operatorname{diag}(S) V^\top$, where $U$ and $V$ have orthonormal columns and $S \ge 0$ holds singular values sorted largest to smallest.

The critical practical detail is **`full_matrices=False`** (thin / economy SVD). On a fat matrix of shape `(40, 1500)` (`N = 40` samples, `D = 1,500` features, rank at most $r = \min(N, D) = 40$):

- `full_matrices=True` (NumPy's default!) allocates a complete `1500 × 1500` matrix `Vt` (`18.0 MB` in `float64`) — `1,460` rows of which are unused null-space basis vectors! On `D = 50,000`, that wastes `20 GB`.
- `full_matrices=False` returns only the `r = 40` active singular vectors: `U` `(40, 40)`, `S` `(40,)`, `Vt` `(40, 1500)` (`480 KB` — **37.5× smaller**) with the exact same reconstruction `(U * S) @ Vt`.

Here is a complete, production-clean **PCA / low-rank projection** built directly from thin SVD:

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(40, 1500))                    # (N=40, D=1500) fat data matrix
X_c = X - X.mean(axis=0, keepdims=True)            # center each feature column

# Compare full vs thin SVD shapes and memory
U_f, S_f, Vt_f = np.linalg.svd(X_c, full_matrices=True)
U,   S,   Vt   = np.linalg.svd(X_c, full_matrices=False)

print("full Vt:", Vt_f.shape, f"({Vt_f.nbytes / 1e6:.1f} MB)")  # (1500, 1500) (18.0 MB)
print("thin Vt:", Vt.shape,   f"({Vt.nbytes / 1e3:.0f} KB)")    # (40, 1500)   (480 KB)

# Top-k PCA projection & explained variance ratio (with zero-variance guard)
k = 5
components = Vt[:k]                                # (k, D) top-k principal directions
projected  = U[:, :k] * S[:k]                      # (N, k) == X_c @ components.T
X_low_rank = projected @ components                # (N, D) rank-k reconstruction
explained_ratio = (S ** 2) / np.maximum((S ** 2).sum(), 1e-12)

print("proj matches X_c @ V_k:", np.allclose(projected, X_c @ components.T))  # True
print("exact full recon      :", np.allclose((U * S) @ Vt, X_c))              # True
print("top-5 explained var   :", round(float(explained_ratio[:k].sum()), 4))  # 0.1643
```

Notice `projected = U[:, :k] * S[:k]`: broadcasting `S[:k]` of shape `(k,)` across `(N, k)` scales each column without ever building a diagonal matrix `np.diag(S[:k])`, and gives the exact same coordinates as `X_c @ components.T` without an extra matrix multiply!

Beyond SVD, four specialized `np.linalg` routines cover almost every remaining numerical linear algebra need:

| Routine | When to use | Input requirement | Returns |
| --- | --- | --- | --- |
| `np.linalg.eigh(A)` | Eigenvalues/vectors of covariance or Laplacian matrices | Symmetric / Hermitian (`A == A.T`) | Real sorted eigenvalues `w`, orthonormal `V` (`faster & stabler than eig`) |
| `np.linalg.qr(A)` | Orthonormalizing columns, Gram-Schmidt, least squares | Any `(M, N)` matrix | Orthonormal `Q` and upper-triangular `R` (`A == Q @ R`) |
| `np.linalg.lstsq(A, b, rcond=None)` | Over- or under-determined linear regression $\min_x \|Ax - b\|_2$ | Any `(M, N)` matrix `A`, RHS `b` | `(x, residuals, rank, singular_values)` |
| `np.linalg.cholesky(A)` | Fast sampling $\mathcal{N}(\mu, \Sigma)$ & SPD linear solves | Symmetric positive-definite (`A ≻ 0`) | Lower-triangular `L` with `A == L @ L.T` (~2× faster than LU) |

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
3. **Leaving `optimize=False` in multi-tensor `einsum` or `full_matrices=True` in `svd`:** Both are NumPy's defaults, and both can silently blow up FLOPs or memory on large shapes. Always pass `optimize=True` for 3+ `einsum` operands and `full_matrices=False` for rectangular SVD unless you specifically need the full orthogonal null space.
4. **Forgetting to cast integers before squaring:** If `A` and `B` are `uint8` pixel values, `A ** 2` wraps modulo 256 before summing. Cast to `float64` or `float32` *before* arithmetic.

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

> [!question] Exercise 4 — Thin SVD shapes and `tensordot` axes
> 1. If `X` has shape `(2000, 12)` (`float64`), what are the shapes of `U, S, Vt` from `np.linalg.svd(X, full_matrices=False)` vs `full_matrices=True`?
> 2. Given `patches` `(10, 12, 3, 3)` and `kernels` `(8, 3, 3)` (`8` output filters), what is the output shape of `np.tensordot(patches, kernels, axes=([2, 3], [1, 2]))`?

> [!example]- Reveal answer
> 1. With `full_matrices=False`: `U` `(2000, 12)`, `S` `(12,)`, `Vt` `(12, 12)` (`U` is `192 KB`). With `full_matrices=True`: `U` `(2000, 2000)` (`32 MB` — 166× larger!), `S` `(12,)`, `Vt` `(12, 12)`.
> 2. `(10, 12, 8)`. Axes `(2, 3)` of `patches` (`(3, 3)`) contract against axes `(1, 2)` of `kernels` (`(3, 3)`), leaving the uncontracted axes of `patches` `(10, 12)` followed by the uncontracted axis of `kernels` `(8,)`.

## Key takeaways

> [!summary] Mental model capsule
> - `*` multiplies aligned cells; `@` multiplies and sums over a shared inner axis (`(M, K) @ (K, N) → (M, N)`).
> - On 3D+ arrays, `@` broadcasts leading batch axes and contracts the last two — use `.swapaxes(-1, -2)`, never `.T`, to transpose matrices inside a batch.
> - `np.einsum` turns named coordinates directly into code: pass `optimize=True` (and inspect with `np.einsum_path`) whenever contracting 3+ tensors.
> - `np.tensordot(A, B, axes=...)` contracts arbitrary axis pairs cleanly — ideal for matching `(H_out, W_out, kH, kW)` patches against `(kH, kW)` kernels.
> - Use `np.linalg.solve` over `inv(A) @ b`, `np.linalg.svd(..., full_matrices=False)` for thin SVD / PCA, and `eigh`/`qr`/`lstsq`/`cholesky` when structure applies.
> - Expanding $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2 a^\top b$ collapses `O(N·M·D)` pairwise broadcast memory to `O(N·M)`, provided you clamp negative floating-point roundoff with `np.maximum(..., 0.0)`.

---

[← Previous: 10. Sorting, Partitioning, Searching, and Unique Values](10%20-%20Sorting,%20Partitioning,%20Searching,%20and%20Unique%20Values.md) · [↑ Course Roadmap](index.md) · [Next: 12. Under the Hood — Strides and Memory Layout →](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md)
