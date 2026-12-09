---
title: NumPy Foundations
aliases:
  - Tensor Foundations
  - NumPy Track
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
description: A sequential 14-chapter course that builds NumPy fundamentals from first principles — one mental model at a time — and bridges cleanly into modern ML compilers.
publish: true
---

> [!abstract] Central idea
> NumPy is not a grab-bag of functions to memorize — it is a small, consistent grammar of coordinates, shapes, and contiguous memory. Once you internalize that grammar one piece at a time, you can predict what any array expression will produce before you run it.

## How to read this track

This course is designed to be read **in order from Chapter 01 to Chapter 14**. Every chapter introduces one core mental model and uses **only** concepts already taught in earlier chapters — no surprise syntax, no sudden leaps.

- **Predict before revealing.** Every chapter includes short exercises with collapsed answers. Write down your predicted shape and one sample value before opening the reveal.
- **Name the axes.** Whenever you work with 2D or 3D arrays, label what each axis represents (rows, columns, batches, tokens, features) before choosing an operation.
- **Explore the interactive labs.** Chapters 03, 06, 07, 08, 09, 12, 13, and 14 embed interactive visual labs that expose one mechanism at a time — culminating in Chapter 13's 5-tab tensor sandbox and Chapter 14's execution-stack & kernel-fusion explorer.

---

## Course roadmap

### Stage I — Building Blocks
Understand what an `ndarray` actually is in memory, how to construct and type it cleanly, how to slice without accidental mutation, and how element-wise math runs at C speed.

| Chapter | Core mental model |
| --- | --- |
| [**01. Why NumPy and the ndarray**](01%20-%20Why%20NumPy%20and%20the%20ndarray.md) | Contiguous typed memory vs Python lists; reading `ndim`, `shape`, `size`, `dtype`, `itemsize`; why `(3,)`, `(1, 3)`, and `(3, 1)` are different. |
| [**02. Creating Arrays and Data Types**](02%20-%20Creating%20Arrays%20and%20Data%20Types.md) | Constructors (`zeros`, `arange`, `linspace`, `default_rng`), numeric `dtype`s, `nbytes` footprint, type promotion, `uint8` overflow, and `.astype()`. |
| [**03. Indexing, Slicing, and Views vs Copies**](03%20-%20Indexing,%20Slicing,%20and%20Views%20vs%20Copies.md) | Integer indices drop axes, slices keep axes; multi-axis indexing, `...`, and why slicing returns a live **view** rather than a copy. |
| [**04. Element-Wise Operations and Ufuncs**](04%20-%20Element-Wise%20Operations%20and%20Ufuncs.md) | Position-by-position math and comparisons, `&`/`\|`/`~` Boolean rules, universal functions, and IEEE-754 `NaN`/`inf` traps. |

### Stage II — Geometry & Alignment
Learn to reshape grids without corrupting data, align mismatched shapes by coordinate reuse, and collapse axes safely while staying broadcast-ready.

| Chapter | Core mental model |
| --- | --- |
| [**05. Reshaping, Axes, and Combining Arrays**](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md) | `reshape` vs `.T` (re-chunking vs relabeling), `ravel` vs `flatten`, inserting/squeezing singleton axes (`None`), `concatenate` vs `stack`. |
| [**06. Broadcasting**](06%20-%20Broadcasting.md) | Right-to-left shape alignment as coordinate-dependent reuse; designing broadcasts backwards from equations; silent square-matrix bugs and memory costs. |
| [**07. Reductions, Axis, and Keepdims**](07%20-%20Reductions,%20Axis,%20and%20Keepdims.md) | The named `axis` disappears; `keepdims=True` bridges reductions back to broadcasting; `axis=-1`, empty reductions, and `initial=`. |

### Stage III — Selection, Ordering & Contraction
Master the three distinct ways to mask data safely, gather and scatter with integer index arrays, sort/partition/search along axes, and contract shared axes with `@`, `einsum`, `tensordot`, and thin SVD.

| Chapter | Core mental model |
| --- | --- |
| [**08. Boolean Masking, np.where, and Safe Computation**](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md) | Extract (`X[m]`) vs conditional select (`np.where`) vs masked reduction (`where=`); causal triangular masks; avoiding `0 * NaN` and uninitialized `out=` pitfalls. |
| [**09. Fancy Indexing, Gathering, and Scattering**](09%20-%20Fancy%20Indexing,%20Gathering,%20and%20Scattering.md) | Paired gather vs slice+fancy vs Cartesian grid (`np.ix_`); copy semantics; empty-sequence guards; duplicate-index scatter bugs (`np.add.at`, `bincount`). |
| [**10. Sorting, Partitioning, Searching, and Unique Values**](10%20-%20Sorting,%20Partitioning,%20Searching,%20and%20Unique%20Values.md) | `sort`/`argsort`, linear-time top-$k$ (`argpartition`), N-D `take_along_axis`/`put_along_axis`, binary search (`searchsorted`), and `unique`/`isin`. |
| [**11. Linear Algebra and Tensor Contractions**](11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md) | Batched `@`, `np.einsum` contraction order (`einsum_path`), `np.tensordot`, `np.linalg.norm`/`solve`, thin `svd`, and memory-safe pairwise distances. |

### Stage IV — Mastery, Synthesis & Beyond
Peek beneath the hood to see how strides make views, broadcasting, and sliding windows O(1), compose every skill into production-safe ML/scientific routines, and trace how kernel fusion and ML compilers take array math beyond NumPy.

| Chapter | Core mental model |
| --- | --- |
| [**12. Under the Hood — Strides and Memory Layout**](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md) | Byte-stride arithmetic, C vs Fortran contiguity, zero-stride broadcasting, negative-stride reversals, `sliding_window_view`/`as_strided`, and when `reshape` must copy. |
| [**13. Capstone — Putting All Fundamentals Together**](13%20-%20Capstone%20-%20Putting%20All%20Fundamentals%20Together.md) | Stable softmax & cross-entropy, fast pairwise distances, production-safe `masked_sequence_pool`, full 5-tab lab, cheat sheet, and mastery self-test. |
| [**14. Beyond NumPy — From Array Kernels to ML Compilers**](14%20-%20Beyond%20NumPy%20-%20From%20Array%20Kernels%20to%20ML%20Compilers.md) | Separating mathematical meaning from physical execution across CPython, NumPy, Numba, JAX, `torch.compile`, and Triton; kernel fusion byte traffic, computational visibility, and FlashAttention intuition. |

### Quick Reference

> [!tip] Desk guide: [Coordinate Spaces Cheat Sheet](Coordinate%20Spaces%20Cheat%20Sheet.md)
> Need a one-glance shape check while reading or coding? Open the [**Coordinate Spaces Cheat Sheet**](Coordinate%20Spaces%20Cheat%20Sheet.md) for the unifying mantra & 4 diagnostic questions, interactive 4D shape predictor lab, 13-row `(a, b, c, d)` lookup table, non-adjacent fancy-index & `mask.astype(int)` traps, algebraic stride rule, and 7 rapid-fire active-recall drills.

---

Ready to start? [Begin with 01. Why NumPy and the ndarray →](01%20-%20Why%20NumPy%20and%20the%20ndarray.md)
