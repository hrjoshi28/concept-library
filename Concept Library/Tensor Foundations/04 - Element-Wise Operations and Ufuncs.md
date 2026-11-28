---
title: "04. Element-Wise Operations and Ufuncs"
aliases:
  - Element-Wise Operations and Ufuncs
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - ufuncs
  - nan
description: Learn vectorized element-wise arithmetic, comparisons, Boolean operators (&, |, ~), universal functions (ufuncs), and IEEE-754 NaN/inf rules.
publish: true
---

> [!abstract] Central idea
> Element-wise operators and universal functions (ufuncs) pair up identically positioned cells across arrays and execute in compiled C — replacing Python `for` loops while following strict Boolean and IEEE-754 floating-point rules.
>
> **You will be able to:** write vectorized arithmetic and comparison expressions without loops; combine Boolean arrays with `&`, `|`, and `~` without hitting operator-precedence bugs; pick the right ufunc (`exp`, `log`, `sqrt`, `clip`, `np.maximum`); and handle `NaN` and `inf` safely.

## Why this matters

Now that you can create arrays (Chapter 02) and slice them cleanly (Chapter 03), it is time to **compute** with them. In NumPy, you almost never write a `for` loop to add two arrays, check which values exceed a threshold, or apply `exp` or `sqrt` to a million numbers. Every element-wise operation applies automatically to every matching coordinate at once.

There are only two surprises that trip up Python programmers: **Boolean logic** (`&`/`|`/`~` instead of `and`/`or`/`not`) and **IEEE-754 special floats** (`NaN` and `inf`). Mastering both here makes Stage II and Stage III effortless.

## Same-shape arithmetic and scalar operations

When two arrays have the **same shape**, arithmetic operators (`+`, `-`, `*`, `/`, `//`, `**`, `%`) pair up every cell at coordinate `[i, j]` independently and return a **new array** of that same shape:

```python
import numpy as np

a = np.array([10.0, 20.0, 30.0])
b = np.array([ 2.0,  5.0,  6.0])

a + b    # array([12., 25., 36.])
a - b    # array([ 8., 15., 24.])
a * b    # array([20., 100., 180.])  -> element-wise multiply!
a / b    # array([ 5.,  4.,  5.])
b ** 2   # array([ 4., 25., 36.])
```

Combining an array with a single **scalar** applies that scalar to every element:

```python
import numpy as np

temps_c = np.array([[0.0, 20.0], [37.0, 100.0]])
temps_f = temps_c * 1.8 + 32.0
# array([[ 32. ,  68. ],
#        [ 98.6, 212. ]])
```

*(Applying a scalar to an array is the simplest special case of **broadcasting** — we will learn the full multi-axis rule in Chapter 06.)*

Notice a key habit: **multiplication `*` is ALWAYS element-wise** in NumPy, even for 2D matrices (`A * B` multiplies matching cells `A[i, j] * B[i, j]`, NOT matrix multiplication — matrix multiplication has its own operator, taught in Chapter 11).

## Element-wise comparisons and Boolean operators (`&`, `|`, `~`)

Comparison operators (`==`, `!=`, `<`, `<=`, `>`, `>=`) also operate element by element, returning a `bool` array of the exact same shape:

```python
import numpy as np

scores = np.array([45, 72, 88, 61, 95])

passed = scores >= 60
# array([False,  True,  True,  True,  True]), dtype('bool')

high_or_low = (scores < 50) | (scores >= 90)
# array([ True, False, False, False,  True])

mid_range = (scores >= 60) & (scores < 90)
# array([False,  True,  True,  True, False])

failed = ~passed
# array([ True, False, False, False, False])
```

Look closely at the three Boolean array operators:

| Python keyword (scalars only) | NumPy array operator | Meaning |
| --- | --- | --- |
| `and` | `&` | Element-wise AND |
| `or` | `\|` | Element-wise OR |
| `not` | `~` | Element-wise NOT (flips `True` ↔ `False`) |

**Why can't you write `scores >= 60 and scores < 90`?** Python's `and`, `or`, and `not` try to collapse the entire array into a single `True` or `False` for short-circuiting. Because an array of multiple booleans has no single truth value, NumPy raises:

```text
ValueError: The truth value of an array with more than one element is ambiguous.
```

And **always wrap every comparison in parentheses** when using `&` or `|`! In Python's operator precedence, `&` and `|` bind *tighter* than `>=` and `<`, so `scores >= 60 & scores < 90` is parsed as `scores >= (60 & scores) < 90` — completely wrong! Write `(scores >= 60) & (scores < 90)`.

## Universal functions (ufuncs)

A **universal function (ufunc)** is a C-implemented function that operates element-by-element across an array of any shape (1D, 2D, 3D, ...). Here are the workhorses you will reach for constantly:

```python
import numpy as np

x = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])

np.abs(x)              # array([4., 1., 0., 1., 4.])
np.clip(x, -2.0, 2.0)  # array([-2., -1.,  0.,  1.,  2.])  -> clamp to [-2, 2]

pos = np.array([1.0, 4.0, 9.0, 16.0])
np.sqrt(pos)           # array([1., 2., 3., 4.])
np.exp(np.array([0.0, 1.0]))   # array([1.        , 2.71828183])
np.log(np.array([1.0, np.e]))  # array([0., 1.])  -> natural logarithm (ln)
```

Two especially useful **binary** ufuncs compare two aligned arrays cell by cell:

```python
import numpy as np

a = np.array([3, 8, 2])
b = np.array([5, 4, 2])

np.maximum(a, b)   # array([5, 8, 2]) -> element-wise larger value (ReLU: np.maximum(x, 0))
np.minimum(a, b)   # array([3, 4, 2]) -> element-wise smaller value
```

Notice the naming: `np.maximum(a, b)` compares **two inputs cell by cell** and keeps the shape. (Collapsing *one* array down to its single largest number is a reduction, which we cover in Chapter 07.)

### Sign, rounding, and high-precision ufuncs

Three more element-wise ufuncs handle signs and integer boundaries cleanly:

```python
import numpy as np

v = np.array([-2.3, -1.5, 0.0, 1.2, 2.9])
np.sign(v)    # array([-1., -1.,  0.,  1.,  1.])
np.floor(v)   # array([-3., -2.,  0.,  1.,  2.])  -> round down toward -inf
np.ceil(v)    # array([-2., -1.,  0.,  2.,  3.])  -> round up toward +inf
```

When working with very small or very large numbers in floating point, naive formulas lose accuracy or overflow. NumPy provides dedicated numerically stable ufuncs:
- **`np.log1p(x)`** computes $\ln(1 + x)$ accurately for tiny $x$ (where `1.0 + x` loses digits to rounding).
- **`np.expm1(x)`** computes $e^x - 1$ accurately for tiny $x$ (avoiding catastrophic cancellation when $e^x \approx 1$).
- **`np.logaddexp(a, b)`** computes $\ln(e^a + e^b)$ without overflowing even when $a$ or $b$ is huge.

```python
import numpy as np

tiny = np.array([1e-12])
np.log(1.0 + tiny)             # array([1.0000889e-12])  <- lost ~12 digits!
np.log1p(tiny)                 # array([1.e-12])         <- full float64 precision

np.exp(tiny) - 1.0             # array([1.0000889e-12])  <- cancellation error
np.expm1(tiny)                 # array([1.e-12])         <- full float64 precision

# Overflow-safe log(exp(a) + exp(b)): np.exp(1000.0) overflows to inf!
big_a = np.array([1000.0])
big_b = np.array([1000.0])
np.logaddexp(big_a, big_b)     # array([1000.69314718])  -> 1000 + ln(2), no inf!
```

## IEEE-754 special floats: `NaN` and `inf`

Floating-point arrays (`float32`, `float64`) can contain three special IEEE-754 values you will frequently encounter in real data, padded tensors, and numerical algorithms:
- **`np.nan`** ("Not a Number") — undefined results like `0.0 / 0.0`, `np.inf - np.inf`, or `np.sqrt(-1.0)`
- **`np.inf`** and **`-np.inf`** — positive and negative infinity, e.g., `1.0 / 0.0` or `np.exp(1000.0)`

NumPy provides dedicated ufuncs to detect them cleanly:

```python
import numpy as np

vals = np.array([2.5, np.nan, np.inf, -np.inf, 0.0])

np.isnan(vals)     # array([False,  True, False, False, False])
np.isinf(vals)     # array([False, False,  True,  True, False])
np.isfinite(vals)  # array([ True, False, False, False,  True]) -> neither NaN nor ±inf
```

Now lock in the **two golden IEEE-754 traps**:

```python
import numpy as np

vals = np.array([2.5, np.nan, np.inf, -np.inf, 0.0])

# Trap 1: NaN is NEVER equal to anything — not even itself!
np.nan == np.nan   # False
vals == np.nan     # array([False, False, False, False, False])  <-- WRONG way to check!

# Trap 2: Multiplying NaN or inf by zero does NOT give zero!
0.0 * np.nan       # nan
0.0 * np.inf       # nan
```

Look closely at Trap 2: **`0.0 * np.inf` is `nan`, not `0.0`**! That single fact explains why "zeroing out invalid padding by multiplying by `0` and `1`" breaks as soon as padding holds `NaN` or `inf` — a lesson that will pay off hugely when we learn safe masking in Chapter 08.

## Common pitfalls

### 1. Forgetting parentheses around `&` and `|`
`x > 0 & x < 10` parses as `x > (0 & x) < 10` — it raises `ValueError` on multi-element arrays, and silently computes bitwise `0 & x` on 1-element integer arrays! Always parenthesize every comparison: `(x > 0) & (x < 10)`.

### 2. Testing `arr == np.nan` instead of `np.isnan(arr)`
Because `np.nan == np.nan` evaluates to `False`, `arr == np.nan` always returns an all-`False` array even when the array is full of `NaN`s. Always use `np.isnan(arr)` or `np.isfinite(arr)`.

### 3. Confusing `~` on integers vs booleans
On a `bool` array, `~mask` flips `True` ↔ `False`. On an **integer** array, `~` is bitwise complement (`~np.array([0, 1])` gives `array([-1, -2])`, NOT `[1, 0]`!). Only use `~` on `bool` arrays.

## Check your understanding

> [!question] Exercise 1 — Predict the output and dtype
> Predict the exact output array and `dtype` of:
> ```python
> x = np.array([-3.0, 0.0, 2.0, 5.0])
> y = np.maximum(x, 0.0)
> m = (x >= 0.0) & (x < 5.0)
> ```

> [!example]- Reveal answer
> - `y` is `array([0., 0., 2., 5.])` with `dtype('float64')` (this is the famous ReLU activation function!).
> - `m` is `array([False,  True,  True, False])` with `dtype('bool')`.

> [!question] Exercise 2 — Spot two bugs in one line
> A student writes this line to find values that are finite and strictly positive:
> ```python
> ok = vals != np.nan and vals > 0
> ```
> Name both bugs and write the corrected expression.

> [!example]- Reveal answer
> 1. `vals != np.nan` is always `True` (even for `NaN`, because `NaN != NaN` is `True`!) — and it also misses `np.inf`. Use `np.isfinite(vals)`.
> 2. `and` fails on multi-element arrays with `ValueError`. Use `&` with parentheses.
>
> **Corrected:** `ok = np.isfinite(vals) & (vals > 0)`

> [!question] Exercise 3 — The `0 * padding` trap
> Suppose `tokens = np.array([4.0, 8.0, np.inf])` and `keep = np.array([1.0, 1.0, 0.0])`. What does `tokens * keep` produce? Why?

> [!example]- Reveal answer
> `array([ 4.,  8., nan])`! Even though the third weight is `0.0`, IEEE-754 defines `np.inf * 0.0` as `nan` (because $0 \times \infty$ is mathematically indeterminate). You cannot safely erase `NaN` or `inf` by multiplying by zero.

## Key takeaways

> [!summary] Mental model capsule
> - Arithmetic (`+`, `-`, `*`, `/`, `**`), comparisons (`<`, `==`, ...), and ufuncs (`exp`, `log`, `sqrt`, `abs`, `clip`, `maximum`, `sign`, `floor`, `ceil`) operate **element by element** in compiled C and return new arrays.
> - Use `np.log1p`, `np.expm1`, and `np.logaddexp` to avoid catastrophic cancellation on tiny inputs and overflow on large exponentials.
> - Combine Boolean arrays with **`&`, `|`, `~`** (never `and`, `or`, `not`), and always wrap each comparison in parentheses: `(x > 0) & (x < 10)`.
> - Never compare against `np.nan` with `==` or `!=` — always use `np.isnan`, `np.isinf`, or `np.isfinite`.
> - `0.0 * np.nan` and `0.0 * np.inf` both evaluate to `nan`, never `0.0`.

---

[← Previous: 03. Indexing, Slicing, and Views vs Copies](03%20-%20Indexing,%20Slicing,%20and%20Views%20vs%20Copies.md) · [↑ Course Roadmap](index.md) · [Next: 05. Reshaping, Axes, and Combining Arrays →](05%20-%20Reshaping,%20Axes,%20and%20Combining%20Arrays.md)
