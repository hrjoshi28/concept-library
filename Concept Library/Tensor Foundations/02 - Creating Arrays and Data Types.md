---
title: "02. Creating Arrays and Data Types"
aliases:
  - Creating Arrays and Data Types
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - dtypes
  - array-creation
description: Learn NumPy's core array constructors, modern random generation, numeric data types, memory footprints, type promotion, and safe casting.
publish: true
---

> [!abstract] Central idea
> Every array is born with two contracts: its **shape** (container geometry) and its **dtype** (fixed-width binary representation per cell). Choosing both deliberately prevents silent integer overflow, wasted RAM, and accidental precision loss.
>
> **You will be able to:** create arrays directly without building intermediate Python lists; generate reproducible random arrays with `np.random.default_rng`; calculate an array's exact memory footprint with `nbytes`; and prevent silent `uint8` overflow and unintended type promotion.

## Why this matters

In Chapter 01 we created tiny arrays by hand with `np.array([...])`. In real scientific and machine learning code, you rarely type out a million values — you allocate an array of zeros, a grid of evenly spaced coordinates, or a matrix of random weights directly in C memory, using the exact numeric precision you need.

Picking the wrong constructor wastes memory or creates subtle floating-point endpoint bugs. Picking the wrong `dtype` can silently wrap `200 + 100` into `44`! Let's build clean habits for both.

## Core array constructors

### Wrapping existing data: `np.array` vs `np.asarray`
When writing functions that accept either a Python list or an existing NumPy array, choose deliberately between `np.array` and `np.asarray`:
- **`np.array(x)`** **always allocates a new copy** by default, even if `x` is already an `ndarray`.
- **`np.asarray(x)`** converts lists or tuples into an `ndarray`, but returns `x` **as-is (zero copy)** if `x` is already an `ndarray` with a matching `dtype`.

```python
import numpy as np

existing = np.array([1.0, 2.0, 3.0], dtype=np.float64)

copied = np.array(existing)                         # new array (always copies)
reused = np.asarray(existing)                       # same object (zero copy)
casted = np.asarray(existing, dtype=np.float32)     # new array (dtype changed)

copied is existing   # False
reused is existing   # True
casted is existing   # False
```

Library functions routinely start with `x = np.asarray(x, dtype=np.float64)` so callers can pass either a Python list or an `ndarray` without paying for an unnecessary copy when `x` already has the right type.

### Constant-filled grids: `zeros`, `ones`, `full`, and `empty`
Pass the desired `shape` as a tuple (or a single integer for 1D):

```python
import numpy as np

z = np.zeros((2, 3))            # shape (2, 3), dtype float64, all 0.0
o = np.ones((2, 3), dtype=int)  # shape (2, 3), dtype int64, all 1
f = np.full((2, 3), 7.5)        # shape (2, 3), dtype float64, all 7.5
```

Sometimes you already have an array `template` and want a fresh array with the **same shape and dtype**:

```python
import numpy as np

template = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

same_zeros = np.zeros_like(template)      # shape (2, 3), dtype float32
same_ones = np.ones_like(template)        # shape (2, 3), dtype float32
same_sevens = np.full_like(template, 7.0) # shape (2, 3), dtype float32
```

> [!warning] Beware `np.empty`
> `np.empty((2, 3))` allocates memory **without clearing it** — every cell holds whatever leftover garbage bytes happened to sit in RAM. Only use `np.empty` if you are 100% guaranteed to overwrite every single cell before reading it. Otherwise, use `np.zeros`.

### Diagonal and triangular matrices: `eye`, `diag`, `triu`, and `tril`
Matrix math and masking frequently need identity, diagonal, or triangular structure directly:

```python
import numpy as np

I = np.eye(3)                         # 3x3 identity matrix (1s on diagonal)
D = np.diag(np.array([10, 20, 30]))   # 1D -> 3x3 diagonal matrix

M = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
])
diag_vals = np.diag(M)        # 2D -> 1D main diagonal: array([1, 5, 9])

upper = np.triu(M)            # upper triangle (keeps main diagonal, k=0)
# array([[1, 2, 3],
#        [0, 5, 6],
#        [0, 0, 9]])

strict_upper = np.triu(M, k=1)  # strictly above diagonal (k=1 zeros the diagonal too)
# array([[0, 2, 3],
#        [0, 0, 6],
#        [0, 0, 0]])

lower = np.tril(M)            # lower triangle (keeps main diagonal, k=0)
# array([[1, 0, 0],
#        [4, 5, 0],
#        [7, 8, 9]])
```

Notice how `np.diag` works in both directions (1D vector → diagonal matrix, 2D matrix → 1D diagonal), and `k=1` in `np.triu(..., k=1)` shifts the boundary one diagonal up — handy whenever you want only entries strictly above the main diagonal (such as future positions in a sequence).

### Numeric sequences: `arange` vs `linspace`
Both build 1D sequences, but they answer two different questions:
- **`np.arange(start, stop, step)`** — "I know the **step size**." Stop is **excluded** (just like Python's `range`).
- **`np.linspace(start, stop, num)`** — "I know **how many points** I want." Stop is **included** by default.

```python
import numpy as np

steps = np.arange(0, 10, 2)       # array([0, 2, 4, 6, 8]), shape (5,)
grid = np.linspace(0.0, 1.0, 5)   # array([0.  , 0.25, 0.5 , 0.75, 1.  ]), shape (5,)
```

Use `np.arange` for **integer** sequences and `np.linspace` for **floating-point** ranges. With floating-point steps like `np.arange(0.0, 0.3, 0.1)`, tiny binary rounding errors can unpredictably include or exclude the endpoint, whereas `np.linspace(0.0, 0.3, 4)` always delivers the exact count you asked for.

### Modern random arrays: `np.random.default_rng`
In modern NumPy, always create an explicit random generator object with `np.random.default_rng(seed)` rather than mutating global state with the legacy `np.random.seed(...)`. An explicit generator is isolated, reproducible, and uses a faster, statistically stronger algorithm (PCG64).

```python
import numpy as np

rng = np.random.default_rng(42)

uniform = rng.random((2, 3))                     # floats in [0.0, 1.0), shape (2, 3)
normal = rng.normal(loc=0.0, scale=1.0, size=4)  # mean 0, std 1, shape (4,)
dice = rng.integers(low=1, high=7, size=(2, 4))  # ints in [1, 6], high is excluded

# Sampling without replacement and random permutations
sample = rng.choice(10, size=4, replace=False)   # 4 unique ints from 0..9, shape (4,)
perm = rng.permutation(5)                        # shuffled copy of 0..4, shape (5,)
```

Running the same snippet with seed `42` produces the exact same numbers every time. Use `rng.choice(..., replace=False)` to draw unique items without duplicates (e.g., picking random mini-batch indices), and `rng.permutation(n)` to get a fresh shuffled ordering without mutating any existing array.

## Data types (`dtype`) and memory footprint (`nbytes`)

Because every cell in an `ndarray` shares one fixed-width binary format, an array's data buffer occupies exactly:

$$\text{nbytes} = \text{size} \times \text{itemsize}$$

Here are the six dtypes you will meet constantly:

| `dtype` | Bytes (`itemsize`) | What it stores | Typical use |
| --- | ---: | --- | --- |
| `bool` | 1 | `True` / `False` | Validity masks |
| `uint8` | 1 | Unsigned ints `0` to `255` | 8-bit image pixels |
| `int32` | 4 | Signed ints $\approx \pm 2.1 \times 10^9$ | Compact indices, counts |
| `int64` | 8 | Signed ints $\approx \pm 9.2 \times 10^{18}$ | Default integer type |
| `float32` | 4 | ~7 decimal digits of precision | Deep learning weights & tensors |
| `float64` | 8 | ~15–17 decimal digits of precision | Default float, scientific math |

Look at how dramatically `dtype` changes memory for the exact same `(1000, 1000)` grid (one million elements):

```python
import numpy as np

f64 = np.zeros((1000, 1000), dtype=np.float64)
f32 = np.zeros((1000, 1000), dtype=np.float32)
u8  = np.zeros((1000, 1000), dtype=np.uint8)

f64.nbytes  # 8_000_000 bytes (8 MB)
f32.nbytes  # 4_000_000 bytes (4 MB)
u8.nbytes   # 1_000_000 bytes (1 MB)
```

Cutting from `float64` to `float32` halves memory immediately — which is why deep learning frameworks default to `float32` (or smaller), while scientific computing defaults to `float64` for numerical accuracy.

## Type promotion and explicit casting (`.astype`)

When two arrays of different dtypes combine, NumPy promotes the result to a common dtype that preserves precision:

```python
import numpy as np

ints = np.array([1, 2, 3], dtype=np.int32)
floats = np.array([0.5, 0.5, 0.5], dtype=np.float64)

promoted = ints + floats
# array([1.5, 2.5, 3.5]), dtype('float64')
```

Notice also that `np.array([1, 2.5])` immediately promotes the integer `1` to `float64` during construction.

To convert an array to a different dtype explicitly, call **`.astype(new_dtype)`**. By default, `.astype()` **always allocates a brand-new array** and leaves the original untouched:

```python
import numpy as np

pixels = np.array([0, 128, 255], dtype=np.uint8)
pixels_f = pixels.astype(np.float32)
# array([  0., 128., 255.], dtype=float32)

# Casting float -> int truncates toward zero (does NOT round!)
raw = np.array([1.9, -2.7, 3.1])
truncated = raw.astype(np.int64)
# array([ 1, -2,  3])
```

## Common pitfalls

### 1. Silent fixed-width integer overflow (`uint8` wraparound)
Python's built-in `int` grows automatically to any size — it never overflows. NumPy integer arrays have **fixed bit widths**, so arithmetic between two `uint8` arrays wraps modulo `256` with **no error and no warning**:

```python
import numpy as np

a = np.array([200], dtype=np.uint8)
b = np.array([100], dtype=np.uint8)
c = a + b
# array([44], dtype=uint8)   <-- (200 + 100) % 256 = 44!
```

And subtraction below zero wraps to the top: `np.array([10], dtype=np.uint8) - np.array([20], dtype=np.uint8)` gives `array([246], dtype=uint8)`!

*(Good to know in NumPy 2.x: adding a Python scalar that cannot fit in `uint8`, like `np.uint8(200) + 300`, raises an `OverflowError` — but array + array operations like `a + b` above still wrap silently!)*

**Fix:** Always cast narrow integer arrays (`uint8`, `int16`) to `np.int64` or `np.float64` **before** doing arithmetic that can exceed their range:

```python
import numpy as np

a = np.array([200], dtype=np.uint8)
b = np.array([100], dtype=np.uint8)
safe = a.astype(np.int64) + b.astype(np.int64)
# array([300])
```

### 2. Casting *after* the arithmetic is too late
Writing `(a + b).astype(np.int64)` on two `uint8` arrays gives `array([44])`, because `a + b` already wrapped to `44` before `.astype()` ever saw it.

### 3. Passing a shape without parentheses to `zeros` / `ones`
`np.zeros(2, 3)` is a `TypeError`! The first argument is `shape` (a tuple) and the second argument is `dtype`. Always write `np.zeros((2, 3))`.

## Check your understanding

> [!question] Exercise 1 — Predict memory usage
> You allocate `imgs = np.zeros((100, 64, 64, 3), dtype=np.uint8)` to store 100 RGB images of size 64×64. How many elements (`size`) and how many bytes (`nbytes`) does `imgs` occupy? What happens to `nbytes` if you convert it via `imgs.astype(np.float32)`?

> [!example]- Reveal answer
> - `size = 100 * 64 * 64 * 3 = 1,228,800` elements.
> - With `uint8` (`itemsize = 1`), `nbytes = 1,228,800` bytes (~1.23 MB).
> - Converting to `float32` (`itemsize = 4`) quadruples memory to `4,915,200` bytes (~4.92 MB), because each element now takes 4 bytes instead of 1.

> [!question] Exercise 2 — `arange` vs `linspace`
> Predict the exact arrays produced by `np.arange(0, 5, 1)` and `np.linspace(0, 5, 5)`. Why are they different?

> [!example]- Reveal answer
> - `np.arange(0, 5, 1)` → `array([0, 1, 2, 3, 4])` (`int64`, stop `5` is **excluded**, step is `1`).
> - `np.linspace(0, 5, 5)` → `array([0.  , 1.25, 2.5 , 3.75, 5.  ])` (`float64`, stop `5` is **included**, `5` evenly spaced points).

> [!question] Exercise 3 — Spot the silent overflow bug
> Two `uint8` grayscale pixels have values `p1 = np.array([10], dtype=np.uint8)` and `p2 = np.array([50], dtype=np.uint8)`. A student computes `(p1 - p2).astype(np.int32)` expecting `-40`. What do they actually get, and how should they fix it?

> [!example]- Reveal answer
> They get `array([216], dtype=int32)`! Inside `uint8`, `10 - 50` wraps to `(-40) % 256 = 216`, and casting *after* subtraction only converts `216` to `int32`. Fix it by casting **before** subtracting: `p1.astype(np.int32) - p2.astype(np.int32)` → `array([-40], dtype=int32)`.

## Key takeaways

> [!summary] Mental model capsule
> - Prefer `zeros`, `ones`, `full`, `eye`, `diag`, `triu`/`tril`, `*_like`, `arange` (integers), `linspace` (floats), and `np.random.default_rng(seed)` (`random`, `normal`, `integers`, `choice(..., replace=False)`, `permutation`) over building Python lists first.
> - Use `np.asarray(x)` to accept lists or arrays without copying when `x` is already an `ndarray` of the right `dtype`; `np.array(x)` always copies by default.
> - Avoid `np.empty` unless you immediately overwrite every element.
> - Every array's data buffer takes `nbytes = size * itemsize` bytes; pick `float32` vs `float64` vs `uint8` deliberately.
> - Fixed-width integer arrays wrap silently on overflow (`uint8`: `200 + 100 -> 44`). Always cast with `.astype(...)` **before** arithmetic that could exceed the dtype's range.

---

[← Previous: 01. Why NumPy and the ndarray](01%20-%20Why%20NumPy%20and%20the%20ndarray.md) · [↑ Course Roadmap](index.md) · [Next: 03. Indexing, Slicing, and Views vs Copies →](03%20-%20Indexing,%20Slicing,%20and%20Views%20vs%20Copies.md)
