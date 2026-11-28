---
title: "14. Beyond NumPy — From Array Kernels to ML Compilers"
aliases:
  - Beyond NumPy — From Array Kernels to ML Compilers
  - Beyond NumPy
  - From Array Kernels to ML Compilers
topic: Tensor Foundations
status: Ready
tags:
  - numpy
  - tensors
  - compilers
  - systems
  - performance
description: Trace one array expression across CPython, NumPy, Numba, JAX, torch.compile, and Triton to see how kernel fusion and graph-level visibility bridge NumPy to modern ML compilers.
publish: true
---

> [!abstract] Central idea
> **Separate mathematical meaning from physical execution.** Every layer of the modern ML stack removes a deeper kind of uncertainty — about **data**, **future operations**, or **physical hardware**.
>
> **You will be able to:** explain why eager NumPy writes temporary arrays on compound expressions, compute unfused vs fused logical memory traffic, contrast how Numba, JAX, `torch.compile`, and Triton execute the same formula, trace Triton block offsets and boundary masks, and recognize which compiler optimizations require graph-level visibility.

## One expression, six execution strategies

Chapters 01–13 taught you how to think in shapes, axes, broadcasts, reductions, and strides. Now step one level back and ask: **once we know the math, how does the machine actually run it?**

Take the simplest possible compound formula on three 1D `float32` vectors of length $N = 10^9$ (1 billion elements — `4.0 GB` per vector):

$$
y = a \odot b + c
$$

The mathematical meaning never changes. What changes across the modern ML stack is **how much of the computation the system can see before moving bytes through memory**:

| Layer | Mental Model | Unit of Execution / Compilation | What Uncertainty It Removes |
| --- | --- | --- | --- |
| **CPython** | Dynamic interpreter loop | One Python bytecode / element at a time | None — types, shapes, and next ops remain unknown until runtime |
| **NumPy** | Eager precompiled C kernels | One array operation (`*`, `+`) at a time | **Data uncertainty** — contiguous typed `ndarray` memory (`dtype`, `shape`, `strides`) |
| **Numba** | Function-level JIT compiler (LLVM) | One numerical Python function / loop | **Loop & operator boundary** — fuses element loops into one native register pass |
| **JAX** | Pure functional tracer + XLA compiler | Whole traced computation graph (`Jaxpr`) | **Future-operation uncertainty** — sees the entire math graph before launching kernels |
| **`torch.compile`** | Bytecode graph capture + Inductor | Captured FX graph regions (with fallback breaks) | **Future-operation uncertainty** inside imperative Python without giving up eager UX |
| **Triton** | Block-level GPU kernel language | One parallel tile/block program (`pid`) | **Physical hardware uncertainty** — explicit tile sizes, coalesced loads/stores, SRAM reuse |

Explore the exact same $y = a \odot b + c$ expression interactively below. Use **Six Strategies** to compare how each layer dispatches work, switch to **Fusion & Memory Traffic** to watch temporary memory round-trips disappear as chains grow, and open **Triton Block & Mask Map** to step through parallel program IDs (`pid`), block offsets, and boundary masks on arbitrary array sizes:

<iframe class="note-explorer stack-explorer" title="Six execution strategies, kernel fusion traffic, and Triton block explorer" src="../Media/NumPy/execution-stack-explorer.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the execution stack & fusion explorer](../Media/NumPy/execution-stack-explorer.htm)

---

## Walking down the execution stack

Keep the main flow conceptual first — unfold any deep dive below when you want to inspect exact code, IR dumps, or compiler internals.

### 1. CPython → NumPy: Eager precompiled kernels

In pure **CPython**, a loop over a billion floats performs **element-level dispatch**: every single iteration unboxes Python objects, checks types, allocates a new Python `float`, and interprets bytecode. **NumPy** jumps to **operation-level dispatch** — because an `ndarray` guarantees homogeneous, strided memory ([Chapter 01](01%20-%20Why%20NumPy%20and%20the%20ndarray.md) & [Chapter 12](12%20-%20Under%20the%20Hood%20-%20Strides%20and%20Memory%20Layout.md)), one Python call hands all billion elements to a tight precompiled C loop.

The catch is **eager execution**. When Python evaluates `y = a * b + c`, it calls `np.multiply(a, b)` to completion *before* NumPy ever knows `+ c` is coming next. That forces **two full passes over RAM** with a full-sized temporary buffer `t` in between:

```python
import numpy as np

# 1. Eager NumPy evaluates y = a * b + c in TWO separate memory passes:
N = 1_000_000
rng = np.random.default_rng(42)
a = rng.standard_normal(N, dtype=np.float32)
b = rng.standard_normal(N, dtype=np.float32)
c = rng.standard_normal(N, dtype=np.float32)

# Pass 1 allocates a full temporary array t; Pass 2 reads t back from memory:
t = a * b                                # Pass 1: read a, b; write t  (12 B/elem)
y = t + c                                # Pass 2: read t, c; write y  (12 B/elem)
print("temp nbytes:", t.nbytes, f"({t.nbytes / 1e6:.1f} MB)")  # 4000000 (4.0 MB)
print("distinct buffers:", not np.shares_memory(t, y))         # True

# Using out= avoids the extra RAM allocation, but STILL runs two eager passes:
y_out = np.empty_like(a)
np.multiply(a, b, out=y_out)             # Pass 1: read a, b; write y_out
np.add(y_out, c, out=y_out)              # Pass 2: read y_out, c; write y_out
print("exact match:", np.array_equal(y, y_out))                # True

# 2. Scale logical float32 byte accounting to N = 1 billion elements (1 GB = 10^9 B):
elem_bytes = np.dtype(np.float32).itemsize                     # 4 bytes
N_billion = 1_000_000_000
unfused_gb = (6 * elem_bytes * N_billion) / 1e9                # 24.0 GB
fused_gb   = (4 * elem_bytes * N_billion) / 1e9                # 16.0 GB
saved_gb   = unfused_gb - fused_gb                             # 8.0 GB
print(f"Unfused: {unfused_gb:.1f} GB | Fused: {fused_gb:.1f} GB | Saved: {saved_gb:.1f} GB ({saved_gb / unfused_gb:.1%})")
# Unfused: 24.0 GB | Fused: 16.0 GB | Saved: 8.0 GB (33.3%)
```

Notice the key systems distinction above: `out=` saves **peak RAM capacity** (no separate `t` buffer), yet it **still reads and writes `y_out` twice** because each ufunc is compiled independently. To eliminate the extra memory trip, the system must see `*` and `+` *together*.

### 2. Numba: Manufacture one fused kernel

Instead of choosing from a catalog of precompiled single-op C kernels, **Numba** compiles your Python function directly through **LLVM** into one custom native loop. Inside that compiled loop, the intermediate product `a[i] * b[i]` never touches RAM — it stays inside a **CPU register** and adds `c[i]` immediately.

This is your first encounter with **operation fusion**, along with the fundamental **JIT (Just-In-Time) tradeoff**: you pay a one-time compilation cost on the first call for a given input signature, then reuse the specialized machine code at native speed on every subsequent call.

> [!example]- Unfold: Numba `@njit` code & compilation pipeline
> ```python
> import numpy as np
> from numba import njit
>
> @njit
> def fused_fma(a, b, c):
>     out = np.empty_like(a)
>     for i in range(a.size):
>         # a[i] * b[i] stays in a CPU register — never written to RAM as a temp array!
>         out[i] = a[i] * b[i] + c[i]
>     return out
> ```
>
> **Compilation pipeline on first call:**
>
> ```text
> Python function
>   → Type inference  (a: float32[:], b: float32[:], c: float32[:])
>   → Numba IR        (typed SSA control-flow graph)
>   → LLVM IR         (loop vectorization / SIMD / FMA instruction selection)
>   → Native fused loop (cached per input dtype & ndim signature)
> ```
>
> `@njit` ("nopython mode") enforces strict static typing inside the compiled region: if you pass an unsupported Python object, it fails loudly instead of silently dropping back to slow CPython interpretation.

### 3. JAX: Trace the math, transform the program

**JAX** flips the mental model from *"execute numbers immediately"* to ***"trace the mathematical program first."*** When you call a `@jax.jit` function, JAX runs your Python function once using abstract **`Tracer(shape, dtype)`** placeholders instead of real numbers. Recording every array primitive along the way produces a clean functional intermediate representation called a **`Jaxpr`**, which the **XLA** compiler fuses and compiles into optimized CPU/GPU/TPU executables.

Once a computation exists as a pure graph rather than opaque Python side effects, you can **transform the program itself** — composing compilation (`jit`), automatic differentiation (`grad`), and automatic vectorization (`vmap`) freely.

> [!example]- Unfold: JAX tracing, `Jaxpr` IR, and composable transforms
> ```python
> import jax
> import jax.numpy as jnp
>
> def f(a, b, c):
>     return a * b + c
>
> x = jnp.ones((1024,), dtype=jnp.float32)
> print(jax.make_jaxpr(f)(x, x, x))
> ```
>
> **Conceptually, the traced `Jaxpr` captures pure dataflow:**
>
> ```text
> { lambda ; a:f32[1024] b:f32[1024] c:f32[1024]. let
>     d:f32[1024] = mul a b
>     e:f32[1024] = add d c
>   in (e,) }
> ```
>
> Because XLA sees both `mul` and `add` together in one `Jaxpr`, it fuses them into a single pass without materializing `d` in main memory.
>
> | Transform | What it rewrites on the traced program |
> | --- | --- |
> | `jax.jit(f)` | Traces `f` into a `Jaxpr` and compiles a fused XLA executable |
> | `jax.grad(f)` | Differentiates the traced graph symbolically into a reverse-mode gradient function |
> | `jax.vmap(f)` | Lifts a single-example function into a batched computation without manual loops |
>
> **Core constraints:** JAX functions must be **pure** (no in-place array mutation or hidden global state) and have **static shapes and control flow** at trace time. A Python branch like `if a[0] > 0:` cannot evaluate an abstract `Tracer` and must instead be expressed as a traceable primitive (`jax.lax.cond` or `jnp.where`).

### 4. PyTorch & `torch.compile`: Recover graphs from imperative Python

**PyTorch** takes the opposite starting point: it is **eager by default**, so standard Python debugging, `print` statements, mutation, and dynamic control flow always work naturally. When you wrap a model or function in **`torch.compile`**, PyTorch keeps that imperative surface while recovering compiler visibility under the hood: **TorchDynamo** inspects CPython bytecode, captures pure tensor subgraphs (**FX graphs**), hands them to **AOTAutograd** and **TorchInductor** to generate fused C++ or Triton kernels, and inserts graceful **graph breaks** back to Python wherever unsupported dynamic code appears.

Compare the two philosophies side by side:
- **JAX** asks you to write pure, traceable functional code up front so the entire computation compiles as one unbroken graph.
- **PyTorch + `torch.compile`** accepts ordinary imperative Python and extracts as much compilable graph as possible, prioritizing Python ergonomics while accepting that **graph breaks** block fusion across the break boundary.

> [!example]- Unfold: Inside `torch.compile` (`TorchDynamo → Inductor`)
> ```text
> Python bytecode
>   → TorchDynamo     (intercepts frames, inserts shape/dtype guards, captures tensor ops)
>   → FX Graph        (clean graph of tensor primitives; splits at graph breaks if needed)
>   → AOTAutograd     (captures joint forward + backward graphs ahead of execution)
>   → TorchInductor   (loop-level IR, fusion, memory planning, autotuning)
>   → Generated Code  (OpenMP/C++ on CPU, or Triton kernels on GPU)
> ```
>
> **Guards & graph breaks:**
> - **Guards** are tiny runtime checks (e.g., *"is `a` still `float32`, contiguous, on CUDA?"*). If guards pass, PyTorch skips Python entirely and jumps straight to the compiled kernel; if an input changes rank or dtype, Dynamo recompiles a specialized variant.
> - **Graph breaks** occur on non-traceable Python side effects or data-dependent control flow (`if x.sum() > 0:`). Instead of crashing, Dynamo splits execution into `[Compiled Graph 1] → Python fallback → [Compiled Graph 2]`. Code keeps working, though any temporary tensor crossing the break must be materialized in memory.

### 5. Triton: Design the parallel hardware machine

Automatic compilers like XLA and TorchInductor fuse standard element-wise and reduction patterns brilliantly. When you need a **brand-new hardware algorithm** (like FlashAttention or custom quantized matmuls), you step one layer down into **Triton** — the exact GPU kernel language that TorchInductor itself compiles down to!

Triton shifts your mental vocabulary away from whole arrays (too high-level) and away from individual CUDA scalar threads (too tedious) into **parallel blocks of elements**:
- Each GPU program instance gets a **program ID (`pid`)** specifying which chunk of the array it owns.
- It builds a vector of element **`offsets`** (`pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`).
- It guards the final partial chunk with a Boolean **`mask = offsets < N`** (the exact masking intuition from [Chapter 08](08%20-%20Boolean%20Masking,%20np.where,%20and%20Safe%20Computation.md)!).
- It issues explicit **`tl.load`** transfers from GPU HBM into fast on-chip SRAM/registers, computes `a * b + c` in registers, and writes back once via **`tl.store`**.

> [!example]- Unfold: Triton block kernel for `y = a * b + c`
> ```python
> import triton
> import triton.language as tl
>
> @triton.jit
> def fma_kernel(a_ptr, b_ptr, c_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
>     # 1. Which block am I?
>     pid = tl.program_id(axis=0)
>
>     # 2. Vector of element indices owned by this block:
>     offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
>
>     # 3. Guard out-of-bounds lanes on the final partial block:
>     mask = offsets < N
>
>     # 4. Explicit HBM -> register/SRAM loads, fused math, single HBM store:
>     a = tl.load(a_ptr + offsets, mask=mask)
>     b = tl.load(b_ptr + offsets, mask=mask)
>     c = tl.load(c_ptr + offsets, mask=mask)
>     y = a * b + c
>     tl.store(y_ptr + offsets, y, mask=mask)
>
> # Launch grid: ceil(N / BLOCK_SIZE) parallel block programs
> # grid = (triton.cdiv(N, BLOCK_SIZE),)
> # fma_kernel[grid](a, b, c, y, N, BLOCK_SIZE=1024)
> ```
>
> Notice how `mask = offsets < N` protects memory safety whenever `N` is not an exact multiple of `BLOCK_SIZE`: any lane with `offset >= N` is skipped during `tl.load` and `tl.store` so the kernel never reads or overwrites unowned GPU memory.

---

## Why kernel fusion is a physical game-changer

On modern CPUs and GPUs, **moving data costs far more than doing arithmetic.** Floating-point multiply-add units can retire billions of operations per second, yet sit idle waiting for bytes to travel across DRAM or GPU HBM bandwidth. That makes element-wise expressions **memory-bandwidth bound**: performance is governed by *how many bytes cross main memory*, not how many `+` or `*` instructions you execute.

Count the exact logical memory traffic of `float32` (`4 B/elem`) $y = a \odot b + c$ scaled to $N = 10^9$ elements (`1 GB = 10^9 B`):

| Strategy | Kernel Passes | Logical Traffic per Element | Total Traffic at $N = 10^9$ | Temporary Array Allocated |
| --- | --- | --- | --- | --- |
| **Unfused (Eager NumPy)** | Pass 1: `t = a * b` (read `a`, `b`; write `t` = `12 B`)<br>Pass 2: `y = t + c` (read `t`, `c`; write `y` = `12 B`) | **`24 B/elem`** | **`24.0 GB`** | **`4.0 GB`** (`t`) |
| **Fused (Numba / XLA / Inductor / Triton)** | Single pass: `y[i] = a[i] * b[i] + c[i]` (read `a`, `b`, `c`; write `y` = `16 B`) | **`16 B/elem`** | **`16.0 GB`** | **`0 GB`** |
| **Net Fusion Win** | 1 kernel launch eliminated | **`-8 B/elem`** | **`8.0 GB` avoided (`33.3%` less traffic)** | **`4.0 GB` peak RAM saved** |

> [!note] Idealized accounting caveat
> The numbers above measure **logical array traffic** assuming vectors vastly exceed on-chip cache (`4 GB` each). Real hardware traffic is also affected by cache-line granularity, **write-allocate** policies (where a CPU fetches a destination cache line before overwriting it unless non-temporal stores are used), and whether smaller intermediates remain resident in L2/L3 cache or GPU SRAM.

### From `a * b + c` to FlashAttention

You actually met this exact physical principle earlier in this track: in [Chapter 06](06%20-%20Broadcasting.md) and [Chapter 11](11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md), we rewrote pairwise Euclidean distances from a naive broadcast that materialized a giant $O(N \cdot M \cdot D)$ intermediate tensor into `a2 + b2 - 2.0 * (A @ B.T)` — **identical math, drastically less memory traffic**.

**FlashAttention** applies the exact same idea to Transformer attention at the GPU hardware level:
- **Standard unfused attention** computes $S = QK^\top / \sqrt{d}$, writes the entire $O(T^2)$ score matrix to slow GPU HBM, reads it back for softmax, writes $P$ to HBM, and reads it back to multiply by $V$.
- **FlashAttention** tiles $Q, K, V$ into fast on-chip SRAM, fuses $\text{matmul} \to \text{online softmax} \to \text{value matmul}$ inside one custom kernel, and writes only the final output back to HBM.

Same mathematical equation — radically different physical machine schedule.

---

## Computational visibility and the modern ML stack

Zoom out across everything we just saw, and a single unifying axis emerges: **computational visibility** — how much of the program the system can inspect *before* committing to physical execution.

![Computational visibility from CPython to graph compilers alongside the six-layer modern ML execution stack from mathematics down to physical hardware.](../Media/NumPy/execution-visibility-stack.svg)

Consider a toy algebraic example:

$$
f(x) = (x + 1)^2 - (x^2 + 2x + 1)
$$

An eager executor sees one operator at a time and faithfully runs every addition, square, multiplication, and subtraction. A compiler with **whole-expression visibility** can see the entire structure and recognize that algebraically $f(x) = 0$.

*(IEEE-754 caveat from [Chapter 04](04%20-%20Element-Wise%20Operations%20and%20Ufuncs.md): in finite floating point, algebraic identities are not always bit-identical — for instance, at `x = np.float32(1e20)`, `(x + 1)**2` overflows to `inf`, so `inf - inf` produces `nan` rather than `0.0`! Real ML compilers only apply algebraic rewrites when numeric semantics permit or fast-math is explicitly allowed.)*

Notice also an important **JIT nuance**: **dynamism makes optimization harder, not impossible.** Modern JIT systems (Numba, TorchDynamo guards, dynamic-shape XLA) observe runtime types and shapes, specialize fast compiled graphs behind cheap guard checks, and recompile or fall back only when those assumptions change.

> [!note]- Unfold: Eight optimizations unlocked by graph-level visibility
> Once a compiler sees a computation graph instead of isolated eager calls, it unlocks an entire catalog of automatic transformations:
>
> | Optimization | What the compiler does | Why eager NumPy cannot do it |
> | --- | --- | --- |
> | **1. Operator fusion** | Merges adjacent ops (`*`, `+`, `relu`) into one pass keeping intermediates in registers/SRAM | Executes each ufunc to completion before seeing the next |
> | **2. Dead code elimination (DCE)** | Drops computations whose results are never used downstream | Does not know whether a freshly computed array will be read later |
> | **3. Constant folding** | Evaluates compile-time constant subexpressions once ahead of time | Re-runs constant array arithmetic on every call |
> | **4. Common subexpression elimination (CSE)** | Computes identical subexpressions once and reuses the result | Recomputes repeated terms independently |
> | **5. Memory planning / buffer reuse** | Analyzes tensor lifetimes across the graph to alias non-overlapping buffers | Allocates fresh output arrays per call (unless manually managed with `out=`) |
> | **6. Tiling (blocking)** | Splits large matmuls/attention into cache- or SRAM-sized tiles | Relies on fixed single-op BLAS kernels; cannot tile *across* ops |
> | **7. Layout optimization** | Chooses optimal strides/memory order (`NCHW` vs `NHWC`, C vs F order) globally | Preserves whatever layout each isolated call produces |
> | **8. Scheduling** | Reorders independent ops to overlap memory loads with arithmetic and reduce peak memory | Must execute strictly in Python statement order |

> [!tip]- Unfold: Where to go next — a 6-step ML systems roadmap
> You now hold the complete tensor foundation. If you want to grow into ML systems and performance engineering, move through these six layers in order — each one answers a sharper question:
>
> 1. **NumPy** *(this track)* — *What are shapes, axes, broadcasts, reductions, contractions, and strided views?*
> 2. **Numba** — *How does compiling one numerical loop remove Python overhead and keep intermediates in CPU registers?*
> 3. **PyTorch** — *How do eager GPU tensors, autograd, and neural network modules work in practice?*
> 4. **JAX** — *What happens when computations become pure traceable graphs (`Jaxpr`) and composable transforms (`jit`, `grad`, `vmap`)?*
> 5. **`torch.compile`** — *How do TorchDynamo guards, FX graphs, and TorchInductor recover compiler speed from imperative Python?*
> 6. **Triton** — *How do I explicitly design tiled GPU programs with blocks, offsets, masks, and SRAM/HBM schedules?*

---

## Check your understanding

Predict each answer on paper before unfolding the reveal.

> [!question] Exercise 1 — Unfused vs fused byte traffic for a 3-op chain
> Consider $y = (a \odot b + c) \odot d$ where `a`, `b`, `c`, and `d` are 1D `float32` (`4 B/elem`) arrays of length `N = 100_000_000` (100 million elements). Using idealized logical byte accounting (`1 GB = 10^9 B`):
> 1. How many bytes/element and total GB move through main memory in eager unfused NumPy?
> 2. How many bytes/element and total GB move in a single fused kernel?
> 3. How many GB and what percentage of logical memory traffic does fusion eliminate?

> [!example]- Reveal answer
> 1. **Unfused eager NumPy (3 passes):**
>    - `t1 = a * b`: read `a` (4), read `b` (4), write `t1` (4) = `12 B/elem`
>    - `t2 = t1 + c`: read `t1` (4), read `c` (4), write `t2` (4) = `12 B/elem`
>    - `y = t2 * d`: read `t2` (4), read `d` (4), write `y` (4) = `12 B/elem`
>    - **Total:** **`36 B/elem`** $\times 10^8$ elements = **`3.6 GB`** (plus two `400 MB` temporary buffers `t1`, `t2`).
> 2. **Fused single pass (`y[i] = (a[i] * b[i] + c[i]) * d[i]`):**
>    - Read `a` (4), `b` (4), `c` (4), `d` (4), write `y` (4) = **`20 B/elem`** $\times 10^8$ elements = **`2.0 GB`** (zero temporaries).
> 3. **Savings:** `16 B/elem` = **`1.6 GB` avoided (`44.4%` less logical memory traffic)**. Notice how fusion pays off *even more* as element-wise chains grow longer (`33.3%` for 2 ops → `44.4%` for 3 ops)!

> [!question] Exercise 2 — Trace a Triton boundary block
> In `fma_kernel` with `N = 20` and `BLOCK_SIZE = 8`, trace block **`pid = 2`**:
> 1. What vector does `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` produce?
> 2. What Boolean vector does `mask = offsets < N` produce?
> 3. Why would omitting `mask` from `tl.load` and `tl.store` be dangerous here?

> [!example]- Reveal answer
> 1. `pid * BLOCK_SIZE = 2 * 8 = 16`, so `offsets = [16, 17, 18, 19, 20, 21, 22, 23]`.
> 2. `mask = offsets < 20` evaluates to `[True, True, True, True, False, False, False, False]`.
> 3. Only the first 4 lanes (`16..19`) lie inside the 20-element array; lanes `20..23` point past the end of the buffer. Without `mask`, `tl.load` and `tl.store` would perform out-of-bounds GPU memory reads/writes, risking silent corruption of neighboring tensors or an illegal-memory-access crash.

> [!question] Exercise 3 — Side effects and data-dependent branches across three systems
> Suppose a function contains a Python `print(x[0])` side effect and a data-dependent branch `if x.sum() > 0: return x * 2` else `return x + 1`. Contrast how **NumPy**, **JAX (`@jax.jit`)**, and **`torch.compile`** handle it.

> [!example]- Reveal answer
> - **NumPy:** Executes eagerly in Python every call, so both `print(x[0])` and `if x.sum() > 0:` run normally with concrete values — at the cost of no cross-op fusion.
> - **JAX (`@jax.jit`):** Traces with abstract `Tracer(shape, dtype)` values that have no concrete numbers. `if x.sum() > 0:` raises a `TracerBoolConversionError` (requiring a traceable primitive like `jax.lax.cond` or `jnp.where`), and Python `print(x[0])` fires only once at trace time printing tracer metadata instead of runtime numbers (unless you use `jax.debug.print`).
> - **`torch.compile`:** TorchDynamo inserts **graph breaks** around the unsupported Python side effect and data-dependent branch, executing those lines eagerly in Python while compiling separate FX subgraphs before and after them — preserving Python behavior at the cost of losing fusion across the break.

## Key takeaways

> [!summary] Mental model capsule
> - **Separate mathematical meaning from physical execution:** one equation ($y = a \odot b + c$) can run across six completely different execution machines depending on whether the system sees elements, single ops, loops, whole graphs, guarded bytecode subgraphs, or explicit GPU blocks.
> - **Modern ML systems sit at the intersection of three worlds:** **Mathematics** (what to compute), **Compilers** (how to represent and transform the program graph), and **Computer Architecture** (how bytes move across registers, cache/SRAM, and DRAM/HBM).
> - **Data movement dominates arithmetic:** kernel fusion and tiling win by eliminating temporary memory round-trips — the exact same principle behind `a * b + c`, Chapter 11's pairwise distance rewrite, and FlashAttention.
> - Carry one research instinct into every new system you build: ***"What alternative representation of this same computation makes the best use of the machine?"***

---

[← Previous: 13. Capstone — Putting All Fundamentals Together](13%20-%20Capstone%20-%20Putting%20All%20Fundamentals%20Together.md) · [↑ Course Roadmap](index.md)
