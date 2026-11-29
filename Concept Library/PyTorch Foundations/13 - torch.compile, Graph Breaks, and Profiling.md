---
title: "13. torch.compile, Graph Breaks, and Profiling"
aliases:
  - torch.compile, Graph Breaks, and Profiling
  - torch.compile and Profiling
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - compilers
  - torch-compile
  - profiling
  - performance
description: Trace how torch.compile turns imperative Python into fused C++/Triton kernels via TorchDynamo, AOTAutograd, and TorchInductor, diagnose graph breaks and guard recompilations, and pinpoint bottlenecks with torch.profiler.
publish: true
---

> [!abstract] Central idea
> Eager PyTorch optimizes for developer speed by executing one operation at a time — paying Python dispatch overhead and extra memory round-trips on every op. **`torch.compile`** keeps your imperative Python surface while recovering whole-graph visibility under the hood (**TorchDynamo → FX Graph → AOTAutograd → TorchInductor**), and **`torch.profiler`** tells you where time and memory *actually* go before you optimize a single line.
>
> **You will be able to:** trace the four stages of `torch.compile`, inspect a captured FX graph live, choose among `default`, `reduce-overhead`, and `max-autotune` modes, diagnose and eliminate graph breaks with `torch._dynamo.explain` and `fullgraph=True`, prevent guard-recompilation thrashing with `dynamic=True`, and separate `Self` time from `Total` time in `torch.profiler`.

## Why this matters

Back in [NumPy Foundations Chapter 14](../Tensor%20Foundations/14%20-%20Beyond%20NumPy%20-%20From%20Array%20Kernels%20to%20ML%20Compilers.md), we saw the physical reason eager execution hits a wall: on modern CPUs and GPUs, **moving bytes through DRAM/HBM costs far more than doing arithmetic**. In [Chapter 12](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md), you beat that wall by hand-writing a tiled FlashAttention algorithm.

Now ask the natural systems question: **do you have to hand-write a custom C++ or Triton kernel for every normalization, SwiGLU gate, residual add, or loss expression in your model?**

No. Consider a single gated activation with a residual skip:

```python
y = F.silu(x) * w + x
```

In eager PyTorch, Python dispatches **four separate kernels** (`sigmoid(x)` → `x * sig` → `* w` → `+ x`), allocating temporary tensors and pushing bytes back and forth across memory between every step. Wrapping that function in `@torch.compile` lets PyTorch see the entire expression at once and fuse it into **one native pass** (OpenMP C++ on CPU, Triton on GPU) — without changing your model code:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)

def gated_residual(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.silu(x) * w + x

compiled_fn = torch.compile(gated_residual)

x = torch.randn(64, 128, requires_grad=True)
w = torch.randn(64, 128, requires_grad=True)

# First call pays one-time JIT compilation cost; subsequent calls hit cached machine code
y_eager = gated_residual(x, w)
y_comp  = compiled_fn(x, w)
print("Forward matches eager:", torch.allclose(y_eager, y_comp, atol=1e-5))  # True

# Autograd backward is compiled too (via AOTAutograd):
y_comp.sum().backward()
print("x.grad shape & finite:", tuple(x.grad.shape), bool(torch.isfinite(x.grad).all()))
# (64, 128) True
```

Notice that last line: `torch.compile` does not only compile your forward pass — it compiles the **backward pass** as well. To debug it effectively when speedups vanish or compiles spike, you need one clear mental model of what happens inside those four stages.

---

## Inside the four-stage `torch.compile` pipeline

Why was compiling PyTorch so hard for years? **Python's dynamic freedom broke traditional ahead-of-time static compilers**: any function can mutate types, change tensor shapes, or branch on runtime values, so a static compiler cannot safely fuse kernels without banning half of Python. **TorchDynamo solves this with runtime Guards** — it lazily assumes the shapes, dtypes, and control flow it observes on call 1 are static to unlock full **TorchInductor** kernel fusion, and falls back or recompiles *only* when Python dynamism violates a guard.

When you call a `@torch.compile`-wrapped function for the first time, PyTorch runs your Python bytecode through this four-stage compiler pipeline:

```text
Imperative Python bytecode
  │
  ▼  1. TorchDynamo   (PEP 523 frame hook: captures tensor ops + inserts runtime Guards;
  │                    splits cleanly at Graph Breaks on unsupported Python)
  ▼  2. FX Graph      (pure functional DAG of PyTorch ops — no Python loops/dispatch)
  │
  ▼  3. AOTAutograd   (Ahead-Of-Time traces joint Forward + Backward FX graphs;
  │                    runs min-cut partitioning to save minimal activations)
  ▼  4. TorchInductor (loop-level IR, operator fusion, buffer reuse, autotuning
                       → emits OpenMP C++ on CPU or Triton kernels on GPU)
```

Each stage has one crisp responsibility:

1. **TorchDynamo (Graph Acquisition):** Hooks into CPython's frame evaluator (`PEP 523`) and symbolically executes Python bytecode. Pure tensor operations get recorded into an **FX Graph**, alongside a compact list of **guards** (cheap runtime checks like *"is `x` still `float32`, contiguous, 2D, on CPU?"*). Whenever Dynamo hits something it cannot safely trace (like a data-dependent Python `if`), it inserts a **graph break** and hands control back to CPython rather than crashing.
2. **FX Graph (Intermediate Representation):** A clean, inspectable dataflow graph of `placeholder` inputs, `call_function` tensor ops, and `output` nodes.
3. **AOTAutograd (Joint Forward + Backward):** Instead of waiting for `.backward()` to walk a dynamic eager DAG ([Chapter 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md)), AOTAutograd traces the forward *and* reverse-mode backward graphs ahead of time. Because it sees both passes together, its **min-cut partitioner** decides whether it is cheaper to save an intermediate tensor or recompute a cheap element-wise op (like `silu`) during backward — automating a lightweight version of [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)'s activation checkpointing!
4. **TorchInductor (Code Generation):** Lowers the FX graph to loop-level IR, fuses consecutive point-wise and reduction ops into single passes, reuses dead buffers in memory, and compiles native **OpenMP C++** (on CPU) or **Triton** (on GPU).

You can prove that this pipeline is not a black box by plugging a 4-line custom `backend` function into `torch.compile` to print the exact **FX Graph** TorchDynamo captured:

```python
import torch

def inspect_fx_backend(gm: torch.fx.GraphModule, example_inputs):
    print("Captured FX graph nodes:")
    for node in gm.graph.nodes:
        print(f"  {node.op:13s} | {node.name:10s} | target={node.target}")
    return gm.forward  # run the captured FX graph directly without Inductor

@torch.compile(backend=inspect_fx_backend)
def residual_mlp_step(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.relu(x @ w) + x

x = torch.randn(4, 8)
w = torch.randn(8, 8)
out = residual_mlp_step(x, w)
print("Output shape:", tuple(out.shape))  # (4, 8)
```

When you run that snippet, you see the exact captured DAG: two `placeholder` nodes (`L_x_`, `L_w_`), three `call_function` nodes (`matmul` → `relu` → `add`), and one `output` node. Once `residual_mlp_step` is in that pure graph form, TorchInductor can fuse the `relu` and `+ x` directly into a single pass over memory.

### Choosing a `torch.compile` mode

`torch.compile(model, mode=...)` trades **compilation time** and **memory overhead** for **runtime throughput**:

| Mode / Backend | What it does under the hood | Best for | Tradeoff |
| --- | --- | --- | --- |
| `mode="default"` | Standard TorchInductor fusion + memory planning | Most training & inference workloads (start here!) | Balanced compile time and memory |
| `mode="reduce-overhead"` | Wraps compiled GPU graphs in **CUDA Graphs** to replay kernel launches from GPU memory with near-zero Python/driver overhead | Small-batch or latency-bound GPU models where launch overhead dominates | Requires static shapes; allocates extra workspace VRAM for CUDA Graph pools |
| `mode="max-autotune"` | Benchmarks multiple candidate Triton/C++ GEMM & convolution kernel templates and picks the fastest for your exact hardware | Long training runs or serving deployments where compile time amortizes | Much slower first-call compilation (minutes on large models) |
| `backend="eager"` / `"aot_eager"` | Runs TorchDynamo (and optionally AOTAutograd) without codegen | Fast debugging of graph breaks & custom autograd functions | No kernel fusion speedup |

---

## Graph breaks: the silent fusion killer

Here is the #1 trap with `torch.compile`: **a graph break does not raise an error.** Your code keeps running and producing the exact right numbers — so everything *looks* fine, while performance quietly collapses.

What actually happens on a graph break? TorchDynamo chops your function into fragments:

```text
[Compiled Graph 1]  ──▶  Materialize tensors to RAM/HBM  ──▶  CPython fallback  ──▶  [Compiled Graph 2]
```

Every graph break pays two penalties:
1. **Lost fusion across the boundary:** any intermediate tensor live across the break must be written to main memory before entering CPython and read back in the next subgraph.
2. **Extra Python dispatch & guard checks** on every fragment transition.

### Four classic graph-break causes (and their fixes)

| Culprit | Why Dynamo must break | Drop-in graph-friendly fix |
| --- | --- | --- |
| **Data-dependent Python branch** (`if x.sum() > 0:`) | Python `if` needs a concrete boolean at trace time, which depends on tensor values | Replace with branchless `torch.where(x.sum() > 0, branch_a, branch_b)` |
| **Host scalar sync** (`val = x.mean().item()`) | Pulls a tensor value out into a Python `float` (and stalls GPU queues — [Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)!) | Keep `x.mean()` as a 0-D tensor inside compiled code; call `.item()` only outside for logging |
| **Python side effects** (`print(x.shape)`, mutating external lists/dicts) | I/O and arbitrary Python state cannot be replayed inside compiled C++/Triton | Remove `print`/logging from the compiled hot path |
| **Untraceable external / NumPy ops** (`np.unique(x.detach().numpy())`, SciPy) | Data-dependent output shapes or non-PyTorch C extensions cannot be lowered to Inductor | Replace with native PyTorch ops (`torch.unique`, `torch.linalg`, etc.) |

### Diagnosing breaks live with `torch._dynamo.explain` and `fullgraph=True`

Never guess whether your model has graph breaks — **audit it directly** with `torch._dynamo.explain`, and lock down critical modules with `fullgraph=True` so any future graph break fails loudly in tests:

```python
import numpy as np
import torch
import torch._dynamo as dynamo

x = torch.randn(16)

# 1. Clean branchless function -> 1 unbroken graph, 0 breaks
def clean_fn(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x.sum() > 0, x * 2.0, x + 1.0)

# 2. Data-dependent Python `if` -> graph break!
def branch_break_fn(x: torch.Tensor) -> torch.Tensor:
    if x.sum() > 0:
        return x * 2.0
    return x + 1.0

# 3. `.item()` scalar extraction -> graph break!
def item_break_fn(x: torch.Tensor) -> torch.Tensor:
    y = x * 2.0
    mean_val = y.mean().item()
    return y + mean_val

# 4. Python `print` side effect -> graph break!
def print_break_fn(x: torch.Tensor) -> torch.Tensor:
    y = x * 2.0
    print("shape:", y.shape)
    return y + 1.0

# 5. Untraceable NumPy interop (data-dependent unique count) -> graph break!
def numpy_break_fn(x: torch.Tensor) -> torch.Tensor:
    y = x * 2.0
    uniq = np.unique(y.detach().numpy())
    return y + float(uniq.size)

for name, fn in [
    ("clean_fn", clean_fn),
    ("branch_break_fn", branch_break_fn),
    ("item_break_fn", item_break_fn),
    ("print_break_fn", print_break_fn),
    ("numpy_break_fn", numpy_break_fn),
]:
    exp = dynamo.explain(fn)(x)
    print(f"{name:16s} -> graphs={exp.graph_count}, breaks={exp.graph_break_count}")

# Enforce zero graph breaks in CI/tests with fullgraph=True:
compiled_clean = torch.compile(clean_fn, fullgraph=True)
assert torch.allclose(compiled_clean(x), clean_fn(x))

try:
    torch.compile(branch_break_fn, fullgraph=True)(x)
except dynamo.exc.Unsupported as err:
    print("fullgraph=True caught break:", type(err).__name__)
```

Look how clean that workflow is:
- `clean_fn` compiles into **`graphs=1, breaks=0`** and passes `fullgraph=True`.
- Every single one of the four anti-patterns splits into **`graphs=2, breaks=1`**, and `fullgraph=True` turns silent performance decay into an immediate `Unsupported` exception.

> [!note]- Unfold: What about simple NumPy ufuncs or `capture_scalar_outputs`?
> Modern PyTorch 2.x can actually trace simple NumPy element-wise calls (like `np.sin(x.detach().numpy())`) by translating them into PyTorch ops, and setting `torch._dynamo.config.capture_scalar_outputs = True` allows tracing `.item()` as a symbolic scalar. Even so, keeping pure PyTorch tensor operations inside compiled hot loops is cleaner, avoids subtle NumPy CPU-transfer bugs on GPUs, and prevents host-synchronization stalls.

---

## Guards, dynamic shapes, and recompilation thrashing

Remember from the pipeline diagram that every compiled FX graph is protected by **guards** — lightweight assumptions recorded at trace time (tensor shapes, strides, dtypes, devices, `requires_grad`, Python constants).

If the next call satisfies all guards, PyTorch skips Python completely and launches the compiled code. **If any guard fails** — for example, a variable-length batch arrives with a new sequence length `T` or batch size `B` — TorchDynamo must **re-trace and recompile** a new variant.

PyTorch 2.x gives you three `dynamic` policies for tensor shapes:

1. **`dynamic=False` (strictly static):** Every distinct shape compiles a fresh static graph. Great for fixed-shape benchmarks, terrible for variable sequence lengths (recompiles on every new length until it hits `torch._dynamo.config.cache_size_limit`, default `8`, and then **gives up and falls back to eager execution** — called **recompilation thrashing**!).
2. **`dynamic=None` (the default — automatic dynamic shapes):** Specializes statically on the *first* call (fastest if shapes never change). The moment a dimension changes on a later call, Dynamo automatically re-compiles that changing axis as a symbolic integer (**`SymInt`**), so all future sizes on that axis hit the cached graph with **zero further recompiles**.
3. **`dynamic=True` (symbolic from call 1):** Treats tensor dimensions as symbolic immediately on the very first call — paying only **1 compile total** even when batch size or sequence length varies from step 1 (ideal for LLM serving or uneven micro-batch accumulation!).

Verify all three policies live using a counting backend across five calls with batch sizes `(4, 4, 10, 16, 25)`:

```python
import torch
import torch._dynamo as dynamo

w = torch.randn(8, 8)

def count_compiles(setting) -> int:
    dynamo.reset()  # clear Dynamo cache between experiments
    compile_count = 0

    def counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return gm.forward

    @torch.compile(backend=counting_backend, dynamic=setting)
    def step(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ weight) + x

    for B in (4, 4, 10, 16, 25):
        _ = step(torch.randn(B, 8), w)
    return compile_count

for setting in (False, None, True):
    n = count_compiles(setting)
    print(f"dynamic={str(setting):5s} -> total compiles across B=(4,4,10,16,25): {n}")
# dynamic=False -> total compiles across B=(4,4,10,16,25): 4
# dynamic=None  -> total compiles across B=(4,4,10,16,25): 2
# dynamic=True  -> total compiles across B=(4,4,10,16,25): 1
```

Look at those exact numbers:
- `dynamic=False`: **`4` compiles** (one each for `B=4, 10, 16, 25`, hitting cache only on the repeated `B=4`).
- `dynamic=None`: **`2` compiles** (`B=4` static, then one `SymInt` recompile at `B=10` that handles `B=16` and `B=25` for free).
- `dynamic=True`: **`1` compile** from the very first call!

*(Need even finer control? Call `torch._dynamo.mark_dynamic(x, dim=1)` on an input tensor before calling the compiled model to mark only the sequence axis dynamic while keeping the hidden dimension `D` statically specialized for optimal GEMM tiling.)*

---

## Measure before optimizing: `torch.profiler`

Compiling the wrong function is the fastest way to waste an afternoon. Suppose your training loop spends 60% of wall-clock time waiting on a single-worker `DataLoader` ([Chapter 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md)) or stalling on `.item()` syncs ([Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)) — compiling your model won't touch that bottleneck.

**`torch.profiler.profile`** records operator-level CPU (and CUDA) timings, call counts, tensor shapes, and live memory allocations. The two rules for reading a profiler table accurately are:

1. **Label logical phases with `record_function("...")`** so you can immediately separate `"data_prep"`, `"model_forward"`, `"loss_backward"`, and `"optimizer_step"`.
2. **Distinguish `Self` time from `Total` time (and `Self Mem` from `Total Mem`):**
   - **`CPU total`** (inclusive) = time inside this block **plus** all child ops it called. Great for high-level budget breakdown (`forward` vs `backward`).
   - **`Self CPU`** (exclusive) = time spent **directly inside this op alone**, excluding child ops. **Always sort by `self_cpu_time_total` (or `self_cuda_time_total` on GPU)** when hunting for the actual hot kernels!

Run a complete forward + backward + `AdamW` step under `torch.profiler.profile` with memory tracking enabled:

```python
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

torch.manual_seed(0)

model = nn.Sequential(
    nn.Linear(256, 512),
    nn.GELU(),
    nn.Linear(512, 256),
)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randn(64, 256)

# Warm up once before profiling so one-time lazy setup does not skew timings
out = model(x)
out.pow(2).mean().backward()
opt.step()
opt.zero_grad(set_to_none=True)

with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("phase:forward"):
        out = model(x)
    with record_function("phase:backward"):
        loss = out.pow(2).mean()
        loss.backward()
    with record_function("phase:optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)

print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))
```

When reading the table printed above, watch two things immediately:
- High-level `record_function` scopes like `phase:forward` and `phase:backward` show large **`CPU total`** (because they encompass all linear/GELU/autograd ops inside them), while actual compute primitives like `aten::addmm` (matrix multiply + bias), `aten::mm`, and `aten::gelu` show large **`Self CPU`** (the real arithmetic work!).
- **`CPU Mem`** shows total bytes allocated inside a scope (including children), whereas **`Self CPU Mem`** pinpoints which exact op allocated the buffers (e.g., `aten::addmm` allocating `(64, 512)` activations).

> [!tip]- Unfold: Production GPU profiling (`schedule` & Chrome/Perfetto traces)
> Never wrap an entire 1,000-step training run inside `with profile(...)` — the trace file will explode to gigabytes and profiling overhead will distort timings. Instead, pass a **`schedule`** so the profiler skips warmup/compile steps and captures just 2–3 steady-state iterations, then open the exported JSON in `chrome://tracing` or [Perfetto UI](https://ui.perfetto.dev):
>
> ```python
> # Pattern for multi-step training loops (add ProfilerActivity.CUDA on NVIDIA GPUs):
> # sched = torch.profiler.schedule(wait=1, warmup=2, active=3, repeat=1)
> # with profile(
> #     activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
> #     schedule=sched,
> #     on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
> #     record_shapes=True,
> #     profile_memory=True,
> # ) as prof:
> #     for step, batch in enumerate(loader):
> #         train_step(batch)
> #         prof.step()  # advances wait -> warmup -> active
> ```
>
> On a GPU timeline in Perfetto, healthy training shows a **solid, gap-free strip of GPU kernels**. Giant white gaps between GPU kernels usually point to one of three root causes you already know how to fix: (1) CPU data-loading starvation ([Chapter 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md)), (2) host-synchronization stalls from `.item()` / `.cpu()` inside the step ([Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)), or (3) excessive Python dispatch / graph breaks (fixed by `torch.compile`!).

---

## Common pitfalls

1. **Benchmarking the very first call to a compiled function:** Call #1 includes TorchDynamo tracing, AOTAutograd, and C++/Triton compilation — it is *always* much slower than eager. Run 2–3 warmup iterations (plus `synchronize()` on GPU/MPS) before timing.
2. **Calling `torch.compile(model)` *inside* the training loop:** Creating a new compiled wrapper every step throws away the cache and recompiles on every iteration. Compile the model **once** before the loop.
3. **Ignoring silent graph breaks:** Never assume `@torch.compile` fused your whole forward pass. Run `torch._dynamo.explain` once on every new module, or assert zero breaks with `fullgraph=True` in unit tests.
4. **Recompilation thrashing on variable sequence lengths:** Feeding dozens of unpadded lengths (`T = 17, 23, 31, 45, ...`) with `dynamic=False` blows past `cache_size_limit` and silently drops back to eager. Use `dynamic=True` (or `mark_dynamic`) or bucketed sequence lengths.
5. **Confusing `Total` time with `Self` time in `torch.profiler`:** Optimizing a wrapper function with high `CPU total` and near-zero `Self CPU` misses the real culprit — sort by `self_cpu_time_total` (or `self_cuda_time_total`) to find the actual leaf kernels burning cycles.

---

## Check your understanding

Predict each answer on paper before unfolding the reveal.

> [!question] Exercise 1 — Spot and fix the graph breaks
> Look at this function:
> ```python
> def tricky_step(x: torch.Tensor) -> torch.Tensor:
>     h = F.silu(x)
>     if h.mean().item() > 0.0:
>         return h * 2.0
>     else:
>         return h * 0.5
> ```
> 1. Why will `torch.compile(tricky_step, fullgraph=True)` fail? Name **both** graph-break triggers on the `if` line.
> 2. Rewrite `tricky_step` in 2 lines so `torch._dynamo.explain` reports **`graphs=1, breaks=0`** and `fullgraph=True` succeeds.

> [!example]- Reveal answer
> 1. Two triggers sit on the same line: **`h.mean().item()`** extracts a Python scalar from a tensor (also causing a GPU host sync!), and **`if ... > 0.0:`** performs data-dependent Python control flow that cannot be represented in a static FX branch.
> 2. Keep the comparison as a 0-D boolean tensor and select branchlessly with `torch.where`:
>    ```python
>    import torch
>    import torch.nn.functional as F
>
>    def clean_step(x: torch.Tensor) -> torch.Tensor:
>        h = F.silu(x)
>        return torch.where(h.mean() > 0.0, h * 2.0, h * 0.5)
>
>    x = torch.randn(16)
>    exp = torch._dynamo.explain(clean_step)(x)
>    assert exp.graph_count == 1 and exp.graph_break_count == 0
>    assert torch.allclose(torch.compile(clean_step, fullgraph=True)(x), clean_step(x))
>    print("Verified: 1 graph, 0 breaks!")
>    ```

> [!question] Exercise 2 — Predict guard recompilations
> A compiled function `f(x)` receives five inputs in sequence with shapes `(1, 16, 64)`, `(1, 16, 64)`, `(1, 32, 64)`, `(1, 48, 64)`, `(1, 64, 64)`. Predict the total number of compilations under:
> 1. `dynamic=False`
> 2. `dynamic=None` (default)
> 3. `dynamic=True`

> [!example]- Reveal answer
> 1. **`dynamic=False` → 4 compiles:** compiles static graphs for `T=16`, hits the guard cache on the second `T=16`, then recompiles fresh static graphs for `T=32`, `T=48`, and `T=64`.
> 2. **`dynamic=None` → 2 compiles:** compiles a static graph for `T=16` (reused on the second `T=16`), then on the guard miss at `T=32` automatically generalizes `dim=1` to a symbolic `SymInt` — so `T=48` and `T=64` hit the cached dynamic graph with zero additional compiles.
> 3. **`dynamic=True` → 1 compile:** marks dimensions symbolic on the very first call (`T=16`), so all four remaining calls hit that single compiled graph.

> [!question] Exercise 3 — Reading `Self` vs `Total` in `torch.profiler`
> Your profiler table shows:
> - `phase:attention`: `CPU total = 42.0 ms`, `Self CPU = 1.1 ms`
> - `aten::bmm`: `CPU total = 34.5 ms`, `Self CPU = 34.5 ms`
> - `aten::softmax`: `CPU total = 6.4 ms`, `Self CPU = 6.4 ms`
>
> Where is the actual compute time being spent, and why is `phase:attention`'s `Self CPU` only `1.1 ms`?

> [!example]- Reveal answer
> The real compute is inside **`aten::bmm` (34.5 ms)** and **`aten::softmax` (6.4 ms)**. `phase:attention`'s `CPU total` (`42.0 ms`) includes all child ops it dispatched (`34.5 + 6.4 + 1.1 = 42.0 ms`), whereas its `Self CPU` (`1.1 ms`) measures only the Python/dispatch wrapper overhead *outside* those child kernels. Optimizing the wrapper can save at most `1.1 ms`; real speedups must target the `bmm` + `softmax` kernels (for example, using fused `F.scaled_dot_product_attention` or lower-precision `bfloat16` GEMMs!).

> [!question] Exercise 4 — Compiler fusion vs algorithmic change
> Explain why `@torch.compile` gives huge speedups on a long chain of element-wise ops (`RMSNorm` + `SwiGLU` + residual add), yet **cannot** turn a naive eager $O(T^2)$ attention matrix multiply into FlashAttention's $O(T)$ memory footprint on its own without an algorithmic kernel like `F.scaled_dot_product_attention`.

> [!example]- Reveal answer
> TorchInductor excels at **point-wise and reduction fusion** (fusing `rsqrt`, multiplies, `silu`, and adds into one loop so intermediates stay in registers/SRAM). Turning standard attention into FlashAttention is not just local loop fusion — it requires restructuring two dependent matrix multiplications (`Q @ K^T` and `P @ V`) around a **tiled online safe softmax** recurrence (`m`, `l`, `acc`, $\alpha = \exp(m - m_{\text{new}})$) in GPU shared memory ([Chapter 12](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md)). That is why modern PyTorch stacks **compose both**: use `F.scaled_dot_product_attention` for the hardware-tiled attention kernel, and wrap the surrounding Transformer block in `torch.compile` to fuse norms, RoPE, projections, and SwiGLU!

---

## Key takeaways

> [!summary] Mental model capsule
> - **`torch.compile` recovers compiler visibility without sacrificing eager Python:** **TorchDynamo** captures bytecode into an **FX Graph** behind runtime guards, **AOTAutograd** jointly traces and partitions forward + backward, and **TorchInductor** emits fused C++ or Triton kernels.
> - **Audit graph breaks explicitly:** graph breaks fail *silently* and destroy fusion across the boundary. Use `torch._dynamo.explain` to inspect breaks and `fullgraph=True` to enforce unbroken graphs in tests.
> - **Control dynamic shapes deliberately:** `dynamic=None` auto-generalizes after the first guard miss; `dynamic=True` (or `mark_dynamic`) avoids even that recompile when batch or sequence lengths vary from step 1.
> - **Profile before optimizing:** wrap logical stages in `record_function`, warm up first, and sort by **`Self` time / `Self` memory** so you fix the real bottleneck rather than a harmless wrapper.

---

[← Previous: 12. Online Softmax and Tiled FlashAttention](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md) · [↑ Course Roadmap](index.md) · [Next: 14. PyTorch Architecture, the Dispatcher, and Production Debugging →](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md)
