---
title: "09. Devices, Accelerators, and Asynchronous Execution"
aliases:
  - Devices, Accelerators, and Asynchronous Execution
  - Devices and Asynchronous Execution
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - devices
  - cuda
  - mps
  - async-execution
description: Master physical device memory spaces (CPU, CUDA, Apple Silicon MPS), device-agnostic tensor code, pinned non-blocking transfers, asynchronous kernel queues, accurate synchronization timing, and allocator myths.
publish: true
---

> [!abstract] Central idea
> **A `torch.device` is a physical memory space, and accelerator kernels run asynchronously behind Python.** Tensors on different devices cannot interact directly, Python returns as soon as a kernel is *enqueued* (not finished), and every hidden host synchronization — like `.item()` inside a hot loop — stalls the entire accelerator pipeline.
>
> **You will be able to:** write clean device-agnostic PyTorch code (`cpu`, `cuda`, Apple Silicon `mps`), avoid the tensor-vs-module `.to(device)` trap, overlap host-to-device transfers with `pin_memory=True` + `non_blocking=True`, time accelerator workloads accurately with `synchronize()`, eliminate `.item()` pipeline bubbles, and debunk `empty_cache()` myths.

## Why this matters

Every chapter from [Chapter 01](01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md) through [Chapter 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md) ran on the CPU. In real deep learning, however, matrix multiplications run orders of magnitude faster on massively parallel accelerators — NVIDIA GPUs (`cuda`) or Apple Silicon GPUs (`mps`).

Moving a working training loop onto an accelerator looks deceptively simple: call `.to(device)` on your model and batches. Yet three subtle hardware realities routinely trip up practitioners:

1. **Disjoint physical memory spaces:** A tensor in CPU RAM and a tensor in GPU VRAM cannot be added together; one must be copied across the bus first.
2. **Asynchronous execution:** Python does not wait for the GPU to finish a matrix multiplication before advancing to the next line. Naive `time.perf_counter()` timers lie by 100×, and innocent-looking `.item()` calls silently destroy throughput.
3. **Caching allocators:** GPU memory managers recycle freed blocks internally rather than returning them to the operating system — which makes `empty_cache()` one of the most misunderstood calls in PyTorch.

Once you hold the right hardware mental model, every device error, timing bug, and throughput stall becomes immediately obvious.

## Physical memory spaces: `cpu`, `cuda`, and `mps`

In [Chapter 02](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md), you saw that every `torch.Tensor` is a lightweight metadata header pointing into a flat `UntypedStorage` buffer. The `.device` attribute records **which hardware memory space** owns that buffer:

| Device string | Hardware | Memory architecture | Availability check |
| --- | --- | --- | --- |
| `"cpu"` | Host CPU | System RAM | Always available |
| `"cuda"` / `"cuda:0"` | NVIDIA GPU (or AMD ROCm via HIP) | Discrete high-bandwidth VRAM over PCIe / NVLink | `torch.cuda.is_available()` |
| `"mps"` / `"mps:0"` | Apple Silicon GPU (M-series) | Unified memory shared with CPU (still a distinct PyTorch device!) | `torch.backends.mps.is_available()` |

```text
Host (CPU RAM)                        Accelerator (CUDA VRAM / MPS)
┌──────────────────────────┐          ┌──────────────────────────────┐
│  x_cpu: UntypedStorage   │ ──.to()─▶│  x_dev: UntypedStorage       │
│  Python interpreter      │   copy   │  Parallel compute cores      │
│  DataLoader workers      │ ◀──.cpu()│  Kernel command queue        │
└──────────────────────────┘          └──────────────────────────────┘
```

Even on Apple Silicon — where CPU and GPU share physical unified RAM — PyTorch still treats `"cpu"` and `"mps"` as separate device spaces so the programming model stays identical across laptops and multi-GPU servers.

### A clean device-selection helper

Write one helper at the top of your training script instead of scattering `"cuda"` strings throughout your codebase:

```python
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_device()
print("Selected device:", device)
print("CUDA available :", torch.cuda.is_available())
print("MPS available  :", torch.backends.mps.is_available())
```

Two tensors involved in the same operation **must live on the same device**. Mixing them raises an immediate `RuntimeError`:

```python
import torch

a_cpu = torch.ones(4)
dev = torch.device("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available()
                   else "cpu")

if dev.type != "cpu":
    b_dev = torch.ones(4, device=dev)
    try:
        _ = a_cpu + b_dev
    except RuntimeError as exc:
        print("Cross-device error:", str(exc).splitlines()[0])
else:
    print("Running on CPU-only machine; cross-device mismatch occurs whenever cpu meets cuda/mps.")
```

## The `.to(device)` asymmetry: `Tensor` vs `nn.Module`

This is one of the most common silent bugs in PyTorch: **`.to(device)` does NOT behave the same way on a `Tensor` and an `nn.Module`!**

| Object | What `obj.to(device)` does | Must you reassign `obj = obj.to(device)`? |
| --- | --- | --- |
| `torch.Tensor` | **Out-of-place:** allocates a new tensor on `device` (or returns `self` if already on `device` and same `dtype`) | **YES!** Writing `x.to(device)` alone leaves `x` on the old device. |
| `nn.Module` | **In-place:** recursively moves every registered `Parameter` and buffer to `device`, and returns `self` for chaining | **No** (though `model = model.to(device)` is idiomatic and harmless). |

Why does this asymmetry exist? A `Tensor`'s `UntypedStorage` pointer belongs to one fixed physical memory allocator — you cannot mutate a CPU RAM pointer into GPU VRAM, so `Tensor.to(device)` must allocate and return a new tensor on the target device. An `nn.Module`, by contrast, is a Python container registry ([Chapter 05](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md)) that walks its module tree in place, moving each tensor and rebinding its `_parameters` and `_buffers` references to the new device storage.

Verify both behaviors directly:

```python
import torch
import torch.nn as nn

target = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

# 1. Tensor.to() is OUT-OF-PLACE (returns a new tensor when device changes)
x = torch.randn(2, 3)
x.to(target)                         # BUG if target != cpu: return value discarded!
x_moved = x.to(target)               # RIGHT: bind the returned tensor

# 2. nn.Module.to() mutates registered parameters & buffers IN-PLACE
model = nn.Linear(3, 2)
model.to(target)                     # moves model.weight and model.bias in-place

print("target         :", target)
print("x.device       :", x.device)
print("x_moved.device :", x_moved.device)
print("weight.device  :", model.weight.device)
```

> [!warning] Never forget `register_buffer` for non-trainable constants
> As you saw in [Chapter 05](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md), a plain tensor attribute like `self.mask = torch.tril(...)` is **invisible** to `model.to(device)`! When you move the model to `cuda` or `mps`, `self.mask` stays stranded on `cpu` and crashes your first forward pass. Always register persistent or non-persistent tensor constants with `self.register_buffer("mask", tensor)`.

## Writing device-agnostic code

A well-written function or `nn.Module.forward` should **never** hardcode `"cpu"`, `"cuda"`, or `"mps"`. Whenever your function creates an auxiliary tensor — position indices, masks, running accumulators, or noise — anchor it directly to the input tensor's `.device` (and usually `.dtype`):

| Fragile (hardcodes CPU!) | Device-agnostic (works everywhere) |
| --- | --- |
| `torch.arange(n)` | `torch.arange(n, device=x.device)` |
| `torch.zeros(x.shape)` | `torch.zeros_like(x)` |
| `torch.full((B, T), -1e9)` | `torch.full((B, T), -1e9, device=x.device, dtype=x.dtype)` |
| `torch.eye(d)` | `torch.eye(d, device=x.device, dtype=x.dtype)` |
| `torch.tensor([1.0, 2.0])` | `x.new_tensor([1.0, 2.0])` (inherits both `device` and `dtype`) |

Here is a clean, completely device-agnostic causal masking helper that works identically on CPU, CUDA, and MPS without a single device branch:

```python
import torch


def apply_causal_mask(scores: torch.Tensor) -> torch.Tensor:
    """Mask future positions (col > row) using purely device-agnostic ops."""
    T = scores.shape[-1]
    idx = torch.arange(T, device=scores.device)       # inherits scores.device!
    future = idx[None, :] > idx[:, None]              # (T, T) bool on same device
    return scores.masked_fill(future, float("-inf"))


dev = torch.device("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available()
                   else "cpu")

scores = torch.zeros(2, 4, 4, device=dev)
masked = apply_causal_mask(scores)
print("masked.device:", masked.device, "| shape:", tuple(masked.shape))
print("row 1 finite count:", torch.isfinite(masked[0, 1]).sum().item())  # 2 (cols 0 and 1)
```

Notice the habit: `torch.arange(T, device=scores.device)`. You will use this exact pattern in every attention and positional-encoding module from here on.

## Pinned host memory and `non_blocking=True` transfers

In [Chapter 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md), we introduced `DataLoader(..., pin_memory=True)` as a performance hook. Now you can see the physical hardware mechanism behind it.

By default, CPU tensors live in **pageable memory**: the operating system is allowed to move or swap those memory pages at any time. A discrete GPU's **DMA (Direct Memory Access)** engine cannot safely read pageable RAM directly, so a plain `x.to("cuda")` must do **two** copies:

```text
Pageable RAM (pin_memory=False):
  [Pageable CPU RAM] ──CPU copy──▶ [Temp Pinned Staging Buffer] ──DMA──▶ [GPU VRAM]
  (CPU blocks until copy finishes)

Pinned RAM (pin_memory=True) + non_blocking=True:
  [Pinned CPU RAM] ──────────────────────DMA──────────────────────────▶ [GPU VRAM]
  (Python returns immediately; DMA overlaps with GPU compute!)
```

When you pair **both** pieces together — `pin_memory=True` on the `DataLoader` AND `non_blocking=True` on `.to(device)` — PyTorch can fire the DMA transfer asynchronously and return control to Python immediately:

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
use_pin = device.type == "cuda"   # pinned DMA staging is specifically a CUDA speedup

ds = TensorDataset(torch.randn(32, 16), torch.randint(0, 4, (32,)))
loader = DataLoader(ds, batch_size=8, pin_memory=use_pin)

for xb, yb in loader:
    # non_blocking=True is always safe (no-op on CPU/MPS, async DMA on pinned CUDA tensors)
    xb = xb.to(device, non_blocking=True)
    yb = yb.to(device, non_blocking=True)
    break

print("Batch device:", xb.device, "| pin_memory enabled:", use_pin)
```

> [!tip] Two rules for `pin_memory` and `non_blocking`
> 1. **Never pin huge datasets manually in RAM:** Pinned memory cannot be paged out by the OS. Over-allocating pinned RAM starves the OS and degrades system stability. Let `DataLoader(pin_memory=True)` pin only the small prefetched batch queue.
> 2. **`non_blocking=True` without `pin_memory=True` falls back to synchronous copies on CUDA:** Both flags work as a pair. And never mutate a CPU tensor in-place immediately after kicking off a `non_blocking=True` copy from it — wait until the transfer completes.

## Asynchronous execution and kernel queues

Here is the single most important systems mental model of this chapter:

**Calling a PyTorch op on an accelerator does NOT execute the math right then. It enqueues a kernel launch onto a hardware command queue and returns immediately to Python.**

```text
CPU / Python thread:
  [enqueue matmul 1] [enqueue relu] [enqueue matmul 2] [Python moves on...]
          │                 │               │
          ▼                 ▼               ▼
Accelerator Queue (FIFO stream):
  ┌───────────────────┬────────┬───────────────────┐
  │     matmul 1      │  relu  │     matmul 2      │   <-- hardware executes asynchronously
  └───────────────────┴────────┴───────────────────┘
```

PyTorch maintains **in-order semantics** on the default stream: `relu` is guaranteed to see the finished output of `matmul 1`, and `matmul 2` is guaranteed to wait for `relu`. From a mathematical correctness standpoint, everything behaves as if it ran sequentially.

From a **timing and performance** standpoint, however, asynchronous execution changes two huge things:

### 1. Why naive `time.perf_counter()` lies on GPUs

If you wrap a GPU matmul in `t0 = time.perf_counter(); y = a @ b; t1 = time.perf_counter()`, `t1 - t0` measures only **how long Python took to push the kernel onto the queue** (a few microseconds!), while the GPU is still chewing through the matrix multiplication in the background!

To measure **real execution time**, you must:
1. Run a few **warmup** iterations (to initialize allocator pools and lazy kernel caches).
2. Call a **device synchronization barrier** (`torch.cuda.synchronize()` or `torch.mps.synchronize()`) **before** starting the timer AND **before** stopping the timer.

```python
import time
import torch


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark_matmul(device: torch.device, size: int = 512, iters: int = 10) -> tuple[float, float]:
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # Warmup: exclude first-launch kernel compilation / allocator warm-up
    for _ in range(3):
        _ = a @ b
    sync_device(device)

    # Naive timing (no sync after loop — measures queue dispatch on accelerators!)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    naive_ms = (time.perf_counter() - t0) * 1000 / iters
    sync_device(device)

    # Accurate timing (sync before start AND before stop)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    sync_device(device)
    true_ms = (time.perf_counter() - t0) * 1000 / iters
    return naive_ms, true_ms


cpu_naive, cpu_true = benchmark_matmul(torch.device("cpu"), size=256, iters=5)
print(f"CPU (synchronous): naive={cpu_naive:.3f} ms | synced={cpu_true:.3f} ms")

accel = (torch.device("cuda") if torch.cuda.is_available()
         else torch.device("mps") if torch.backends.mps.is_available()
         else None)
if accel is not None:
    acc_naive, acc_true = benchmark_matmul(accel, size=512, iters=10)
    print(f"{accel.type.upper()} (async)    : naive={acc_naive:.3f} ms | synced={acc_true:.3f} ms")
```

On a CPU, execution is synchronous so `naive` and `synced` match closely. On CUDA or MPS, `naive` can look deceptively tiny because Python finished enqueuing before the GPU finished computing!

> [!note]- CUDA Events for sub-microsecond GPU timing
> On NVIDIA GPUs, PyTorch also provides hardware-timestamped `torch.cuda.Event(enable_timing=True)` markers (`start.record()`, `end.record()`, `torch.cuda.synchronize()`, `start.elapsed_time(end)`). Events record timestamps directly on the GPU stream, removing even CPU-side wall-clock jitter.

### 2. Host-sync pipeline stalls (the `.item()` trap)

Asynchronous queuing is *why* GPUs stay 100% busy: Python sprints ahead enqueuing kernels for step $t+1$ while the GPU executes step $t$.

Now look at what happens when you call **any operation that forces the CPU to read a concrete scalar value back from the accelerator** inside your hot training loop:

- `loss.item()` on every single step
- `print(loss)` or logging `float(loss)`
- Data-dependent Python branching: `if loss > 10.0:` or `if (x > 0).any():`
- Moving tensors mid-step with `.cpu()` or `.numpy()`

The CPU **cannot** return a Python `float` or evaluate an `if` branch until the accelerator finishes *every single kernel queued ahead of that tensor* and copies the result back across the bus. That creates a hard **synchronization bubble**:

```text
Smooth pipelining (sync only every N steps):
  CPU: [step 1][step 2][step 3][step 4]
  GPU:   [===step 1===][===step 2===][===step 3===][===step 4===]   (100% utilized)

Sync bubble on every step (loss.item() inside loop):
  CPU: [step 1]──WAIT──[log][step 2]──WAIT──[log][step 3]──WAIT──
  GPU:   [===step 1===] idle  [===step 2===] idle  [===step 3===]   (stalls every step!)
```

**The clean fix:** Accumulate logging metrics as **on-device 0D tensors** (`running_loss += loss.detach()`) and call `.item()` only once every `log_every` steps (or once per epoch)!

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(9)
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.1)

# Accumulate loss on-device without forcing a host sync every iteration
running_loss = torch.zeros((), device=device)
log_every = 10

for step in range(1, 21):
    x = torch.randn(32, 16, device=device)
    y = torch.randint(0, 4, (32,), device=device)

    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()

    # .detach() drops the autograd graph (Ch 04) AND stays on-device (zero host sync!)
    running_loss += loss.detach()

    if step % log_every == 0:
        # Only ONE host sync every 10 steps!
        avg_loss = (running_loss / log_every).item()
        print(f"step {step:2d} | avg_loss={avg_loss:.4f}")
        running_loss.zero_()
```

Notice how [Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md) and Chapter 09 fit together cleanly here:
- `loss.detach()` prevents retaining the autograd graph in RAM (stopping the Ch 04 memory leak).
- Keeping `running_loss` on `device` prevents a host-sync bubble on every step (fixing the Ch 09 pipeline stall).
- Calling `.item()` only on logging boundaries gives you the best of both worlds!

## The caching allocator and `empty_cache()` myths

When a tensor on `cuda` (or `mps`) goes out of scope in Python, PyTorch's **caching allocator** marks that memory block as **free for future PyTorch tensors**, but does **not** immediately call the slow OS/driver `cudaFree` to return it to the operating system.

Why? Because allocating raw GPU memory from the driver is slow and triggers global device synchronization. Keeping a private pool of reserved blocks lets PyTorch satisfy `torch.empty(...)` in nanoseconds.

This creates a famous diagnostic trap:

- **Allocated memory** (`torch.cuda.memory_allocated()` / `torch.mps.current_allocated_memory()`): bytes actively held by live PyTorch tensors.
- **Reserved memory** (`torch.cuda.memory_reserved()` / `torch.mps.driver_allocated_memory()`): total pool held from the OS/driver (allocated + cached free blocks).

External tools like `nvidia-smi` show **reserved** memory, NOT allocated memory — so even after `del big_tensor`, `nvidia-smi` still looks full!

> [!warning] Myth: "Calling `torch.cuda.empty_cache()` every step prevents Out-Of-Memory (OOM) errors"
> **False — and actively harmful to speed!**
> 1. `empty_cache()` **never** frees memory held by live Python references or retained autograd graphs. If you have a real leak (`history.append(loss)` without `.detach()`/`.item()`), `empty_cache()` does nothing.
> 2. When PyTorch genuinely needs memory for a new tensor and its cache is fragmented or short, **PyTorch already triggers cache cleanup automatically before raising OOM**.
> 3. Calling `empty_cache()` in a training loop forces expensive driver frees and re-allocations on every step, slowing training down.
>
> **When `empty_cache()` actually helps:** only when you want to release unused cached blocks back to **another separate process** sharing the same GPU (for example, between an independent training stage and a separate inference service).

Let's inspect the allocator metrics safely on whichever device is active:

```python
import torch

if torch.cuda.is_available():
    x = torch.empty(4096, 4096, device="cuda")          # 64 MB
    print("CUDA allocated (MB):", torch.cuda.memory_allocated() / 1e6)
    print("CUDA reserved  (MB):", torch.cuda.memory_reserved() / 1e6)
    del x
    print("After del — allocated (MB):", torch.cuda.memory_allocated() / 1e6)
    print("After del — reserved  (MB):", torch.cuda.memory_reserved() / 1e6)
elif torch.backends.mps.is_available():
    x = torch.empty(2048, 2048, device="mps")           # 16 MB
    print("MPS allocated (MB):", round(torch.mps.current_allocated_memory() / 1e6, 2))
    del x
    print("After del — MPS allocated (MB):", round(torch.mps.current_allocated_memory() / 1e6, 2))
else:
    x = torch.empty(2048, 2048, device="cpu")
    print("CPU tensor bytes:", x.numel() * x.element_size())
```

## Common pitfalls

1. **Ignoring the return value of `tensor.to(device)`:** `model.to(device)` mutates in place, so beginners write `xb.to(device)` and are shocked when `model(xb)` throws a CPU/GPU device mismatch error. Always bind `xb = xb.to(device)`.
2. **Creating helper tensors on CPU inside `forward()`:** Calling `torch.arange(T)` or `torch.zeros(B, T)` without `device=x.device` works during CPU unit tests and crashes the instant you deploy to a GPU.
3. **Timing GPU code without `synchronize()`:** Measuring `time.perf_counter()` around an async GPU op times Python's dispatch overhead, not the kernel. Always warm up and call `synchronize()` before both the start and end timestamps.
4. **Calling `.item()` or `if tensor > 0:` inside every step:** Every scalar host read forces a full accelerator drain. Accumulate on-device with `tensor.detach()` and sync only at logging boundaries.
5. **Sprinkling `torch.cuda.empty_cache()` in loops to "fix OOM":** It cannot reclaim live tensors, hurts throughput, and hides the real culprit (batch size, retained graph, or unfreed references).

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — Spot the two device bugs
> What fails when this code runs on a CUDA or MPS machine?
> ```python
> class ScaledShift(nn.Module):
>     def __init__(self, d):
>         super().__init__()
>         self.scale = nn.Parameter(torch.ones(d))
>         self.offset = torch.zeros(d)
>
>     def forward(self, x):
>         return x * self.scale + self.offset
>
> m = ScaledShift(8)
> m.to(device)
> x = torch.randn(4, 8)
> x.to(device)
> out = m(x)
> ```

> [!example]- Reveal answer
> There are **two** bugs:
> 1. `self.offset = torch.zeros(d)` is a plain tensor attribute, not a registered buffer (`self.register_buffer("offset", torch.zeros(d))`), so `m.to(device)` leaves `self.offset` on CPU!
> 2. `x.to(device)` discards its return value because `Tensor.to()` is out-of-place — `x` is still on CPU! It must be `x = x.to(device)`.

> [!question] Exercise 2 — Why did the GPU benchmark claim 0.02 ms?
> You benchmark a `(4096, 4096)` matrix multiply on a GPU with `t0 = time.perf_counter(); y = a @ b; print((time.perf_counter() - t0) * 1000)` and get `0.02 ms`. Why is that number impossible, and how do you fix it?

> [!example]- Reveal answer
> A `4096 × 4096` matmul requires $2 \times 4096^3 \approx 137\text{ GFLOPs}$, which cannot finish in `0.02 ms`. Because GPU kernels run asynchronously, `time.perf_counter()` measured only the time for Python to enqueue the kernel launch! Fix it by running a few warmup passes and calling `torch.cuda.synchronize()` (or `torch.mps.synchronize()`) immediately before `t0` AND immediately before measuring `t1`.

> [!question] Exercise 3 — Fixing a throughput stall without leaking memory
> A colleague logs training loss inside a 10,000-step GPU loop:
> - Version A: `losses.append(loss)` (no `.item()`, no `.detach()`)
> - Version B: `running += loss.item()` every single step
>
> Explain what goes wrong in Version A and Version B, and write the 2-line pattern that fixes both.

> [!example]- Reveal answer
> - **Version A** leaks GPU memory because appending `loss` keeps the entire computation graph alive across all 10,000 steps (Ch 04).
> - **Version B** forces a CPU-GPU synchronization barrier on every single step, stalling the accelerator pipeline.
> - **Fix:** Keep an on-device scalar `running = torch.zeros((), device=device)`, update `running += loss.detach()` each step (zero graph leak, zero host sync), and read `(running / log_every).item()` only every `log_every` steps.

> [!question] Exercise 4 — Will `empty_cache()` save an OOM training step?
> Your model crashes with `OutOfMemoryError` during `loss.backward()`. A teammate suggests adding `torch.cuda.empty_cache()` right before `loss.backward()`. Will that reliably fix the OOM?

> [!example]- Reveal answer
> **No.** PyTorch's caching allocator already reclaims unused cached blocks automatically before throwing OOM, and `empty_cache()` cannot free memory owned by live weights, optimizer states, or saved forward activations. To genuinely reduce peak VRAM, you need smaller micro-batches (Ch 07 gradient accumulation) or memory-saving training techniques — which is the exact subject of Chapter 10!

## Key takeaways

> [!summary] Mental model capsule
> - Every `torch.device` (`cpu`, `cuda`, `mps`) is a separate memory space; tensors must share a device before interacting.
> - `nn.Module.to(device)` mutates registered parameters and buffers **in-place**; `Tensor.to(device)` returns a **new** tensor and must be reassigned.
> - Write device-agnostic code by anchoring created tensors to inputs (`device=x.device`, `torch.zeros_like(x)`) and registering module constants with `register_buffer`.
> - Pair `DataLoader(pin_memory=True)` with `.to(device, non_blocking=True)` for asynchronous DMA copies on CUDA.
> - Accelerator execution is **asynchronous**: always `synchronize()` around benchmarks, avoid `.item()` inside hot loops, and never treat `empty_cache()` as an OOM cure.

---

[← Previous: 08. Datasets, DataLoaders, and Batch Collation](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md) · [↑ Course Roadmap](index.md) · [Next: 10. Mixed Precision, Training Memory Accounting, and Checkpointing →](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)
