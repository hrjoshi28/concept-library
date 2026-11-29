---
title: "10. Mixed Precision, Training Memory Accounting, and Checkpointing"
aliases:
  - Mixed Precision, Training Memory Accounting, and Checkpointing
  - Mixed Precision and Training Memory
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - mixed-precision
  - memory-accounting
  - autocast
  - gradscaler
  - activation-checkpointing
description: Account for every byte of training memory across weights, gradients, optimizer states, and activations; master fp32 vs bf16 vs fp16 with torch.amp.autocast and GradScaler; and trade compute for memory with activation checkpointing.
publish: true
---

> [!abstract] Central idea
> **Training memory equals Weights + Gradients + Optimizer States + Activations — and a 1B-parameter model needs far more than 4 GB to train.** By combining exact byte accounting, lower-precision compute (`bf16`/`fp16` via `torch.amp.autocast` + `GradScaler`), and activation checkpointing (`checkpoint(..., use_reentrant=False)`), you can cut memory and accelerate training without losing numerical stability.
>
> **You will be able to:** compute exact VRAM budgets for `SGD` vs `AdamW` in FP32 and mixed precision, explain the bit-level difference between `fp32` (1/8/23), `bf16` (1/8/7), and `fp16` (1/5/10), run unified `torch.amp.autocast` and `GradScaler` safely, and shrink activation memory with `checkpoint(..., use_reentrant=False)`.

## Why this matters

Suppose you load a 1-billion-parameter model (`P = 10^9`) in `float32`. Each weight takes 4 bytes, so the model weights occupy `4 GB`. You spin up a training run on a `16 GB` GPU — and immediately crash with `OutOfMemoryError` on step 1!

Where did the other `12+ GB` go?

Deep learning engineers do not guess why training runs OOM. They **account for all four memory buckets** before launching a job, then choose the right lever — **mixed precision**, **micro-batch gradient accumulation** ([Chapter 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md)), or **activation checkpointing** — to fit inside hardware limits.

## The four buckets of training memory

Every byte of VRAM during training belongs to one of four buckets:

1. **Weights (Parameters):** the learnable tensors owned by your `nn.Module`.
2. **Gradients:** one `.grad` tensor of the exact same shape as every trainable parameter, populated by `.backward()`.
3. **Optimizer States:** per-parameter history tracked by stateful optimizers like `AdamW` (first moment $m$ and second moment $v$, plus an `fp32` master copy of weights during mixed-precision training).
4. **Activations:** intermediate tensors saved during the forward pass so autograd can compute local derivatives in the backward pass (the exact saved tensors from [Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md) and [Chapter 06](06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md)).

Notice a fundamental split:
- **Static model state (Buckets 1 + 2 + 3)** depends only on parameter count $P$ — it does **not** change when you shrink the batch size.
- **Dynamic activations (Bucket 4)** scales with **micro-batch size $B$**, **sequence length $T$**, **hidden width $D$**, and **number of layers $L$** — on the order of $O(L \cdot B T D)$ bytes for projections/MLPs **plus** naive attention's quadratic $O(L \cdot B H T^2)$ score matrices, which alone can reach `10–40+ GB` at long context and dwarf the weights.

### Exact byte formulas for static training state

Let $P$ be the number of trainable parameters:

| Training setup | Weights | Gradients | Optimizer states | Total static bytes / param | 1B model (`P = 10^9`) |
| --- | --- | --- | --- | --- | --- |
| **Pure FP32 + SGD (no momentum)** | `4P` | `4P` | `0` | **`8P`** | **8 GB** |
| **Pure FP32 + SGD (momentum)** | `4P` | `4P` | `4P` (velocity) | **`12P`** | **12 GB** |
| **Pure FP32 + AdamW** | `4P` | `4P` | `8P` ($m, v$ in fp32) | **`16P`** | **16 GB** |
| **Mixed Precision (`bf16`/`fp16`) + AdamW** | `2P` (cast) | `2P` (low-prec) or `4P` (fp32) | `12P` (fp32 master + $m$ + $v$) | **`16P` – `18P`** | **16 – 18 GB** |

Pause on that last row — it surprises almost everyone the first time they see it!

**Why does mixed-precision `AdamW` still use `16P`–`18P` static bytes?** Because optimizer updates are tiny (`lr * grad` can be $10^{-7}$), and adding $10^{-7}$ to a `1.0` weight in 16-bit precision **rounds straight back to `1.0` (zero update!)**. So mixed precision keeps **FP32 master weights** (`4P`) and **FP32 Adam moments** (`4P + 4P`) inside the optimizer, while running forward/backward matrix math in 16-bit!

That means mixed precision shrinks **Bucket 4 (Activations)** by ~2× and boosts **Tensor Core throughput** by 2×–4×, while **Buckets 1–3** stay dominated by AdamW's FP32 optimizer state. Equally important, halving tensor element width cuts **GPU HBM memory-bus traffic in half** — the exact bandwidth bottleneck that drives KV-cache compression in [Chapter 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) and tiled FlashAttention in [Chapter 12](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md) (and when all four buckets still outgrow a single GPU, [Chapter 16](16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md) shows how to shard them across multiple GPUs).

![Training memory buckets and mixed-precision data types (FP32, BF16, FP16) with autocast and GradScaler.](../Media/PyTorch/training-memory-and-amp.svg)

Let's verify our exact byte accounting on a real PyTorch model + `AdamW`:

```python
import torch
import torch.nn as nn


def static_memory_bytes(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, int]:
    w_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    g_bytes = sum(p.grad.numel() * p.grad.element_size()
                  for p in model.parameters() if p.grad is not None)
    opt_bytes = 0
    for state in optimizer.state.values():
        for val in state.values():
            if isinstance(val, torch.Tensor):
                opt_bytes += val.numel() * val.element_size()
    return {
        "weights": w_bytes,
        "grads": g_bytes,
        "optimizer": opt_bytes,
        "total": w_bytes + g_bytes + opt_bytes,
    }


torch.manual_seed(10)
model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 256))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

# One step populates both .grad and AdamW's exp_avg (m) & exp_avg_sq (v)
loss = model(torch.randn(8, 256)).pow(2).mean()
loss.backward()
opt.step()

P = sum(p.numel() for p in model.parameters())
mem = static_memory_bytes(model, opt)
print(f"Parameters P    : {P:,}")
print(f"Weights         : {mem['weights']:,} B ({mem['weights'] / P:.1f} B/param)")
print(f"Gradients       : {mem['grads']:,} B ({mem['grads'] / P:.1f} B/param)")
print(f"Optimizer state : {mem['optimizer']:,} B ({mem['optimizer'] / P:.1f} B/param)")
print(f"Total static    : {mem['total']:,} B ({mem['total'] / P:.1f} B/param)")
```

Every single byte checks out: `4.0 + 4.0 + 8.0 = 16.0` bytes per parameter for FP32 `AdamW` (plus a tiny 8-byte scalar `step` tensor per parameter tensor).

Explore how model size, optimizer choice, micro-batch accumulation, and activation checkpointing shift the 4-bucket VRAM bar interactively below:

<iframe class="note-explorer pytorch-memory-lab" title="Training memory and checkpointing calculator" src="../Media/PyTorch/training-memory-lab.htm#memory-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the training memory calculator](../Media/PyTorch/training-memory-lab.htm#memory-only)

## Floating-point bit layouts: `fp32` vs `bf16` vs `fp16`

To understand mixed precision without cargo-culting recipes, look at the exact **sign / exponent / mantissa** bit budgets of the three IEEE-style formats:

```text
FP32 (32 bits): [ S (1) | Exponent (8) |         Mantissa (23)         ]
BF16 (16 bits): [ S (1) | Exponent (8) | Mantissa (7) ]
FP16 (16 bits): [ S (1) | Exp (5) |   Mantissa (10)   ]
```

Remember what each field controls:
- **Exponent bits** set the **dynamic range** (the largest and smallest magnitudes representable without overflowing to `inf` or underflowing to `0.0`).
- **Mantissa (significand) bits** set the **relative precision** (how finely spaced numbers are between consecutive powers of 2).

Inspect the exact hardware limits directly with `torch.finfo`:

```python
import torch

for dt in (torch.float32, torch.bfloat16, torch.float16):
    info = torch.finfo(dt)
    print(
        f"{str(dt):14s} | bits={info.bits:2d} | max={info.max:10.3e} "
        f"| tiny(min_normal)={info.tiny:9.3e} | eps={info.eps:9.3e}"
    )

# Watch a realistic small gradient (1e-8) in all three formats:
g = torch.tensor(1e-8, dtype=torch.float32)
print("\nRepresenting gradient 1e-8:")
print("  fp32:", g.item())
print("  bf16:", g.to(torch.bfloat16).item())   # preserved cleanly!
print("  fp16:", g.to(torch.float16).item())    # flushed to 0.0 (underflow!)

# Watch a large intermediate activation (70000.0):
big = torch.tensor(70000.0, dtype=torch.float32)
print("\nRepresenting activation 70000.0:")
print("  bf16:", big.to(torch.bfloat16).item()) # 70144.0 (finite!)
print("  fp16:", big.to(torch.float16).item())  # inf (overflow > 65504!)
```

Look closely at those two demonstrations:
- **`fp16` (1/5/10)** has only **5 exponent bits**: anything above `65,504` overflows to `inf`, and under IEEE-754 round-to-nearest-even, small gradients below $2^{-25} \approx 2.98 \times 10^{-8}$ (half the smallest positive subnormal $2^{-24} \approx 5.96 \times 10^{-8}$) flush silently to **`0.0`**!
- **`bf16` (1/8/7)** keeps the **exact same 8 exponent bits as `fp32`**: its dynamic range is identical to `fp32` ($\pm 3.4 \times 10^{38}$, down to $\approx 10^{-38}$), trading only mantissa precision (`eps ≈ 7.8e-3` vs `9.8e-4` for `fp16`). Because deep learning training is far more sensitive to **range** (overflow/underflow) than to the 4th decimal digit of a matmul, **`bf16` is the preferred default on modern hardware** (NVIDIA Ampere/Hopper/Blackwell GPUs, TPUs, modern CPUs, and Apple Silicon).

## Automatic Mixed Precision: `torch.amp.autocast`

Even with `bf16` or `fp16`, blindly casting your entire model with `model.half()` breaks sensitive operations like `softmax`, `layer_norm`, `cross_entropy`, and large reductions.

**`torch.amp.autocast(device_type, dtype=...)`** solves this automatically by maintaining an internal **op allowlist / denylist**:

- **Cast to low precision (`bf16`/`fp16`):** compute-heavy linear algebra where Tensor Cores shine — `nn.Linear`, `torch.matmul` / `@`, `nn.Conv2d`, `bmm`.
- **Kept in `fp32` automatically:** numerically sensitive ops — `softmax`, `log_softmax`, `cross_entropy`, `layer_norm`, `batch_norm`, `pow`, `sum`, `mean`.

Always use PyTorch 2.x's unified **`torch.amp.autocast(device_type, dtype=...)`** API (not the legacy `torch.cuda.amp.autocast`). Notice how it works cleanly even on CPU with `torch.bfloat16`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(10)
x = torch.randn(4, 32, dtype=torch.float32)
linear = nn.Linear(32, 16)         # weights remain float32!
targets = torch.randint(0, 16, (4,))

with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits = linear(x)                       # matmul auto-cast -> bfloat16!
    loss = F.cross_entropy(logits, targets)  # loss promoted to float32 for stability!
    grad_like = logits.float().softmax(-1)   # explicit float32 when extra precision is needed

print("weight dtype :", linear.weight.dtype) # torch.float32 (master weights untouched!)
print("logits dtype :", logits.dtype)        # torch.bfloat16
print("loss dtype   :", loss.dtype)          # torch.float32
print("probs dtype  :", grad_like.dtype)     # torch.float32
```

Notice two crucial details:
1. **`linear.weight` stays `float32`!** `autocast` casts inputs and weights on the fly inside eligible ops; you do **not** call `model.bfloat16()` when using `autocast`.
2. **Never put `loss.backward()` inside the `with autocast(...)` block** (though PyTorch handles backward dtypes automatically by mirroring each forward op's precision, standard practice is to exit `autocast` right after computing `loss` and run `loss.backward()` outside).

## Rescuing `fp16` gradients with `torch.amp.GradScaler`

If you train in **`fp16`** (for example, on older GPUs without native `bf16` support like V100 or T4), small gradients below $2^{-25} \approx 2.98 \times 10^{-8}$ flush to `0.0` during the backward pass, stalling learning completely.

**Dynamic Loss Scaling (`torch.amp.GradScaler`)** fixes this with a simple mathematical trick:

1. **Scale the loss up** by a large power of 2 (e.g., $S = 65{,}536$) before calling `.backward()`. By the chain rule, **every gradient in the network is multiplied by $S$**, shifting tiny gradients safely up into `fp16`'s representable range!
2. **Unscale the gradients** back down (`grad /= S`) in `fp32` right before gradient clipping and `optimizer.step()`.
3. **Check for `inf`/`NaN` overflow:** if scaling pushed any gradient over `65,504`, `scaler.step(optimizer)` **skips the optimizer update** for that step (protecting weights from corruption!) and `scaler.update()` **halves $S$** (e.g., $S \leftarrow S / 2$). After many clean steps in a row, `scaler.update()` doubles $S$ back up.

**Why `bf16` does NOT need `GradScaler`:** Because `bf16` has the same 8-bit exponent as `fp32`, small gradients don't underflow to zero — so you simply pass `enabled=(dtype == torch.float16 and device_type == "cuda")`. When `enabled=False`, every `GradScaler` call becomes a zero-overhead pass-through so you can write **one** unified training loop for `fp32`, `bf16`, and `fp16`!

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(10)
device_type = "cuda" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.bfloat16
use_scaler = (device_type == "cuda" and amp_dtype == torch.float16)

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).to(device_type)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
scaler = torch.amp.GradScaler(device_type, enabled=use_scaler)

x = torch.randn(8, 16, device=device_type)
y = torch.randint(0, 4, (8,), device=device_type)

optimizer.zero_grad(set_to_none=True)

with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
    logits = model(x)
    loss = F.cross_entropy(logits, y)

# Canonical 4-step GradScaler protocol (works seamlessly whether enabled=True or False!)
scaler.scale(loss).backward()                    # 1. scale loss & backprop
scaler.unscale_(optimizer)                       # 2. unscale BEFORE clipping!
grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)                           # 3. step (or skip if inf/NaN)
scaler.update()                                  # 4. adjust scale factor

print(f"device={device_type} | scaler_enabled={scaler.is_enabled()} | loss={loss.item():.4f} | grad_norm={grad_norm.item():.4f}")
```

> [!warning] Always call `scaler.unscale_(optimizer)` BEFORE `clip_grad_norm_`!
> If you clip gradients while they are still multiplied by `S = 65536`, `clip_grad_norm_(..., max_norm=1.0)` sees a norm that is `65536×` too big and crushes your true gradients down by `65536×`! Calling `scaler.unscale_(optimizer)` first restores true gradient magnitudes before clipping, and `scaler.step(optimizer)` remembers that unscaling already happened so it won't unscale twice.

Slide the gradient magnitude across $10^{-9}$ to $10^{5}$ in the interactive lab below to watch `fp16` flush small gradients to zero, see `bf16` preserve them, and test `GradScaler` rescue and overflow backoff firsthand:

<iframe class="note-explorer pytorch-memory-lab" title="Floating-point bit layout and GradScaler laboratory" src="../Media/PyTorch/training-memory-lab.htm#amp-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the AMP & GradScaler lab](../Media/PyTorch/training-memory-lab.htm#amp-only)

## Activation checkpointing: trading compute for memory

Even with `bf16` mixed precision and small micro-batches, **Bucket 4 (Activations)** can still dominate memory on deep networks with long sequences.

Why? Because standard reverse-mode autograd ([Chapter 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md)) must save the intermediate outputs of **every layer** $1, 2, \dots, L$ during the forward pass until the backward pass reaches that layer:

```text
Standard backprop (save all L layers):
  Forward:   [x0] ─▶ [act1] ─▶ [act2] ─▶ ... ─▶ [actL] ─▶ loss    (O(L) activation memory)
  Backward:  reads all saved activations back from memory

Activation checkpointing (save only block boundaries):
  Forward:   [x0] ─▶ (discard internals) ─▶ [x_mid] ─▶ (discard) ─▶ loss  (O(√L) or boundary-only!)
  Backward:  re-runs each block's forward on the fly right before backpropagating through it
```

**Activation checkpointing** (also called *gradient checkpointing*) deliberately **throws away** the intermediate activations inside each checkpointed block during the forward pass, keeping only the block's input tensor. When `.backward()` arrives at that block, PyTorch **re-runs the block's forward pass** under autograd to regenerate the discarded activations just in time, computes the block's gradients, and immediately frees them again.

### The exact compute-vs-memory tradeoff

- **Memory saved:** Instead of storing internals for all $L$ blocks simultaneously, you store only the block boundary inputs plus **one** block's internals at a time — easily cutting activation memory by **5×–10×** on deep models!
- **Compute cost:** A standard step costs ~`1×` forward + `2×` backward = `3×` units of compute. Checkpointing adds one extra forward pass (`+1×`), making the total `4×` — roughly **+33% extra compute** (often allowing a 2×–4× larger batch size that *increases* overall GPU utilization!).

### Using `checkpoint(..., use_reentrant=False)` cleanly

Always pass **`use_reentrant=False`** in PyTorch 2.x (the older `use_reentrant=True` engine is deprecated, fails silently when inputs lack `requires_grad=True`, and breaks with `torch.autograd.grad` and hooks).

Let's verify both facts live in Python:
1. A checkpointed block runs its forward pass **twice** during a single forward+backward step (once during initial forward without saving internals, once during backward recomputation).
2. Its gradients are **numerically identical** to standard non-checkpointed backprop!

```python
import copy
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class CountedBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.forward_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return x + self.net(x)


torch.manual_seed(10)
blocks_std = nn.ModuleList([CountedBlock(32) for _ in range(4)])
blocks_ckpt = copy.deepcopy(blocks_std)

x_std = torch.randn(4, 32, requires_grad=True)
x_ckpt = x_std.detach().clone().requires_grad_(True)

# 1. Standard forward + backward
h = x_std
for blk in blocks_std:
    h = blk(h)
h.pow(2).mean().backward()

# 2. Checkpointed forward + backward (modern non-reentrant engine)
h_c = x_ckpt
for blk in blocks_ckpt:
    h_c = checkpoint(blk, h_c, use_reentrant=False)
h_c.pow(2).mean().backward()

print("Standard forward calls per block    :", [b.forward_calls for b in blocks_std])
print("Checkpointed forward calls per block:", [b.forward_calls for b in blocks_ckpt])
print("Output max diff :", (h - h_c).abs().max().item())
print("Input grad diff :", (x_std.grad - x_ckpt.grad).abs().max().item())
w_diff = max((p1.grad - p2.grad).abs().max().item()
             for p1, p2 in zip(blocks_std.parameters(), blocks_ckpt.parameters()))
print("Weight grad diff:", w_diff)
```

Look at those outputs:
- Standard forward calls per block: `[1, 1, 1, 1]`
- Checkpointed forward calls per block: `[2, 2, 2, 2]` (proving on-the-fly recomputation during backward!)
- Output diff, input grad diff, and weight grad diff: all `0.0` (exact match!).

> [!note]- What about Dropout or other random ops inside a checkpointed block?
> Because the block's forward pass runs twice, a naive recomputation with `nn.Dropout` would draw a *different* random mask the second time and corrupt the gradient! By default (`preserve_rng_state=True`), `torch.utils.checkpoint.checkpoint` automatically snapshots and restores CPU and accelerator RNG state before recomputing, so stochastic layers like Dropout remain 100% consistent!

## Common pitfalls

1. **Assuming `bf16` mixed precision halves total VRAM on `AdamW`:** Static model state (`16P` bytes for FP32 master weights + FP32 $m, v$ + low-precision copy) barely shrinks; mixed precision primarily halves **activation memory** and accelerates matrix math.
2. **Calling `model.half()` instead of using `torch.amp.autocast`:** Casting all parameters permanently to `fp16` destroys small weight updates (underflow in optimizer steps) and destabilizes norms/softmaxes. Keep parameters in `fp32` and wrap the forward pass in `torch.amp.autocast`.
3. **Forgetting `scaler.unscale_(optimizer)` before `clip_grad_norm_`:** Clipping scaled gradients shrinks true gradients by `1 / scale`, silently freezing learning.
4. **Using `GradScaler` with `bf16` unnecessarily:** `bf16` has the same 8-bit exponent range as `fp32` and does not suffer from `fp16` gradient underflow; pass `enabled=(dtype == torch.float16 and device_type == "cuda")`.
5. **Omitting `use_reentrant=False` in `checkpoint(...)`:** Leaving the legacy default triggers deprecation warnings and subtle bugs with `autograd.grad`, unused inputs, and module hooks.

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — Exact static VRAM calculation
> A Transformer has $P = 2 \times 10^9$ (2 billion) parameters and is trained with pure **FP32 `AdamW`**. How many gigabytes (using $1\text{ GB} = 10^9\text{ B}$) do **weights + gradients + optimizer states** consume before you even load a single batch of activations?

> [!example]- Reveal answer
> Pure FP32 `AdamW` requires `16P` static bytes: `4P` (weights = 8 GB) + `4P` (gradients = 8 GB) + `8P` (first moment $m$ and second moment $v$ = 16 GB) = **`32 GB`**. That means even before batch size 1 activations, a 2B model in FP32 AdamW cannot fit on a 24 GB GPU!

> [!question] Exercise 2 — `bf16` vs `fp16` gradient survival
> A small layer produces a gradient of magnitude $1 \times 10^{-8}$. What happens to this gradient when cast to `torch.bfloat16` versus `torch.float16` (without loss scaling)?

> [!example]- Reveal answer
> - **`torch.bfloat16` (8 exponent bits):** represents $1 \times 10^{-8}$ cleanly with no underflow (its normal range extends down to $\approx 1.18 \times 10^{-38}$).
> - **`torch.float16` (5 exponent bits):** flushes $1 \times 10^{-8}$ straight to **`0.0`** — under IEEE-754 round-to-nearest-even, values below $2^{-25} \approx 2.98 \times 10^{-8}$ (half the smallest positive subnormal $2^{-24} \approx 5.96 \times 10^{-8}$) round down to zero, wiping out the weight update unless `GradScaler` scales the loss up first.

> [!question] Exercise 3 — Spot the `GradScaler` bug
> What goes wrong in this `fp16` training snippet?
> ```python
> scaler.scale(loss).backward()
> nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
> scaler.step(optimizer)
> scaler.update()
> ```

> [!example]- Reveal answer
> `scaler.unscale_(optimizer)` is missing before `clip_grad_norm_`! Because the gradients are still multiplied by `scaler.get_scale()` (often `65,536`), `clip_grad_norm_` clips the inflated norm to `1.0`, and then `scaler.step(optimizer)` unscales the already-clipped gradients — shrinking real updates by `65,536×`! Insert `scaler.unscale_(optimizer)` immediately before `clip_grad_norm_`.

> [!question] Exercise 4 — Why does checkpointing cost ~33% extra compute, not +100%?
> If activation checkpointing re-runs every block's forward pass during `.backward()`, why is the total step time only ~33% slower rather than 2× slower?

> [!example]- Reveal answer
> In standard backprop, the backward pass does roughly **2×** the FLOPs of the forward pass (one matmul for `dX` and one matmul for `dW` per linear layer), so a full step costs `1 (fwd) + 2 (bwd) = 3` units of compute. Recomputing the forward pass adds `1` unit (`4` total), which is $4 / 3 = 1.33\times$ — only **+33%** extra compute for a dramatic reduction in activation VRAM!

## Key takeaways

> [!summary] Mental model capsule
> - Training memory = **Weights + Gradients + Optimizer States + Activations**. Pure FP32 `AdamW` costs **`16P` static bytes** before activations; mixed precision keeps FP32 master weights & moments (`16P`–`18P` static) while halving activations and accelerating Tensor Core math.
> - **`bf16` (1/8/7)** matches `fp32`'s huge dynamic range and needs no loss scaling; **`fp16` (1/5/10)** overflows above `65,504` and flushes gradients below $2^{-25} \approx 2.98 \times 10^{-8}$ (half the smallest subnormal $2^{-24} \approx 5.96 \times 10^{-8}$) to zero.
> - Use unified **`torch.amp.autocast(device_type, dtype=...)`** so matmuls run in low precision while norms, softmaxes, and losses stay in `fp32`.
> - For `fp16`, follow the exact 4-step **`torch.amp.GradScaler`** protocol: `scale(loss).backward()` → `unscale_(opt)` → `clip_grad_norm_` → `step(opt)` → `update()`.
> - **`checkpoint(fn, *args, use_reentrant=False)`** discards intermediate block activations during forward and recomputes them in backward, trading ~33% extra compute for massive activation memory savings.

---

[← Previous: 09. Devices, Accelerators, and Asynchronous Execution](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md) · [↑ Course Roadmap](index.md) · [Next: 11. Attention Internals — RoPE, GQA, and Compact KV-Caching →](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md)
