---
title: "07. Losses, Optimizers, and the Canonical Training Loop"
aliases:
  - Losses, Optimizers, and the Canonical Training Loop
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - training-loop
  - optimizers
  - cross-entropy
  - gradient-accumulation
description: Combine F.cross_entropy, AdamW with decoupled weight decay, LR schedulers, gradient clipping, and exact sample-weighted micro-batch gradient accumulation into a bug-free training loop.
publish: true
---

> [!abstract] Central idea
> **A training step is a strict five-part protocol — `zero_grad → forward → loss → backward → step` — and every silent training bug breaks one of its invariants.** Understanding exact loss reductions, decoupled weight decay, lifecycle switching (`train`/`eval` + `no_grad`), and sample-weighted gradient accumulation turns fragile scripts into deterministic systems.
>
> **You will be able to:** use `F.cross_entropy` safely with raw logits, `reduction='sum'`, and `ignore_index`, configure `SGD`/`Adam`/`AdamW` with norm/bias-excluding parameter groups, wire LR schedulers and `clip_grad_norm_`, diagnose and squash the four deadliest training-loop bugs using live hooks, and implement exact micro-batch gradient accumulation that stays mathematically identical even on uneven final chunks.

## Why this matters

You now know how tensors store data (Chapters 01–02), how autograd computes and guards gradients (Chapters 03–04), and how `nn.Module` organizes parameters, buffers, hooks, and custom layers (Chapters 05–06). This chapter wires all of those pieces into the canonical PyTorch training and evaluation loop.

Most real-world PyTorch failures are not syntax errors — they are **silent bugs** where the loss still prints a number while gradients leak, double-count, run dropout during validation, or skew batch statistics. We will build the canonical loop piece by piece, deliberately inspect every trap, and prove exact correctness with hooks and numerical equivalence checks.

## Classification loss: `F.cross_entropy`

For $C$-class classification (and next-token prediction in language models), PyTorch's workhorse is **`torch.nn.functional.cross_entropy`** (or its module wrapper `nn.CrossEntropyLoss`).

Three rules prevent 95% of cross-entropy bugs:
1. **Pass raw, unnormalized logits — NEVER apply `softmax` or `log_softmax` first!** Why does PyTorch fuse them? Computing `log(softmax(z))` in two separate steps breaks numerically at both extremes: a large logit overflows `exp(100) → inf` (yielding `inf / inf = NaN`), while a very negative logit underflows `softmax → 0.0` and explodes `log(0.0) → -inf`. Internally, `F.cross_entropy` fuses the max-shifted log-sum-exp trick (`log_softmax`) directly with negative log-likelihood in one stable pass — so passing probabilities after `softmax` computes the *softmax of a softmax* and destroys gradients.
2. **Targets are `torch.int64` (`long`) class indices**, not one-hot vectors (shape `(N,)` for logits `(N, C)`).
3. **Know `reduction` and `ignore_index`**:
   - `reduction="mean"` (default) divides by the number of non-ignored examples.
   - `reduction="sum"` returns the raw sum — essential when accumulating across uneven micro-batches!
   - `ignore_index=-100` (default) skips padding tokens cleanly so padded slots contribute zero loss and zero gradient.

```python
import torch
import torch.nn.functional as F

# 3 examples, 4 classes — raw unnormalized logits
logits = torch.tensor([
    [ 2.0,  0.5, -1.0,  0.0],
    [-0.5,  1.5,  0.2, -0.3],
    [ 0.1,  0.2,  0.3,  0.4],  # padded slot (will be ignored)
], requires_grad=True)

# Class indices (int64); -100 marks an ignored padding position
targets = torch.tensor([0, 1, -100], dtype=torch.long)

loss_mean = F.cross_entropy(logits, targets, reduction="mean", ignore_index=-100)
loss_sum = F.cross_entropy(logits, targets, reduction="sum", ignore_index=-100)

print(f"mean over 2 valid items: {loss_mean.item():.6f}")
print(f"sum / 2 valid items:     {(loss_sum / 2).item():.6f}")
print("exact match:", torch.allclose(loss_mean, loss_sum / 2))  # True

loss_mean.backward()
print("grad on ignored row 2:", logits.grad[2].tolist())  # [0.0, 0.0, 0.0, 0.0]
```

Notice that row 2 received an exact `[0.0, 0.0, 0.0, 0.0]` gradient even though its logits were non-zero.

## Optimizers: `SGD`, `Adam`, and `AdamW`

In Chapter 03, we wrote manual SGD inside `with torch.no_grad():`. **`torch.optim`** automates parameter updates, maintains per-parameter optimizer state (momentum buffers, running first and second moments), and supports multiple parameter groups.

| Optimizer | Per-parameter state | How weight decay works | Typical use |
| --- | --- | --- | --- |
| `optim.SGD(..., momentum=0.9)` | Velocity buffer $v$ (1× params) | Coupled L2 penalty in gradient | Vision CNNs, baselines |
| `optim.Adam(...)` | $m_t, v_t$ (2× params) | Coupled L2 penalty (distorted by adaptive $\sqrt{\hat{v}_t}$!) | Legacy / zero-decay runs |
| `optim.AdamW(...)` | $m_t, v_t$ (2× params) | **Decoupled** shrinkage $w \leftarrow w - \eta \lambda w$ | Modern Transformers & LLMs |

### Why `AdamW` + parameter groups matter

In classic `Adam(weight_decay=λ)`, PyTorch adds $\lambda w$ directly into the gradient $g_t$ *before* scaling by $1 / \sqrt{\hat{v}_t}$. Parameters with large historical gradients get tiny effective decay while quiet parameters get large decay. **`AdamW`** decouples weight decay from the adaptive gradient step: weights shrink uniformly by `lr * weight_decay * w`.

Even better: **never apply weight decay to 1D parameters** (biases and normalization scale weights like `nn.LayerNorm.weight` / `nn.RMSNorm.weight`), because shrinking a norm scale toward zero collapses activation variance. Pass two **parameter groups** into `AdamW`:

```python
import torch
import torch.nn as nn


def build_adamw(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.01) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Decay 2D+ weight matrices; skip 1D biases and normalization scales
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


model = nn.Sequential(nn.Linear(16, 32), nn.RMSNorm(32), nn.Linear(32, 4))
opt = build_adamw(model, lr=1e-3, weight_decay=0.05)

for i, group in enumerate(opt.param_groups):
    n_tensors = len(group["params"])
    n_elems = sum(p.numel() for p in group["params"])
    print(f"group {i}: weight_decay={group['weight_decay']:4.2f}, tensors={n_tensors}, params={n_elems}")
# group 0: weight_decay=0.05, tensors=2, params=640  (the two Linear.weight matrices)
# group 1: weight_decay=0.00, tensors=3, params=68   (two Linear.bias + one RMSNorm.weight)
```

### Always clear gradients with `optimizer.zero_grad(set_to_none=True)`

Remember Chapter 03: `.backward()` **accumulates (`+=`)** into `p.grad`. Calling `optimizer.zero_grad(set_to_none=True)` (the default in PyTorch 2.x) resets `p.grad = None` rather than writing zeros into every gradient buffer. That saves a full memory-write pass *and* ensures any parameter unused in the current forward pass is skipped cleanly instead of receiving a phantom zero-gradient update.

## Learning rate schedules and gradient clipping

Two small guardrails stabilize nearly every deep-learning training run:

1. **Gradient clipping (`nn.utils.clip_grad_norm_`)**: computed **after `.backward()` and before `optimizer.step()`**. Why rescale by a single global L2 norm instead of clamping each coordinate independently (`clip_grad_value_`)? Per-element clamping distorts the direction of the gradient vector, whereas multiplying every parameter's gradient by the same scalar $\frac{\text{max\_norm}}{\|\mathbf{g}\|_2}$ shrinks the step size on exploding loss cliffs while keeping the **exact steepest-descent direction** intact.
2. **Learning rate schedulers (`torch.optim.lr_scheduler`)**: adjust `group["lr"]` over time — for example, `CosineAnnealingLR` smoothly decays the learning rate along a cosine curve from `lr` down to `eta_min`. Always call **`scheduler.step()` after `optimizer.step()`**.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=1e-4)

lrs = []
for step in range(5):
    opt.zero_grad(set_to_none=True)
    x = torch.randn(4, 8) * 10.0  # intentionally large input to trigger clipping
    loss = model(x).pow(2).mean()
    loss.backward()

    pre_clip_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    post_clip_norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()))
    opt.step()
    lrs.append(round(opt.param_groups[0]["lr"], 5))
    scheduler.step()
    if step == 0:
        print(f"step 0 -> pre_clip: {pre_clip_norm.item():.2f}, post_clip: {post_clip_norm.item():.2f}")

print("cosine LR schedule:", lrs)
# step 0 -> pre_clip: 126.08, post_clip: 1.00
# cosine LR schedule: [0.01, 0.00905, 0.00658, 0.00352, 0.00105]
```

## Squashing the four deadly training-loop bugs

Before writing a single real experiment, memorize the **four classic bugs** that silently ruin PyTorch training loops:

| # | Buggy line | What goes wrong | Clean fix |
| --- | --- | --- | --- |
| **1** | `pred -= y_train` | In-place op bumps `_version` counter (Ch 04) and crashes `.backward()`! | `diff = pred - y_train` (out-of-place) |
| **2** | *(forgot `opt.zero_grad()`)* | Gradients sum forever across steps via `+=`, exploding or diverging. | `opt.zero_grad(set_to_none=True)` each step |
| **3** | `history.append(loss)` | Pins the entire autograd graph of every step in RAM until OOM! | `history.append(float(loss.item()))` |
| **4** | *(forgot `model.train()` before training, or `model.eval()` + `torch.no_grad()` in validation)* | If caller passes a Dropout/BatchNorm model in `eval()`, training never enables Dropout; and validation leaks graphs and runs random Dropout! | Explicit `model.train()` before train; `model.eval()` + `with torch.no_grad():` for val |

Notice how subtle **Bug 4** is: people often remember `model.eval()` during validation, yet forget **`model.train()`** at the top of the training phase! If a caller runs validation first (or hands you a pre-evaluated model), your entire training loop silently runs with Dropout turned off and BatchNorm frozen.

Here is the bulletproof `train_and_eval` loop — verified live using Chapter 05's **`register_forward_hook`** to assert that every training forward runs with `(training=True, grad_enabled=True)` and every validation forward runs with `(training=False, grad_enabled=False)`:

```python
import torch
import torch.nn as nn


def train_and_eval(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    steps: int = 15,
    lr: float = 0.1,
) -> tuple[list[float], float]:
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history: list[float] = []

    # Fix 4a: ALWAYS explicitly enter training mode!
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)  # Fix 2: clear previous gradients
        pred = model(X_train)
        diff = pred - y_train            # Fix 1: out-of-place (never `pred -= y_train`)
        loss = diff.pow(2).mean()
        loss.backward()
        opt.step()
        history.append(float(loss.item()))  # Fix 3: plain Python float, no graph leak!

    # Fix 4b: ALWAYS pair model.eval() with torch.no_grad() during validation!
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val)
        val_loss = float((val_pred - y_val).pow(2).mean().item())

    return history, val_loss


# Stress-test: pass a Dropout model that STARTS in eval() mode!
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(p=0.2), nn.Linear(16, 1))
model.eval()  # Deliberate trap: model begins in eval() mode!

X_tr, y_tr = torch.randn(32, 4), torch.randn(32, 1)
X_va, y_va = torch.randn(16, 4), torch.randn(16, 1)

# Audit live mode + grad status on the Dropout layer via a forward hook
observed: list[tuple[bool, bool]] = []
handle = model[2].register_forward_hook(
    lambda mod, inp, out: observed.append((mod.training, torch.is_grad_enabled()))
)
try:
    hist, val_loss = train_and_eval(model, X_tr, y_tr, X_va, y_va, steps=15, lr=0.1)
finally:
    handle.remove()

print("all 15 train steps had (training=True, grad=True):", all(m == (True, True) for m in observed[:-1]))
print("validation step had   (training=False, grad=False):", observed[-1] == (False, False))
print("history holds plain floats:", all(type(v) is float for v in hist))
print(f"loss dropped: {hist[0]:.4f} -> {hist[-1]:.4f}, val_loss: {val_loss:.4f}")
```

Every single invariant is verified mechanically — zero guesswork.

## Exact micro-batch gradient accumulation

Suppose your model needs an effective batch size of $N = 30$ (or $N = 1024$ in LLM training), but your hardware can only fit micro-batches of size $\le 8$ in memory at once.

Why does splitting a batch of size $N$ into $K$ micro-batches slash peak memory by $\approx K\times$ while producing the **exact same weight update**? Two invariants you already proved combine directly:
1. **[Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md)'s eager graph freeing:** calling `.backward()` on micro-batch $k$ immediately frees its saved forward activations (the dynamic activation memory we account for in [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)) *before* micro-batch $k+1$ runs!
2. **[Chapter 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md)'s `+=` accumulation:** every micro-batch sums its gradients into the same fixed-size `p.grad` buffer, so you call **`optimizer.step()` once** at the end after all $K$ chunks finish.

### The uneven last-chunk trap (`N = 30, accum_steps = 4`)

Here is a trap that catches even experienced engineers. Suppose $N = 30$ and `accum_steps = 4`. Calling `torch.chunk(X, 4, dim=0)` splits 30 rows into four chunks of sizes **`8, 8, 8, 6`** (since $\lceil 30 / 4 \rceil = 8$, leaving $6$ in the last chunk!).

Look what happens if you naively average per-chunk means by dividing by `accum_steps`:
- Each of the 24 samples in chunks 0, 1, 2 gets weight $\frac{1}{8} \times \frac{1}{4} = \frac{1}{32}$.
- Each of the 6 samples in chunk 3 gets weight $\frac{1}{6} \times \frac{1}{4} = \frac{1}{24}$ — **33% heavier** than every other sample, and not equal to $\frac{1}{30}$!

The exact mathematical fix is one line: use **`reduction="sum"`** on every micro-batch and divide by **`total_n = X.shape[0]`**:

$$\frac{1}{N} \sum_{i=1}^{N} \ell_i = \sum_{k=1}^{K} \left(\frac{1}{N} \sum_{i \in \mathcal{B}_k} \ell_i\right)$$

Now **every single sample** — whether it sits in a chunk of size 8 or a ragged tail chunk of size 6 — gets exact weight $\frac{1}{N}$!

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def accumulated_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    X: torch.Tensor,
    y: torch.Tensor,
    accum_steps: int,
) -> float:
    """Exact micro-batch gradient accumulation matching one full-batch mean CE step."""
    optimizer.zero_grad(set_to_none=True)  # Clear any pre-seeded stale gradients!
    total_n = X.shape[0]
    total_loss = 0.0

    x_chunks = torch.chunk(X, accum_steps, dim=0)
    y_chunks = torch.chunk(y, accum_steps, dim=0)

    for xb, yb in zip(x_chunks, y_chunks):
        logits = model(xb)
        # Exact sample weighting: sum over chunk, divide by TOTAL batch size N
        loss = F.cross_entropy(logits, yb, reduction="sum") / total_n
        loss.backward()
        total_loss += float(loss.item())

    optimizer.step()
    return total_loss


# Prove exact equivalence on UNEVEN chunks: N=30, accum_steps=4 -> sizes [8, 8, 8, 6]
torch.manual_seed(0)
model_full = nn.Sequential(nn.Linear(8, 16), nn.RMSNorm(16), nn.ReLU(), nn.Linear(16, 5))
model_accum = copy.deepcopy(model_full)

opt_full = torch.optim.SGD(model_full.parameters(), lr=0.1)
opt_accum = torch.optim.SGD(model_accum.parameters(), lr=0.1)

# Pre-seed stale garbage gradients to ensure accumulated_step clears them!
for p in model_accum.parameters():
    p.grad = torch.full_like(p, 999.0)

X = torch.randn(30, 8)
y = torch.randint(0, 5, (30,))

# Reference: single full-batch step
opt_full.zero_grad(set_to_none=True)
ref_loss = F.cross_entropy(model_full(X), y, reduction="mean")
ref_loss.backward()
opt_full.step()

# Micro-batch accumulated step, auditing chunk sizes live via forward hook
seen_chunk_sizes: list[int] = []
h = model_accum[0].register_forward_hook(lambda m, inp, out: seen_chunk_sizes.append(inp[0].shape[0]))
try:
    acc_loss = accumulated_step(model_accum, opt_accum, X, y, accum_steps=4)
finally:
    h.remove()

print("micro-batch sizes seen:", seen_chunk_sizes)  # [8, 8, 8, 6]
print(f"full loss: {ref_loss.item():.6f}, accum loss: {acc_loss:.6f}")
print("losses match:", abs(ref_loss.item() - acc_loss) < 1e-6)  # True
weights_match = all(
    torch.allclose(p1, p2, atol=1e-6)
    for p1, p2 in zip(model_full.parameters(), model_accum.parameters())
)
print("all updated weights match:", weights_match)  # True
```

### Why `BatchNorm` breaks accumulation equivalence (while `LayerNorm` / `RMSNorm` preserve it)

Look closely at the model we just tested: it used **`nn.RMSNorm`**. Why did the accumulated step match the full-batch step to $10^{-6}$?

Because `Linear`, `ReLU`, `LayerNorm`, and `RMSNorm` are **per-sample independent**: the output for sample $i$ depends *only* on sample $i$, so the gradient of the sum equals the sum of the gradients.

**`nn.BatchNorm1d`** is *not* per-sample independent: in `train()` mode, it computes mean and variance **across the batch dimension**. Running `BatchNorm1d` on four micro-batches of sizes `[8, 8, 8, 6]` normalizes with four noisy small-batch statistics (and updates `running_mean`/`running_var` four times instead of once!), so it is **not** mathematically equivalent to a single batch of size 30. That is a major reason modern architectures (Transformers, ConvNeXt, modern LLMs) favor **`LayerNorm`**, **`RMSNorm`**, or **`GroupNorm`** over `BatchNorm`.

## Common pitfalls

### Pitfall 1: Applying `F.softmax` before `F.cross_entropy`

`F.cross_entropy` expects raw logits in $(-\infty, +\infty)$. Passing `F.softmax(logits, dim=-1)` squashes values into $[0, 1]$, capping the maximum possible logit gap at $1.0$ and making the loss plateau far above `0.0` even for a perfect classifier!

### Pitfall 2: Calling `scheduler.step()` before `optimizer.step()`

Calling `scheduler.step()` before `optimizer.step()` skips the very first learning rate in the schedule and emits a PyTorch `UserWarning`. Always follow: `zero_grad → forward → loss → backward → clip_grad_norm_ → optimizer.step → scheduler.step`.

### Pitfall 3: Returning a live `Tensor` loss from a helper step

If a training helper returns `loss` instead of `float(loss.item())` and the caller appends it to a list across 10,000 iterations, every single computation graph stays pinned in memory. Convert scalar metrics at the boundary with `float(loss.item())`.

## Check your understanding

Predict each answer before opening the reveal.

> [!question] Exercise 1 — Why does `loss / accum_steps` fail on `N = 30, accum_steps = 4`?
> Using `torch.chunk(X, 4, dim=0)` on 30 samples produces chunk sizes `[8, 8, 8, 6]`. What exact weight does sample #0 receive vs sample #29 under naive `F.cross_entropy(..., reduction="mean") / 4`? What weights do they receive under `F.cross_entropy(..., reduction="sum") / 30`?

> [!example]- Reveal answer
> Under naive `mean / 4`, sample #0 (in an 8-sample chunk) gets weight $\frac{1}{8 \times 4} = \frac{1}{32} = 0.03125$, while sample #29 (in the 6-sample chunk) gets weight $\frac{1}{6 \times 4} = \frac{1}{24} \approx 0.04167$ — a 33% skew! Under `reduction="sum" / 30`, **every** sample (#0 through #29) gets exact weight $\frac{1}{30} \approx 0.03333$, identical to one full-batch step.

> [!question] Exercise 2 — Why skip weight decay on `RMSNorm.weight` and biases?
> When building `AdamW` parameter groups, why do we place `p.ndim >= 2` tensors in the `weight_decay=0.01` group and `p.ndim < 2` tensors (`bias`, `RMSNorm.weight`, `LayerNorm.weight`) in the `weight_decay=0.0` group?

> [!example]- Reveal answer
> Weight decay regularizes high-capacity linear projection matrices (2D+ tensors) against overfitting. Applying weight decay to 1D normalization scales pushes them toward `0.0` (collapsing activation scale instead of staying near `1.0`), and decaying 1D bias offsets adds bias without meaningfully reducing model complexity.

> [!question] Exercise 3 — Spot the silent bug
> What is wrong with the following validation function?
> ```python
> def evaluate(model, X_val, y_val):
>     with torch.no_grad():
>         probs = F.softmax(model(X_val), dim=-1)
>         return F.cross_entropy(probs, y_val).item()
> ```

> [!example]- Reveal answer
> **Two** bugs!
> 1. It never calls **`model.eval()`**, so Dropout stays active and BatchNorm keeps mutating running statistics during evaluation.
> 2. It passes **`F.softmax(model(X_val), dim=-1)`** into `F.cross_entropy` instead of raw logits `model(X_val)`!

> [!question] Exercise 4 — Does `accumulated_step` match full-batch training with `nn.BatchNorm1d`?
> If we swap `nn.RMSNorm(16)` for `nn.BatchNorm1d(16)` in our `accumulated_step` test (`N = 30, accum_steps = 4`), will the updated weights still match a full-batch step? Why or why not?

> [!example]- Reveal answer
> **No.** `nn.BatchNorm1d` computes mean and variance across the current batch dimension (`8`, `8`, `8`, `6`) and updates its running buffers four times instead of once over all `30` samples. Only per-sample-independent layers (`Linear`, `LayerNorm`, `RMSNorm`, `GroupNorm`, element-wise activations) yield exact equivalence under gradient accumulation.

## Key takeaways

> [!summary] Mental model capsule
> - Pass **raw logits** (never post-softmax probabilities) and `int64` class indices to `F.cross_entropy`; use `ignore_index=-100` for padding and `reduction="sum"` when normalizing across custom totals.
> - Prefer **`AdamW`** (decoupled weight decay) over `Adam` when using weight decay, and split `param_groups` so 1D biases and norm scales get `weight_decay=0.0`.
> - Follow the canonical step order: `optimizer.zero_grad(set_to_none=True)` → `forward` → `loss` → `loss.backward()` → `clip_grad_norm_` → `optimizer.step()` → `scheduler.step()`.
> - Squash the four deadly bugs every time: out-of-place ops (no `pred -= y`), `zero_grad`, `float(loss.item())` (never store live loss tensors), and explicit `model.train()` for training paired with `model.eval()` + `with torch.no_grad():` for evaluation.
> - For exact micro-batch gradient accumulation — even on uneven final chunks — split with `torch.chunk`, compute `F.cross_entropy(logits, yb, reduction="sum") / total_n`, accumulate gradients with `.backward()`, and call `optimizer.step()` once. Remember that `LayerNorm`/`RMSNorm` preserve exact equivalence while `BatchNorm` does not.

---

[← Previous: 06. Custom Autograd Functions, Gradcheck, and TorchDispatchMode](06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md) · [↑ Course Roadmap](index.md) · [Next: 08. Datasets, DataLoaders, and Batch Collation →](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md)
