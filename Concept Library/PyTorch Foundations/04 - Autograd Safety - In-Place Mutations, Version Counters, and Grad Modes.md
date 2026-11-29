---
title: "04. Autograd Safety — In-Place Mutations, Version Counters, and Grad Modes"
aliases:
  - Autograd Safety — In-Place Mutations, Version Counters, and Grad Modes
  - In-Place Mutations, Version Counters, and Grad Modes
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - autograd
  - version-counter
  - no-grad
  - inference-mode
  - memory-leak
description: Understand how Tensor._version catches silent in-place autograd corruption, choose accurately between detach(), no_grad(), and inference_mode(), prevent graph leaks, and use retain_graph and autograd.grad.
publish: true
---

> [!abstract] Central idea
> Autograd saves forward tensors so it can compute local derivatives during `.backward()`. To stop silent numerical corruption, PyTorch stamps every tensor with a monotonic **`_version` counter** and crashes loudly if an in-place op modifies a saved value. Meanwhile, **`detach()`**, **`torch.no_grad()`**, and **`torch.inference_mode()`** give you three precise boundaries for turning gradient recording off cleanly.
>
> **You will be able to:** diagnose both leaf and saved-tensor in-place autograd errors via `_version` counters (including view aliasing); choose cleanly between `detach()`, `no_grad()`, and `inference_mode()`; prevent computation-graph RAM leaks when logging metrics; and use `retain_graph=True` and functional `torch.autograd.grad` safely.

## Why this matters

In Chapter 03, our autograd engine ran cleanly on toy scalars. In real PyTorch training code, three subtle autograd failures account for a huge fraction of production bugs:

1. **In-place mutation crashes:** writing `pred -= y` or mutating a slice view `v = x[0]; v += 1` throws a `RuntimeError` during `.backward()` — sometimes far away from the line that actually caused it.
2. **Slowly creeping OOMs (graph leaks):** appending live `loss` tensors to a Python list pins every step's entire activation graph in memory until the process runs out of RAM.
3. **Wasted memory during evaluation:** calling `.item()` *after* an evaluation forward pass still built and stored the entire autograd graph during the forward pass unless gradient tracking was disabled *before* calling the model.

Every one of those problems becomes trivial to spot once you see the exact mechanism behind `_version` counters and gradient modes.

## How `Tensor._version` guards saved tensors

Remember from Chapter 03 that `mul` needed `self.data` and `other.data` during `_backward()`, and `pow` needed `self.data ** (power - 1)`. PyTorch saves those exact forward tensors inside `grad_fn`.

Now imagine what would happen if you overwrote a saved tensor in-place *after* the forward op ran, *before* calling `.backward()`: PyTorch would read the **mutated** numbers and compute completely wrong gradients silently!

To prevent silent corruption, every tensor carries an integer **`_version`** counter (starting at `0`) tied to its underlying storage. Every in-place mutation (`+=`, `-=`, `.mul_()`, item assignment `t[0] = ...`) increments `_version` by `1`. When `grad_fn` saves a tensor, it records the `_version` at save time; when `.backward()` runs, it checks whether the current `_version` still matches:

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
y = torch.tensor([1.0, 1.0])

pred = x * 2.0                    # non-leaf; pred._version == 0
loss = (pred * pred).mean()       # MulBackward0 saves `pred` at version 0!
print("before in-place, _version:", pred._version)  # 0

pred -= y                         # bumps pred._version -> 1!
print("after in-place,  _version:", pred._version)  # 1

try:
    loss.backward()
except RuntimeError as e:
    print("Caught:", str(e).splitlines()[0])
# Caught: one of the variables needed for gradient computation has been modified by an inplace operation: ...
```

### Two different in-place errors — know both!

PyTorch actually raises **two distinct** in-place `RuntimeError` messages depending on *which* tensor you mutated:

1. **Leaf in-place error (fails immediately, *before* `.backward()`):**
   Mutating a leaf tensor that has `requires_grad=True` outside `no_grad()` (`w -= lr * w.grad`) fails on the mutation line itself (`a leaf Variable that requires grad is being used in an in-place operation`).
2. **Saved-tensor `_version` error (fails later, *inside* `.backward()`):**
   Mutating a non-leaf tensor — or **any view sharing its storage** (remember Chapter 02!) — after an op saved it for backward bumps `_version` and fails inside `.backward()`.

Watch how a view shares `_version` with its base tensor:

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
b = a * 2.0           # b._version == 0
v = b[0:2]            # zero-copy view sharing b's storage AND _version!
loss = (b * b).sum()  # saves b at version 0

v += 10.0             # mutates view v -> bumps b._version to 1 too!
print("b._version after view mutation:", b._version)  # 1

try:
    loss.backward()
except RuntimeError as e:
    print("View crash:", str(e).splitlines()[0])
# View crash: one of the variables needed for gradient computation has been modified by an inplace operation: ...
```

**The universal fix:** write **out-of-place** expressions (`diff = pred - y` instead of `pred -= y`) whenever tensors participate in autograd.

Step through safe out-of-place math, sabotaged `pred -= y`, and view-aliased `v += 1` in the interactive `_version` simulator below:

<iframe class="note-explorer pytorch-storage-lab" title="In-place mutation and tensor version counter lab" src="../Media/PyTorch/storage-strides-lab.htm#version-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the version counter crash lab](../Media/PyTorch/storage-strides-lab.htm#version-only)

> [!tip] Pinpointing mysterious in-place bugs in large models
> If `.backward()` crashes with a version-counter error in a large network and you cannot tell which forward op saved the mutated tensor, temporarily wrap your forward + backward pass in `with torch.autograd.set_detect_anomaly(True):` (debugging only — it adds overhead). PyTorch will print the exact forward stack trace that created the failing node.

## Drawing clean boundaries: `detach()` vs `no_grad()` vs `inference_mode()`

PyTorch gives you **three** distinct tools for disabling gradient tracking. Beginners often treat them as synonyms, yet each exists for a specific job:

### 1. `tensor.detach()` — sever ONE tensor from the graph (zero-copy view!)
`y = x.detach()` creates a new `Tensor` header sharing the **exact same `UntypedStorage`** as `x`, but with `requires_grad=False` and `grad_fn=None`.
- Use it when you want to **stop gradients flowing through one specific branch** (e.g., target networks in RL, stop-gradient losses, or returning clean learned weights from a function) while leaving autograd ON everywhere else.
- Watch out: because `detach()` shares storage with `x`, mutating `x.detach()` in-place **still mutates `x`'s storage** and can still break `x`'s backward pass! Use `.detach().clone()` if you need an independent mutable copy.

### 2. `with torch.no_grad():` — pause autograd recording in a code block
Inside `with torch.no_grad():`, `torch.is_grad_enabled()` becomes `False`. No `grad_fn` nodes are created and no forward activations are saved for backward.
- Tensors produced inside `no_grad()` are **ordinary tensors**: you can freely pass them into later grad-enabled computations or mutate them in-place afterward.
- **Best for:** manual parameter updates (`w -= lr * w.grad`) and validation loops inside training scripts.

### 3. `with torch.inference_mode():` — fastest possible pure-inference mode
`torch.inference_mode()` disables **both** autograd recording **AND** `_version` counter tracking (plus view-tracking metadata overhead).
- Tensors created inside `inference_mode()` are tagged as **inference tensors** (`t.is_inference() == True`).
- Because they skip version tracking, PyTorch forbids mutating them in-place or saving them in autograd ops *outside* `inference_mode()` (unless you `.clone()` them outside).
- **Best for:** pure evaluation, offline batch scoring, and production model serving where tensors will never re-enter training!

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

# 1. detach(): single-tensor zero-copy boundary
d = x.detach()
print("detach   | requires_grad:", d.requires_grad,
      "shares:", d.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
# detach   | requires_grad: False shares: True

# 2. no_grad(): ordinary tensor, usable later in autograd
with torch.no_grad():
    y_ng = x * 3.0
    print("no_grad  | grad_enabled:", torch.is_grad_enabled(), "is_inference:", y_ng.is_inference())
# no_grad  | grad_enabled: False is_inference: False

# y_ng can safely be mutated in-place outside no_grad:
y_ng += 1.0

# 3. inference_mode(): skips _version tracking too (fastest serving mode)
with torch.inference_mode():
    y_inf = x * 3.0
    print("inf_mode | grad_enabled:", torch.is_grad_enabled(), "is_inference:", y_inf.is_inference())
# inf_mode | grad_enabled: False is_inference: True

try:
    y_inf += 1.0  # blocked outside inference_mode!
except RuntimeError as e:
    print("inf_mode mutate blocked:", str(e).splitlines()[0])
# inf_mode mutate blocked: Inplace update to inference tensor outside InferenceMode is not allowed.You can make a clone to get a normal tensor before doing inplace update.See https://github.com/pytorch/rfcs/pull/17 for more details.
```

Keep this three-way comparison table handy:

| Mechanism | Scope | `is_grad_enabled()` | Tracks `_version`? | Can re-enter autograd / mutate outside? | Primary use case |
| --- | --- | --- | --- | --- | --- |
| **`x.detach()`** | Single tensor (zero-copy view) | Unchanged (`True`) | Yes (shares storage with `x`) | Yes (call `.clone()` before mutating!) | Stop-gradient on one branch; returning clean tensors |
| **`torch.no_grad()`** | Context manager / decorator | `False` | Yes | Yes — ordinary tensors | Weight updates; validation inside training loops |
| **`torch.inference_mode()`** | Context manager / decorator | `False` | **No** (fastest) | Only after `.clone()` outside | Pure evaluation & production serving |

## Preventing computation-graph memory leaks

Every live tensor with `grad_fn is not None` holds strong Python/C++ references to its parent `grad_fn` nodes — and to **every intermediate activation saved along the entire forward pass**.

Look at what happens in a loop if you log `history.append(loss)` instead of `history.append(float(loss.item()))`:

```python
import torch

w = torch.randn(64, 64, requires_grad=True)
x = torch.randn(64, 64)

bad_history = []
good_history = []

for _ in range(5):
    loss = ((x @ w) ** 2).mean()
    bad_history.append(loss)                 # LEAK: pins the entire graph for every step!
    good_history.append(float(loss.item()))  # SAFE: plain Python float, graph freed!

print("bad_history[0]  grad_fn:", type(bad_history[0].grad_fn).__name__)  # MeanBackward0
print("good_history[0] type   :", type(good_history[0]).__name__)         # float
```

Notice a second subtle version of the same mistake during **validation**:
- Writing `val_loss = ((x_val @ w) ** 2).mean().item()` **without** `with torch.no_grad():` still allocates and saves the entire forward activation graph during `x_val @ w`, and only frees it *after* `.item()` finishes! On a large model, that extra activation memory can OOM validation even though you never call `.backward()`.
- Always wrap evaluation forward passes in `with torch.no_grad():` (or `with torch.inference_mode():`) **before** the forward math begins!

Explore `detach()`, `no_grad()`, `inference_mode()`, and live retained-graph RAM growth step by step below:

<iframe class="note-explorer pytorch-autograd-lab" title="Autograd modes and graph-leak simulator" src="../Media/PyTorch/autograd-dag-lab.htm#modes-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the autograd modes & graph-leak lab](../Media/PyTorch/autograd-dag-lab.htm#modes-only)

## Calling backward twice: `retain_graph` and functional `autograd.grad`

Remember the physical memory price of reverse-mode AD from [Chapter 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md): saved forward activations can occupy gigabytes of memory. To reclaim that memory as fast as possible during training, calling `loss.backward()` **eagerly frees all saved intermediate buffers** the moment the reverse pass finishes — which is why calling `loss.backward()` a second time on the same graph raises `RuntimeError: Trying to backward through the graph a second time`.

When you genuinely need two backward passes through one shared forward graph (for instance, inspecting separate gradients from two different losses) before those buffers are freed, pass **`retain_graph=True`** on the first pass (and leave `retain_graph=False` on the final pass so the activations are released):

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
h = x ** 2
loss1 = 2.0 * h
loss2 = 5.0 * h

loss1.backward(retain_graph=True)  # keeps h's saved buffers alive
g1 = x.grad.item()                 # d(2x^2)/dx = 4x = 12.0

x.grad.zero_()
loss2.backward()                   # final pass: frees the graph!
g2 = x.grad.item()                 # d(5x^2)/dx = 10x = 30.0

print("g1, g2:", g1, g2)           # 12.0 30.0
```

Even cleaner when you want derivatives as **return values** without mutating `.grad` attributes at all — or when you need **higher-order derivatives** like $d^2y / dx^2$ — is **`torch.autograd.grad(outputs, inputs)`**:

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 3

# First derivative: dy/dx = 3x^2 = 27.0 (create_graph=True lets us differentiate again!)
(dy_dx,) = torch.autograd.grad(y, x, create_graph=True)
# Second derivative: d^2y/dx^2 = 6x = 18.0
(d2y_dx2,) = torch.autograd.grad(dy_dx, x)

print("dy/dx:", dy_dx.item(), "| d^2y/dx^2:", d2y_dx2.item())  # 27.0 | 18.0
print("x.grad untouched:", x.grad)                           # None
```

Notice that `torch.autograd.grad` always returns a **tuple** (one gradient tensor per input in `inputs`) and leaves `x.grad` completely untouched!

## Check your understanding

> [!question] Exercise 1 — Predict whether `.backward()` succeeds or crashes
> Does this snippet run cleanly or raise a `RuntimeError`? Why?
> ```python
> x = torch.tensor([1.0, 2.0], requires_grad=True)
> y = x * 3.0
> z = y.sum()
> y += 1.0
> z.backward()
> ```

> [!example]- Reveal answer
> **It runs cleanly!** Look at the derivative of `z = y.sum()`: $\frac{\partial z}{\partial y} = [1, 1]$ is a constant that does **not** depend on `y`'s values, so `SumBackward0` does not save `y` for backward! By contrast, if `z = (y * y).sum()`, `MulBackward0` *does* save `y`, and `y += 1.0` crashes `.backward()` immediately. Never rely on whether a particular op happens to save its input — avoid in-place edits on autograd tensors altogether.

> [!question] Exercise 2 — Why did `d = x.detach(); d.zero_()` still break `x`'s backward?
> Suppose `x = torch.tensor([2.0, 3.0], requires_grad=True)`, `y = (x * x).sum()`, then you run `x.detach().zero_()` and `y.backward()`. What happens?

> [!example]- Reveal answer
> It **crashes with a `_version` error**! `x.detach()` is a zero-copy view sharing `x`'s `UntypedStorage` and `_version` counter, so `.zero_()` mutates the exact storage `MulBackward0` saved. Always call `x.detach().clone()` if you intend to mutate the detached tensor.

> [!question] Exercise 3 — Pick the right grad mode
> For each scenario, choose **`detach()`**, **`torch.no_grad()`**, or **`torch.inference_mode()`**:
> 1. Running a trained model inside a production HTTP API to return predictions.
> 2. Computing a stop-gradient target tensor `target = z_ema.detach()` inside a training loss.
> 3. Running manual weight updates `w -= lr * w.grad` inside a training loop.

> [!example]- Reveal answer
> 1. **`torch.inference_mode()`** — fastest pure-inference mode (skips both autograd and `_version` tracking).
> 2. **`detach()`** — severs only the single `z_ema` tensor while keeping autograd active for the rest of the loss.
> 3. **`torch.no_grad()`** — pauses autograd for the in-place leaf update while keeping `w` an ordinary mutable training tensor.

> [!question] Exercise 4 — Spot the hidden validation memory bug
> During validation, a teammate writes:
> ```python
> val_loss = float(((X_val @ w + b - y_val) ** 2).mean().item())
> ```
> They argue: *"I called `.item()`, so there's no memory waste!"* Why are they wrong?

> [!example]- Reveal answer
> `.item()` only frees the graph **after** the entire forward pass finishes. Because `torch.is_grad_enabled()` was still `True` during `X_val @ w + b`, PyTorch allocated and saved every forward activation for a `.backward()` call that will never happen! Wrapping the forward pass inside `with torch.no_grad():` (or `with torch.inference_mode():`) prevents those activations from ever being saved in the first place.

## Key takeaways

> [!summary] Mental model capsule
> - Every `Tensor` carries a monotonic **`_version`** counter tied to its storage; mutating a saved tensor (or any view sharing its storage) in-place bumps `_version` and crashes `.backward()` to prevent silent gradient corruption.
> - Use **`detach()`** to cut one branch (zero-copy view — `.clone()` before mutating), **`torch.no_grad()`** for weight updates and in-training validation, and **`torch.inference_mode()`** for maximum-speed pure serving.
> - Always log **`float(loss.item())`** (never raw `loss` tensors) to prevent computation-graph RAM leaks, and wrap validation forward passes in `no_grad()` *before* executing them.
> - `.backward()` frees intermediate buffers after one pass unless `retain_graph=True`; use **`torch.autograd.grad(y, x, create_graph=True)`** for functional gradients and higher-order derivatives.

---

[← Previous: 03. How Autograd Works — Computation Graphs and Reverse-Mode AD](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md) · [↑ Course Roadmap](index.md) · [Next: 05. nn.Module, Parameters, Buffers, and Model Lifecycle →](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md)
