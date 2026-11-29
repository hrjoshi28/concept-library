---
title: "11. Attention Internals — RoPE, GQA, and Compact KV-Caching"
aliases:
  - Attention Internals — RoPE, GQA, and Compact KV-Caching
  - RoPE, GQA, and KV-Caching
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - attention
  - rope
  - gqa
  - kv-cache
  - llm
description: Build modern LLM causal attention from first principles in PyTorch — half-split Rotary Position Embeddings (RoPE), Grouped-Query Attention (MHA/GQA/MQA), compact KV-caching, and offset-aware causal masks for prefill, streaming, and chunked decoding.
publish: true
---

> [!abstract] Central idea
> **Modern LLM attention solves two coupled bottlenecks: encoding relative token order cleanly via orthogonal 2D rotations (RoPE), and slashing decoding memory bandwidth via Grouped-Query Attention (GQA) with a compact `(B, Hkv, Tk, D)` KV-cache.** Every inference mode — full prefill, 1-token streaming, and multi-token chunked decoding — obeys one single causal mask formula: `offset = Tk - Tq`.
>
> **You will be able to:** implement vectorized half-split RoPE (`apply_rope`) preserving L2 norms and relative-position invariance, unify MHA/GQA/MQA cleanly using `repeat_interleave` or zero-copy `.expand()`, maintain a compact KV-cache saved *before* head expansion, and prove exact equivalence across full prefill, 1-token streaming, and multi-token chunked decoding.

## Why this matters

Every modern open-weight LLM — Llama 3, Mistral, Qwen, Gemma — shares the same attention backbone, and it looks meaningfully different from the 2017 original Transformer:

1. **No additive sinusoidal tables:** Instead of adding positional vectors to token embeddings, modern models **rotate** query and key vectors inside every attention layer with **RoPE** so attention scores depend purely on relative distance $n - m$.
2. **Fewer key/value heads than query heads:** During autoregressive generation, loading the KV-cache from GPU memory dominates latency (a memory-bandwidth bottleneck, just like the memory accounting you studied in [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)). **Grouped-Query Attention (GQA)** shares each KV head across a group of query heads, shrinking the KV-cache by 4×–8× with virtually zero quality loss.
3. **Incremental KV-caching:** Rather than recomputing keys and values for all past tokens at every generated step, inference appends only the new tokens to `(k_cache, v_cache)` — using an offset-aware causal mask that must work identically for single-token streaming *and* multi-token chunked/speculative decoding.

By the end of this chapter, you will write both `apply_rope` and `gqa_causal_attention` from pure PyTorch tensor primitives with zero Python loops.

## Anatomy of scaled dot-product attention

In multi-head attention, every tensor flows in the standard 4D layout **`(B, H, T, D)`**:

- `B`: batch size
- `H`: number of attention heads (`H_q` for queries, `H_kv` for keys and values)
- `T`: sequence length (`T_q` for queries, `T_k` for keys/values)
- `D`: per-head dimension (`d_model // H_q`, always even for RoPE)

Given queries $Q \in \mathbb{R}^{B \times H \times T_q \times D}$, keys $K \in \mathbb{R}^{B \times H \times T_k \times D}$, and values $V \in \mathbb{R}^{B \times H \times T_k \times D}$, causal attention computes:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{D}} + M_{\text{causal}}\right) V
$$

Why divide by $\sqrt{D}$? If entries of $q$ and $k$ are independent with mean $0$ and variance $1$, their dot product $q \cdot k = \sum_{i=1}^D q_i k_i$ has variance $D$ (standard deviation $\sqrt{D}$). For $D = 128$, raw dot products swing wildly by $\pm 20$, pushing `softmax` into flat saturated regions with vanishing gradients. Dividing by $\sqrt{D}$ restores unit variance before softmax.

Notice that pure dot-product attention is **permutation-equivariant**: if you shuffle the keys and values identically, attention has no built-in sense of which token came first! That is why we need positional encoding — and why RoPE is so elegant.

## Rotary Position Embeddings (RoPE)

### The geometric intuition: 2D plane rotations

Why **rotate** queries and keys instead of **adding** a sinusoidal position vector $p_m$ to each token embedding? Look at the dot product:
- **Additive embeddings** mix position into content, injecting three noisy cross-terms tied to absolute indices $m$ and $n$: $(q + p_m)^\top (k + p_n) = q^\top k + q^\top p_n + p_m^\top k + p_m^\top p_n$.
- **Multiplicative rotations (RoPE)** apply an orthogonal 2D rotation $R_m$ so the dot product collapses to one clean term depending **purely** on relative offset $n - m$: $\langle R_m q, R_n k \rangle = q^\top R_m^\top R_n k = q^\top R_{n - m} k$.

Concretely, **RoPE** splits every $D$-dimensional query or key head into $D/2$ **2D coordinate pairs** and rotates each pair $i \in \{0, 1, \dots, D/2 - 1\}$ at sequence position $m$ by an angle $\theta_{m, i}$:

$$
\theta_{m, i} = m \cdot \omega_i, \qquad \omega_i = \text{base}^{-2i / D}
$$

Look at what the standard 2D rotation matrix $R(\theta)$ does to a 2D pair $(x_1, x_2)$:

$$
\begin{bmatrix} x_1' \\ x_2' \end{bmatrix}
=
\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} x_1 \cos\theta - x_2 \sin\theta \\ x_1 \sin\theta + x_2 \cos\theta \end{bmatrix}
$$

Two geometric properties fall out immediately from orthogonal rotation matrices ($R(\theta)^\top R(\theta) = I$ and $R(m\omega)^\top R(n\omega) = R((n - m)\omega)$):

1. **Exact L2 norm preservation:** $\|R_m x\|_2 = \|x\|_2$. Rotating a query or key never stretches or shrinks its magnitude!
2. **Pure relative-position invariance in dot products:**
   $$
   \langle R_m q,\; R_n k \rangle = (R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n - m} k
   $$
   The attention logit between query at position $m$ and key at position $n$ depends **ONLY** on their relative offset $(n - m)$! So $\langle R_2 q, R_5 k \rangle$ equals $\langle R_6 q, R_9 k \rangle$ down to machine precision (both have offset $+3$).
3. **Position 0 is exact identity:** At $m = 0$, every angle is $0$, so $\cos(0) = 1, \sin(0) = 0 \implies R_0 x = x$.
4. **Multi-scale wavelengths (`base`):** Low-index pairs ($i = 0$, $\omega_0 = 1$) spin fast to track immediate neighbor tokens; high-index pairs ($i \approx D/2 - 1$, $\omega_i \approx 1/\text{base}$) spin very slowly to track long-range context. Original RoPE used `base = 10000.0`; **Llama-3** raised `base = 500000.0` to stretch the slowest wavelengths across 128K-token contexts!

### The half-split (Llama / HuggingFace) layout

How should we pair the $D$ coordinates into $D/2$ pairs? While the original RoPE paper paired adjacent elements `(0, 1), (2, 3), ...`, modern PyTorch LLM codebases (**Llama, Mistral, Qwen, HuggingFace Transformers**) use the **half-split** convention, pairing the first half with the second half: `(0, D//2), (1, D//2 + 1), ...`:

```text
x: [ x_0, x_1, ..., x_{D/2-1} | x_{D/2}, x_{D/2+1}, ..., x_{D-1} ]
     └────────── x1 ──────────┘ └────────────── x2 ───────────────┘

output = concat([ x1 * cos - x2 * sin,  x1 * sin + x2 * cos ], dim=-1)
```

Both conventions are mathematically isomorphic (just a fixed permutation of head coordinates), and half-split avoids interleaved stride slicing — requiring only two contiguous slices `x[..., :D//2]` and `x[..., D//2:]` plus a single `torch.cat(..., dim=-1)`!

### Vectorized `apply_rope` with zero loops

Notice our device and dtype hygiene from [Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md): pass `device=x.device, dtype=x.dtype` to every `torch.arange` so `apply_rope` works identically on `float32`, `float64`, `cpu`, `cuda`, and `mps` without mutating `x`!

```python
import torch


def apply_rope(x: torch.Tensor, base: float = 10000.0, offset: int = 0) -> torch.Tensor:
    """Apply half-split Llama/HuggingFace RoPE to x of shape (B, H, T, D)."""
    _, _, T, D = x.shape
    half = D // 2

    # 1. Inverse frequencies: shape (D/2,)
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=x.dtype) / D))

    # 2. Positions [offset, ..., offset + T - 1]: shape (T,)
    pos = torch.arange(offset, offset + T, device=x.device, dtype=x.dtype)

    # 3. Outer product -> angle grid of shape (T, D/2), broadcast over (B, H)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs)[None, None, :, :]          # (1, 1, T, D/2)
    sin = torch.sin(freqs)[None, None, :, :]          # (1, 1, T, D/2)

    # 4. Half-split 2D rotation (non-mutating!)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# --- Verify all 5 geometric & PyTorch invariants ---
torch.manual_seed(7)

# 1. Exact identity at position 0 (T = 1)
x_one = torch.randn(1, 2, 1, 8, dtype=torch.float64)
assert torch.allclose(apply_rope(x_one), x_one, atol=1e-12)

# 2. Norm preservation & relative-position invariance with Llama-3 base=500000.0
q_const = torch.randn(1, 1, 1, 16, dtype=torch.float64).expand(1, 1, 12, 16).clone()
k_const = torch.randn(1, 1, 1, 16, dtype=torch.float64).expand(1, 1, 12, 16).clone()
rq = apply_rope(q_const, base=500000.0)
rk = apply_rope(k_const, base=500000.0)

norm_err = (rq.norm(dim=-1) - q_const.norm(dim=-1)).abs().max().item()
dot_2_5 = (rq[0, 0, 2] * rk[0, 0, 5]).sum().item()    # relative offset = +3
dot_6_9 = (rq[0, 0, 6] * rk[0, 0, 9]).sum().item()    # relative offset = +3

print(f"L2 norm max error     : {norm_err:.2e}")
print(f"<R_2 q, R_5 k>        : {dot_2_5:.10f}")
print(f"<R_6 q, R_9 k>        : {dot_6_9:.10f}")
print(f"Relative-offset error : {abs(dot_2_5 - dot_6_9):.2e}")

# 3. float32 preservation & finite autograd gradient flow
x32 = torch.randn(2, 4, 10, 16, dtype=torch.float32, requires_grad=True)
y32 = apply_rope(x32, base=500000.0)
y32.sum().backward()
print("float32 preserved     :", y32.dtype == torch.float32)
print("finite gradients      :", bool(torch.isfinite(x32.grad).all().item()))
```

Notice that optional `offset: int = 0` parameter: during full training or prefill (`offset=0`), positions are `0..T-1`. During cached streaming inference when `offset` past tokens are already in the KV-cache, the new token at step `offset` gets rotated by its true absolute position `offset`!

> [!warning] Never apply RoPE to `V` (values), and NEVER hardcode `base = 10000.0`
> RoPE is applied **only to `Q` and `K`** (so their dot products encode relative distance), never to `V`. And always thread `base` into the exponent formula — hardcoding `10000.0` silently breaks Llama-3 (`base=500000.0`) models!

## Grouped-Query Attention (GQA): unifying MHA, GQA, and MQA

Why did modern LLMs move away from standard Multi-Head Attention (MHA)?

Think about autoregressive token generation: to generate **one single new token**, the GPU must load the **entire cached $K$ and $V$ history** for every layer from VRAM! With 32 layers, 32 heads, $D = 128$, and context $T = 8{,}192$ in `bf16` (2 bytes):

$$
\text{MHA KV-Cache per request} = 2\;(K,V) \times 32\;\text{layers} \times 32\;\text{heads} \times 8192 \times 128 \times 2\;\text{B} \approx 4.3\;\text{GB!}
$$

At batch size 16, the KV-cache alone explodes to **68+ GB** — bottlenecking serving throughput on memory bandwidth long before GPU compute cores break a sweat.

**Grouped-Query Attention (GQA)** cuts this memory footprint directly by keeping `H_q` query heads, while projecting only **`H_kv` key/value heads** (where `H_q` is a multiple of `H_kv`, with `groups = H_q // H_kv` query heads sharing each KV head):

```text
MHA (H_q = 8, H_kv = 8, groups = 1):   GQA (H_q = 8, H_kv = 2, groups = 4):   MQA (H_q = 8, H_kv = 1, groups = 8):
Q: [0][1][2][3][4][5][6][7]            Q: [0 1 2 3]    [4 5 6 7]              Q: [0 1 2 3 4 5 6 7]
    │  │  │  │  │  │  │  │                    │            │                              │
K/V:[0][1][2][3][4][5][6][7]           K/V:  [0]          [1]                 K/V:       [0]
Cache: 1× (baseline)                   Cache: 4× smaller!                     Cache: 8× smaller!
```

All three architectures are **one single formula** parameterized by `groups = H_q // H_kv`:

| Architecture | `H_kv` | `groups = H_q // H_kv` | KV-cache reduction |
| --- | --- | --- | --- |
| **MHA** (Multi-Head Attention) | `H_kv == H_q` | `1` | `1×` |
| **GQA** (Grouped-Query Attention, e.g. Llama-3) | `1 < H_kv < H_q` | `4` or `8` | `4×` – `8×` |
| **MQA** (Multi-Query Attention) | `H_kv == 1` | `H_q` | `H_q×` |

### Expanding KV heads: `repeat_interleave` vs zero-copy `.expand()`

Suppose `q` has shape `(B, Hq, Tq, D)` and `k` has shape `(B, Hkv, Tk, D)` with `groups = Hq // Hkv`. How do we match each KV head `h` with its `groups` query heads `[h*groups, ..., (h+1)*groups - 1]`?

There are two idioms — and connecting back to [Chapter 02](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md) reveals an important storage subtlety!

```python
import torch

B, Hq, Hkv, Tq, Tk, D = 2, 8, 2, 3, 7, 16
groups = Hq // Hkv
q = torch.randn(B, Hq, Tq, D)
k = torch.randn(B, Hkv, Tk, D)

# Idiom 1: repeat_interleave (clean, readable, allocates a 4D copy of shape (B, Hq, Tk, D))
k_rep = k.repeat_interleave(groups, dim=1)

# Idiom 2a: 5D zero-stride .expand() (TRUE zero-copy view — Ch 02!)
k_5d = k[:, :, None, :, :].expand(B, Hkv, groups, Tk, D)

# Idiom 2b: collapsing 5D -> 4D with .reshape() MUST copy (cannot merge stride-0 axis!)
k_4d_from_expand = k_5d.reshape(B, Hq, Tk, D)

print("k_rep shares storage           :", k_rep.untyped_storage().data_ptr() == k.untyped_storage().data_ptr())
print("k_5d (.expand) shares storage  :", k_5d.untyped_storage().data_ptr() == k.untyped_storage().data_ptr(),
      "| stride:", k_5d.stride())
print("k_4d (.reshape) shares storage :", k_4d_from_expand.untyped_storage().data_ptr() == k.untyped_storage().data_ptr())
print("k_rep == k_4d_from_expand      :", torch.equal(k_rep, k_4d_from_expand))

# Zero-copy 5D batched matmul: reshape Q to (B, Hkv, groups, Tq, D) and broadcast K on axis 2!
scores_4d = q @ k_rep.transpose(-1, -2)                                  # (B, Hq, Tq, Tk)
scores_5d = (q.view(B, Hkv, groups, Tq, D) @ k[:, :, None, :, :].transpose(-1, -2)).reshape(B, Hq, Tq, Tk)
print("4D vs zero-copy 5D max diff    :", (scores_4d - scores_5d).abs().max().item())
```

Look at what Chapter 02's stride model explains immediately:
- `k[:, :, None, :, :].expand(B, Hkv, groups, Tk, D)` inserts a **stride-0** axis (`stride == (..., 0, ...)`) — **zero bytes allocated!**
- Calling `.reshape(B, Hq, Tk, D)` on that expanded 5D tensor forces a copy because one 4D axis cannot simultaneously step by `Tk * D` between groups and by `0` inside a group (identical to `.T.reshape(-1)` in Ch 02!).
- Keeping the matmul in 5D (`q.view(B, Hkv, groups, Tq, D) @ k[:, :, None, :, :].transpose(-1, -2)`) avoids copying `K` or `V` altogether; while `repeat_interleave(groups, dim=1)` is a crisp 1-liner when working directly in 4D.

> [!warning] Never confuse `repeat_interleave` with `repeat`!
> - `k.repeat_interleave(4, dim=1)` produces heads `[0, 0, 0, 0, 1, 1, 1, 1]` (**correct GQA grouping**: adjacent query heads `0..3` share KV head `0`, and `4..7` share KV head `1`).
> - `k.repeat(1, 4, 1, 1)` produces heads `[0, 1, 0, 1, 0, 1, 0, 1]` (**wrong interleaved layout**, breaking weight compatibility with Llama-3 checkpoints!).

## Compact KV-Caching and the general offset causal mask

Now combine GQA with incremental autoregressive caching. Watch **two critical invariants**:

### Invariant 1: Save `(k_cache, v_cache)` BEFORE head expansion!

If you concatenate incoming `k` and `v` onto `past_kv` along sequence axis `dim=2`, you MUST save `new_kv = (k, v)` **immediately**, while their shape is still compact **`(B, Hkv, Tk, D)`** — *before* expanding to `H_q` heads!

If you accidentally saved the expanded `(B, Hq, Tk, D)` tensors into `new_kv`, you would throw away the entire 4×–8× GQA memory savings AND break the head dimension on the next decode step!

### Invariant 2: The general offset-aware causal mask (`offset = Tk - Tq`)

Now think carefully about the causal mask shape during all **three** real-world inference modes! Suppose the full sequence so far has `Tk` keys/values (positions `0, 1, ..., Tk - 1`), and this call supplies `Tq` new query tokens:

| Mode | Example (`Tk`, `Tq`) | `offset = Tk - Tq` | Query positions `q_pos` | Allowed keys for each query |
| --- | --- | --- | --- | --- |
| **1. Full prefill** (`past_kv=None`) | `Tk=7, Tq=7` | `0` | `[0, 1, 2, 3, 4, 5, 6]` | standard lower triangle (`k_pos <= q_pos`) |
| **2. 1-token streaming decode** | `Tk=5, Tq=1` | `4` | `[4]` | all keys `0..4` (`mask` is all `False`) |
| **3. Multi-token chunked / speculative decode** | `Tk=5, Tq=2` | `3` | `[3, 4]` | row 0 (`pos=3`) sees `0..3` (**MUST mask key 4!**); row 1 (`pos=4`) sees `0..4`! |

Look closely at Mode 3 (chunked prefill or speculative decoding, where `1 < Tq < Tk`):

```text
Chunked decode: past 3 tokens [0, 1, 2], new chunk of 2 tokens [3, 4]  (Tk=5, Tq=2, offset=3)

                 k_pos =  0   1   2   3   4
  q_pos = 3 (row 0):    [ ✓   ✓   ✓   ✓   ✗ ]   <-- token 3 CANNOT see token 4!
  q_pos = 4 (row 1):    [ ✓   ✓   ✓   ✓   ✓ ]   <-- token 4 sees all 0..4
```

**The deadly shortcut trap:** Many tutorials write `if past_kv is None: apply_causal_mask()` — assuming that whenever `past_kv` is present, `Tq` must be `1` so no mask is needed. That shortcut **silently corrupts multi-token chunked prefill and speculative decoding** by letting token 3 peek at future token 4!

With **one 4-line coordinate formula**, all three modes work identically with zero `if` branches:

```python
offset = Tk - Tq
q_pos = torch.arange(offset, Tk, device=q.device)[:, None]   # (Tq, 1)
k_pos = torch.arange(Tk, device=q.device)[None, :]           # (1, Tk)
mask = k_pos > q_pos                                         # (Tq, Tk) True where future!
scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
```

Verify that single formula mentally on all three cases:
- `Tk=7, Tq=7` → `offset=0`, `q_pos=0..6`, `k_pos=0..6` → standard upper-triangular mask.
- `Tk=5, Tq=1` → `offset=4`, `q_pos=[4]`, `k_pos=0..4` → `k_pos > 4` is all `False` (attends to all past + self).
- `Tk=5, Tq=2` → `offset=3`, `q_pos=[3, 4]`, `k_pos=0..4` → masks ONLY `(row=0, col=4)`!

### Full runnable GQA + Compact KV-Cache & 3-Mode Equivalence Proof

Let's assemble `gqa_causal_attention` cleanly and prove that:
1. Full parallel prefill (`T=7`)
2. Prefill 4 + 1-token streaming decode (`4 + 1 + 1 + 1`)
3. Multi-token chunked / speculative decode (`3 + 2 + 2`)
all produce **bit-for-bit equivalent** outputs (within floating-point rounding `atol=1e-5`), while also passing extreme MQA (`Hkv=1`, `float64`) and standard MHA (`Hkv=Hq`)!

```python
import math
import torch


def gqa_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Grouped-Query Causal Attention with compact (B, Hkv, Tk, D) KV-cache."""
    # 1. Append incoming keys/values to compact cache BEFORE expanding heads!
    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=2)
        v = torch.cat([past_kv[1], v], dim=2)
    new_kv = (k, v)                                   # compact (B, Hkv, Tk, D)

    B, Hq, Tq, D = q.shape
    Hkv, Tk = k.shape[1], k.shape[2]
    groups = Hq // Hkv

    # 2. Expand KV heads to match Q heads (works for MQA Hkv=1, GQA, and MHA Hkv=Hq)
    k_exp = k.repeat_interleave(groups, dim=1)        # (B, Hq, Tk, D)
    v_exp = v.repeat_interleave(groups, dim=1)        # (B, Hq, Tk, D)

    # 3. Scaled dot-product scores + general offset-aware causal mask
    scores = (q @ k_exp.transpose(-1, -2)) / math.sqrt(D)
    offset = Tk - Tq
    q_pos = torch.arange(offset, Tk, device=q.device)[:, None]  # (Tq, 1)
    k_pos = torch.arange(Tk, device=q.device)[None, :]          # (1, Tk)
    mask = k_pos > q_pos                                        # (Tq, Tk)
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

    # 4. Softmax over keys and weighted sum of values
    attn = torch.softmax(scores, dim=-1)
    out = attn @ v_exp                                # (B, Hq, Tq, D)
    return out, new_kv


torch.manual_seed(100)
B, Hq, Hkv, T, D = 2, 8, 2, 7, 16
q = torch.randn(B, Hq, T, D)
k = torch.randn(B, Hkv, T, D)
v = torch.randn(B, Hkv, T, D)

# Mode 1: Full parallel prefill
out_full, kv_full = gqa_causal_attention(q, k, v, past_kv=None)
assert kv_full[0].shape == (B, Hkv, T, D)

# Mode 2: Prefill 4 tokens + 1-token streaming decode (4 + 1 + 1 + 1)
out_p, cache = gqa_causal_attention(q[:, :, :4, :], k[:, :, :4, :], v[:, :, :4, :])
outs = [out_p]
for step in range(4, T):
    out_s, cache = gqa_causal_attention(
        q[:, :, step : step + 1, :],
        k[:, :, step : step + 1, :],
        v[:, :, step : step + 1, :],
        past_kv=cache,
    )
    assert cache[0].shape == (B, Hkv, step + 1, D)
    outs.append(out_s)
out_stream = torch.cat(outs, dim=2)

# Mode 3: Multi-token chunked / speculative decode (3 + 2 + 2)
c0, kv_c = gqa_causal_attention(q[:, :, :3, :], k[:, :, :3, :], v[:, :, :3, :])
c1, kv_c = gqa_causal_attention(q[:, :, 3:5, :], k[:, :, 3:5, :], v[:, :, 3:5, :], past_kv=kv_c)
c2, kv_c = gqa_causal_attention(q[:, :, 5:7, :], k[:, :, 5:7, :], v[:, :, 5:7, :], past_kv=kv_c)
out_chunked = torch.cat([c0, c1, c2], dim=2)

print("Compact cache shape           :", tuple(kv_full[0].shape))
print("Streaming (4+1+1+1) max error :", f"{(out_stream - out_full).abs().max().item():.2e}")
print("Chunked   (3+2+2)   max error :", f"{(out_chunked - out_full).abs().max().item():.2e}")

# Edge cases: MQA (Hkv=1, float64) and standard MHA (Hkv=Hq)
q_mqa = torch.randn(1, 8, 5, 12, dtype=torch.float64)
k_mqa = torch.randn(1, 1, 5, 12, dtype=torch.float64)
v_mqa = torch.randn(1, 1, 5, 12, dtype=torch.float64)
o_mqa, kv_mqa = gqa_causal_attention(q_mqa, k_mqa, v_mqa)
print("MQA (Hkv=1, f64) out & cache  :", tuple(o_mqa.shape), tuple(kv_mqa[0].shape), o_mqa.dtype)

q_mha = torch.randn(1, 4, 4, 8)
o_mha, kv_mha = gqa_causal_attention(q_mha, q_mha, q_mha)
print("MHA (Hkv=Hq)     out & cache  :", tuple(o_mha.shape), tuple(kv_mha[0].shape))
```

## Common pitfalls

1. **Saving the expanded `(B, Hq, Tk, D)` cache instead of the compact `(B, Hkv, Tk, D)` cache:** Doing `new_kv = (k_exp, v_exp)` wipes out GQA's memory savings and crashes on the next step when `torch.cat` tries to concatenate `H_q` cached heads with `H_kv` incoming heads.
2. **Skipping the causal mask whenever `past_kv is not None`:** Works for `Tq == 1` streaming, but silently corrupts multi-token chunked prefill and speculative decoding (`1 < Tq < Tk`). Always use `offset = Tk - Tq`.
3. **Using `k.repeat(1, groups, 1, 1)` instead of `k.repeat_interleave(groups, dim=1)`:** `repeat` tiles `[0, 1, 0, 1]` instead of grouping `[0, 0, 1, 1]`, scrambling which query heads attend to which KV heads.
4. **Hardcoding `base = 10000.0` or CPU `float32` in `apply_rope`:** Breaks Llama-3's `base = 500000.0`, breaks `float64` precision tests, and crashes on CUDA/MPS when `torch.arange` defaults to CPU.
5. **Forgetting the RoPE position `offset` during cached decoding:** During incremental decoding, token `t` must be rotated with position `offset = past_len`, NOT position `0`!

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — RoPE relative-position invariance
> Suppose you take two fixed vectors $q, k \in \mathbb{R}^{16}$, apply `apply_rope` with `base=500000.0`, and compute $\langle R_{10} q, R_{17} k \rangle$ and $\langle R_{42} q, R_{49} k \rangle$. How do these two dot products compare, and why?

> [!example]- Reveal answer
> They are **identical** (up to floating-point rounding): both pairs have relative offset $n - m = +7$, and because 2D rotations are orthogonal, $(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k$.

> [!question] Exercise 2 — KV-cache compression ratio
> A model has `Hq = 32` query heads and `Hkv = 8` key/value heads. By what factor does GQA shrink the KV-cache compared to standard MHA, and what is the shape of `k_cache` for batch size `B = 4`, cached length `Tk = 1024`, head dim `D = 128`?

> [!example]- Reveal answer
> `groups = Hq // Hkv = 32 // 8 = 4`, so GQA shrinks the KV-cache by **`4×`**. The compact `k_cache` has shape **`(4, 8, 1024, 128)`** (saved *before* head expansion!).

> [!question] Exercise 3 — Tracing the offset causal mask on chunked decode
> A sequence already has `past_len = 10` tokens in `past_kv`, and you pass a new speculative chunk of `Tq = 3` tokens. What are `Tk`, `offset`, `q_pos`, and how many entries are masked (`True`) in the `(Tq, Tk)` boolean mask?

> [!example]- Reveal answer
> `Tk = 10 + 3 = 13`, `offset = Tk - Tq = 10`, and `q_pos = [10, 11, 12]`.
> - Query at `pos=10` masks keys `{11, 12}` (2 masked entries)
> - Query at `pos=11` masks key `{12}` (1 masked entry)
> - Query at `pos=12` masks nothing (0 masked entries)
> Total masked entries: **3** (the strict upper triangle of the last `3 × 3` block).

> [!question] Exercise 4 — Why did `.expand().reshape()` allocate memory?
> In GQA, `k_5d = k[:, :, None, :, :].expand(B, Hkv, groups, Tk, D)` shares storage with `k` (zero bytes copied), yet `k_5d.reshape(B, Hq, Tk, D)` does **not** share storage. Why?

> [!example]- Reveal answer
> `k_5d` uses stride `0` along the `groups` axis (repeating each KV head without copying). Merging `(Hkv, groups)` into one 4D axis `Hq` requires a single constant stride across all `Hq` heads — impossible when consecutive slices must step by `0` within a group and by `Tk * D` between groups! So `.reshape()` must materialize a contiguous copy, whereas keeping the matmul in 5D stays 100% zero-copy.

## Key takeaways

> [!summary] Mental model capsule
> - **Half-split RoPE** rotates pairs `(x[..., :D//2], x[..., D//2:])` by `freqs = torch.outer(pos, inv_freq)` with `inv_freq = 1 / base^(2i/D)`: it preserves L2 norms, makes `<R_m q, R_n k>` depend strictly on `(n - m)`, and keeps position `0` as exact identity.
> - **GQA** unifies MHA (`Hkv = Hq`), GQA (`1 < Hkv < Hq`), and MQA (`Hkv = 1`) via `groups = Hq // Hkv`, shrinking KV-cache memory by `groups×`.
> - Expand KV heads with `repeat_interleave(groups, dim=1)` (or zero-copy 5D `.expand()` broadcasting), never `repeat`.
> - **Always save `(k_cache, v_cache)` in compact `(B, Hkv, Tk, D)` shape BEFORE expanding heads.**
> - One offset-aware causal mask — `offset = Tk - Tq`, `q_pos = arange(offset, Tk)[:, None]`, `k_pos = arange(Tk)[None, :]`, masking `k_pos > q_pos` — handles full prefill, 1-token streaming, and multi-token chunked/speculative decode identically.

---

[← Previous: 10. Mixed Precision, Training Memory Accounting, and Checkpointing](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md) · [↑ Course Roadmap](index.md) · [Next: 12. Online Softmax and Tiled FlashAttention →](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md)
