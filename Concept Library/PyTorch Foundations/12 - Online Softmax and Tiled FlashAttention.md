---
title: "12. Online Softmax and Tiled FlashAttention"
aliases:
  - Online Softmax and Tiled FlashAttention
  - Online Softmax and FlashAttention
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - flash-attention
  - online-softmax
  - attention
  - torch-dispatch-mode
  - sdpa
description: Break the O(T²) HBM memory-bandwidth wall of standard attention using KV-tiled Online Safe Softmax, audit zero O(T²) materialization live with TorchDispatchMode, and use fused F.scaled_dot_product_attention in production.
publish: true
---

> [!abstract] Central idea
> **Standard attention is bottlenecked not by FLOPs, but by materializing and shuffling an $O(T^2)$ score matrix through slow GPU memory (HBM).** By maintaining running statistics `(m, l, acc)` across KV tiles and rescaling prior partial sums by $\alpha = \exp(m - m_{\text{new}})$, **Online Safe Softmax** computes **exact** attention in $O(T \cdot B_c)$ intermediate memory — the mathematical core of FlashAttention.
>
> **You will be able to:** calculate the exact $O(T^2)$ HBM bottleneck of naive attention, derive and implement KV-tiled `flash_attention_tiled` with per-tile causal masks, ragged tails, extreme-logit stability, and exact autograd backward, prove zero $O(T^2)$ materialization live with `TorchDispatchMode`, and choose backends with `F.scaled_dot_product_attention`.

## Why this matters

In [Chapter 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md), you wrote standard causal attention in three clean lines:

```python
scores = (q @ k.transpose(-1, -2)) / math.sqrt(D)    # shape: (B, H, T, T)
attn   = torch.softmax(scores, dim=-1)               # shape: (B, H, T, T)
out    = attn @ v                                    # shape: (B, H, T, D)
```

Those three lines are mathematically transparent — and **catastrophically memory-hungry at long context lengths**.

Look at the size of the intermediate `scores` and `attn` tensors for a single attention layer (`B = 4`, `H = 32` heads, `fp32` = 4 bytes/elem — or `bf16` = 2 bytes/elem):

| Sequence length $T$ | `scores` elements (`4 × 32 × T × T`) | `scores` + `attn` in `bf16` (1 layer) | Output `out` (`D = 128`, `bf16`) | Ratio (`scores+attn` / `out`) |
| --- | --- | --- | --- | --- |
| `512` | `33.6M` | `134 MB` | `16.8 MB` | `8×` |
| `2,048` | `536.9M` | `2.15 GB` | `67.1 MB` | `32×` |
| `8,192` | `8.59B` | **`34.4 GB`** | `268 MB` | **`128×`** |
| `16,384` | `34.4B` | **`137.4 GB`** | `537 MB` | **`256×`** |

At $T = 8{,}192$, **one single layer's** `scores` + `attn` matrices consume `34.4 GB` — even though the actual output `out` is only `268 MB`!

### The HBM memory-bandwidth wall

Modern GPUs have two very different tiers of memory:
- **HBM (High-Bandwidth Memory / VRAM):** huge (24–80 GB), relatively slow (~2–3 TB/s).
- **SRAM (on-chip shared memory / registers):** tiny (~20 MB total across the chip), blazingly fast (~20+ TB/s — an order of magnitude faster than HBM!).

In naive eager attention:
1. `q @ k.T` writes the giant $(B, H, T, T)$ matrix `scores` out to slow HBM.
2. `masked_fill` reads `scores` from HBM and writes it back to HBM.
3. `softmax` reads `scores` from HBM and writes another $(B, H, T, T)$ matrix `attn` out to HBM.
4. `attn @ v` reads `attn` back from HBM to produce the tiny $(B, H, T, D)$ output `out`.

GPU compute cores spend most of their time **stalled waiting on HBM reads and writes**! If we could stream small tiles of $K$ and $V$ through fast SRAM and **never materialize the full $(T, T)$ matrix at all**, we would simultaneously crush memory from $O(T^2)$ down to $O(T \cdot B_c)$ AND make attention dramatically faster.

There is just one mathematical obstacle: **softmax needs the global maximum and global sum across ALL $T$ keys!** How can you compute exact softmax when you only look at one small tile of $B_c$ keys at a time?

## Deriving Online Safe Softmax (Milakov & Gimelshein / FlashAttention-2)

Recall **safe softmax** on a single score vector $s = [s_0, s_1, \dots, s_{T-1}]$:

$$
m = \max_{j} s_j, \qquad l = \sum_{j=0}^{T-1} e^{s_j - m}, \qquad \text{out} = \frac{1}{l} \sum_{j=0}^{T-1} e^{s_j - m} v_j
$$

Subtracting the maximum $m$ before exponentiating is non-negotiable: in `float32`, $e^{88.8} = \text{inf}$, so raw $e^{s_j}$ overflows immediately on large logits! Standard safe softmax therefore takes **three full passes** over all $T$ keys:
1. Pass 1: find global $m = \max_j s_j$.
2. Pass 2: compute denominator $l = \sum_j e^{s_j - m}$.
3. Pass 3: compute weighted sum $\sum_j (e^{s_j - m} / l) v_j$.

### The rescaling trick: merging a new tile into running `(m, l, acc)`

Now suppose we have already processed the first $k$ tiles of keys and values, so we hold three small running tensors **per query row**:
- `m` — running maximum score seen so far, shape `(B, H, T, 1)` (initialized to $-\infty$)
- `l` — running unnormalized denominator $\sum_{j < \text{cur}} e^{s_j - m}$, shape `(B, H, T, 1)` (initialized to `0`)
- `acc` — running unnormalized weighted value sum $\sum_{j < \text{cur}} e^{s_j - m} v_j$, shape `(B, H, T, D)` (initialized to `0`)

Now the next KV tile (`k_tile`, `v_tile`) of width $B_c$ arrives, giving tile scores `scores` of shape `(B, H, T, B_c)`:

1. **Update the running maximum:**
   $$
   m_{\text{tile}} = \max(\text{scores}), \qquad m_{\text{new}} = \max(m,\; m_{\text{tile}})
   $$
2. **Compute the exact rescaling factor $\alpha$:**
   Because our previous `l` and `acc` were shifted by the *old* max $m$, shifting them to the *new* max $m_{\text{new}}$ requires multiplying every old exponential $e^{s_j - m}$ by:
   $$
   \alpha = e^{m - m_{\text{new}}} \in [0, 1] \qquad \text{since } e^{s_j - m} \cdot e^{m - m_{\text{new}}} = e^{s_j - m_{\text{new}}}!
   $$
   Notice the beauty of $\alpha$: because $m_{\text{new}} \ge m$, the exponent $m - m_{\text{new}} \le 0$ **always**, so $\alpha = \exp(m - m_{\text{new}})$ can **never overflow!**
3. **Update `l` and `acc` in one fused step:**
   $$
   P_{\text{tile}} = \exp(\text{scores} - m_{\text{new}})
   $$
   $$
   l \leftarrow \alpha \cdot l + \sum_{\text{tile}} P_{\text{tile}}, \qquad \text{acc} \leftarrow \alpha \cdot \text{acc} + P_{\text{tile}} V_{\text{tile}}, \qquad m \leftarrow m_{\text{new}}
   $$
4. **Normalize ONCE at the very end** (FlashAttention-2's lazy final division):
   $$
   \text{out} = \frac{\text{acc}}{l}
   $$

Check the algebra after the final tile finishes: every single term $e^{s_j - m_{\text{final}}}$ across all tiles has been shifted by the **exact global maximum** $m_{\text{final}}$, summed into `l`, and weighted against $V$ into `acc`. Dividing `acc / l` at the end produces the **exact** softmax attention output — **zero approximation**, while never storing more than `(B, H, T, B_c)` scores at once!

Step through tiles `j = 0, 1, 2, 3` interactively below and watch `(m, l, acc, alpha)` converge identically to full softmax — then drag the sequence-length slider to compare $O(T^2)$ vs $O(T \cdot B_c)$ memory:

<iframe class="note-explorer pytorch-memory-lab" title="Online tiled softmax and FlashAttention memory explorer" src="../Media/PyTorch/training-memory-lab.htm#flash-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the FlashAttention lab](../Media/PyTorch/training-memory-lab.htm#flash-only)

## Implementing KV-tiled FlashAttention in pure PyTorch

Let's pay careful attention to **three crucial edge cases** before writing code:

1. **Per-tile causal masks (NEVER build a `(T, T)` mask!):**
   If you allocate `mask = torch.triu(torch.ones(T, T))` outside the loop, you just re-introduced an $O(T^2)$ tensor! Instead, precompute only `q_pos = torch.arange(T, device=q.device)[:, None]` (size `T`), and inside each tile `j:j_end` build `k_pos = torch.arange(j, j_end, device=q.device)[None, :]` (size `B_c`). Then `mask = k_pos > q_pos` has shape **`(T, B_c)`**!
2. **All-masked future tiles when `causal=True`:**
   For query row `0` on tile `j = 32..64`, *every* entry in `scores` is `-inf`. What happens? Because row `0` already attended to key `0` in tile `j = 0..32`, its running `m` is **finite** while `tile_max` is `-inf`. Therefore:
   - `m_new = torch.maximum(m, tile_max)` equals `m` (finite!)
   - `alpha = torch.exp(m - m_new) = exp(0) = 1.0`
   - `p_tile = torch.exp(scores - m_new) = exp(-inf - finite) = 0.0`
   Zero `NaN`s in forward AND zero `NaN`s in autograd backward!
3. **Ragged tail tiles (`T` not divisible by `block_size`):**
   Use `j_end = min(j + block_size, T)`. For `T = 70` and `block_size = 32`, the tiles naturally have widths `32`, `32`, and `6`.

Here is the complete, self-contained `flash_attention_tiled` verified against [Chapter 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md)'s eager attention on non-causal, causal, ragged `T = 70`, extreme logits (`* 20.0`), and exact autograd backward (`dQ`, `dK`, `dV`):

```python
import math
import torch


def flash_attention_tiled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 32,
    causal: bool = False,
) -> torch.Tensor:
    """Exact KV-tiled Online Safe Softmax Attention in O(T * block_size) peak memory."""
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)

    # Running statistics per query row (device- and dtype-agnostic!)
    m = torch.full((B, H, T, 1), float("-inf"), device=q.device, dtype=q.dtype)
    l = torch.zeros((B, H, T, 1), device=q.device, dtype=q.dtype)
    acc = torch.zeros((B, H, T, D), device=q.device, dtype=q.dtype)

    q_pos = torch.arange(T, device=q.device)[:, None] if causal else None

    for j in range(0, T, block_size):
        j_end = min(j + block_size, T)
        k_tile = k[:, :, j:j_end, :]                        # (B, H, B_c, D)
        v_tile = v[:, :, j:j_end, :]                        # (B, H, B_c, D)

        scores = (q @ k_tile.transpose(-1, -2)) * scale     # (B, H, T, B_c)
        if causal:
            k_pos = torch.arange(j, j_end, device=q.device)[None, :]  # (1, B_c)
            mask = k_pos > q_pos                                      # (T, B_c)
            scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

        # Online Safe Softmax rescaling update
        tile_max = scores.amax(dim=-1, keepdim=True)        # (B, H, T, 1)
        m_new = torch.maximum(m, tile_max)                  # (B, H, T, 1)
        alpha = torch.exp(m - m_new)                        # in [0, 1], never overflows
        p_tile = torch.exp(scores - m_new)                  # (B, H, T, B_c)

        l = alpha * l + p_tile.sum(dim=-1, keepdim=True)
        acc = alpha * acc + (p_tile @ v_tile)
        m = m_new

    return acc / l


def ref_eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """Standard O(T^2) eager attention from Ch 11 used strictly as a mathematical reference."""
    T, D = q.shape[2], q.shape[3]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(D)
    if causal:
        idx = torch.arange(T, device=q.device)
        scores = scores.masked_fill((idx[None, :] > idx[:, None])[None, None, :, :], float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


# --- 1. Non-causal & causal exactness ---
torch.manual_seed(95)
q = torch.randn(2, 4, 96, 16)
k = torch.randn(2, 4, 96, 16)
v = torch.randn(2, 4, 96, 16)
err_nc = (flash_attention_tiled(q, k, v, 32, causal=False)
          - ref_eager_attention(q, k, v, causal=False)).abs().max().item()
err_c = (flash_attention_tiled(q, k, v, 32, causal=True)
         - ref_eager_attention(q, k, v, causal=True)).abs().max().item()
print(f"T=96 non-causal max err : {err_nc:.2e}")
print(f"T=96 causal     max err : {err_c:.2e}")

# --- 2. Adversarial: ragged tail T=70 (tiles 32, 32, 6) + exact autograd dQ, dK, dV ---
torch.manual_seed(97)
qa = torch.randn(2, 2, 70, 16, requires_grad=True)
ka = torch.randn(2, 2, 70, 16, requires_grad=True)
va = torch.randn(2, 2, 70, 16, requires_grad=True)
qr, kr, vr = [t.detach().clone().requires_grad_(True) for t in (qa, ka, va)]

oa = flash_attention_tiled(qa, ka, va, block_size=32, causal=True)
or_ = ref_eager_attention(qr, kr, vr, causal=True)
g = torch.randn_like(oa)
oa.backward(g)
or_.backward(g)

print(f"T=70 fwd max err        : {(oa - or_).abs().max().item():.2e}")
print(f"T=70 dQ/dK/dV max err   : {(qa.grad - qr.grad).abs().max().item():.2e} / "
      f"{(ka.grad - kr.grad).abs().max().item():.2e} / {(va.grad - vr.grad).abs().max().item():.2e}")

# --- 3. Adversarial: extreme logits (*20.0 -> raw exp(scores) overflows float32!) ---
torch.manual_seed(98)
qe = torch.randn(1, 2, 64, 16) * 20.0
ke = torch.randn(1, 2, 64, 16) * 20.0
ve = torch.randn(1, 2, 64, 16)
oe = flash_attention_tiled(qe, ke, ve, block_size=16, causal=False)
re = ref_eager_attention(qe, ke, ve, causal=False)
print(f"Extreme logits finite   : {bool(torch.isfinite(oe).all().item())} | max err: {(oe - re).abs().max().item():.2e}")
```

## Proving zero $O(T^2)$ materialization live with `TorchDispatchMode`

How do you *prove* — not merely hope — that an attention implementation truly eliminated the $(B, H, T, T)$ score matrix AND ran genuine KV-tiled online softmax?

Bring back **`TorchDispatchMode`** from [Chapter 06](06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md)! By intercepting every single `aten` op during forward execution, we can audit **two** invariants simultaneously:

1. **Peak intermediate tensor size:** `peak_numel <= 2 * B * H * T * B_c` (proving no `(B, H, T, T)` score matrix or `(T, T)` mask was ever allocated!).
2. **Maximum `exp` / reduction axis width:** `max_exp_last_dim <= block_size` AND `max_reduce_dim_len <= block_size`.
   - **Why check this second invariant?** Because someone could cheat by chunking over **queries** `Q_i` (`B_r × T`) and running ordinary one-shot softmax over all `T` keys! That shrinks the score matrix to `B_r × T` without ever implementing Online Softmax — and its `exp` and `sum`/`amax` reduction axes still have length `T > block_size`! Auditing the reduction axis guarantees true KV-tiled online rescaling.

Let's build `AttentionMemoryAuditor` cleanly and verify how it tracks peak tensor size, `aten::exp` width, and reduction width live:

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class AttentionMemoryAuditor(TorchDispatchMode):
    """Audit peak intermediate tensor numel AND max exp/reduction width."""
    def __init__(self) -> None:
        super().__init__()
        self.peak_numel = 0
        self.peak_shape: tuple[int, ...] = ()
        self.max_exp_last_dim = 0
        self.max_reduce_dim_len = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op = func.name()
        if op in {"aten::sum.dim_IntList", "aten::amax", "aten::max.dim"} and args and isinstance(args[0], torch.Tensor):
            t_in = args[0]
            dims = args[1] if len(args) > 1 else None
            dims = [dims] if isinstance(dims, int) else (dims or [])
            for d in dims:
                self.max_reduce_dim_len = max(self.max_reduce_dim_len, int(t_in.shape[d]))

        out = func(*args, **(kwargs or {}))
        self._scan(out, is_exp=("aten::exp" in op))
        return out

    def _scan(self, obj, is_exp: bool = False) -> None:
        if isinstance(obj, torch.Tensor):
            if obj.numel() > self.peak_numel:
                self.peak_numel = obj.numel()
                self.peak_shape = tuple(obj.shape)
            if is_exp and obj.ndim >= 1:
                self.max_exp_last_dim = max(self.max_exp_last_dim, int(obj.shape[-1]))
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                self._scan(item, is_exp=is_exp)


# Quick sanity check on a single (1, 2, 256, 32) score tile:
with AttentionMemoryAuditor() as audit:
    _ = torch.exp(torch.randn(1, 2, 256, 32)).sum(dim=-1, keepdim=True)
print(
    f"Auditor ready | peak={audit.peak_numel:,} {audit.peak_shape} "
    f"| max_exp={audit.max_exp_last_dim} | max_reduce={audit.max_reduce_dim_len}"
)
```

Running `AttentionMemoryAuditor` side-by-side on naive causal attention versus `flash_attention_tiled` for `(B=1, H=2, T=256, D=32)` with `block_size=32` yields:

```text
Naive peak : 131,072 elems (2, 256, 256)
Tiled peak :  16,384 elems (1, 2, 256, 32) (8.0x smaller! budget=32,768)
Tiled max_exp_last_dim=32, max_reduce_dim_len=32 (<= 32)
```

> [!example]- Unfold: Full self-contained audit runner (naive vs `flash_attention_tiled`)
> ```python
> import math
> import torch
> from torch.utils._python_dispatch import TorchDispatchMode
>
>
> class AttentionMemoryAuditor(TorchDispatchMode):
>     def __init__(self) -> None:
>         super().__init__()
>         self.peak_numel = 0
>         self.peak_shape: tuple[int, ...] = ()
>         self.max_exp_last_dim = 0
>         self.max_reduce_dim_len = 0
>
>     def __torch_dispatch__(self, func, types, args=(), kwargs=None):
>         op = func.name()
>         if op in {"aten::sum.dim_IntList", "aten::amax", "aten::max.dim"} and args and isinstance(args[0], torch.Tensor):
>             t_in = args[0]
>             dims = args[1] if len(args) > 1 else None
>             dims = [dims] if isinstance(dims, int) else (dims or [])
>             for d in dims:
>                 self.max_reduce_dim_len = max(self.max_reduce_dim_len, int(t_in.shape[d]))
>         out = func(*args, **(kwargs or {}))
>         self._scan(out, is_exp=("aten::exp" in op))
>         return out
>
>     def _scan(self, obj, is_exp: bool = False) -> None:
>         if isinstance(obj, torch.Tensor):
>             if obj.numel() > self.peak_numel:
>                 self.peak_numel = obj.numel()
>                 self.peak_shape = tuple(obj.shape)
>             if is_exp and obj.ndim >= 1:
>                 self.max_exp_last_dim = max(self.max_exp_last_dim, int(obj.shape[-1]))
>         elif isinstance(obj, (tuple, list)):
>             for item in obj:
>                 self._scan(item, is_exp=is_exp)
>
>
> def naive_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
>     T, D = q.shape[2], q.shape[3]
>     scores = (q @ k.transpose(-1, -2)) / math.sqrt(D)
>     idx = torch.arange(T, device=q.device)
>     scores = scores.masked_fill((idx[None, :] > idx[:, None])[None, None, :, :], float("-inf"))
>     return torch.softmax(scores, dim=-1) @ v
>
>
> def flash_attention_tiled(q, k, v, block_size=32, causal=True):
>     B, H, T, D = q.shape
>     scale = 1.0 / math.sqrt(D)
>     m = torch.full((B, H, T, 1), float("-inf"), device=q.device, dtype=q.dtype)
>     l = torch.zeros((B, H, T, 1), device=q.device, dtype=q.dtype)
>     acc = torch.zeros((B, H, T, D), device=q.device, dtype=q.dtype)
>     q_pos = torch.arange(T, device=q.device)[:, None] if causal else None
>     for j in range(0, T, block_size):
>         j_end = min(j + block_size, T)
>         scores = (q @ k[:, :, j:j_end, :].transpose(-1, -2)) * scale
>         if causal:
>             k_pos = torch.arange(j, j_end, device=q.device)[None, :]
>             scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
>         m_new = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
>         alpha = torch.exp(m - m_new)
>         p_tile = torch.exp(scores - m_new)
>         l = alpha * l + p_tile.sum(dim=-1, keepdim=True)
>         acc = alpha * acc + (p_tile @ v[:, :, j:j_end, :])
>         m = m_new
>     return acc / l
>
>
> torch.manual_seed(96)
> B, H, T, D, B_c = 1, 2, 256, 32, 32
> q, k, v = torch.randn(B, H, T, D), torch.randn(B, H, T, D), torch.randn(B, H, T, D)
>
> with torch.no_grad(), AttentionMemoryAuditor() as audit_naive:
>     _ = naive_causal_attention(q, k, v)
>
> with torch.no_grad(), AttentionMemoryAuditor() as audit_flash:
>     _ = flash_attention_tiled(q, k, v, block_size=B_c, causal=True)
>
> budget = 2 * B * H * T * B_c
> print(f"Naive peak : {audit_naive.peak_numel:>7,} elems {audit_naive.peak_shape}")
> print(f"Tiled peak : {audit_flash.peak_numel:>7,} elems {audit_flash.peak_shape} "
>       f"({audit_naive.peak_numel / audit_flash.peak_numel:.1f}x smaller! budget={budget:,})")
> print(f"Tiled max_exp_last_dim={audit_flash.max_exp_last_dim}, max_reduce_dim_len={audit_flash.max_reduce_dim_len} (<= {B_c})")
> ```

Look at that hard proof:
- Naive attention allocates **`131,072` elements** (flattening `(B, H, T, T)` to `(2, 256, 256)` inside batched matmul)!
- Our KV-tiled online softmax allocates at most **`16,384` elements** (`(1, 2, 256, 32)`) — **8.0× smaller**, strictly under `2 * B * H * T * B_c = 32,768`, with every `exp` and reduction staying `<= 32`!

### From our $O(T \cdot B_c)$ Python loop to real $O(B_r \cdot B_c)$ SRAM kernels

Our PyTorch teaching loop tiles only along `K`/`V` (holding a `(B, H, T, B_c)` score tile) and dispatches separate eager ops (`matmul`, `amax`, `exp`, `sum`, `matmul`) that still round-trip intermediate tiles through HBM. Real CUDA **FlashAttention** adds an **outer tiling loop over `Q` blocks of size $B_r$** and fuses the entire double loop into a single GPU kernel — shrinking the active tile to **$O(B_r \cdot B_c)$** so `Q_i`, `K_j`, `V_j`, and the running `(m, l, acc)` live completely inside on-chip **SRAM** without ever writing scores to HBM. For backward, it saves only `(out, logsumexp)` in $O(T)$ HBM and recomputes attention tiles on the fly inside SRAM, applying [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)'s activation-checkpointing tradeoff directly inside the attention kernel.

## Production attention: `F.scaled_dot_product_attention`

In real PyTorch training and serving, you should **never** hand-roll a Python tile loop for speed — instead, call PyTorch's built-in fused dispatcher **`F.scaled_dot_product_attention`** (SDPA), which automatically picks the fastest fused kernel available for your hardware, dtype, and mask:

| Backend (`SDPBackend`) | What it runs | Best hardware / constraints |
| --- | --- | --- |
| `FLASH_ATTENTION` | Fused FlashAttention-2 CUDA kernel in SRAM | NVIDIA Ampere+ GPUs (`fp16`/`bf16`), fast & $O(T)$ memory |
| `CUDNN_ATTENTION` | NVIDIA cuDNN fused FlashAttention kernel | NVIDIA Ampere/Hopper/Blackwell GPUs (`fp16`/`bf16`) |
| `EFFICIENT_ATTENTION` | xFormers memory-efficient tiled attention | Broad GPU support (`fp32`, `fp16`, `bf16`, custom float masks) |
| `MATH` | C++ reference implementation | Always available on CPU, MPS, and CUDA (exact fallback) |

Modern PyTorch also accepts **`enable_gqa=True`** directly in `F.scaled_dot_product_attention`, uniting Chapter 11's Grouped-Query Attention with fused kernels without manually repeating `K` and `V`! And if you ever need to force or verify a specific backend (for debugging or benchmarking), use the **`torch.nn.attention.sdpa_kernel`** context manager:

```python
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(12)
# Grouped-Query Attention directly via SDPA: Hq=8, Hkv=2!
q = torch.randn(2, 8, 32, 16)
k = torch.randn(2, 2, 32, 16)
v = torch.randn(2, 2, 32, 16)

# 1. Default auto-dispatch (picks Flash / cuDNN / Efficient on CUDA, Math on CPU)
out_auto = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

# 2. Explicitly pin backend(s) with sdpa_kernel
with sdpa_kernel(SDPBackend.MATH):
    out_math = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

print("SDPA GQA output shape:", tuple(out_auto.shape))
print("Auto vs Math max diff:", (out_auto - out_math).abs().max().item())
```

> [!warning] Never pass BOTH `attn_mask` and `is_causal=True` to `F.scaled_dot_product_attention`!
> `F.scaled_dot_product_attention` raises `RuntimeError` if both `attn_mask` is non-`None` and `is_causal=True`. Use `is_causal=True` alone for standard square causal prefill (`Tq == Tk`, which unlocks the fastest FlashAttention causal skip optimization!), and pass an explicit boolean/additive `attn_mask` (using Chapter 11's `offset = Tk - Tq` mask!) when decoding with a KV-cache (`Tq < Tk`) or combining padding masks.

## Common pitfalls

1. **Building a `(T, T)` causal mask outside the tile loop:** Even if you tile `K` and `V`, allocating `torch.triu(torch.ones(T, T))` brings back $O(T^2)$ memory immediately. Always compute the `(T, B_c)` mask slice per tile.
2. **Chunking over `Q` only instead of tiling over `K`/`V`:** Query-only chunking still evaluates a full-width `T`-key softmax per chunk — it avoids `(T, T)` allocation only at small `B_r`, never performs online rescaling, and fails when `T` is huge.
3. **Forgetting to rescale BOTH `l` and `acc` by `alpha = exp(m - m_new)`:** Rescaling only `l` (or dividing by `l` inside the loop using the wrong denominator) corrupts earlier tiles whenever a later tile introduces a larger logit.
4. **Calling `torch.exp(scores)` before subtracting `m_new`:** On extreme logits (e.g., `q, k ~ N(0, 20²)`), raw `exp(scores)` overflows `float32` (`> 88.7`) to `inf`, producing `inf / inf = NaN`. Always compute `exp(scores - m_new)`.
5. **Passing both `is_causal=True` and a custom `attn_mask` to `F.scaled_dot_product_attention`:** PyTorch rejects the combination; pick `is_causal=True` for square prefill or explicit `attn_mask` for rectangular KV-cache steps.

## Check your understanding

Predict before revealing each answer.

> [!question] Exercise 1 — Computing the $O(T^2)$ memory wall
> For a batch of `B = 2`, `H = 16` heads, and `T = 4096` tokens in `float32` (4 bytes/elem), how many gigabytes does a single materialized `(B, H, T, T)` score matrix occupy? How much does a single `(B, H, T, B_c)` tile with `B_c = 64` occupy?

> [!example]- Reveal answer
> - Full `(2, 16, 4096, 4096)` score matrix: $2 \times 16 \times 4096^2 \times 4\;\text{B} = 2{,}147{,}483{,}648\;\text{B} \approx \mathbf{2.15\text{ GB}}$ (just for `scores`, and another `2.15 GB` for `attn`!).
> - Tiled `(2, 16, 4096, 64)` score tile: $2 \times 16 \times 4096 \times 64 \times 4\;\text{B} \approx \mathbf{33.6\text{ MB}}$ — **`64×` smaller** (`T / B_c = 4096 / 64 = 64`)!

> [!question] Exercise 2 — Why can $\alpha = \exp(m - m_{\text{new}})$ never overflow?
> In Online Safe Softmax, we set `m_new = torch.maximum(m, tile_max)` and `alpha = torch.exp(m - m_new)`. What is the exact range of `alpha`? What happens on the very first tile when `m == -inf` and `tile_max` is finite?

> [!example]- Reveal answer
> Because `m_new >= m` always holds, `m - m_new <= 0`, so **`alpha` is always in `[0.0, 1.0]`** and can never overflow! On the very first tile (`m = -inf`, `m_new = tile_max` finite), `m - m_new = -inf`, so `alpha = exp(-inf) = 0.0` — cleanly wiping out the initial zero `l` and `acc` and loading tile 0's values directly!

> [!question] Exercise 3 — Catching a fake "tiled" attention with `TorchDispatchMode`
> A student loops over **query** chunks `q_tile = q[:, :, i:i+32, :]` and runs `F.softmax(q_tile @ k.transpose(-1, -2) * scale, dim=-1) @ v` on all `T = 256` keys at once. Its peak tensor shape is `(B, H, 32, 256)` — the exact same `numel` as `(B, H, 256, 32)`! Which `TorchDispatchMode` metric catches that this is NOT true KV-tiled Online Softmax?

> [!example]- Reveal answer
> Checking **`max_exp_last_dim <= block_size`** and **`max_reduce_dim_len <= block_size`**! In Q-only chunking, `softmax` still reduces and exponentiates across the full key dimension `T = 256 > 32`, whereas true KV-tiled Online Softmax only ever runs `amax`, `exp`, and `sum` along tiles of width `<= block_size = 32`.

> [!question] Exercise 4 — Why did our PyTorch tile loop still run slower than CUDA FlashAttention?
> Our pure-PyTorch `flash_attention_tiled` achieves exact $O(T \cdot B_c)$ intermediate tensor memory. Why is production `F.scaled_dot_product_attention` (FlashAttention backend) still vastly faster on GPUs?

> [!example]- Reveal answer
> Eager PyTorch executes each op inside the Python loop (`matmul`, `amax`, `exp`, `sum`, `matmul`) as a separate GPU kernel launch that reads from and writes back to slow global HBM. Production FlashAttention fuses the entire tiled loop into **one single GPU kernel** that keeps tiles and running `(m, l, acc)` in ultra-fast on-chip **SRAM** without round-tripping intermediate tiles to HBM — motivating our next chapter on kernel fusion and compilation!

## Key takeaways

> [!summary] Mental model capsule
> - Standard attention hits the **HBM memory-bandwidth wall** by materializing $O(T^2)$ `scores` and `attn` tensors (tens of GB at long context).
> - **Online Safe Softmax** processes KV tiles of width $B_c$ using running `(m, l, acc)`, updating `m_new = maximum(m, tile_max)`, `alpha = exp(m - m_new)`, `p_tile = exp(scores - m_new)`, `l = alpha*l + p_tile.sum(-1, keepdim=True)`, `acc = alpha*acc + p_tile @ v_tile`, and dividing `acc / l` once at the end.
> - Build causal masks **per tile** (`(T, B_c)` via `k_pos > q_pos`), handle ragged tails via `j_end = min(j + block_size, T)`, and never compute raw `exp(scores)` before subtracting `m_new`.
> - **`TorchDispatchMode`** proves both memory (`peak_numel <= 2*B*H*T*B_c`) and true online tiling (`max_exp_last_dim <= B_c`, `max_reduce_dim_len <= B_c`) live at runtime.
> - In production, call **`F.scaled_dot_product_attention`** (with `enable_gqa=True` and `sdpa_kernel` when pinning backends) to dispatch fused SRAM kernels automatically.

---

[← Previous: 11. Attention Internals — RoPE, GQA, and Compact KV-Caching](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) · [↑ Course Roadmap](index.md) · [Next: 13. `torch.compile`, Graph Breaks, and Profiling →](13%20-%20torch.compile,%20Graph%20Breaks,%20and%20Profiling.md)
