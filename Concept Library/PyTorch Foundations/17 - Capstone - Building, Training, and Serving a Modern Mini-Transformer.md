---
title: "17. Capstone — Building, Training, and Serving a Modern Mini-Transformer"
aliases:
  - Capstone — Building, Training, and Serving a Modern Mini-Transformer
  - PyTorch Capstone
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - capstone
  - transformer
  - llm
  - systems
description: Synthesize all 16 chapters into a runnable modern mini-Llama Transformer — combining custom RMSNorm, RoPE, GQA with compact KV-caching, tiled FlashAttention/SDPA, SwiGLU, AMP, checkpointing, uneven micro-batch accumulation, torch.compile, meta-device dry runs, torch.func, and FSDP2/TP scaling.
publish: true
---

> [!abstract] Central idea
> A modern Llama-style Transformer is not an opaque monolith — it is the clean composition of every single mechanism you built from scratch in Chapters 01–16: **strided views**, **custom autograd**, **`nn.Module` trees**, **RoPE + GQA + compact KV-caching**, **online tiled FlashAttention**, **AMP + checkpointing + exact micro-batch accumulation**, **`torch.compile`**, the **`c10::Dispatcher`**, **`torch.func` transforms**, and **multi-GPU FSDP2 / Tensor Parallelism**.
>
> **You will be able to:** assemble and verify a complete modern mini-Llama block (checking custom `RMSNorm` via `gradcheck` and proving `eager == tiled == SDPA`), prove exact numerical equivalence across full recomputation, 1-token streaming, and chunked KV-cache decoding, run a production compiled + AMP + checkpointed training harness with uneven micro-batch accumulation, and reason quantitatively about `meta` dry-runs, `vmap(grad)`, and FSDP2 scaling.

## Why this matters

Every chapter in this track isolated one foundational mechanism so you could verify its invariants cleanly. In production LLM engineering, all 16 chapters' mechanisms run inside the **same training and serving stack** — and a single broken invariant (an unscaled uneven micro-batch, a forgotten `position_offset` in RoPE, an unguarded weight decay on `RMSNorm`, an in-place mutation, or a mis-sized FSDP cluster) quietly corrupts training or serving.

Here is how every piece of our **Modern Mini-Llama Transformer** maps back to the chapters where you mastered it:

| Mini-Transformer Component | Exact Mechanism Used | Source Chapters |
| --- | --- | --- |
| **Normalization (`RMSNorm`)** | Custom `torch.autograd.Function` (`torch.rsqrt`, analytical `(dx, dw, None)`), verified by `float64` `gradcheck` | [Ch 05](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md), [Ch 06](06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md) |
| **Positional Encoding (`RoPE`)** | Half-split 2D rotation (`base=500_000.0`) with `position_offset` for cached decoding | [Ch 01](01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md), [Ch 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) |
| **Attention (`GQA` + Compact KV-Cache)** | `(B, Hkv, Tk, D)` cache stored *before* head expansion + offset causal mask `offset = Tk - Tq` | [Ch 02](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md), [Ch 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) |
| **Attention Kernel (`Tiled` / `SDPA`)** | KV-tiled Online Safe Softmax `(m, l, acc, alpha)` toggleable with fused `F.scaled_dot_product_attention` | [Ch 12](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md) |
| **Feed-Forward (`SwiGLU`)** | Bias-free 3-linear gated FFN (`w_gate`, `w_up`, `w_down`, exact `3 * d_model * d_ff` params) | [Ch 05](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md) |
| **Training Loop & Accumulation** | `DataLoader`, `AdamW` param groups (no decay on 1D norms), exact uneven `reduction="sum" / total_tokens`, `clip_grad_norm_`, `float(loss.item())` | [Ch 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md), [Ch 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md), [Ch 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md), [Ch 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md) |
| **Memory, Precision & Compilation** | `torch.amp.autocast('cpu', dtype=torch.bfloat16)`, `checkpoint(..., use_reentrant=False)`, `torch.compile(..., dynamic=True)`, `eval()` + `inference_mode()` | [Ch 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md), [Ch 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md), [Ch 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md), [Ch 13](13%20-%20torch.compile,%20Graph%20Breaks,%20and%20Profiling.md) |
| **Architecture, Transforms & Scaling** | `c10::Dispatcher` & `device="meta"` dry runs, safe `weights_only=True` checkpoints, `torch.func` (`vmap(grad)`, JVP/VJP), and FSDP2 (`16Ψ/N`) / Megatron TP | [Ch 14](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md), [Ch 15](15%20-%20Forward-Mode%20vs%20Reverse-Mode%20AD%20and%20torch.func.md), [Ch 16](16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md) |

---

## Capstone 1: Building and verifying the Modern Mini-Llama Block

First, assemble the complete pre-norm Transformer block (`RMSNormFunction` → `GQAAttention` with toggleable `eager` / `tiled` / `sdpa` backends → `SwiGLU`) and verify three non-negotiable invariants before training a single step:
1. **`RMSNormFunction` passes official `float64` `torch.autograd.gradcheck`** on 3D `(B, T, D)` inputs — while still upcasting `bf16`/`fp16` intermediates to `float32` safely under mixed precision!
2. **`SwiGLU` has exact bias-free `state_dict()` keys** (`w_gate.weight`, `w_up.weight`, `w_down.weight`) and exact parameter count `3 * d_model * d_ff`.
3. **Eager attention, KV-tiled Online FlashAttention, and PyTorch `SDPA` match to `~1e-7`** on both forward outputs and backward gradients — even on a ragged sequence length `T = 13` not divisible by `block_size = 8`!

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import gradcheck

torch.manual_seed(42)

# 1. Custom Autograd RMSNorm (Ch 06) — float64-exact for gradcheck & fp32-safe under bf16/fp16 AMP
class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
        calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xc, wc = x.to(calc_dtype), weight.to(calc_dtype)
        r = torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_hat = xc * r
        ctx.save_for_backward(x_hat, wc, r)
        ctx.x_dtype, ctx.w_dtype = x.dtype, weight.dtype
        return (x_hat * wc).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_hat, wc, r = ctx.saved_tensors
        go = grad_output.to(x_hat.dtype)
        g = go * wc
        dx = r * (g - x_hat * (g * x_hat).mean(dim=-1, keepdim=True))
        reduce_dims = tuple(range(go.ndim - 1))
        dw = (go * x_hat).sum(dim=reduce_dims)
        return dx.to(ctx.x_dtype), dw.to(ctx.w_dtype), None

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return RMSNormFunction.apply(x, self.weight, self.eps)

# 2. Half-split Llama-3 RoPE with position_offset for cached decoding (Ch 11)
def apply_rope(x: torch.Tensor, position_offset: int = 0, base: float = 500_000.0) -> torch.Tensor:
    T, D = x.shape[-2], x.shape[-1]
    pos = torch.arange(position_offset, position_offset + T, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=x.dtype) / D))
    freqs = torch.outer(pos, inv_freq)[None, None, :, :]  # (1, 1, T, D // 2)
    cos, sin = freqs.cos(), freqs.sin()
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

# 3. Bias-free SwiGLU Feed-Forward Network (Ch 05)
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

# 4. KV-Tiled Online Safe Softmax FlashAttention (Ch 12)
def flash_attention_tiled(q, k, v, block_size: int = 8, causal: bool = True, pos_offset: int = 0):
    B, H, Tq, D = q.shape
    Tk = k.shape[2]
    scale = 1.0 / math.sqrt(D)
    m = torch.full((B, H, Tq, 1), float("-inf"), device=q.device, dtype=q.dtype)
    l = torch.zeros((B, H, Tq, 1), device=q.device, dtype=q.dtype)
    acc = torch.zeros((B, H, Tq, D), device=q.device, dtype=q.dtype)
    q_pos = torch.arange(pos_offset, pos_offset + Tq, device=q.device)[:, None]

    for j in range(0, Tk, block_size):
        j_end = min(j + block_size, Tk)
        k_tile, v_tile = k[:, :, j:j_end, :], v[:, :, j:j_end, :]
        scores = (q @ k_tile.transpose(-2, -1)) * scale
        if causal:
            k_pos = torch.arange(j, j_end, device=q.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        m_new = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
        # Guard (-inf - (-inf)) on completely masked future tiles
        alpha  = torch.where(m_new == float("-inf"), torch.zeros_like(m), torch.exp(m - m_new))
        p_tile = torch.where(m_new == float("-inf"), torch.zeros_like(scores), torch.exp(scores - m_new))
        l = alpha * l + p_tile.sum(dim=-1, keepdim=True)
        acc = alpha * acc + p_tile @ v_tile
        m = m_new
    return acc / l

# 5. Grouped-Query Attention with Compact KV-Cache & Toggleable Kernel (Ch 11 + Ch 12)
class GQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, rope_base: float = 500_000.0):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, past_kv=None, attn_impl: str = "sdpa"):
        B, Tq, _ = x.shape
        q = self.wq(x).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, Tq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, Tq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        q = apply_rope(q, position_offset=past_len, base=self.rope_base)
        k = apply_rope(k, position_offset=past_len, base=self.rope_base)

        # Save compact (B, Hkv, Tk, D) cache BEFORE expanding heads!
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)

        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        Tk = k.shape[2]
        offset = Tk - Tq

        if attn_impl == "sdpa":
            if offset == 0:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            else:
                q_pos = torch.arange(offset, Tk, device=x.device)[:, None]
                k_pos = torch.arange(Tk, device=x.device)[None, :]
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=(k_pos <= q_pos))
        elif attn_impl == "tiled":
            out = flash_attention_tiled(q, k_exp, v_exp, block_size=8, causal=True, pos_offset=offset)
        else:
            scores = (q @ k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
            q_pos = torch.arange(offset, Tk, device=x.device)[:, None]
            k_pos = torch.arange(Tk, device=x.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            out = F.softmax(scores, dim=-1) @ v_exp

        out = out.transpose(1, 2).contiguous().view(B, Tq, self.n_heads * self.head_dim)
        return self.wo(out), present_kv

class MiniLlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn  = GQAAttention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn   = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, past_kv=None, attn_impl: str = "sdpa"):
        attn_out, present_kv = self.attn(self.norm1(x), past_kv=past_kv, attn_impl=attn_impl)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, present_kv

# --- Verification Suite ---
x64 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
w64 = torch.randn(8, dtype=torch.float64, requires_grad=True)
print("RMSNorm gradcheck (3D float64):", gradcheck(RMSNormFunction.apply, (x64, w64, 1e-6)))

ffn = SwiGLU(d_model=32, d_ff=80)
print("SwiGLU keys  :", sorted(ffn.state_dict().keys()))
print("SwiGLU params:", sum(p.numel() for p in ffn.parameters()), "==", 3 * 32 * 80)

block = MiniLlamaBlock(d_model=32, n_heads=4, n_kv_heads=2, d_ff=80)
x_in = torch.randn(2, 13, 32)  # ragged T=13 not divisible by block_size=8
results = {}
for impl in ("eager", "tiled", "sdpa"):
    x_req = x_in.clone().requires_grad_(True)
    y, kv = block(x_req, attn_impl=impl)
    y.sum().backward()
    results[impl] = (y.detach(), x_req.grad.detach())
    block.zero_grad()

print("Tiled vs Eager fwd max diff:", f"{(results['tiled'][0] - results['eager'][0]).abs().max().item():.2e}")
print("SDPA  vs Eager fwd max diff:", f"{(results['sdpa'][0]  - results['eager'][0]).abs().max().item():.2e}")
print("Tiled vs Eager bwd max diff:", f"{(results['tiled'][1] - results['eager'][1]).abs().max().item():.2e}")
print("SDPA  vs Eager bwd max diff:", f"{(results['sdpa'][1]  - results['eager'][1]).abs().max().item():.2e}")
print("Compact KV-cache shape     :", tuple(kv[0].shape), "(2x smaller than Hq=4)")
```

Look closely at `out.transpose(1, 2).contiguous().view(...)` in `GQAAttention`: that single line synthesizes [Chapter 02](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md) — transposing `(B, H, Tq, D)` to `(B, Tq, H, D)` makes the tensor non-contiguous, so `.view()` requires `.contiguous()` first!

---

## Capstone 2: Streaming and chunked KV-cache decoding equivalence proof

In serving, you never want to re-run attention over the entire prompt every time you generate one new token. Instead, you **prefill** the prompt once to populate each layer's compact `(B, Hkv, Tk, D)` KV-cache, then decode either **1 token at a time** (standard autoregressive decoding) or **multi-token chunks** (speculative decoding / prompt continuation).

Both cached modes MUST produce **bit-for-bit (within `float32` tolerance `1e-5`) identical logits** to full recomputation. That equivalence depends on two exact invariants from [Chapter 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md):
1. Passing `position_offset = past_len` into `apply_rope` so newly decoded tokens rotate at their true absolute positions `[past_len, ..., past_len + Tq - 1]`.
2. Building the causal mask with `offset = Tk - Tq` (`k_pos > q_pos`, where `q_pos` starts at `offset`), which unifies prefill (`offset == 0`), 1-token streaming (`Tq == 1`), and multi-token chunked decode (`Tq > 1`) in one formula!

Verify all three execution paths on a 2-layer `MiniServeLM` with `Hq = 8, Hkv = 2` (**4× KV-cache compression**) under `model.eval()` and `torch.inference_mode()`:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)

def apply_rope(x: torch.Tensor, position_offset: int = 0, base: float = 500_000.0) -> torch.Tensor:
    T, D = x.shape[-2], x.shape[-1]
    pos = torch.arange(position_offset, position_offset + T, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=x.dtype) / D))
    freqs = torch.outer(pos, inv_freq)[None, None, :, :]
    cos, sin = freqs.cos(), freqs.sin()
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class CachedGQABlock(nn.Module):
    def __init__(self, d_model: int = 32, n_heads: int = 8, n_kv_heads: int = 2, d_ff: int = 64):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, past_kv=None):
        h = self.norm1(x)
        B, Tq, _ = h.shape
        q = self.wq(h).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, Tq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, Tq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        q = apply_rope(q, position_offset=past_len)
        k = apply_rope(k, position_offset=past_len)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)  # compact (B, Hkv=2, Tk, D)

        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        Tk = k.shape[2]
        offset = Tk - Tq

        scores = (q @ k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        q_pos = torch.arange(offset, Tk, device=x.device)[:, None]
        k_pos = torch.arange(Tk, device=x.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = (F.softmax(scores, dim=-1) @ v_exp).transpose(1, 2).contiguous().view(B, Tq, -1)

        x = x + self.wo(attn)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, present_kv

class MiniServeLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 2, n_heads: int = 8, n_kv_heads: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)  # learnable (vocab, d_model) token lookup table
        self.layers = nn.ModuleList([CachedGQABlock(d_model, n_heads, n_kv_heads) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor, past_kvs=None):
        x = self.embed(idx)
        new_kvs = []
        for i, layer in enumerate(self.layers):
            past = None if past_kvs is None else past_kvs[i]
            x, kv = layer(x, past_kv=past)
            new_kvs.append(kv)
        return self.lm_head(self.norm(x)), new_kvs

model = MiniServeLM().eval()
tokens = torch.tensor([[3, 14, 15, 9, 26, 5, 35, 8]])  # (B=1, T=8)

with torch.inference_mode():
    # Path 1: Full recomputation baseline (no cache)
    logits_full, _ = model(tokens)

    # Path 2: Prefill 4 tokens, then 1-token streaming decode for tokens 4..7
    out_prefill, kvs = model(tokens[:, :4])
    stream_parts = [out_prefill]
    for t in range(4, 8):
        out_t, kvs = model(tokens[:, t : t + 1], past_kvs=kvs)
        stream_parts.append(out_t)
    logits_stream = torch.cat(stream_parts, dim=1)

    # Path 3: Multi-token chunked / speculative decode: chunks of (3, 2, 3)
    c1, ckvs = model(tokens[:, 0:3])
    c2, ckvs = model(tokens[:, 3:5], past_kvs=ckvs)
    c3, ckvs = model(tokens[:, 5:8], past_kvs=ckvs)
    logits_chunked = torch.cat([c1, c2, c3], dim=1)

print("1-token streaming max diff:", f"{(logits_stream - logits_full).abs().max().item():.2e}")
print("Chunked (3+2+3) max diff  :", f"{(logits_chunked - logits_full).abs().max().item():.2e}")
print("Cached K shape per layer  :", tuple(kvs[0][0].shape), "(4x smaller than Hq=8!)")
assert torch.allclose(logits_stream, logits_full, atol=1e-5)
assert torch.allclose(logits_chunked, logits_full, atol=1e-5)
print("Streaming & chunked KV-cache equivalence verified!")
```

---

## Capstone 3: End-to-end production training harness

Now put the entire training stack together on a learnable next-token task (`target[t] = (input[t] + 1) % vocab`) — combining **every** production guard from Stages II, III, and IV:
- **`DataLoader` + deterministic `torch.Generator`** ([Chapter 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md))
- **Exact uneven micro-batch gradient accumulation** (`N = 10` split into chunks `4, 4, 2` via `reduction="sum" / total_tokens`, verified against full-batch gradients to `~1e-8`! — [Chapter 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md))
- **`AdamW` with separate parameter groups** skipping weight decay on 1D `RMSNorm` weights ([Chapter 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md))
- **`torch.amp.autocast("cpu", dtype=torch.bfloat16)`** + **`checkpoint(blk, x, use_reentrant=False)`** ([Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md))
- **`torch.compile(model, dynamic=True)`** so uneven chunk sizes `4` and `2` share one compiled symbolic graph without recompilation thrashing ([Chapter 13](13%20-%20torch.compile,%20Graph%20Breaks,%20and%20Profiling.md))
- **`clip_grad_norm_`**, **`float(loss.item())`** (zero graph leak!), and **`model.eval()` + `torch.inference_mode()`** validation ([Chapter 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md), [Chapter 05](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md))!

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)

class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps=1e-6):
        calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xc, wc = x.to(calc_dtype), weight.to(calc_dtype)
        r = torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_hat = xc * r
        ctx.save_for_backward(x_hat, wc, r)
        ctx.x_dtype, ctx.w_dtype = x.dtype, weight.dtype
        return (x_hat * wc).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x_hat, wc, r = ctx.saved_tensors
        go = grad_output.to(x_hat.dtype)
        g = go * wc
        dx = r * (g - x_hat * (g * x_hat).mean(dim=-1, keepdim=True))
        dw = (go * x_hat).sum(dim=tuple(range(go.ndim - 1)))
        return dx.to(ctx.x_dtype), dw.to(ctx.w_dtype), None

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return RMSNormFunction.apply(x, self.weight, self.eps)

def apply_rope(x: torch.Tensor, base: float = 500_000.0) -> torch.Tensor:
    T, D = x.shape[-2], x.shape[-1]
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=x.dtype) / D))
    freqs = torch.outer(pos, inv_freq)[None, None, :, :]
    cos, sin = freqs.cos(), freqs.sin()
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class TrainBlock(nn.Module):
    def __init__(self, d_model: int = 32, n_heads: int = 4, n_kv_heads: int = 2, d_ff: int = 64):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        B, T, _ = h.shape
        q = apply_rope(self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        k = apply_rope(self.wk(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2))
        v = self.wv(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.n_heads // self.n_kv_heads
        attn = F.scaled_dot_product_attention(
            q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True
        )
        x = x + self.wo(attn.transpose(1, 2).contiguous().view(B, T, -1))
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

class MiniLlamaLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 32, n_layers: int = 2, use_checkpoint: bool = True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([TrainBlock(d_model) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.lm_head(self.norm(x))

# Synthetic next-token dataset: target[t] = (input[t] + 1) % vocab
vocab, seq_len = 32, 12
X_all = torch.randint(0, vocab, (30, seq_len))
Y_all = (X_all + 1) % vocab
gen = torch.Generator().manual_seed(42)
train_loader = DataLoader(TensorDataset(X_all[:20], Y_all[:20]), batch_size=10, shuffle=True, generator=gen)
val_loader   = DataLoader(TensorDataset(X_all[20:], Y_all[20:]), batch_size=10, shuffle=False)

model = MiniLlamaLM(vocab=vocab, d_model=32, n_layers=2, use_checkpoint=True)

# 1. Prove exact uneven micro-batch gradient accumulation (N=10 -> chunks 4, 4, 2)
xb_test, yb_test = X_all[:10], Y_all[:10]
model.train()
model.zero_grad()
F.cross_entropy(model(xb_test).reshape(-1, vocab), yb_test.reshape(-1), reduction="mean").backward()
full_grads = [p.grad.clone() for p in model.parameters()]

model.zero_grad()
total_tokens = yb_test.numel()
for xm, ym in zip(torch.chunk(xb_test, 3, dim=0), torch.chunk(yb_test, 3, dim=0)):
    micro_loss = F.cross_entropy(model(xm).reshape(-1, vocab), ym.reshape(-1), reduction="sum") / total_tokens
    micro_loss.backward()
max_diff = max((p.grad - fg).abs().max().item() for p, fg in zip(model.parameters(), full_grads))
print(f"Uneven accum (4,4,2) vs full-batch max grad diff: {max_diff:.2e}")

# 2. Separate AdamW param groups: skip weight decay on 1D RMSNorm weights
decay_params   = [p for p in model.parameters() if p.ndim >= 2]
nodecay_params = [p for p in model.parameters() if p.ndim < 2]
optimizer = torch.optim.AdamW(
    [{"params": decay_params, "weight_decay": 0.01},
     {"params": nodecay_params, "weight_decay": 0.0}],
    lr=3e-2,
)
print(f"Param groups -> decay: {len(decay_params)} tensors | no-decay (norms): {len(nodecay_params)} tensors")

# 3. Compile with dynamic=True (Ch 13) so uneven chunks (4, 4, 2) reuse 1 compiled graph!
compiled_model = torch.compile(model, dynamic=True)
history = []
for epoch in range(4):
    model.train()
    epoch_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad(set_to_none=True)
        total_tokens = yb.numel()
        step_loss = 0.0
        for xm, ym in zip(torch.chunk(xb, 3, dim=0), torch.chunk(yb, 3, dim=0)):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                logits = compiled_model(xm)
                loss = F.cross_entropy(logits.reshape(-1, vocab), ym.reshape(-1), reduction="sum") / total_tokens
            loss.backward()
            step_loss += float(loss.item())  # Python float -> zero graph memory leak!
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += step_loss / len(train_loader)
    history.append(round(epoch_loss, 4))

# 4. Eval mode + inference_mode validation
model.eval()
with torch.inference_mode():
    val_loss = sum(
        float(F.cross_entropy(model(xv).reshape(-1, vocab), yv.reshape(-1)).item())
        for xv, yv in val_loader
    ) / len(val_loader)

print("Train loss per epoch:", history)
print(f"Final val loss      : {val_loss:.4f} (random baseline ln(32)={torch.tensor(32.0).log().item():.4f})")
assert history[-1] < history[0] and val_loss < 0.5
```

Watch every chapter fire in harmony: in just 4 tiny epochs on CPU, the compiled, `bfloat16`-autocast, activation-checkpointed, uneven-accumulated mini-Llama drops from random guessing (`ln(32) = 3.4657`) down to near-zero validation loss (`< 0.1`)!

---

## Explore all four interactive PyTorch labs

All four interactive PyTorch sandboxes are unlocked as permanent reference tools. Experiment with **4-Bucket Training Memory & Checkpointing**, **FP32/BF16/FP16 & `GradScaler`**, and **Online Tiled Softmax** side by side below — or open the Storage/Strides, Autograd/Grad-Modes, and Distributed Collectives/FSDP labs directly:

<iframe class="note-explorer pytorch-memory-lab" title="Full training memory, AMP, and online FlashAttention lab" src="../Media/PyTorch/training-memory-lab.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

- [Open the full Storage, Strides & `_version` Lab](../Media/PyTorch/storage-strides-lab.htm)
- [Open the full Diamond Autograd DAG & Grad-Modes Lab](../Media/PyTorch/autograd-dag-lab.htm)
- [Open the full Training Memory, AMP & FlashAttention Lab](../Media/PyTorch/training-memory-lab.htm)
- [Open the full Distributed Collectives & FSDP Lab](../Media/PyTorch/distributed-scaling-lab.htm)

---

## One-page PyTorch internals cheat sheet

| Question | Canonical PyTorch Pattern | Key Invariant / Gotcha | Chapter |
| --- | --- | --- | --- |
| Bridge NumPy cleanly & avoid loops | `torch.as_tensor(arr, dtype=torch.float32)`, `idx[None, :] >= idx[:, None]`, `L @ x` | `as_tensor` shares memory when dtype matches; preserve `x.dtype` via `.to(x.dtype)` | [Ch 01](01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md) |
| Reason about memory & zero-copy views | `untyped_storage().data_ptr()`, `.stride()`, `.storage_offset()`, `.is_contiguous()`, `.expand()` | Strides & offset are in **elements** (not bytes!); `.view()` requires contiguity; `.expand()` sets `stride=0` | [Ch 02](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md) |
| Trace reverse-mode AD & manual SGD | `requires_grad=True` at creation, `loss.backward()`, `with torch.no_grad(): w -= lr * w.grad; w.grad.zero_()` | Reverse topo order with **`+=` accumulation** (Diamond DAGs!); `.float()` after `requires_grad=True` breaks `is_leaf` | [Ch 03](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md) |
| Prevent autograd crashes & leaks | Out-of-place ops, `detach()`, `no_grad()`, `inference_mode()`, `float(loss.item())` | In-place ops bump `_version` and break saved tensors; storing `loss` instead of `.item()` leaks the entire DAG | [Ch 04](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md) |
| Build modules & test train/eval modes | `nn.Parameter`, `register_buffer`, `state_dict()`, `model.train()`/`eval()`, hooks, bias-free `SwiGLU` | Inverted Dropout invariants: `E[train(x)] == x` (`1/(1-p)` scaling) & `eval(x) == x` deterministically | [Ch 05](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md) |
| Plug in custom VJP & audit ops live | `torch.autograd.Function`, `ctx.save_for_backward`, `gradcheck` (`float64`), `TorchDispatchMode` | Return 1-to-1 tuple with `None` for non-tensor args; sum `dw` over `tuple(range(ndim - 1))` | [Ch 06](06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md) |
| Train cleanly & accumulate micro-batches | `F.cross_entropy`, `AdamW` param groups, `zero_grad(set_to_none=True)`, `reduction="sum" / total_n`, `clip_grad_norm_` | Naive `loss / accum_steps` over-weights uneven last chunks; BatchNorm breaks micro-batch equivalence | [Ch 07](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md) |
| Stream batches reproducibly | `Dataset`, `DataLoader(..., collate_fn=..., num_workers=..., generator=...)`, `pad_sequence` | Always pass a `torch.Generator` + `worker_init_fn` for reproducible multi-worker pipelines | [Ch 08](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md) |
| Manage devices & async queues | `device=x.device`, `pin_memory=True` + `non_blocking=True`, `synchronize()` | `.to()` copies tensors but mutates `nn.Module` in-place; `.item()` inside hot loops stalls async queues | [Ch 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md) |
| Fit huge models in VRAM | 4 VRAM buckets, `torch.amp.autocast(dev, dtype=...)`, `GradScaler`, `checkpoint(..., use_reentrant=False)` | `bf16` keeps `fp32`'s 8-bit exponent (no `GradScaler` needed); `fp16` needs `GradScaler`; checkpointing adds ~33% fwd compute | [Ch 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md) |
| Build modern LLM causal attention | Half-split `apply_rope` (`base=500_000`), GQA `repeat_interleave`/`.expand()`, compact `(B, Hkv, Tk, D)` cache | Cache BEFORE head expansion; offset causal mask `offset = Tk - Tq` unifies prefill, 1-token, and chunked decode | [Ch 11](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) |
| Break the $O(T^2)$ attention memory wall | KV-tiled Online Safe Softmax (`m, l, acc`, $\alpha = \exp(m - m_{\text{new}})$), `F.scaled_dot_product_attention` | Never materialize `(B, H, T, T)` scores; verify $O(T \cdot B_c)$ peak allocation via `TorchDispatchMode` | [Ch 12](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md) |
| Compile graphs & profile bottlenecks | `torch.compile(..., dynamic=True)`, `torch._dynamo.explain`, `fullgraph=True`, `torch.profiler.profile` | Audit silent graph breaks; sort profiler tables by **`Self` time**, not `Total` time | [Ch 13](13%20-%20torch.compile,%20Graph%20Breaks,%20and%20Profiling.md) |
| Debug production runs & inspect internals | `c10::Dispatcher` (`DispatchKeySet`), `device="meta"`, `torch.load(..., weights_only=True, map_location="cpu")`, `set_detect_anomaly(True)` | `meta` allocates 0 physical bytes (`data_ptr == 0`); `weights_only=True` blocks pickle RCE; disable anomaly detection after debugging | [Ch 14](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md) |
| Differentiate & vectorize functionally | `torch.func` (`jvp`, `vjp`, `jacfwd`, `jacrev`, `functional_call`, `vmap(grad)`) | Forward-mode JVP sweeps columns ($O(n)$, zero tape); reverse-mode VJP sweeps rows ($O(m)$); use `in_dims=(None, 0, 0)` to share params | [Ch 15](15%20-%20Forward-Mode%20vs%20Reverse-Mode%20AD%20and%20torch.func.md) |
| Scale beyond one GPU | `AllReduce == ReduceScatter + AllGather`, `DDP`, `fully_shard` (FSDP2/`DTensor`), Megatron Column+Row TP | FSDP2 shrinks static state $N\times$ (`16Ψ/N`) for `1.5×` comm (`3Ψ` vs `2Ψ`); keep TP inside NVLink nodes and FSDP2 across nodes | [Ch 16](16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md) |

---

## Mastery self-test

Solve all six challenges on paper or in a blank file **before** unfolding the answers.

> [!question] Challenge 1 — Storage, strides, and zero-stride `.expand()` (Ch 02)
> Given `x = torch.arange(24, dtype=torch.float32).reshape(4, 6)`, predict `(shape, stride, storage_offset, is_contiguous, shares_storage)` **without running Python** for:
> 1. `a = x[1:, 2:]`
> 2. `b = x[:, :1].expand(4, 6)`
> 3. `c = x.T.contiguous()`
> 4. Which of `a`, `b`, `c` raise a `RuntimeError` on `.view(-1)`, and why?

> [!example]- Reveal answer
> Base `x` has `shape=(4, 6)`, `stride=(6, 1)` (in elements!), `storage_offset=0`.
> 1. **`a = x[1:, 2:]`**: `shape=(3, 4)`, `stride=(6, 1)`, `storage_offset = 1*6 + 2*1 = 8`, `is_contiguous=False`, `shares_storage=True`.
> 2. **`b = x[:, :1].expand(4, 6)`**: `shape=(4, 6)`, `stride=(6, 0)`, `storage_offset=0`, `is_contiguous=False`, `shares_storage=True`.
> 3. **`c = x.T.contiguous()`**: `shape=(6, 4)`, `stride=(4, 1)`, `storage_offset=0`, `is_contiguous=True`, `shares_storage=False` (fresh buffer allocated).
> 4. **Both `a` and `b` raise `RuntimeError` on `.view(-1)`** because neither is contiguous (`a` skips columns `0..1` between rows; `b` repeats each row element 6 times with `stride=0`), so no single 1D stride can represent their elements. `c.view(-1)` succeeds with zero copy.

> [!question] Challenge 2 — Diamond autograd `+=` and view-aliased `_version` crashes (Ch 03 + Ch 04)
> 1. On the Diamond DAG `h = x * y + x; z = h * h + x**3` at `x = 2.0, y = 3.0`, compute the exact analytical `dz/dx` and explain what wrong value a buggy autograd engine using `=` instead of `+=` produces.
> 2. Why does the snippet below crash during `.backward()`, even though `x` itself was never written to directly?
>    ```python
>    x = torch.randn(4, 4, requires_grad=True)
>    y = x.relu()
>    v = y[0]
>    v += 1.0
>    y.sum().backward()
>    ```

> [!example]- Reveal answer
> 1. Forward: `h = 2*3 + 2 = 8`, `z = 64 + 8 = 72`.
>    Backward:
>    - `dz/dh = 2*h = 16`
>    - `x` receives gradient from **three** paths: `dz/dx = (dz/dh)*(y + 1) + 3*x^2 = 16*(3 + 1) + 3*(4) = 64 + 12 = 76.0` (equivalently `16*3 + 16*1 + 12 = 76.0`).
>    - A buggy engine using `=` overwrites earlier paths with whichever parent visits `x` last (e.g., `16*3 = 48` or `16` or `12`), silently corrupting gradients.
> 2. `v = y[0]` is a **view sharing storage and `_version` counter** with `y`. Executing `v += 1.0` mutates `y`'s underlying storage in-place and increments `y._version` (`0 → 1`). Because `ReluBackward0` saved `y` at version `0` to compute its mask (`y > 0`), `y.sum().backward()` detects the version mismatch and raises `RuntimeError`. Fix: use out-of-place `y = y + ...` or clone before mutating.

> [!question] Challenge 3 — Inverted Dropout invariants and uneven micro-batch bias (Ch 05 + Ch 07)
> 1. State the two behavioral invariants any valid **Inverted Dropout** layer (`p = 0.5`) must satisfy in `train()` vs `eval()` mode, and explain why checking `cls is nn.Dropout` is a terrible unit test.
> 2. A dataset batch of `N = 30` examples is split with `torch.chunk(..., 4)` into chunks of sizes `8, 8, 8, 6`. If you compute `loss = F.cross_entropy(logits, yb, reduction="mean") / 4` per chunk, how much **more weight** does each example in the last chunk get compared to an example in the first chunk? Write the 1-line exact fix.

> [!example]- Reveal answer
> 1. **Two invariants:** (a) In `train()` mode, kept activations are scaled by `1 / (1 - p)` so `E[layer(x)] ≈ x` (e.g., on `torch.ones(50_000)`, the mean stays close to `1.0`, not `0.5`, while variance is non-zero); (b) in `eval()` mode, `layer(x)` is the **exact deterministic identity** (`torch.allclose(layer(x), x)`). Checking `cls is nn.Dropout` rejects valid custom implementations — test the *invariants* instead.
> 2. Under naive `mean / 4`: each sample in a size-8 chunk gets weight `1 / (4 * 8) = 1/32`, whereas each sample in the size-6 chunk gets weight `1 / (4 * 6) = 1/24` — that is **`(1/24) / (1/32) = 4/3 = 1.333×` (33.3% over-weighted!)**.
>    **Exact 1-line fix:**
>    ```python
>    loss = F.cross_entropy(logits, yb, reduction="sum") / total_n
>    ```
>    Every single one of the `30` samples now gets exact weight `1/30`.

> [!question] Challenge 4 — Analytical 3D `RMSNorm` backward & `TorchDispatchMode` auditor (Ch 06 + Ch 12)
> 1. In `RMSNormFunction.backward(ctx, grad_output)` for an input `x` of shape `(B, T, D)` and weight `w` of shape `(D,)`, why must `dw` sum over `tuple(range(grad_output.ndim - 1))` instead of `dim=0`, and why must `backward` return `(dx, dw, None)`?
> 2. Write a minimal `TorchDispatchMode` subclass that tracks the **maximum single-tensor element count** allocated inside its `with` block and verify it live on a `(4, 64)` tensor op.

> [!example]- Reveal answer
> 1. `w` has shape `(D,)` and broadcasts across **all leading axes** (`dim=0` for 2D `(N, D)`, `(0, 1)` for 3D `(B, T, D)`). Summing only `dim=0` on a 3D input leaves shape `(T, D)` instead of `(D,)`, crashing autograd. Returning `(dx, dw, None)` matches `forward(ctx, x, weight, eps)` 1-to-1: `eps` is a non-tensor float, so its gradient slot must be `None`.
> 2. Minimal runnable `TorchDispatchMode` peak-element auditor:
>    ```python
>    import torch
>    from torch.utils._python_dispatch import TorchDispatchMode
>
>    class PeakNumelAuditor(TorchDispatchMode):
>        def __init__(self):
>            self.peak_numel = 0
>
>        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
>            out = func(*args, **(kwargs or {}))
>            tensors = [out] if isinstance(out, torch.Tensor) else (
>                [t for t in out if isinstance(t, torch.Tensor)] if isinstance(out, (tuple, list)) else []
>            )
>            for t in tensors:
>                self.peak_numel = max(self.peak_numel, t.numel())
>            return out
>
>    x = torch.randn(4, 64)
>    with PeakNumelAuditor() as audit:
>        y = (x @ x.T) + 1.0          # (4, 4) -> 16 elements
>        z = x * 2.0                  # (4, 64) -> 256 elements
>    print("Peak tensor numel:", audit.peak_numel)  # 256
>    assert audit.peak_numel == 256
>    ```

> [!question] Challenge 5 — GQA KV-cache compression, offset mask, and Online Softmax rescaling (Ch 11 + Ch 12)
> 1. A model has `Hq = 32` query heads and `Hkv = 8` KV heads. By what factor does storing compact `(B, Hkv, Tk, D)` caches before head expansion shrink KV-cache VRAM?
> 2. During chunked speculative decoding, `past_len = 10` tokens are cached and `Tq = 3` new query tokens arrive (`Tk = 13`). Write the exact 3 lines building the `(3, 13)` boolean causal mask (`True` = masked out) and state which keys query token `1` (middle token of the chunk) is allowed to attend to.
> 3. In Online Safe Softmax, after Tile 0 you have running max `m = 2.0`, normalizer `l = 1.5`, and unnormalized accumulator `acc = 3.0`. Tile 1 arrives with a single score `s = 4.0` and value `v = 10.0`. Compute `m_new`, `alpha`, `l_new`, `acc_new`, and the resulting output `acc_new / l_new`.

> [!example]- Reveal answer
> 1. **`32 / 8 = 4×` smaller KV-cache VRAM** (and `4×` less HBM bandwidth read per decode token!).
> 2. Offset causal mask:
>    ```python
>    import torch
>
>    Tk, Tq = 13, 3
>    offset = Tk - Tq                                   # 10
>    q_pos = torch.arange(offset, Tk)[:, None]          # [[10], [11], [12]]
>    k_pos = torch.arange(Tk)[None, :]                  # [[0, 1, ..., 12]]
>    masked = k_pos > q_pos                             # (3, 13) bool
>    assert masked[1].tolist() == [False] * 12 + [True] # q_pos=11 attends to keys 0..11, masks key 12
>    print("Chunked causal mask verified:", tuple(masked.shape))
>    ```
>    Query token `1` sits at absolute position `11`, so it attends to keys **`0..11`** and masks only key **`12`**.
> 3. Online Safe Softmax update:
>    - `m_new = max(2.0, 4.0) = 4.0`
>    - `alpha = exp(2.0 - 4.0) = exp(-2) ≈ 0.1353`
>    - `p_tile = exp(4.0 - 4.0) = 1.0`
>    - `l_new = alpha * 1.5 + 1.0 ≈ 1.2030`
>    - `acc_new = alpha * 3.0 + 1.0 * 10.0 ≈ 10.4060`
>    - Output: `acc_new / l_new ≈ 10.4060 / 1.2030 ≈ 8.6500` — mathematically identical to computing full softmax across both tiles at once!

> [!question] Challenge 6 — `device="meta"` dry-run, `vmap(grad)` per-sample gradients, and FSDP2 scaling (Ch 14 + Ch 15 + Ch 16)
> 1. You instantiate a **16-layer** Transformer (`d_model = 4096`, `d_ff = 14336`, roughly `Ψ = 4 × 10^9` trainable parameters) inside `with torch.device("meta"):` on a laptop. How many **physical bytes of RAM** do its parameters allocate, and what is its **static mixed-precision `AdamW` VRAM per GPU** (`16 B/param`) when sharded across **`N = 8` GPUs with FSDP2** versus replicated with **DDP**?
> 2. Write a 6-line runnable snippet using `functional_call` + `vmap(grad(...))` to compute **exact per-sample gradients** for a 2-layer bias-free MLP on a batch of `B = 8` samples (`x: (8, 6)`, `y: (8, 3)`), and verify the output gradient tensor shape for the first weight matrix.

> [!example]- Reveal answer
> 1. - **Physical RAM on `device="meta"`:** **`0 bytes`** (every parameter has `data_ptr() == 0` because `Meta` is a storage-free `DispatchKey`).
>    - **Total static AdamW state:** `16 B/param × 4B = 64 GB`.
>    - **DDP (`N = 8`):** **`64 GB / GPU`** (replicated), communication volume `2Ψ`.
>    - **FSDP2 (`N = 8`):** **`64 / 8 = 8 GB / GPU`** (`8×` smaller!), communication volume `3Ψ` (`AllGather` fwd + `AllGather` bwd + `ReduceScatter` bwd).
> 2. Loop-free per-sample gradients via `functional_call` + `vmap(grad)` (plus `meta` verification):
>    ```python
>    import torch
>    import torch.nn as nn
>    import torch.nn.functional as F
>    from torch.func import functional_call, grad, vmap
>
>    torch.manual_seed(0)
>    with torch.device("meta"):
>        meta_proj = nn.Linear(4096, 14336, bias=False)
>    assert meta_proj.weight.data_ptr() == 0  # 0 physical bytes!
>
>    mlp = nn.Sequential(nn.Linear(6, 12, bias=False), nn.SiLU(), nn.Linear(12, 3, bias=False))
>    params = dict(mlp.named_parameters())
>    xb, yb = torch.randn(8, 6), torch.randn(8, 3)
>
>    def loss_fn(p, x_one, y_one):
>        return F.mse_loss(functional_call(mlp, p, (x_one,)), y_one)
>
>    per_sample = vmap(grad(loss_fn), in_dims=(None, 0, 0))(params, xb, yb)
>    assert per_sample["0.weight"].shape == (8, 12, 6)
>    print("Verified meta data_ptr=0 & per-sample grad shape:", tuple(per_sample["0.weight"].shape))
>    ```

**Spaced recall:** Close these notes today and rebuild `GQAAttention` + `apply_rope(..., position_offset)` from a blank editor. Tomorrow, write `RMSNormFunction` and verify it with `float64` `gradcheck` without peeking; next week, implement KV-tiled Online FlashAttention, write a `vmap(grad)` per-sample gradient test, and compute DDP vs FSDP2 memory and collective budgets from memory.

---

## Key takeaways

> [!summary] Mental model capsule
> - **PyTorch is transparent all the way down:** every high-level LLM block reduces to strided `UntypedStorage` buffers, a key-peeling `c10::Dispatcher`, a version-guarded reverse-mode autograd DAG, `nn.Module` parameter trees, explicit memory-hierarchy scheduling, guarded FX graph compilation, and four symmetric distributed collectives.
> - **Verify invariants, not just loss curves:** `gradcheck` in `float64`, `eager == tiled == SDPA` equivalence, `full == streaming == chunked` KV-cache equivalence, exact uneven micro-batch gradient parity, `device="meta"` dry-runs, `weights_only=True` resumable checkpoints, `TorchDispatchMode` peak-memory audits, and `torch._dynamo.explain` graph-break checks catch bugs before they burn compute.
> - **You now hold the full PyTorch systems stack** — from single-tensor strides and the C++ Dispatcher to functional `torch.func` transforms, `torch.compile`, and multi-GPU FSDP2 / Megatron Tensor Parallelism.

---

[← Previous: 16. Distributed Collectives and Scaling Beyond One GPU](16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md) · [↑ Course Roadmap](index.md)
