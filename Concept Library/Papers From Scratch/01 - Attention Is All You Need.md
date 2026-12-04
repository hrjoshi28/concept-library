---
title: "01. Attention Is All You Need (Vaswani et al., 2017)"
aliases:
  - Attention Is All You Need
  - Transformer From Scratch
topic: Papers From Scratch
status: Ready
tags:
  - papers
  - transformer
  - attention
  - pytorch
  - vaswani-2017
description: Build the complete Vaswani et al. (2017) Encoder-Decoder Transformer from scratch in PyTorch across 10 progressive steps — from tokenization and sinusoidal encodings to multi-head cross-attention, custom LayerNorm, weight tying, and a verified end-to-end seq2seq training run.
publish: true
---

> [!abstract] Central idea
> *Attention Is All You Need* (Vaswani et al., 2017) replaced recurrence and convolutions entirely with stacked **multi-head attention** and **position-wise feed-forward layers**, connected by residual streams and Layer Normalization. Dropping recurrence gave every pair of tokens an $O(1)$ path length and unlocked massive training parallelism across GPUs.
>
> **You will be able to:** implement every component of the 2017 Encoder-Decoder Transformer in clean PyTorch from scratch across 10 progressive bricks, prove the sinusoidal relative-shift identity and causal/padding mask invariants numerically, tie embeddings with the output projection, train the full model end-to-end with the paper's Noam warmup schedule to **100% exact sequence reversal accuracy** on CPU, and map every 2017 design choice to modern LLMs like Llama-3 and DeepSeek.

---

## Paper blueprint & build roadmap

Before writing code, anchor the exact dimensions of the original paper alongside the compact CPU-trainable configuration we will verify end-to-end in Step 10:

| Hyperparameter | Paper symbol | Transformer-Base (2017) | Transformer-Big (2017) | Our CPU build (Step 10) |
| --- | :---: | :---: | :---: | :---: |
| Stack depth (Encoder = Decoder) | $N$ | $6$ | $6$ | $2$ |
| Model / residual width | $d_{\text{model}}$ | $512$ | $1024$ | $64$ |
| Feed-forward inner width | $d_{\text{ff}}$ | $2048$ | $4096$ | $256$ |
| Attention heads | $h$ | $8$ | $16$ | $4$ |
| Per-head key/value width | $d_k = d_v = d_{\text{model}}/h$ | $64$ | $64$ | $16$ |
| Residual & attention dropout | $P_{\text{drop}}$ | $0.1$ | $0.3$ | $0.0$ *(toy convergence)* |
| Total parameters | $\Psi$ | $\sim 65\text{M}$ | $\sim 213\text{M}$ | $232{,}768$ |

> [!tip] Want the mathematical derivation of attention first?
> This guide focuses on **exact implementation mechanics, tensor shapes, and runnable PyTorch invariants**. For the first-principles geometric derivation of $W_Q, W_K, W_V$, convex-hull softmax, and the drunkard's-walk proof of $1/\sqrt{d_k}$, pair this chapter with [**01. Attention as Differentiable Memory**](../ML%20Foundations/01%20-%20Attention%20as%20Differentiable%20Memory.md).

![Full Encoder-Decoder Transformer architecture from Vaswani et al. (2017) with exact tensor shapes flowing through every block and cross-attention bridge.](../Media/Papers/transformer-2017-architecture.svg)

We build the entire diagram above from the bottom up in **10 steps**:

1. **Tokenization** → map symbols and special tokens (`<PAD>`, `<BOS>`, `<EOS>`) to integer IDs.
2. **Input Embedding & $\sqrt{d_{\text{model}}}$ Scaling** → lift IDs to $\mathbb{R}^{d_{\text{model}}}$ at the right scale.
3. **Sinusoidal Positional Encoding** → inject order with fixed multi-frequency waves.
4. **Scaled Dot-Product Attention** → core differentiable retrieval with $-\infty$ masking.
5. **Multi-Head Attention** → one unified module serving self-, causal-, and cross-attention.
6. **Position-Wise Feed-Forward Network** → per-token nonlinear capacity ($d_{\text{model}} \to d_{\text{ff}} \to d_{\text{model}}$).
7. **Layer Normalization & `Add & Norm`** → scratch `LayerNorm` + Post-LN vs. Pre-LN stability.
8. **Encoder Block & Stack ($N\times$)** → bidirectional source representation (`memory`).
9. **Decoder Block, Cross-Attention & Stack ($N\times$)** → causal target decoding + masks + weight tying.
10. **Full `Transformer` Assembly & End-to-End Training** → Noam warmup + live CPU training & greedy decode.

---

## Step 1 — Tokenization

**Why this brick exists.** Neural networks operate on dense tensors, not strings. Tokenization defines the discrete vocabulary $\mathcal{V}$ and reserves three control IDs every seq2seq Transformer relies on:
- `<PAD> = 0`: pads shorter sequences in a ragged batch so tensors stay rectangular (masked out in attention and ignored in the loss).
- `<BOS> = 1`: *Beginning of Sequence* — seeds the decoder at step $t = 0$ so it can predict the first target token.
- `<EOS> = 2`: *End of Sequence* — marks where the source ends and tells autoregressive decoding when to stop.

**Paper spec & shape contract.** Vaswani et al. (2017) trained a shared **Byte-Pair Encoding (BPE)** vocabulary of ~37,000 subword tokens for WMT14 English–German (and a 32,000 **WordPiece** vocabulary for English–French). Subwords solve the open-vocabulary problem without exploding the embedding table or collapsing rare words into `<UNK>`. For our self-contained build, a clean symbol-level tokenizer exposes the exact same `encode` / `decode` interface:

$$\text{sequence of length } L \xrightarrow{\;\text{encode}\;} \text{int64 tensor of shape } (L,)$$

```python
import torch

class SimpleTokenizer:
    def __init__(self, tokens):
        self.specials = ["<PAD>", "<BOS>", "<EOS>"]
        self.itos = self.specials + list(tokens)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, seq, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi[t] for t in seq]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_specials: bool = True) -> list[str]:
        out = []
        for idx in ids:
            idx = int(idx)
            if skip_specials and idx == self.eos_id:
                break
            if skip_specials and idx in (self.pad_id, self.bos_id, self.eos_id):
                continue
            out.append(self.itos[idx])
        return out

# --- Shape & invariant check ---
tok = SimpleTokenizer(["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
ids = tok.encode(["3", "7", "4", "9", "5"], add_bos=True, add_eos=True)
decoded = tok.decode(ids + [tok.pad_id, tok.pad_id])
print(f"vocab_size={tok.vocab_size} | encoded={ids} | decoded={decoded}")
assert tok.vocab_size == 13
assert ids == [1, 6, 10, 7, 12, 8, 2]
assert decoded == ["3", "7", "4", "9", "5"]
```

---

## Step 2 — Input Embedding & √d_model Scaling

**Why this brick exists.** Token IDs like `3` and `7` are arbitrary integer indices — `7` is not "larger" than `3`. An embedding table $E \in \mathbb{R}^{|\mathcal{V}| \times d_{\text{model}}}$ maps each discrete ID to a learnable dense vector by row lookup.

**Paper spec & shape contract (Section 3.4).** Vaswani et al. multiply every looked-up embedding by $\sqrt{d_{\text{model}}}$:

$$\text{Embed}(x) = E[x] \cdot \sqrt{d_{\text{model}}}, \qquad (B, T) \xrightarrow{\;\text{TokenEmbedding}\;} (B, T, d_{\text{model}})$$

Why the $\sqrt{d_{\text{model}}}$ factor? Because in Section 3.4 the embedding matrix is **weight-tied** with the final linear projection (`lm_head`) and initialized with variance $\sim 1/d_{\text{model}}$ (Xavier scale), giving raw embedding entries magnitude $\mathcal{O}(1/\sqrt{d_{\text{model}}})$ — tiny compared to the $\mathcal{O}(1)$ sinusoidal positional encodings we add in Step 3. Multiplying by $\sqrt{d_{\text{model}}}$ restores semantic embedding entries to $\mathcal{O}(1)$ so positional waves do not drown out token identity at initialization. Passing `padding_idx=pad_id` also freezes the `<PAD>` row at exact zeros.

```python
import math
import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(token_ids) * self.scale

# --- Shape & invariant check ---
torch.manual_seed(0)
emb = TokenEmbedding(vocab_size=13, d_model=64, pad_id=0)
nn.init.xavier_uniform_(emb.emb.weight)
with torch.no_grad():
    emb.emb.weight[0].zero_()

ids = torch.tensor([[3, 7, 4, 0], [5, 2, 0, 0]])  # (B=2, T=4)
out = emb(ids)
raw_std = emb.emb(ids[:, :2]).std().item()
scaled_std = out[:, :2].std().item()
print(f"shape={tuple(out.shape)} | raw_std={raw_std:.3f} -> scaled_std={scaled_std:.3f}")
assert out.shape == (2, 4, 64)
assert torch.allclose(out[0, 3], torch.zeros(64))        # <PAD> stays zero
assert abs(scaled_std / raw_std - math.sqrt(64)) < 1e-5  # exact sqrt(d_model) boost
```

---

## Step 3 — Sinusoidal Positional Encoding

**Why this brick exists.** Without recurrence or convolution, self-attention is **permutation-equivariant**: shuffling the input tokens merely shuffles the output vectors (proven in [ML Foundations Ch. 01](../ML%20Foundations/01%20-%20Attention%20as%20Differentiable%20Memory.md)). To tell `"dog bites man"` from `"man bites dog"`, we inject position information into the input representations.

**Paper spec & shape contract (Section 3.5).** For position $\text{pos} \in \{0, \dots, T-1\}$ and pair index $i \in \{0, \dots, d_{\text{model}}/2 - 1\}$:

$$
\begin{aligned}
\text{PE}_{(\text{pos},\, 2i)} &= \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \\
\text{PE}_{(\text{pos},\, 2i+1)} &= \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right).
\end{aligned}
$$

The wavelengths form a geometric progression from $2\pi$ (fast-oscillating local channels at $i=0$) to $10000 \cdot 2\pi$ (slow global channels at $i \approx d_{\text{model}}/2$). Why sinusoids instead of raw integers? Because for *any* fixed offset $k$, every $(\sin(\omega \text{pos}), \cos(\omega \text{pos}))$ pair transforms by a **position-independent $2\times 2$ rotation matrix**:

$$\begin{bmatrix} \sin(\omega(\text{pos}+k)) \\ \cos(\omega(\text{pos}+k)) \end{bmatrix} = \underbrace{\begin{bmatrix} \cos(\omega k) & \sin(\omega k) \\ -\sin(\omega k) & \cos(\omega k) \end{bmatrix}}_{R(\omega k)} \begin{bmatrix} \sin(\omega\,\text{pos}) \\ \cos(\omega\,\text{pos}) \end{bmatrix} \implies \text{PE}_{\text{pos}+k} = M_k\,\text{PE}_{\text{pos}}$$

Thus a linear layer can attend by *relative* offset $k$ regardless of absolute position $\text{pos}$. We store `pe` via `register_buffer` (see [PyTorch Foundations Ch. 05](../PyTorch%20Foundations/05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md)) so it moves with `.to(device)` and saves in `state_dict()` while staying excluded from `model.parameters()`.

> [!note] Modern upgrade: additive sinusoids → RoPE
> Modern LLMs (Llama, Mistral, DeepSeek) replace additive sinusoidal encodings with **Rotary Position Embeddings (RoPE)**, which apply these exact $2\times 2$ rotations directly to $Q$ and $K$ inside attention so $q_m^\top k_n$ depends *strictly* on relative distance $m - n$. See [**PyTorch Foundations Ch. 11 — RoPE, GQA, and Compact KV-Caching**](../PyTorch%20Foundations/11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md).

```python
import math
import torch
import torch.nn as nn

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)

# --- Shape & linear relative-shift invariant check ---
pe_layer = SinusoidalPositionalEncoding(d_model=64, max_len=128, dropout=0.0)
x = torch.zeros(2, 10, 64)
out = pe_layer(x)

# Prove PE[pos + k] == M_k @ PE[pos] for fixed offset k = 7 across arbitrary pos
k = 7
div_term = torch.exp(torch.arange(0, 64, 2, dtype=torch.float32) * (-math.log(10000.0) / 64))
M_k = torch.zeros(64, 64)
for i, w in enumerate(div_term):
    c, s = math.cos(w.item() * k), math.sin(w.item() * k)
    M_k[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = torch.tensor([[c, s], [-s, c]])

pe_table = pe_layer.pe[0]  # (128, 64)
shift_err = (pe_table[15 + k] - M_k @ pe_table[15]).abs().max().item()
print(f"shape={tuple(out.shape)} | trainable_params={sum(p.numel() for p in pe_layer.parameters())} | shift_err={shift_err:.2e}")
assert out.shape == (2, 10, 64)
assert sum(p.numel() for p in pe_layer.parameters()) == 0
assert shift_err < 1e-6
```

---

## Step 4 — Scaled Dot-Product Attention

**Why this brick exists.** Every token needs to dynamically gather context from *any* other token in one parallel matrix multiply, weighted by learned query–key compatibility.

**Paper spec & shape contract (Section 3.2.1).** Given batched multi-head tensors $Q \in \mathbb{R}^{B \times h \times T_q \times d_k}$, $K \in \mathbb{R}^{B \times h \times T_k \times d_k}$, and $V \in \mathbb{R}^{B \times h \times T_k \times d_v}$:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V \in \mathbb{R}^{B \times h \times T_q \times d_v}$$

Two critical invariants:
1. **Why divide by $\sqrt{d_k}$?** Under unit-variance $q, k$, the dot product $q^\top k = \sum_{j=1}^{d_k} q_j k_j$ has variance $d_k$ ($\sigma = \sqrt{d_k}$), pushing softmax into saturated one-hot regimes where gradients vanish (see the full drunkard's-walk proof in [**ML Foundations Ch. 01**](../ML%20Foundations/01%20-%20Attention%20as%20Differentiable%20Memory.md)).
2. **Why mask with $-\infty$ before softmax (never `0`)?** Because $e^0 = 1 \neq 0$, whereas $e^{-\infty} = 0$ removes forbidden keys (padding or future tokens) completely before normalization.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Dropout | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)  # (B, H, T_q, T_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn_weights = dropout(attn_weights)
    return attn_weights @ v, attn_weights

# --- Shape & causal-mask invariant check ---
torch.manual_seed(0)
B, H, T, d_k = 2, 4, 5, 16
q, k, v = torch.randn(B, H, T, d_k), torch.randn(B, H, T, d_k), torch.randn(B, H, T, d_k)
causal = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None, :, :]  # (1, 1, T, T)

out, weights = scaled_dot_product_attention(q, k, v, mask=causal)
upper_leak = weights.triu(diagonal=1).abs().max().item()
row_sums_err = (weights.sum(dim=-1) - 1.0).abs().max().item()
print(f"out={tuple(out.shape)} | weights={tuple(weights.shape)} | upper_leak={upper_leak:.1e} | row_sum_err={row_sums_err:.1e}")
assert out.shape == (B, H, T, d_k)
assert upper_leak == 0.0 and row_sums_err < 1e-6
```

---

## Step 5 — Multi-Head Attention

**Why this brick exists.** A single attention head produces one softmax distribution per query, forcing syntactic, positional, and semantic cues to compete for the same weights. Splitting $d_{\text{model}}$ into $h$ parallel subspaces of width $d_k = d_{\text{model}}/h$ lets different heads attend to different positions simultaneously at the **exact same total FLOP and parameter cost** as one giant head.

**Paper spec & shape contract (Section 3.2.2).** Taking **separate** `(q_in, k_in, v_in, mask)` inputs lets this single module power all three attention sites in the Transformer:
- **Encoder self-attention:** `mha(x, x, x, src_mask)`
- **Decoder masked self-attention:** `mha(y, y, y, tgt_mask)`
- **Decoder cross-attention:** `mha(y, memory, memory, src_mask)` *(queries from decoder, keys & values from encoder!)*

$$
\begin{aligned}
\text{MultiHead}(Q, K, V) &= \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O, \\
\text{head}_i &= \text{Attention}(Q W_i^Q,\, K W_i^K,\, V W_i^V)
\end{aligned}
$$

Because the paper's four projections $W^Q, W^K, W^V, W^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ are pure matrix multiplies (`bias=False`), every `MultiHeadAttention` layer has **exact parameter count $4\,d_{\text{model}}^2$**. Notice `.transpose(1, 2).contiguous().view(...)` when merging heads: transposing makes the tensor non-contiguous in memory, so `.contiguous()` repacks it before `.view()` (see [PyTorch Foundations Ch. 02](../PyTorch%20Foundations/02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md)).

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn_weights = dropout(attn_weights)
    return attn_weights @ v, attn_weights

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T_q, _ = q_in.shape
        T_k = k_in.size(1)
        q = self.w_q(q_in).view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T_q, d_k)
        k = self.w_k(k_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T_k, d_k)
        v = self.w_v(v_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T_k, d_k)

        out, _ = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)
        out = out.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        return self.w_o(out)

# --- Shape, cross-attention & exact 4*d_model^2 parameter check ---
torch.manual_seed(0)
mha = MultiHeadAttention(d_model=64, n_heads=4, dropout=0.0)
x_dec = torch.randn(2, 5, 64)   # T_q = 5 target tokens
mem   = torch.randn(2, 9, 64)   # T_k = 9 source memory tokens

self_out  = mha(x_dec, x_dec, x_dec)
cross_out = mha(x_dec, mem, mem)
n_params  = sum(p.numel() for p in mha.parameters())
print(f"self={tuple(self_out.shape)} | cross={tuple(cross_out.shape)} | params={n_params} (4*64^2={4*64**2})")
assert self_out.shape == (2, 5, 64) and cross_out.shape == (2, 5, 64)
assert n_params == 4 * 64 * 64
```

---

## Step 6 — Position-Wise Feed-Forward Network

**Why this brick exists.** Attention is purely a *data-dependent weighted average* across positions — it routes information *between* tokens, but has zero element-wise nonlinearity inside a token's own feature vector. The Position-Wise FFN supplies the complementary half of computation: it expands each token independently into a $4\times$ wider hidden space ($d_{\text{ff}} = 4\,d_{\text{model}}$), applies a ReLU gate, and projects back. Mechanistically, the first matrix's rows act as pattern detectors (keys) and the second matrix's columns act as stored feature updates (values) — turning the FFN into **static, per-token key–value memory** while attention handles **dynamic, cross-token routing**.

**Paper spec & shape contract (Section 3.3).** Applied identically and independently to every position $t$:

$$\text{FFN}(x) = \max(0,\, x W_1 + b_1)\, W_2 + b_2, \qquad (B, T, d_{\text{model}}) \to (B, T, d_{\text{ff}}) \to (B, T, d_{\text{model}})$$

```python
import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# --- Shape & token-independence invariant check ---
torch.manual_seed(0)
ffn = FeedForward(d_model=64, d_ff=256, dropout=0.0)
x = torch.randn(2, 7, 64)
y = ffn(x)

# Mutating token 4 must have ZERO effect on token 0 (strictly position-wise!)
x_mod = x.clone()
x_mod[:, 4, :] += 100.0
cross_token_diff = (ffn(x_mod)[:, 0] - y[:, 0]).abs().max().item()
n_params = sum(p.numel() for p in ffn.parameters())
print(f"shape={tuple(y.shape)} | params={n_params} | cross_token_diff={cross_token_diff:.1e}")
assert y.shape == (2, 7, 64) and cross_token_diff == 0.0
assert n_params == (64 * 256 + 256) + (256 * 64 + 64)
```

---

## Step 7 — Layer Normalization & Residual Connections (`Add & Norm`)

**Why this brick exists.** Stacking 6+ attention and FFN layers creates two classic failure modes: vanishing gradients through deep chains and drifting activation scales. Residual skip connections (`x + Sublayer(x)`) create a direct gradient highway from the loss back to the embeddings, while **Layer Normalization** re-centers and re-scales every token vector independently across its $d_{\text{model}}$ feature channels (unlike BatchNorm, it never mixes statistics across sequences or breaks on variable batch sizes and autoregressive decoding!).

**Paper spec & shape contract.** For each token vector $x \in \mathbb{R}^{d_{\text{model}}}$:

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \mu = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}} x_j,\quad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}(x_j - \mu)^2$$

where $\gamma \in \mathbb{R}^{d_{\text{model}}}$ (initialized to $1$) and $\beta \in \mathbb{R}^{d_{\text{model}}}$ (initialized to $0$) are learnable affine parameters, and $\sigma^2$ uses the **biased** population variance (`unbiased=False`, dividing by $d_{\text{model}}$ rather than $d_{\text{model}} - 1$).

| Placement | Exact formula | Used by | Optimization behavior |
| --- | --- | --- | --- |
| **Post-LN (2017 paper)** | $\text{LayerNorm}(x + \text{Dropout}(\text{Sublayer}(x)))$ | Vaswani et al. (2017), BERT | LayerNorm sits *on* the residual trunk; gradients at the output layer start large, making **learning-rate warmup mandatory** to avoid early divergence. |
| **Pre-LN (Modern LLMs)** | $x + \text{Dropout}(\text{Sublayer}(\text{Norm}(x)))$ | GPT-2, Llama-3, DeepSeek | Leaves a completely clean identity path $x \to x + \dots$ from bottom to top; dramatically more stable at depth (requires one extra final `Norm` after the last block). |

We follow the **2017 Post-LN** equation faithfully in this chapter — and in Step 10 we will see firsthand why the paper's Noam warmup schedule is essential for keeping Post-LN smooth.

```python
import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta

# --- Exact equivalence vs PyTorch nn.LayerNorm ---
torch.manual_seed(0)
x = torch.randn(2, 6, 64) * 5.0 + 3.0
ln_ours = LayerNorm(64, eps=1e-5)
ln_ref  = nn.LayerNorm(64, eps=1e-5)

y_ours = ln_ours(x)
y_ref  = ln_ref(x)
max_err = (y_ours - y_ref).abs().max().item()
print(f"max_err vs nn.LayerNorm={max_err:.2e} | out_mean={y_ours.mean(dim=-1).abs().max():.1e} | out_std={y_ours.std(dim=-1, unbiased=False).mean():.4f}")
assert max_err < 1e-6
```

---

## Step 8 — Complete Encoder Block & Encoder Stack (N×)

**Why this brick exists.** The Encoder reads the entire source sequence **bidirectionally** (every non-padding source token sees every other non-padding source token) and refines it through $N$ identical layers into a contextual representation `memory` $\in \mathbb{R}^{B \times T_{\text{src}} \times d_{\text{model}}}$.

**Paper spec & shape contract (Section 3.1).** Each `EncoderBlock` wires two Post-LN sublayers in series:

$$
\begin{aligned}
x &\leftarrow \text{LayerNorm}\!\big(x + \text{Dropout}(\text{MultiHeadAttn}(x, x, x, \text{src\_mask}))\big) \\
x &\leftarrow \text{LayerNorm}\!\big(x + \text{Dropout}(\text{FFN}(x))\big)
\end{aligned}
$$

Shape is preserved across every block: $(B, T_{\text{src}}, d_{\text{model}}) \to (B, T_{\text{src}}, d_{\text{model}})$, so `Encoder` simply loops over an `nn.ModuleList` of $N$ blocks.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, mask=src_mask)))
        x = self.norm2(x + self.drop2(self.ffn(x)))
        return x

class Encoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return x

# --- Self-contained check (Steps 5–7 bricks inline for standalone execution) ---
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma, self.beta, self.eps = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), eps
    def forward(self, x):
        return self.gamma * (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + self.eps) + self.beta

class FeedForward(nn.Module):
    def __init__(self, d, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
    def forward(self, x):
        return self.net(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d, h, dropout=0.1):
        super().__init__()
        self.d, self.h, self.dk = d, h, d // h
        self.w_q, self.w_k, self.w_v, self.w_o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.drop = nn.Dropout(dropout)
    def forward(self, q, k, v, mask=None):
        B, Tq, Tk = q.size(0), q.size(1), k.size(1)
        q = self.w_q(q).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.w_k(k).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.w_v(v).view(B, Tk, self.h, self.dk).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        if mask is not None:
            s = s.masked_fill(mask == 0, float("-inf"))
        out = self.drop(F.softmax(s, dim=-1)) @ v
        return self.w_o(out.transpose(1, 2).contiguous().view(B, Tq, self.d))

torch.manual_seed(0)
enc = Encoder(n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.0)
x = torch.randn(2, 7, 64)
src_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)[:, None, None, :]

mem = enc(x, src_mask)
# Mutating masked <PAD> source tokens (positions 5, 6 in batch 0) must NOT change non-pad outputs!
x_pad_mut = x.clone()
x_pad_mut[0, 5:, :] += 50.0
pad_leak = (enc(x_pad_mut, src_mask)[0, :5] - mem[0, :5]).abs().max().item()
print(f"memory={tuple(mem.shape)} | pad_leak={pad_leak:.1e} | enc_params={sum(p.numel() for p in enc.parameters()):,}")
assert mem.shape == (2, 7, 64) and pad_leak == 0.0
```

---

## Step 9 — Complete Decoder Block, Cross-Attention & Decoder Stack (N×)

**Why this brick exists.** The Decoder generates the target sequence one token at a time while conditioned on the Encoder's `memory`. During training, we feed the full shifted target (`[<BOS>, y_1, ..., y_T]`) in parallel (teacher forcing) and enforce causality with a lower-triangular mask so position $t$ can never peek at $y_{>t}$.

**Paper spec & shape contract (Section 3.1 & 3.4).** Each `DecoderBlock` has **three** Post-LN sublayers:

$$
\begin{aligned}
x &\leftarrow \text{LayerNorm}\!\big(x + \text{Dropout}(\text{MHA}(x, x, x, \text{tgt\_mask}))\big) && \text{(1. Masked self-attn)} \\
x &\leftarrow \text{LayerNorm}\!\big(x + \text{Dropout}(\text{MHA}(x, \text{mem}, \text{mem}, \text{src\_mask}))\big) && \text{(2. Cross-attn)} \\
x &\leftarrow \text{LayerNorm}\!\big(x + \text{Dropout}(\text{FFN}(x))\big) && \text{(3. Position-wise FFN)}
\end{aligned}
$$

Two subtle engineering details separate a working seq2seq Transformer from a silently broken one:
1. **Exact mask shapes for broadcasting across `(B, H, T_q, T_k)`:**
   - `src_mask = (src != pad_id)[:, None, None, :]` → shape `(B, 1, 1, T_src)` (used in both Encoder self-attention and Decoder cross-attention).
   - `tgt_mask = pad_mask & causal_mask` → shape `(B, 1, T_tgt, T_tgt)` (blocks both `<PAD>` columns *and* future target tokens $j > i$).
2. **Weight tying (Section 3.4):** The final vocabulary projection `lm_head` ($\mathbb{R}^{d_{\text{model}}} \to \mathbb{R}^{|\mathcal{V}|}$) shares the exact same parameter tensor as the target embedding table (`lm_head.weight = tgt_embed.emb.weight`) — and when source and target share one vocabulary (as in WMT14 BPE and our reversal task), `src_embed.emb.weight` shares that same matrix too! Tying cuts embedding parameters by $2\times$–$3\times$ and aligns input/output geometry from step 1.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_src_mask(src: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    return (src != pad_id).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T_src)

def make_tgt_mask(tgt: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    T = tgt.size(1)
    pad_mask = (tgt != pad_id).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
    causal = torch.tril(torch.ones(T, T, device=tgt.device, dtype=torch.bool))
    return pad_mask & causal.unsqueeze(0).unsqueeze(0)    # (B, 1, T, T)

class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, mask=tgt_mask)))
        x = self.norm2(x + self.drop2(self.cross_attn(x, memory, memory, mask=src_mask)))
        x = self.norm3(x + self.drop3(self.ffn(x)))
        return x

class Decoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, memory, src_mask=None, tgt_mask=None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x

# --- Self-contained causal-invariance & weight-tying check ---
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma, self.beta, self.eps = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), eps
    def forward(self, x):
        return self.gamma * (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + self.eps) + self.beta

class FeedForward(nn.Module):
    def __init__(self, d, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
    def forward(self, x):
        return self.net(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d, h, dropout=0.1):
        super().__init__()
        self.d, self.h, self.dk = d, h, d // h
        self.w_q, self.w_k, self.w_v, self.w_o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.drop = nn.Dropout(dropout)
    def forward(self, q, k, v, mask=None):
        B, Tq, Tk = q.size(0), q.size(1), k.size(1)
        q = self.w_q(q).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.w_k(k).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.w_v(v).view(B, Tk, self.h, self.dk).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        if mask is not None:
            s = s.masked_fill(mask == 0, float("-inf"))
        out = self.drop(F.softmax(s, dim=-1)) @ v
        return self.w_o(out.transpose(1, 2).contiguous().view(B, Tq, self.d))

torch.manual_seed(0)
dec = Decoder(n_layers=2, d_model=64, n_heads=4, d_ff=256, dropout=0.0)
src_ids = torch.tensor([[3, 7, 4, 2, 0], [5, 6, 8, 9, 2]])
tgt_ids = torch.tensor([[1, 4, 7, 3], [1, 9, 8, 6]])
src_mask, tgt_mask = make_src_mask(src_ids), make_tgt_mask(tgt_ids)
memory = torch.randn(2, 5, 64)
y_in   = torch.randn(2, 4, 64)

dec_out = dec(y_in, memory, src_mask, tgt_mask)
# Strict causal check: mutating future target positions [2, 3] cannot change outputs at [0, 1]
y_future_mut = y_in.clone()
y_future_mut[:, 2:, :] += 100.0
future_leak = (dec(y_future_mut, memory, src_mask, tgt_mask)[:, :2] - dec_out[:, :2]).abs().max().item()

# Weight tying check: shared storage pointer between target embedding and output projection
tgt_emb = nn.Embedding(13, 64)
lm_head = nn.Linear(64, 13, bias=False)
lm_head.weight = tgt_emb.weight
tied = lm_head.weight.data_ptr() == tgt_emb.weight.data_ptr()
print(f"dec_out={tuple(dec_out.shape)} | future_leak={future_leak:.1e} | tied_weights={tied}")
assert dec_out.shape == (2, 4, 64) and future_leak == 0.0 and tied
```

### Explore the full architecture, tensor shapes & parameter budget

Now that you have built every single module from Step 1 to Step 9, inspect how tensor shapes flow through the Encoder, Cross-Attention bridge, and Decoder — and compare exact parameter counts across **Transformer-Base**, **Transformer-Big**, and our **Toy CPU build** — in the interactive explorer below:

<iframe class="note-explorer paper-transformer-lab" title="Attention Is All You Need interactive architecture, shape, and parameter explorer" src="../Media/Papers/transformer-architecture-lab.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the interactive Transformer architecture & parameter explorer](../Media/Papers/transformer-architecture-lab.htm)

---

## Step 10 — Assemble & Train End-to-End

**Why this brick exists.** Isolated unit tests can pass while a subtle wiring bug (shifted target off by one, wrong mask axis, forgotten `eval()` mode, or unstable learning rate) breaks actual learning. Assembling the full `Transformer` and training it on **variable-length sequence reversal** (e.g., `[3, 7, 4, 9, 5] → [5, 9, 4, 7, 3]`) exercises *every* single brick simultaneously:
- Bidirectional Encoder self-attention must locate `<EOS>` to infer sequence length $L$.
- Sinusoidal positional encodings must align reverse indices $L - 1 - t$ across variable lengths $L \in \{4, 5, 6\}$.
- Source padding masks must ignore trailing `<PAD>` tokens cleanly.
- Decoder causal masks and cross-attention must align each output step with the exact reversed source slot.

### Architectural assembly (`class Transformer`)

Notice how thin the top-level `Transformer` becomes once Steps 2–9 are cleanly factored:

```python
import torch
import torch.nn as nn

class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.src_embed = TokenEmbedding(src_vocab, d_model, pad_id=pad_id)
        self.tgt_embed = TokenEmbedding(tgt_vocab, d_model, pad_id=pad_id)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.lm_head = nn.Linear(d_model, tgt_vocab, bias=False)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.src_embed.emb.weight[pad_id].zero_()
            self.tgt_embed.emb.weight[pad_id].zero_()

        if tie_weights:
            self.lm_head.weight = self.tgt_embed.emb.weight
            if src_vocab == tgt_vocab:
                self.src_embed.emb.weight = self.tgt_embed.emb.weight

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        return (src != self.pad_id).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        T = tgt.size(1)
        pad_mask = (tgt != self.pad_id).unsqueeze(1).unsqueeze(2)
        causal_mask = torch.tril(torch.ones(T, T, device=tgt.device, dtype=torch.bool))
        return pad_mask & causal_mask.unsqueeze(0).unsqueeze(0)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.pos_enc(self.src_embed(src)), src_mask)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.pos_enc(self.tgt_embed(tgt)), memory, src_mask, tgt_mask)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt_in)
        memory = self.encode(src, src_mask)
        dec_out = self.decode(tgt_in, memory, src_mask, tgt_mask)
        return self.lm_head(dec_out)  # (B, T_tgt, tgt_vocab)
```

### Training recipe (Section 5.3) & observed CPU run

We train with the paper's exact optimizer **Adam** ($\beta_1 = 0.9,\; \beta_2 = 0.98,\; \varepsilon = 10^{-9}$), padding-ignored `F.cross_entropy(..., ignore_index=PAD_ID)`, gradient clipping (`1.0`), and the paper's **Noam warmup + inverse-square-root schedule**:

$$\text{lr}(\text{step}) = c \cdot d_{\text{model}}^{-0.5} \cdot \min\!\left(\text{step}^{-0.5},\; \text{step} \cdot \text{warmup\_steps}^{-1.5}\right)$$

Observed output running the complete self-contained script below on CPU (PyTorch `2.15.0`, `seed=42`, `232,768` parameters, `350` steps, **~3.7 seconds**):

| Step | Learning rate | Cross-entropy loss | Milestone |
| :---: | :---: | :---: | --- |
| `1` | `0.00005` | `3.5384` | Untrained Xavier init ($\approx \ln 13$ + logit scale) |
| `40` | `0.00198` | `1.4024` | Peak of linear warmup; model learns token inventory & `<EOS>` |
| `100` | `0.00125` | `0.4598` | Cross-attention locks onto reverse source positions |
| `200` | `0.00088` | `0.0437` | Near-zero per-token error across variable lengths $L \in \{4, 5, 6\}$ |
| `350` | `0.00067` | `0.0226` | **Held-out greedy decode: `64/64 (100.0%)` exact match** · `[3, 7, 4, 9, 5] → [5, 9, 4, 7, 3]` |

> [!example]- Unfold: Complete runnable Vaswani et al. (2017) Transformer — train & decode from scratch
> Copy and run this single self-contained file directly on CPU (no external datasets or extra modules required):
> ```python
> import math
> import time
> import torch
> import torch.nn as nn
> import torch.nn.functional as F
>
> torch.manual_seed(42)
> PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
> VOCAB = 13  # 0:<PAD>, 1:<BOS>, 2:<EOS>, 3..12: ten content symbols
>
> # --- Bricks from Steps 2–9 ---
> class TokenEmbedding(nn.Module):
>     def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0):
>         super().__init__()
>         self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
>         self.scale = math.sqrt(d_model)
>
>     def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
>         return self.emb(token_ids) * self.scale
>
> class SinusoidalPositionalEncoding(nn.Module):
>     def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
>         super().__init__()
>         self.dropout = nn.Dropout(dropout)
>         pe = torch.zeros(max_len, d_model)
>         pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
>         div_term = torch.exp(
>             torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
>         )
>         pe[:, 0::2] = torch.sin(pos * div_term)
>         pe[:, 1::2] = torch.cos(pos * div_term)
>         self.register_buffer("pe", pe.unsqueeze(0))
>
>     def forward(self, x: torch.Tensor) -> torch.Tensor:
>         return self.dropout(x + self.pe[:, : x.size(1)])
>
> def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
>     scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
>     if mask is not None:
>         scores = scores.masked_fill(mask == 0, float("-inf"))
>     attn = F.softmax(scores, dim=-1)
>     if dropout is not None:
>         attn = dropout(attn)
>     return attn @ v, attn
>
> class MultiHeadAttention(nn.Module):
>     def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
>         super().__init__()
>         assert d_model % n_heads == 0
>         self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
>         self.w_q = nn.Linear(d_model, d_model, bias=False)
>         self.w_k = nn.Linear(d_model, d_model, bias=False)
>         self.w_v = nn.Linear(d_model, d_model, bias=False)
>         self.w_o = nn.Linear(d_model, d_model, bias=False)
>         self.attn_dropout = nn.Dropout(dropout)
>
>     def forward(self, q_in, k_in, v_in, mask=None):
>         B, T_q, _ = q_in.shape
>         T_k = k_in.size(1)
>         q = self.w_q(q_in).view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)
>         k = self.w_k(k_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
>         v = self.w_v(v_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
>         out, _ = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)
>         return self.w_o(out.transpose(1, 2).contiguous().view(B, T_q, self.d_model))
>
> class FeedForward(nn.Module):
>     def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
>         super().__init__()
>         self.net = nn.Sequential(
>             nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
>         )
>
>     def forward(self, x):
>         return self.net(x)
>
> class LayerNorm(nn.Module):
>     def __init__(self, d_model: int, eps: float = 1e-5):
>         super().__init__()
>         self.gamma = nn.Parameter(torch.ones(d_model))
>         self.beta = nn.Parameter(torch.zeros(d_model))
>         self.eps = eps
>
>     def forward(self, x):
>         mean = x.mean(dim=-1, keepdim=True)
>         var = x.var(dim=-1, unbiased=False, keepdim=True)
>         return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta
>
> class EncoderBlock(nn.Module):
>     def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
>         super().__init__()
>         self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
>         self.ffn = FeedForward(d_model, d_ff, dropout)
>         self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)
>         self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)
>
>     def forward(self, x, src_mask=None):
>         x = self.norm1(x + self.drop1(self.self_attn(x, x, x, mask=src_mask)))
>         return self.norm2(x + self.drop2(self.ffn(x)))
>
> class Encoder(nn.Module):
>     def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
>         super().__init__()
>         self.layers = nn.ModuleList(
>             [EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
>         )
>
>     def forward(self, x, src_mask=None):
>         for layer in self.layers:
>             x = layer(x, src_mask)
>         return x
>
> class DecoderBlock(nn.Module):
>     def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
>         super().__init__()
>         self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
>         self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
>         self.ffn = FeedForward(d_model, d_ff, dropout)
>         self.norm1, self.norm2, self.norm3 = LayerNorm(d_model), LayerNorm(d_model), LayerNorm(d_model)
>         self.drop1, self.drop2, self.drop3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
>
>     def forward(self, x, memory, src_mask=None, tgt_mask=None):
>         x = self.norm1(x + self.drop1(self.self_attn(x, x, x, mask=tgt_mask)))
>         x = self.norm2(x + self.drop2(self.cross_attn(x, memory, memory, mask=src_mask)))
>         return self.norm3(x + self.drop3(self.ffn(x)))
>
> class Decoder(nn.Module):
>     def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
>         super().__init__()
>         self.layers = nn.ModuleList(
>             [DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
>         )
>
>     def forward(self, x, memory, src_mask=None, tgt_mask=None):
>         for layer in self.layers:
>             x = layer(x, memory, src_mask, tgt_mask)
>         return x
>
> # --- Step 10: Complete Vaswani et al. (2017) Transformer ---
> class Transformer(nn.Module):
>     def __init__(
>         self, src_vocab, tgt_vocab, d_model=64, n_heads=4, d_ff=256,
>         n_layers=2, max_len=128, dropout=0.1, pad_id=0, tie_weights=True,
>     ):
>         super().__init__()
>         self.pad_id = pad_id
>         self.src_embed = TokenEmbedding(src_vocab, d_model, pad_id=pad_id)
>         self.tgt_embed = TokenEmbedding(tgt_vocab, d_model, pad_id=pad_id)
>         self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len, dropout)
>         self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
>         self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
>         self.lm_head = nn.Linear(d_model, tgt_vocab, bias=False)
>
>         for p in self.parameters():
>             if p.dim() > 1:
>                 nn.init.xavier_uniform_(p)
>         with torch.no_grad():
>             self.src_embed.emb.weight[pad_id].zero_()
>             self.tgt_embed.emb.weight[pad_id].zero_()
>         if tie_weights:
>             self.lm_head.weight = self.tgt_embed.emb.weight
>             if src_vocab == tgt_vocab:
>                 self.src_embed.emb.weight = self.tgt_embed.emb.weight
>
>     def make_src_mask(self, src):
>         return (src != self.pad_id).unsqueeze(1).unsqueeze(2)
>
>     def make_tgt_mask(self, tgt):
>         T = tgt.size(1)
>         pad_mask = (tgt != self.pad_id).unsqueeze(1).unsqueeze(2)
>         causal = torch.tril(torch.ones(T, T, device=tgt.device, dtype=torch.bool))
>         return pad_mask & causal.unsqueeze(0).unsqueeze(0)
>
>     def encode(self, src, src_mask):
>         return self.encoder(self.pos_enc(self.src_embed(src)), src_mask)
>
>     def decode(self, tgt, memory, src_mask, tgt_mask):
>         return self.decoder(self.pos_enc(self.tgt_embed(tgt)), memory, src_mask, tgt_mask)
>
>     def forward(self, src, tgt_in):
>         src_mask, tgt_mask = self.make_src_mask(src), self.make_tgt_mask(tgt_in)
>         return self.lm_head(self.decode(tgt_in, self.encode(src, src_mask), src_mask, tgt_mask))
>
> # --- Seq2seq synthetic task: variable-length sequence reversal ---
> def make_reverse_batch(batch_size: int, vocab_size: int, min_len: int = 4, max_len: int = 6):
>     lengths = torch.randint(min_len, max_len + 1, (batch_size,))
>     src = torch.full((batch_size, max_len + 1), PAD_ID, dtype=torch.long)
>     tgt_in = torch.full((batch_size, max_len + 1), PAD_ID, dtype=torch.long)
>     tgt_out = torch.full((batch_size, max_len + 1), PAD_ID, dtype=torch.long)
>     for i, L in enumerate(lengths.tolist()):
>         seq = torch.randint(3, vocab_size, (L,))
>         rev = seq.flip(0)
>         src[i, :L], src[i, L] = seq, EOS_ID
>         tgt_in[i, 0], tgt_in[i, 1 : L + 1] = BOS_ID, rev
>         tgt_out[i, :L], tgt_out[i, L] = rev, EOS_ID
>     return src, tgt_in, tgt_out
>
> @torch.no_grad()
> def greedy_decode(model: Transformer, src: torch.Tensor, max_new_tokens: int = 8) -> torch.Tensor:
>     model.eval()
>     B = src.size(0)
>     src_mask = model.make_src_mask(src)
>     memory = model.encode(src, src_mask)
>     ys = torch.full((B, 1), BOS_ID, dtype=torch.long, device=src.device)
>     finished = torch.zeros(B, dtype=torch.bool, device=src.device)
>     for _ in range(max_new_tokens):
>         dec_out = model.decode(ys, memory, src_mask, model.make_tgt_mask(ys))
>         next_tok = model.lm_head(dec_out[:, -1]).argmax(dim=-1).masked_fill(finished, PAD_ID)
>         ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
>         finished |= (next_tok == EOS_ID)
>         if finished.all():
>             break
>     return ys
>
> # --- Train with Vaswani Section 5.3 Adam + Noam schedule ---
> model = Transformer(VOCAB, VOCAB, d_model=64, n_heads=4, d_ff=256, n_layers=2, dropout=0.0)
> optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
> warmup_steps, d_model = 40, 64
>
> def noam_lr(step: int) -> float:
>     return 0.10 * (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
>
> print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
> t0 = time.perf_counter()
> model.train()
> for step in range(1, 351):
>     lr = noam_lr(step)
>     for pg in optimizer.param_groups:
>         pg["lr"] = lr
>     src, tgt_in, tgt_out = make_reverse_batch(64, VOCAB)
>     logits = model(src, tgt_in)
>     loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt_out.reshape(-1), ignore_index=PAD_ID)
>     optimizer.zero_grad(set_to_none=True)
>     loss.backward()
>     nn.utils.clip_grad_norm_(model.parameters(), 1.0)
>     optimizer.step()
>     if step in (1, 40, 100, 200, 350):
>         print(f"step {step:3d} | lr {lr:.5f} | loss {loss.item():.4f}")
>
> elapsed = time.perf_counter() - t0
> src_val, _, _ = make_reverse_batch(64, VOCAB)
> pred_ids = greedy_decode(model, src_val, max_new_tokens=8)
> exact = 0
> for i in range(src_val.size(0)):
>     inp = [t for t in src_val[i].tolist() if t not in (PAD_ID, EOS_ID)]
>     got = []
>     for t in pred_ids[i, 1:].tolist():
>         if t == EOS_ID:
>             break
>         got.append(t)
>     if got == list(reversed(inp)):
>         exact += 1
>
> sample = torch.tensor([[3, 7, 4, 9, 5, EOS_ID]])
> out = greedy_decode(model, sample, max_new_tokens=8)[0, 1:].tolist()
> clean = out[: out.index(EOS_ID)] if EOS_ID in out else out
> print(f"Elapsed: {elapsed:.2f}s | Held-out exact match: {exact}/64 ({100.0 * exact / 64:.1f}%)")
> print(f"Sample decode: [3, 7, 4, 9, 5] -> {clean}")
> assert exact == 64 and clean == [5, 9, 4, 7, 3]
> ```

---

## 2017 Paper vs. Modern LLMs

Almost every frontier LLM today (Llama-3, Qwen, Mistral, DeepSeek) keeps Vaswani et al.'s core residual-attention-FFN skeleton intact — while upgrading **six targeted components** for training stability, KV-cache memory efficiency, and long-context generalization:

| Component | Vaswani et al. (2017) | Modern LLMs (Llama-3 / DeepSeek) | Why it changed & where to build it |
| --- | --- | --- | --- |
| **Topology** | Encoder–Decoder (self + cross-attention) | **Decoder-Only** (causal self-attention only) | Unifies prompt and generation into one next-token stream; eliminates cross-attention complexity. Build in [PyTorch Ch. 17](../PyTorch%20Foundations/17%20-%20Capstone%20-%20Building,%20Training,%20and%20Serving%20a%20Modern%20Mini-Transformer.md). |
| **Normalization** | **Post-LN** (`LayerNorm(x + Sub(x))`) | **Pre-RMSNorm** (`x + Sub(RMSNorm(x))`) | Preserves an uninterrupted residual gradient highway and drops mean-centering (`~15%` faster). Build custom autograd `RMSNorm` in [PyTorch Ch. 06](../PyTorch%20Foundations/06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md). |
| **Position encoding** | Additive **Sinusoidal PE** at input only | **RoPE** (rotations applied to $Q, K$ in every layer) | Encodes exact relative distance $m - n$ directly into attention scores and extrapolates cleanly with frequency scaling. Build in [PyTorch Ch. 11](../PyTorch%20Foundations/11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md). |
| **Feed-Forward** | 2-matrix **ReLU FFN** ($4\,d_{\text{model}}$) | 3-matrix bias-free **SwiGLU** ($\approx \frac{8}{3}\,d_{\text{model}}$) | Multiplicative SiLU gating yields lower perplexity per FLOP at matched parameter budget. Build in [PyTorch Ch. 05](../PyTorch%20Foundations/05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md). |
| **Attention & Kernel** | **MHA** ($H_q = H_{kv}$) + materialized $O(T^2)$ scores | **GQA / MLA** ($H_{kv} \ll H_q$) + **FlashAttention** | Shrinks decode KV-cache VRAM by $4\times$–$8\times$ and avoids writing the $T \times T$ score matrix to HBM. Build in [PyTorch Ch. 11](../PyTorch%20Foundations/11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) & [Ch. 12](../PyTorch%20Foundations/12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md). |
| **Optimizer & Schedule** | **Adam** ($\beta_2=0.98$) + **InvSqrt Noam warmup** | **AdamW** (decoupled weight decay) + **Cosine / WSD decay** | Decouples L2 regularization from adaptive variance scaling and anneals LR cleanly to a low floor at end of training. Build in [PyTorch Ch. 07](../PyTorch%20Foundations/07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md). |

---

## Check your understanding

Predict each answer before unfolding the reveal.

> [!question] Exercise 1 — Why scale token embeddings by $\sqrt{d_{\text{model}}}$?
> Suppose your embedding matrix is initialized with Xavier variance $\sim 1/d_{\text{model}}$ (typical when weight-tied with the output linear layer) and $d_{\text{model}} = 512$. What happens in Step 3 (`x + pe`) if you forget to multiply the looked-up embeddings by $\sqrt{d_{\text{model}}}$?

> [!example]- Reveal answer
> Raw embedding entries have standard deviation $\sim 1/\sqrt{512} \approx 0.044$, whereas sinusoidal positional encoding entries lie in $[-1, 1]$ with standard deviation $1/\sqrt{2} \approx 0.707$ — roughly **$16\times$ larger**! The positional signal would overwhelm token semantics at initialization, forcing early gradients to fight a huge positional offset. Scaling by $\sqrt{d_{\text{model}}}$ lifts embedding entries to $\mathcal{O}(1)$ so semantic and positional geometry start balanced.

> [!question] Exercise 2 — Why can a single `MultiHeadAttention` class serve Encoder self-attention, Decoder self-attention, AND Cross-Attention?
> In Cross-Attention (`cross_attn(x, memory, memory, src_mask)`), suppose the source sentence has $T_{\text{src}} = 19$ tokens and the target prefix so far has $T_{\text{tgt}} = 5$ tokens. What are the exact shapes of `Q`, `K`, `V`, the pre-softmax attention score matrix, and the output tensor (for batch $B$, heads $h$, head width $d_k$)?

> [!example]- Reveal answer
> - `Q`: $(B, h, 5, d_k)$ (projected from decoder hidden states `x`)
> - `K`, `V`: $(B, h, 19, d_k)$ (projected from encoder `memory`)
> - Score matrix `Q @ K.T`: **$(B, h, 5, 19)$** — every target position queries all 19 source tokens!
> - Output after `attn @ V` and head merge: **$(B, 5, d_{\text{model}})$** — output length *always* matches the **query** sequence length $T_q = 5$.

> [!question] Exercise 3 — Parameter count check for Transformer-Base
> For Transformer-Base ($d_{\text{model}} = 512$, $d_{\text{ff}} = 2048$, $h = 8$, bias-free MHA, biased FFN), how many parameters live in:
> 1. One **EncoderBlock** vs. one **DecoderBlock**?
> 2. Why does a DecoderBlock have roughly **$1.33\times$** the parameters of an EncoderBlock?

> [!example]- Reveal answer
> - **MHA** = $4 d_{\text{model}}^2 = 4 \times 512^2 = 1{,}048{,}576$ params.
> - **FFN** = $2 d_{\text{model}} d_{\text{ff}} + d_{\text{ff}} + d_{\text{model}} = 2(512)(2048) + 2048 + 512 = 2{,}099{,}712$ params.
> - **LayerNorm** = $2 d_{\text{model}} = 1{,}024$ params each.
> 1. **EncoderBlock** ($1$ MHA + $1$ FFN + $2$ LN) $= 1{,}048{,}576 + 2{,}099{,}712 + 2{,}048 = \mathbf{3{,}150{,}336}$.
>    **DecoderBlock** ($2$ MHA + $1$ FFN + $3$ LN) $= 2{,}097{,}152 + 2{,}099{,}712 + 3{,}072 = \mathbf{4{,}199{,}936}$.
> 2. The extra **Cross-Attention** sublayer adds one full MHA block ($\approx 1.05\text{M}$ params) on top of the $\approx 3.15\text{M}$ EncoderBlock budget: $4.20 / 3.15 \approx 1.33\times$.

> [!question] Exercise 4 — Teacher forcing vs. autoregressive decoding & the off-by-one shift
> Given target sequence `[5, 9, 4, 7, 3]`, why do we pass `tgt_in = [<BOS>, 5, 9, 4, 7, 3]` into `model(src, tgt_in)` while computing cross-entropy against `tgt_out = [5, 9, 4, 7, 3, <EOS>]`? What happens if you accidentally pass `tgt_out` as `tgt_in`?

> [!example]- Reveal answer
> At index $t$, the causal mask allows decoder position $t$ to see `tgt_in[0..t]` and asks it to predict `tgt_out[t]` — the **next** token (e.g., at $t=0$, seeing `<BOS>` predicts `5`; at $t=5$, seeing `[<BOS>, 5, 9, 4, 7, 3]` predicts `<EOS>`). If you accidentally pass `tgt_out` as `tgt_in`, position $t$ already has the answer `tgt_out[t]` in its own input! Loss plunges to `0.000` by learning the trivial identity function, and autoregressive inference produces garbage.

> [!question] Exercise 5 — Why does Post-LN need learning-rate warmup while Pre-LN is far more forgiving?
> Trace the backward gradient path from the final output back to the first layer in Post-LN (`Norm(x + Sub(x))`) vs. Pre-LN (`x + Sub(Norm(x))`).

> [!example]- Reveal answer
> In **Pre-LN**, every block adds to an unnormalized residual trunk $x_{\ell+1} = x_\ell + f_\ell(\text{Norm}(x_\ell))$, so the identity Jacobian $I$ flows straight from the loss to layer 1 without attenuation or amplification. In **Post-LN**, every residual addition passes *through* a `LayerNorm` Jacobian on the main trunk; near initialization, gradients at the top layers are substantially larger than at the bottom layers, causing Adam's early steps (before second-moment estimates stabilize) to destabilize the network unless the learning rate starts near zero and warms up gradually.

---

## Key takeaways

> [!summary] Mental model capsule
> - **10-brick composition:** The entire 2017 Transformer is just `TokenEmbedding` ($\times \sqrt{d_{\text{model}}}$) + `SinusoidalPositionalEncoding` (registered buffer) feeding an $N$-layer `Encoder` (self-attention + FFN) and an $N$-layer `Decoder` (causal self-attention + cross-attention over `memory` + FFN), topped by a weight-tied `lm_head`.
> - **One attention module, three roles:** Accepting `(q_in, k_in, v_in, mask)` lets the exact same $4\,d_{\text{model}}^2$-parameter `MultiHeadAttention` execute bidirectional self-attention, causal self-attention, and encoder–decoder cross-attention.
> - **Masks before softmax, always $-\infty$:** `src_mask` has shape `(B, 1, 1, T_src)` (padding); `tgt_mask` has shape `(B, 1, T_tgt, T_tgt)` (padding $\land$ lower-triangular causal).
> - **Attention routes, FFN transforms:** Multi-head attention mixes information *across* tokens dynamically; the $4\times$ position-wise FFN applies nonlinear key–value transformations *within* each token independently.
> - **2017 → Today:** Modern LLMs keep this exact residual skeleton while swapping six upgrades: Decoder-Only, Pre-RMSNorm, RoPE, SwiGLU, GQA/MLA + FlashAttention, and AdamW + Cosine decay.

---

[↑ Implement ML Papers Roadmap](index.md)
