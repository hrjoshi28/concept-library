---
title: ML Foundations
aliases:
  - Machine Learning Foundations
  - Transformer Foundations
  - ML Track
topic: ML Foundations
status: Ready
tags:
  - ml
  - transformers
  - attention
  - math
description: First-principles mathematical and geometric guides to modern machine learning — discovering why each mechanism had to exist before memorizing a single equation.
publish: true
---

> [!abstract] Central idea
> Modern machine learning architectures are not arbitrary stacks of linear layers and tricks — each core primitive was forced into existence by a concrete geometric, statistical, or optimization bottleneck. When you start from the bottleneck and reconstruct the operator from scratch, the equations become inevitable.

## How to read this track

This track is written in a **first-principles discovery style** — starting from an everyday puzzle, building geometric intuition visually, deriving clean mathematics step by step, and testing every claim in interactive labs and minimal NumPy scripts.

- **Start with the paradox, not the formula.** Before reading an equation, ask what breaks if you try the naive solution (e.g., why a standard hashmap breaks backpropagation, or why raw $X X^\top$ traps every token on itself).
- **Play with the interactive labs.** Each chapter embeds focused visual labs synced to light and dark mode so you can feel how angles, temperatures, variances, and masks move the math in real time.
- **Predict before revealing.** Every chapter closes with self-contained active-recall exercises behind collapsed reveals. Commit to an answer before opening it.
- **Pair theory with systems.** Need the underlying array/linear-algebra mechanics? Visit [**NumPy Foundations**](../Tensor%20Foundations/index.md). Ready to build production GPU kernels, RoPE, GQA KV-Caches, and FlashAttention in code? Continue into [**PyTorch Foundations**](../PyTorch%20Foundations/index.md).

---

## Course roadmap

### Stage I — Attention & Transformer Geometry
Discover how a single dot product grows into a differentiable associative memory, why sequences need positional geometry, how the residual stream routes information through Transformer blocks, and when softmax attention gives way to linear state-space memory.

| Chapter | Core mental model | Status |
| --- | --- | --- |
| [**01. Attention as Differentiable Memory**](01%20-%20Attention%20as%20Differentiable%20Memory.md) | Softening discrete lookup into $y = v(q^\top k)$; why $W_Q, W_K, W_V$ decouple matching from payload; convex-hull softmax & temperature $\tau$; the drunkard's random-walk proof of $1/\sqrt{d_k}$; outer-product memory $M = \sum v_i k_i^\top$; multi-head subspaces; permutation equivariance & causal masking. | **Live** |
| **02. Positional Geometry — Sinusoids, RoPE & Length Extrapolation** | Why set-equivariant attention needs position; additive frequencies vs relative 2D rotations; phase alignment and context-window extrapolation. | Planned |
| **03. The Transformer Block — Residual Stream, LayerNorm & MLP Memory** | Residual highways as shared communication channels, Pre-Norm variance stability, and feed-forward layers as static key-value memories. | Planned |
| **04. Linear Attention, Fast Weights & State-Space Models** | Trading softmax's $O(T^2)$ exact retrieval for fixed-size matrix memory $M_t = \sum_{i \le t} v_i \phi(k_i)^\top$, gated decay, and recurrent-parallel duality. | Planned |

### Stage II — Learning, Information & Scaling
Connect model geometry to information theory, gradient-descent dynamics, and empirical compute-optimal scaling laws.

| Chapter | Core mental model | Status |
| --- | --- | --- |
| **05. Softmax, Cross-Entropy & Next-Token Prediction** | Surprise, Shannon entropy, KL divergence, logit calibration, and why language modeling reduces to density estimation over token trajectories. | Planned |
| **06. Optimization Geometry — Momentum, AdamW & Conditioning** | Ravine curvature, ill-conditioned Hessians, adaptive preconditioning, decoupled weight decay, and learning-rate warmup schedules. | Planned |
| **07. Scaling Laws & Compute-Optimal Training** | Power-law loss frontiers in parameters, tokens, and FLOPs; Chinchilla balance; and why architectural symmetries compound with scale. | Planned |

---

Ready to start? [Begin with 01. Attention as Differentiable Memory →](01%20-%20Attention%20as%20Differentiable%20Memory.md)
