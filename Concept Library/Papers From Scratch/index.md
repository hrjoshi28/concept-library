---
title: Implement ML Papers From Scratch
aliases:
  - Papers From Scratch
  - ML Papers From Scratch
topic: Papers From Scratch
status: Ready
tags:
  - papers
  - pytorch
  - transformers
  - implementations
description: Brick-by-brick PyTorch implementations of landmark machine learning papers — from exact paper specs and tensor shape contracts to verified end-to-end training runs.
publish: true
---

> [!abstract] Central idea
> Reading a paper teaches you the *vocabulary* of an architecture; implementing every tensor shape, mask, normalization, and training loop from scratch teaches you **why the architecture works**. Each chapter in this track translates one landmark paper into a clean, minimal, runnable PyTorch implementation — one brick at a time, with zero black-box shortcuts.

## How to read this track

Every paper chapter follows a repeatable **brick-by-brick build ladder**:

- **Why this brick exists → Paper spec & shape contract → Minimal PyTorch code → Invariant check.** Every standalone code block runs cleanly on CPU and verifies shapes, parameter counts, masks, or numerical identities before moving on.
- **End-to-end verification, not toy fragments.** Each paper finishes by assembling every brick into a single runnable training + inference script and observing real loss convergence and held-out accuracy.
- **Pair implementations with theory & systems.** Want the geometric derivation behind scaled dot-product attention first? Read [**01. Attention as Differentiable Memory**](../ML%20Foundations/01%20-%20Attention%20as%20Differentiable%20Memory.md). Ready to scale these architectures with RoPE, GQA, FlashAttention, `torch.compile`, and FSDP2? Continue into [**PyTorch Foundations**](../PyTorch%20Foundations/index.md).

---

## Paper roadmap

### Transformers & LLMs

| Paper | Focus & build scope | Status |
| --- | --- | --- |
| [**01. Attention Is All You Need (Vaswani et al., 2017)**](01%20-%20Attention%20Is%20All%20You%20Need.md) | Complete Encoder-Decoder Transformer in 10 progressive steps: tokenization, $\sqrt{d_{\text{model}}}$ embeddings, sinusoidal encodings, scaled dot-product & multi-head cross-attention, position-wise FFN, scratch `LayerNorm` (Post-LN vs Pre-LN), 3-way weight tying, Noam warmup, end-to-end seq2seq training & greedy decoding, plus an interactive architecture & parameter explorer. | **Ready** |
| **GPT-2 (Radford et al., 2019)** | Decoder-only causal LM, Pre-LN residual scaling, learned positional embeddings, GELU, and nucleus/top-$k$ sampling. | Planned |
| **BERT (Devlin et al., 2018)** | Bidirectional encoder pretraining, Masked Language Modeling (MLM), segment embeddings, and token classification heads. | Planned |
| **Vision Transformer / ViT (Dosovitskiy et al., 2020)** | Patchification via strided conv / `unfold`, `[CLS]` token, 2D positional interpolation, and encoder-only image classification. | Planned |
| **LLaMA (Touvron et al., 2023)** | Pre-RMSNorm, half-split RoPE, Grouped-Query Attention (GQA), SwiGLU, and KV-cached autoregressive decoding. | Planned |
| **DeepSeek-V3 — MLA & MoE (2024)** | Multi-Head Latent Attention (low-rank KV compression + decoupled RoPE) and auxiliary-loss-free fine-grained Mixture-of-Experts routing. | Planned |

### Convolutional & Vision Architectures

| Paper | Focus & build scope | Status |
| --- | --- | --- |
| **ResNet (He et al., 2015)** | Residual identity shortcuts, bottleneck blocks, BatchNorm placement, and why deep plain networks degrade. | Planned |
| **U-Net (Ronneberger et al., 2015)** | Symmetric encoder–decoder contraction/expansion paths, skip concatenations, and dense pixel-level segmentation. | Planned |
| **VGG (Simonyan & Zisserman, 2014)** | Stacked $3\times 3$ receptive fields, channel-doubling spatial downsampling, and parameter distribution across conv vs FC layers. | Planned |

---

Ready to build? [Start with 01. Attention Is All You Need (Vaswani et al., 2017) →](01%20-%20Attention%20Is%20All%20You%20Need.md)
