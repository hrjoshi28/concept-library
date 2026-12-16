---
title: Concept Library
aliases:
  - Library Home
description: Visual guides to tensors, mathematics, and language models.
publish: true
---

A place to build and revisit mental models in mathematics and machine learning. Each guide starts with a concrete question, builds one mental model at a time, and ends with self-contained exercises to test your recall.

## CS336 · Language Modeling from Scratch

[**CS336 lecture notes**](CS336/index.md)

Follow one training run down to the individual bytes. Predict what will fit, what will be slow, and which changes will help. [Lecture 02 · PyTorch and Resource Accounting →](CS336/02%20-%20PyTorch%20and%20Resource%20Accounting.md)

## Tensor foundations

[**NumPy Foundations — 14-Chapter Sequential Track**](Tensor%20Foundations/index.md)

Build NumPy from first principles — one concept at a time, with zero skipped prerequisites, runnable NumPy 2.x examples, and interactive visual labs. [Start at Chapter 01 →](Tensor%20Foundations/01%20-%20Why%20NumPy%20and%20the%20ndarray.md)

| Stage | Chapters | What you internalize |
| --- | --- | --- |
| **I. Building Blocks** | 01–04 | Contiguous `ndarray` memory, constructors & `dtype`s, slicing & live views, element-wise ufuncs & `NaN`/`inf` |
| **II. Geometry & Alignment** | 05–07 | `reshape` vs `.T` & axes, broadcasting by coordinate reuse, reductions & `keepdims=True` |
| **III. Selection, Ordering & Contraction** | 08–11 | Boolean masking & `np.where`, fancy gather/scatter, sorting/top-$k$/`searchsorted`/`unique`, linear algebra, `einsum` & thin SVD |
| **IV. Mastery, Synthesis & Beyond** | 12–14 | Byte strides & memory layout, production ML/scientific capstones, and bridging NumPy to Numba, JAX, `torch.compile`, and Triton |

## PyTorch foundations

[**PyTorch Foundations — 17-Chapter Sequential Track**](PyTorch%20Foundations/index.md)

Build PyTorch from computational first principles — bridging cleanly from NumPy into `UntypedStorage`, reverse-mode autograd, `nn.Module`, mixed precision, FlashAttention, GQA KV-Cache, `torch.compile`, the `c10::Dispatcher`, `torch.func`, and distributed FSDP2/TP scaling, with interactive visual labs. [Start at Chapter 01 →](PyTorch%20Foundations/01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md)

| Stage | Chapters | What you internalize |
| --- | --- | --- |
| **I. Tensors, Storage & Autograd** | 01–04 | NumPy→PyTorch bridge & tensor puzzles, `UntypedStorage` & element strides, reverse-mode DAGs & raw SGD, `_version` counters & grad modes |
| **II. Modules, Custom Autograd & Training** | 05–08 | `nn.Module` lifecycle, Inverted Dropout & `SwiGLU`, custom `autograd.Function` (RMSNorm) & `gradcheck`, canonical training loop & uneven grad accumulation, `DataLoader` & collation |
| **III. Hardware, Memory & LLM Primitives** | 09–12 | Async CPU/GPU/MPS execution, 4-bucket VRAM accounting, AMP & checkpointing, RoPE & GQA KV-Cache, Online Tiled FlashAttention |
| **IV. Compilation, Architecture & Scaling** | 13–17 | `torch.compile` & `torch.profiler`, `c10::Dispatcher` / `meta` / safe checkpoints & `NaN` forensics, JVP vs VJP & `torch.func`, Distributed Collectives / FSDP2 / Megatron TP, and an end-to-end mini-Transformer capstone |

## ML foundations

[**ML Foundations — First-Principles Theory & Geometry Track**](ML%20Foundations/index.md)

Discover *why* modern machine learning and Transformer primitives had to exist before memorizing a single equation — blending geometric intuition, clean derivations, runnable NumPy checks, and interactive visual labs. [Start at Chapter 01 →](ML%20Foundations/01%20-%20Attention%20as%20Differentiable%20Memory.md)

| Stage | Chapters | What you internalize |
| --- | --- | --- |
| **I. Attention & Transformer Geometry** | 01 *(live)* · 02–04 *(planned)* | Attention as differentiable associative memory (`Q`/`K`/`V`, convex-hull softmax, drunkard's walk $\sqrt{d_k}$, outer-product matrix memory, multi-head subspaces, permutation equivariance & causal masking), followed by positional geometry, Transformer blocks, and linear/SSM memory |
| **II. Learning, Information & Scaling** | 05–07 *(planned)* | Cross-entropy & next-token prediction, optimization geometry (`Momentum`/`AdamW`), and compute-optimal scaling laws |

## Implement ML papers from scratch

[**Implement ML Papers From Scratch — Landmark Paper Implementations**](Papers%20From%20Scratch/index.md)

Translate foundational machine learning papers into clean, runnable PyTorch code brick by brick — verifying exact paper equations, tensor shape contracts, masks, parameter counts, and end-to-end training runs, paired with interactive architecture explorers. [Start with 01. Attention Is All You Need →](Papers%20From%20Scratch/01%20-%20Attention%20Is%20All%20You%20Need.md)

| Family | Papers | What you build |
| --- | --- | --- |
| **Transformers & LLMs** | 01 *(live)* · GPT-2, BERT, ViT, LLaMA, DeepSeek-V3 *(planned)* | Complete Vaswani et al. (2017) Encoder-Decoder Transformer in 10 steps (sinusoidal PE, MHA/cross-attention, scratch `LayerNorm`, 3-way weight tying, Noam warmup, end-to-end seq2seq training & greedy decode), followed by modern LLM architectures |
| **Convolutional & Vision** | ResNet, U-Net, VGG *(planned)* | Residual shortcuts, symmetric skip-connected segmentation, and stacked $3\times 3$ conv hierarchies from scratch |

## Coding prep

[**Data Structures and Algorithms**](DSA/index.md)

Browse coding patterns, worked solutions, and questions to revisit before interviews.
