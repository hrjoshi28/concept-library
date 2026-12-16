---
title: CS336 · Language Modeling from Scratch
aliases:
  - CS336 lecture notes
topic: CS336
status: Ready
tags:
  - cs336
  - language-modeling
description: Independent, illustrated companions to Stanford CS336. Work through one lecture at a time with small experiments and questions you can solve on paper.
publish: true
---

How much of a language model could you reconstruct with a pencil, a Python prompt and a GPU budget?

These are independent companions to [Stanford CS336](https://stanford-cs336.github.io/). The numbers follow the course. Each note starts with a puzzle, works through the mechanism, then changes one assumption to see whether the explanation survives.

## Lectures

### [02 · PyTorch and Resource Accounting](02%20-%20PyTorch%20and%20Resource%20Accounting.md)

**How can 14 GB of weights run out of room on an 80 GB GPU?** Follow one tensor from a change in strides to a training step spread across several devices. Along the way, move a workload across a roofline, share attention heads, and replay a backward pass.

| On a return visit | Start here |
| --- | --- |
| A transpose changed my timings. | [Storage and strides](02%20-%20PyTorch%20and%20Resource%20Accounting.md#1-where-does-a-tensor-live) |
| Updates disappear in BF16. | [Rounding and mixed precision](02%20-%20PyTorch%20and%20Resource%20Accounting.md#2-can-a-weight-ignore-a-thousand-updates) |
| I keep forgetting which attention axis disappears. | [Reading the indices](02%20-%20PyTorch%20and%20Resource%20Accounting.md#3-which-token-is-asking) |
| I want to estimate FLOPs. | [Counting operations](02%20-%20PyTorch%20and%20Resource%20Accounting.md#4-how-much-work-is-one-token) |
| Why does tiling help attention? | [Reuse and online softmax](02%20-%20PyTorch%20and%20Resource%20Accounting.md#5-why-would-the-gpu-wait) |
| Why does generation slow down after the prompt? | [Roofline and decoding](02%20-%20PyTorch%20and%20Resource%20Accounting.md#6-how-fast-could-this-possibly-run) |
| My model fits until training starts. | [Training memory](02%20-%20PyTorch%20and%20Resource%20Accounting.md#7-where-did-the-other-98-gb-come-from) |
| How much does recomputation cost? | [The checkpointing puzzle](02%20-%20PyTorch%20and%20Resource%20Accounting.md#8-what-if-we-remember-less) |

## How to use the notes

On a first pass, make a prediction before moving each control. On a second pass, cover the figures and derive the numbers in the recall problems from their units. For a deeper look at implementation details, keep [PyTorch Foundations](../PyTorch%20Foundations/index.md) nearby.

[← Concept Library](../index.md)
