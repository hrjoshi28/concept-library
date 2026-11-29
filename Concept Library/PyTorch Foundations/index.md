---
title: PyTorch Foundations
aliases:
  - PyTorch Track
  - PyTorch Internals
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - tensors
  - autograd
  - systems
description: A sequential 17-chapter course that builds PyTorch from first principles — from Storage, Strides, and Reverse-Mode Autograd to nn.Module, Mixed Precision, FlashAttention, GQA KV-Cache, torch.compile, the Dispatcher, torch.func, and Distributed FSDP2/TP Scaling.
publish: true
---

> [!abstract] Central idea
> PyTorch is not a bag of magic neural-network layers — it is a small stack of transparent mechanisms: strided `UntypedStorage` buffers, a dynamic reverse-mode autograd DAG, `nn.Module` parameter trees, explicit memory-hierarchy management, graph compilation, a key-peeling `c10::Dispatcher`, composable `torch.func` transforms, and four symmetric distributed collectives. Once you build each layer one mental model at a time, you can debug any training crash and implement or scale modern LLM primitives from scratch.

## How to read this track

This course assumes you have completed [**NumPy Foundations**](../Tensor%20Foundations/index.md) (shapes, dtypes, views, broadcasting, reductions, masking, fancy indexing, `@`, and strides) and is designed to be read **in order from Chapter 01 to Chapter 17**. Every chapter introduces one core PyTorch mental model and uses **only** concepts already taught earlier — zero surprise syntax, zero forward references.

- **Predict before revealing.** Every chapter closes with self-contained exercises with collapsed answers. Write down your predicted shape, contiguity, gradient, or memory footprint before opening the reveal.
- **Verify invariants, not just numbers.** Check `dtype`, `device`, `is_leaf`, `is_contiguous()`, `_version`, and gradient flow as habits — they catch silent PyTorch bugs before they burn GPU hours.
- **Explore the interactive labs.** Chapters 02, 03, 04, 10, 12, and 16 embed bespoke interactive visual labs (Storage & Strides, `_version` Crash Simulator, Diamond-DAG Autograd Stepper, Grad Modes & Graph-Leak Lab, 4-Bucket Training Memory / AMP / Checkpointing Explorer, Online Tiled Softmax Visualizer, and Distributed Collectives & DDP vs FSDP Memory Calculator).

---

## Course roadmap

### Stage I — Tensors, Storage & Autograd Foundations
Bridge your NumPy fluency into PyTorch `float32` tensors, trace Edward Yang's `Tensor` header → `UntypedStorage` layout, build a reverse-mode autograd engine from scratch, and master `_version` counters and gradient boundaries.

| Chapter | Core mental model |
| --- | --- |
| [**01. From NumPy to PyTorch Tensors**](01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md) | Zero-copy `torch.as_tensor` vs `from_numpy`, `float32` DL defaults, `dim`/`keepdim` & `.device` hygiene, and restricted-primitive tensor puzzles (`triu`, `diag`, `cumsum` via `L @ x`). |
| [**02. Under the Hood — Storage, Strides, Views, and Contiguity**](02%20-%20Under%20the%20Hood%20-%20Storage,%20Strides,%20Views,%20and%20Contiguity.md) | `Tensor` header `(sizes, strides, storage_offset)` → flat 1D `UntypedStorage` in **elements** (not bytes); `is_contiguous()`, zero-stride `.expand()`, `.view()` vs `.reshape()`, `.contiguous()`, `.clone()`, and `as_strided`. |
| [**03. How Autograd Works — Computation Graphs and Reverse-Mode AD**](03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md) | Dynamic DAGs (`grad_fn`), reverse topological sort, `+=` accumulation on Diamond DAGs & self-reuse, leaf vs non-leaf traps, pure-Python `Scalar` engine, and raw 15-line autograd SGD. |
| [**04. Autograd Safety — In-Place Mutations, Version Counters, and Grad Modes**](04%20-%20Autograd%20Safety%20-%20In-Place%20Mutations,%20Version%20Counters,%20and%20Grad%20Modes.md) | Monotonic `_version` counters protecting saved tensors, view-aliasing mutation crashes, `detach()` vs `no_grad()` vs `inference_mode()`, graph memory leaks (`.item()`), `retain_graph`, and `autograd.grad`. |

### Stage II — Modules, Custom Autograd & Training Mechanics
Master `nn.Module`'s parameter/buffer registry, plug analytical derivatives into autograd with `gradcheck` and `TorchDispatchMode`, squash the 4 deadliest training-loop bugs, and build clean `DataLoader` pipelines.

| Chapter | Core mental model |
| --- | --- |
| [**05. `nn.Module`, Parameters, Buffers, and Model Lifecycle**](05%20-%20nn.Module,%20Parameters,%20Buffers,%20and%20Model%20Lifecycle.md) | `__setattr__` registration, `nn.Parameter` vs `register_buffer`, `state_dict()`, weight init, `train()` vs `eval()` (Inverted Dropout invariants & behavioral testing), hooks, and bias-free `SwiGLU`. |
| [**06. Custom Autograd Functions, Gradcheck, and `TorchDispatchMode`**](06%20-%20Custom%20Autograd%20Functions,%20Gradcheck,%20and%20TorchDispatchMode.md) | Subclassing `torch.autograd.Function` (`ctx.save_for_backward`, analytical 2D/3D **RMSNorm**, `(dx, dw, None)`), double-precision `torch.autograd.gradcheck`, and live op/allocation auditing via `TorchDispatchMode`. |
| [**07. Losses, Optimizers, and the Canonical Training Loop**](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md) | `F.cross_entropy`, `SGD`/`Adam`/`AdamW` (decoupled weight decay), schedulers, `clip_grad_norm_`, fixing the 4 deadly loop bugs, and exact sample-weighted micro-batch gradient accumulation (surviving uneven chunks!). |
| [**08. Datasets, DataLoaders, and Batch Collation**](08%20-%20Datasets,%20DataLoaders,%20and%20Batch%20Collation.md) | `Dataset` & `IterableDataset`, `DataLoader` sampling & workers, custom `collate_fn` with `pad_sequence` masks, `pin_memory`, and reproducible worker seeding. |

### Stage III — Hardware, Memory & Modern LLM Primitives
Understand asynchronous accelerator queues, account for every byte of training VRAM with AMP & checkpointing, and build modern Llama-3 attention blocks from scratch.

| Chapter | Core mental model |
| --- | --- |
| [**09. Devices, Accelerators, and Asynchronous Execution**](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md) | Physical memory spaces (`cpu`, `cuda`, Apple Silicon `mps`), device-agnostic code, `pin_memory` + `non_blocking=True`, accurate benchmarking with `synchronize()`, and `.item()` pipeline stalls. |
| [**10. Mixed Precision, Training Memory Accounting, and Checkpointing**](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md) | The 4 VRAM buckets (Weights, Gradients, Optimizer States, Activations), `fp32` vs `bf16` vs `fp16` bit layouts, `torch.amp.autocast` & `GradScaler`, and activation recomputation (`checkpoint(..., use_reentrant=False)`). |
| [**11. Attention Internals — RoPE, GQA, and Compact KV-Caching**](11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) | Half-split **RoPE** (norm preservation, relative-position invariance, `base=500000`), **GQA** (`repeat_interleave` & zero-copy `.expand()`), compact `(B, Hkv, Tk, D)` **KV-Cache**, and offset-aware causal masks for prefill, 1-token streaming, and chunked decode. |
| [**12. Online Softmax and Tiled FlashAttention**](12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md) | Breaking the $O(T^2)$ HBM bandwidth wall with KV-tiled Online Safe Softmax `(m, l, acc, alpha)`, per-tile causal masks, live `TorchDispatchMode` memory auditing, and production `F.scaled_dot_product_attention`. |

### Stage IV — Compilation, Systems Architecture & Scaling
Step from eager execution to graph compilation, trace the `c10::Dispatcher` and production debugging workflows, master forward-mode vs reverse-mode AD with `torch.func`, scale beyond one GPU with collectives/FSDP2/TP, and compose the entire stack into one runnable modern mini-Transformer.

| Chapter | Core mental model |
| --- | --- |
| [**13. `torch.compile`, Graph Breaks, and Profiling**](13%20-%20torch.compile,%20Graph%20Breaks,%20and%20Profiling.md) | TorchDynamo FX graph capture, AOTAutograd, TorchInductor kernel fusion, diagnosing graph breaks (`_dynamo.explain`, `fullgraph=True`), dynamic shapes, and `torch.profiler`. |
| [**14. PyTorch Architecture, the Dispatcher, and Production Debugging**](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md) | Key-peeling `c10::Dispatcher` & `DispatchKeySet` ($N \times M \to N + M$), `pytorch/pytorch` repo map, zero-byte `device="meta"` dry runs, safe `weights_only=True` resumable checkpoints, and `NaN` forensics (`set_detect_anomaly`). |
| [**15. Forward-Mode vs Reverse-Mode AD and `torch.func`**](15%20-%20Forward-Mode%20vs%20Reverse-Mode%20AD%20and%20torch.func.md) | Jacobian duality: Forward-mode JVP column sweeps ($O(n)$, zero tape) vs Reverse-mode VJP row sweeps ($O(m)$), `jacfwd` vs `jacrev`, loop-free per-sample gradients via `functional_call` + `vmap(grad)`, and $O(1)$ HvPs. |
| [**16. Distributed Collectives and Scaling Beyond One GPU**](16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md) | Four collectives (`Broadcast`, `AllReduce`, `ReduceScatter`, `AllGather`), the golden identity `AllReduce == ReduceScatter + AllGather`, DDP (`16Ψ`, `2Ψ`) vs FSDP2 (`16Ψ/N`, `3Ψ`) with `fully_shard`/`DTensor`, and Megatron Column+Row Tensor Parallelism. |
| [**17. Capstone — Building, Training, and Serving a Modern Mini-Transformer**](17%20-%20Capstone%20-%20Building,%20Training,%20and%20Serving%20a%20Modern%20Mini-Transformer.md) | End-to-end mini-Llama block (`RMSNormFunction`, `RoPE`, `GQA` + KV-Cache, `SwiGLU`), full training & streaming-decode harness (`DataLoader`, `AdamW`, micro-batch accumulation, `autocast`, `checkpoint`, `torch.compile`), 16-chapter cheat sheet, and mastery self-test. |

---

Ready to start? [Begin with 01. From NumPy to PyTorch Tensors →](01%20-%20From%20NumPy%20to%20PyTorch%20Tensors.md)
