---
title: "16. Distributed Collectives and Scaling Beyond One GPU"
aliases:
  - Distributed Collectives and Scaling Beyond One GPU
  - Distributed Training, Collectives, and FSDP
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - distributed
  - collectives
  - ddp
  - fsdp
  - tensor-parallelism
description: Break the single-GPU VRAM wall from first principles — derive the 4 collective primitives and the golden identity AllReduce = ReduceScatter + AllGather, see why FSDP cuts static memory by Nx for just 1.5x communication, and prove Megatron Column+Row Tensor Parallelism live.
publish: true
---

> [!abstract] Central idea
> From [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)'s `16 B/param` static AdamW law, a **70B-parameter LLM needs `1,120 GB`** of weights, gradients, and optimizer states before storing a single activation — yet one H100 has only `80 GB` of HBM (`14×` too small!). Every multi-GPU strategy (`DDP`, `ZeRO`/`FSDP2`, and `Tensor Parallelism`) reduces to **four collective primitives** and one golden algebraic identity: **`AllReduce == ReduceScatter + AllGather`**.
>
> **You will be able to:** trace `Broadcast`, `AllReduce`, `ReduceScatter`, and `AllGather` and their exact ring communication volumes, explain why FSDP cuts static memory by $N\times$ (`16Ψ / N`) for only $1.5\times$ the communication of DDP (`3Ψ` vs `2Ψ`), prove `AllReduce == ReduceScatter + AllGather` and Megatron Column+Row MLP Tensor Parallelism in runnable CPU simulations, and map those concepts onto PyTorch 2.x `DDP`, `fully_shard` (FSDP2), and `DTensor`.

## The single-GPU memory wall

Apply [Chapter 10](10%20-%20Mixed%20Precision,%20Training%20Memory%20Accounting,%20and%20Checkpointing.md)'s exact static-memory accounting to a **70B-parameter (`Ψ = 70 × 10^9`)** model trained with mixed-precision `AdamW`:
- **Weights + Gradients + FP32 Master/Moments:** `16 bytes/param × 70B = 1,120 GB` of static state!
- **One NVIDIA H100:** `80 GB` of HBM.

Shrinking micro-batch size to `1` or turning on aggressive activation checkpointing shrinks only Bucket 4 (Activations) — **static state does not budge by a single byte**. You have no choice but to split the model or batch across $N$ GPUs. The central engineering question becomes: **how do $N$ GPUs coordinate math across interconnects (NVLink / InfiniBand) without spending all their time waiting on the network?**

---

## The four collective primitives and one golden identity

Every distributed training algorithm in PyTorch builds out of **four symmetric communication primitives** across $N$ GPU ranks (for a tensor of size $\Psi$ bytes):

| Collective | What it does across $N$ ranks | Ring comm volume / rank |
| --- | --- | --- |
| **`Broadcast`** | Rank `0` copies its tensor to all $N$ ranks | $1\Psi$ |
| **`AllReduce`** | Sums every rank's tensor and gives every rank the **full** identical result | $2 \cdot \frac{N-1}{N}\Psi \approx \mathbf{2\Psi}$ |
| **`ReduceScatter`** | Sums across all ranks, then splits the result into $N$ shards (rank $r$ keeps only shard $r$) | $\frac{N-1}{N}\Psi \approx \mathbf{1\Psi}$ |
| **`AllGather`** | Concatenates all $N$ shards so every rank temporarily holds the **full** tensor | $\frac{N-1}{N}\Psi \approx \mathbf{1\Psi}$ |

Now look closely at the last three rows. They obey **one golden identity**:

$$\underbrace{\mathbf{AllReduce}}_{\approx 2\Psi} \;=\; \underbrace{\mathbf{ReduceScatter}}_{\approx 1\Psi} \;+\; \underbrace{\mathbf{AllGather}}_{\approx 1\Psi}$$

Why is that factorization the single most important equation in modern LLM training? **Because breaking `AllReduce` in half lets GPUs stay sharded in between!**

### From DDP (`16Ψ` VRAM, `2Ψ` comm) to FSDP (`16Ψ/N` VRAM, `3Ψ` comm)

1. **DDP (Distributed Data Parallel):** Every GPU holds a **full replica** of all three static buckets (`16Ψ` bytes) and runs forward + backward on a different micro-batch shard. After backward, one **`AllReduce`** (`2Ψ` volume) averages gradients across GPUs so every replica makes the exact same `AdamW` step.
   - *Wall:* DDP accelerates throughput, **not** model size — a 70B model still demands `1,120 GB` per GPU!
2. **FSDP / ZeRO-3 (`fully_shard` + `DTensor`):** Permanently **shard** weights, gradients, and optimizer states across the $N$ GPUs — so each GPU stores only **`16Ψ / N`** bytes! On a 64-GPU cluster, our 70B model drops from **`1,120 GB` → `17.5 GB` per GPU**!
   - **Forward pass:** just before layer $l$ runs, **`AllGather`** (`1Ψ`) its full weights across ranks, compute layer $l$, and **immediately free** the non-owned weight shards!
   - **Backward pass:** **`AllGather`** (`1Ψ`) layer $l$'s weights again, compute local gradients, then **`ReduceScatter`** (`1Ψ`) the gradients so each GPU keeps only its $1/N$ gradient shard and updates only its $1/N$ optimizer shard!
   - **The causal payoff:** total communication per step is `1Ψ + 1Ψ + 1Ψ = 3Ψ` — only **`1.5×`** DDP's `2Ψ`, in exchange for an **$N\times$ memory reduction**! Better yet, PyTorch prefetches layer $l+1$'s `AllGather` asynchronously on a separate CUDA stream while layer $l$'s matmuls run, hiding most of that extra `1Ψ` behind compute.

![Four collective primitives (Broadcast, AllReduce, ReduceScatter, AllGather) and how DDP replicates while FSDP shards the four VRAM buckets.](../Media/PyTorch/distributed-collectives-fsdp.svg)

Step through all four collectives interactively and compare DDP vs FSDP2 static VRAM budgets across cluster sizes below:

<iframe class="note-explorer pytorch-dist-lab" title="Distributed collectives animator and DDP vs FSDP memory calculator" src="../Media/PyTorch/distributed-scaling-lab.htm" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the distributed collectives & FSDP lab](../Media/PyTorch/distributed-scaling-lab.htm)

### Simulation 1: Proving `AllReduce == ReduceScatter + AllGather` across 4 ranks

Verify the golden identity bit-for-bit on CPU across `N = 4` simulated GPU ranks, and verify FSDP's static VRAM collapse on a 70B model:

```python
import torch

torch.manual_seed(0)
N = 4  # 4 simulated GPU ranks, each with a local gradient vector of length 8
local_grads = [torch.randn(8) for _ in range(N)]

# 1. Direct AllReduce (sum): every rank receives the full sum across all ranks
allreduced = [sum(local_grads) for _ in range(N)]

# 2. Factored into ReduceScatter (1Ψ) + AllGather (1Ψ):
#    Step A (ReduceScatter): sum all ranks, then rank r keeps ONLY its 1/N shard!
chunks_per_rank = [g.chunk(N) for g in local_grads]
reduced_shards = [sum(chunks_per_rank[src][r] for src in range(N)) for r in range(N)]

#    Step B (AllGather): concatenate the N reduced shards back into the full vector
reconstructed = [torch.cat(reduced_shards, dim=0) for _ in range(N)]

for r in range(N):
    assert torch.allclose(allreduced[r], reconstructed[r], atol=1e-6)
print("Verified: ReduceScatter + AllGather == AllReduce across all 4 ranks!")

# 3. Exact 70B static AdamW memory (16 B/param): DDP vs FSDP2
params_70b = 70e9
for gpus in (1, 8, 64):
    ddp_gb = (16 * params_70b) / 1e9
    fsdp_gb = (16 * params_70b / gpus) / 1e9
    print(f"N={gpus:2d} GPUs | DDP static: {ddp_gb:6.1f} GB/GPU | FSDP2 static: {fsdp_gb:6.1f} GB/GPU")
```

---

## Tensor Parallelism: two matmuls for the price of one `AllReduce`

FSDP shards weights **between layers**, so every GPU still processes its micro-batch through a full layer's weights. What if a single layer is so wide (or low-latency single-request serving is so urgent) that you want to split **inside** a single Transformer MLP?

Consider a standard 2-layer MLP: $Y = \text{GeLU}(X A) B$. If you naively split both matrices along the same axis, you would pay a slow communication step after **every** linear layer. **Megatron-style Tensor Parallelism** avoids the first collective completely by pairing a **Column-Parallel** first linear with a **Row-Parallel** second linear:

1. **Column-Parallel $A = [A_0 \mid A_1 \mid \dots \mid A_{N-1}]$:** Every GPU holds the same input $X$ and multiplies by its own column slice $A_r$, producing hidden slice $H_r = \text{GeLU}(X A_r)$. Because $\text{GeLU}$ is **element-wise**, $\text{GeLU}([X A_0 \mid X A_1]) = [\text{GeLU}(X A_0) \mid \text{GeLU}(X A_1)]$ — **zero communication needed!**
2. **Row-Parallel $B = \begin{bmatrix} B_0 \\ \vdots \\ B_{N-1} \end{bmatrix}$:** Each GPU multiplies its local slice $H_r$ by its matching row slice $B_r$, producing a partial output $Y_r = H_r B_r$ of the full output shape.
3. **One single `AllReduce` (sum):** By block matrix multiplication, $Y = \sum_{r=0}^{N-1} H_r B_r = \text{GeLU}(X A) B$!

Verify Megatron Column + Row Tensor Parallelism against single-GPU execution live on CPU:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(7)
B_sz, T, D, D_ff = 2, 6, 16, 64
N = 4  # 4 Tensor-Parallel ranks

X = torch.randn(B_sz, T, D)
A = torch.randn(D, D_ff)   # first linear weight (D -> D_ff)
B = torch.randn(D_ff, D)   # second linear weight (D_ff -> D)

# Single-GPU baseline: Y = GeLU(X @ A) @ B
Y_single = F.gelu(X @ A) @ B

# Megatron TP across N=4 ranks:
A_cols = A.chunk(N, dim=1)  # Column-parallel slices: each (D, D_ff // N)
B_rows = B.chunk(N, dim=0)  # Row-parallel slices   : each (D_ff // N, D)

# Each rank runs BOTH matmuls locally with ZERO sync between them!
partial_outputs = [F.gelu(X @ A_cols[r]) @ B_rows[r] for r in range(N)]

# Exactly ONE AllReduce (sum) combines all N partial outputs
Y_tp = sum(partial_outputs)

max_diff = (Y_tp - Y_single).abs().max().item()
print(f"Megatron TP (4 ranks, 1 AllReduce) vs single GPU max diff: {max_diff:.2e}")
assert torch.allclose(Y_tp, Y_single, atol=1e-5)
```

That exact pairing (`ColumnParallel` → element-wise activation/attention heads → `RowParallel` → `1 AllReduce`) is why Megatron Tensor Parallelism runs inside a single 8-GPU NVLink node (where `AllReduce` has `900 GB/s` bandwidth), while **FSDP2** scales outward across nodes!

> [!example]- Unfold: Production PyTorch 2.x DDP, FSDP2 (`fully_shard`), and `DTensor` APIs
> Modern PyTorch 2.x replaces legacy wrapper-heavy FSDP1 with composable **`fully_shard` (FSDP2)** built natively on **`DTensor`** (Distributed Tensor — a `Tensor` subclass dispatched cleanly through `c10::Dispatcher` from [Chapter 14](14%20-%20PyTorch%20Architecture,%20the%20Dispatcher,%20and%20Production%20Debugging.md)!). Every parameter becomes a 1D-sharded `DTensor`, so `state_dict()`, `torch.compile`, and TP+FSDP 2D meshes compose effortlessly:
> ```python
> # Verify the exact PyTorch 2.x distributed entry points exist in this runtime:
> import torch.distributed as dist
> from torch.distributed.fsdp import fully_shard
> from torch.distributed.tensor import DTensor
> from torch.nn.parallel import DistributedDataParallel as DDP
>
> assert callable(fully_shard) and DTensor is not None and DDP is not None
> print("PyTorch 2.x DDP, FSDP2 (fully_shard), and DTensor APIs ready!")
>
> # Multi-GPU launch pattern (run via: torchrun --nproc_per_node=8 train.py):
> # dist.init_process_group("nccl")
> # local_rank = int(os.environ["LOCAL_RANK"])
> # torch.cuda.set_device(local_rank)
> #
> # Option A — DDP (model fits on 1 GPU; replicate weights, AllReduce grads):
> #   model = DDP(model.to(local_rank), device_ids=[local_rank])
> #
> # Option B — FSDP2 (shard each Transformer block + root model via DTensor):
> #   for block in model.blocks:
> #       fully_shard(block)
> #   fully_shard(model)
> #
> # Option C — 2D Parallelism (FSDP across nodes × TP within 8-GPU NVLink node):
> #   mesh_2d = dist.device_mesh.init_device_mesh("cuda", (num_nodes, 8), mesh_dim_names=("dp", "tp"))
> #   # Apply TP along mesh_2d["tp"], then fully_shard(..., mesh=mesh_2d["dp"])!
> ```

---

## Check your understanding

Predict each answer before unfolding the reveal.

> [!question] Exercise 1 — DDP vs FSDP2 memory and communication budget
> You are training a **30B-parameter** model (`Ψ = 30 × 10^9`) with mixed-precision `AdamW` (`16 B/param` static state) across **`N = 16`** `80 GB` GPUs.
> 1. What is the **static VRAM per GPU** under **DDP** vs **FSDP2**? Does DDP even fit on an `80 GB` GPU?
> 2. Compare the gradient/weight collective communication volume per step under DDP (`2Ψ`) vs FSDP2 (`3Ψ`). Why does FSDP2 only pay `1.5×` more communication despite shrinking static memory by `16×`?

> [!example]- Reveal answer
> 1. Total static state = `16 × 30 GB = 480 GB`.
>    - **DDP:** **`480 GB/GPU`** — OOMs immediately on an `80 GB` GPU (`6×` over budget!).
>    - **FSDP2 (`N = 16`):** **`480 / 16 = 30 GB/GPU`** — fits comfortably with `50 GB` left over for activations and KV buffers!
> 2. DDP pays `2Ψ` (`AllReduce` = `ReduceScatter` + `AllGather`). FSDP2 pays `1Ψ` (`AllGather` weights in forward) + `1Ψ` (`AllGather` weights in backward) + `1Ψ` (`ReduceScatter` grads in backward) = **`3Ψ`** — just **`1.5×` DDP's volume** for **`16×` less static memory**, because `AllReduce` was already doing a `ReduceScatter` + `AllGather` under the hood!

> [!question] Exercise 2 — Why not put `ReLU`/`GeLU` *after* a Row-Parallel layer without syncing first?
> In Megatron Tensor Parallelism, why does `ColumnParallel` → `GeLU` → `RowParallel` need **zero** communication before `GeLU`, whereas `RowParallel` → `GeLU` would **corrupt** the math if you skipped the `AllReduce` before `GeLU`?

> [!example]- Reveal answer
> Because **`GeLU` is nonlinear**: $\text{GeLU}(Y_0 + Y_1) \neq \text{GeLU}(Y_0) + \text{GeLU}(Y_1)$! After a `ColumnParallel` layer, each rank holds complete, independent output **columns** $[H_0 \mid H_1]$, so applying an element-wise nonlinearity locally is exact. After a `RowParallel` layer, each rank holds only a **partial sum** $Y_r = H_r B_r$ of the same output coordinates — you **must** sum them via `AllReduce` before any nonlinear op touches them!

> [!question] Exercise 3 — Picking the right parallelism axis for NVLink vs Ethernet
> You have `4` nodes × `8` GPUs/node (`32` GPUs total). Within each node, GPUs share fast `900 GB/s` NVLink; across nodes, bandwidth is `50 GB/s` Ethernet/InfiniBand. Should you put **Tensor Parallelism** inside each 8-GPU node and **FSDP2** across nodes, or the reverse — and why?

> [!example]- Reveal answer
> Put **Tensor Parallelism (`TP=8`) *inside* each 8-GPU NVLink node** and **FSDP2 (`DP=4`) *across* nodes!** Tensor Parallelism performs blocking activation `AllReduce`s **twice per Transformer block** (once after Attention, once after MLP) on the critical latency path — slow inter-node links would stall every layer. FSDP2 only communicates weights/gradients **per block** and overlaps next-layer `AllGather` prefetching asynchronously with compute, making it far more tolerant of slower inter-node bandwidth.

---

## Key takeaways

> [!summary] Mental model capsule
> - **Four collectives rule distributed ML:** `Broadcast` ($1\Psi$), `AllReduce` ($2\Psi$), `ReduceScatter` ($1\Psi$), and `AllGather` ($1\Psi$), governed by **`AllReduce == ReduceScatter + AllGather`**.
> - **DDP vs FSDP2 (`fully_shard` + `DTensor`):** DDP replicates all `16Ψ` static bytes (`2Ψ` comm); FSDP2 shards all static buckets to **`16Ψ / N`** (`3Ψ` comm = `AllGather` fwd + `AllGather` bwd + `ReduceScatter` bwd) — **$N\times$ memory relief for only $1.5\times$ communication**.
> - **Megatron Tensor Parallelism pairs Column + Row splits:** splitting $A$ by columns lets element-wise `GeLU` run with zero sync, and splitting $B$ by rows collapses two matmuls into **one** `AllReduce`.
> - **Match parallelism to hardware topology:** keep latency-sensitive **TP** inside fast intra-node NVLink, and scale **FSDP2** outward across nodes with overlapped prefetching.

---

[← Previous: 15. Forward-Mode vs Reverse-Mode AD and `torch.func`](15%20-%20Forward-Mode%20vs%20Reverse-Mode%20AD%20and%20torch.func.md) · [↑ Course Roadmap](index.md) · [Next: 17. Capstone — Building, Training, and Serving a Modern Mini-Transformer →](17%20-%20Capstone%20-%20Building,%20Training,%20and%20Serving%20a%20Modern%20Mini-Transformer.md)
