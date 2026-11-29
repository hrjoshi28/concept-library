---
title: "08. Datasets, DataLoaders, and Batch Collation"
aliases:
  - Datasets, DataLoaders, and Batch Collation
topic: PyTorch Foundations
status: Ready
tags:
  - pytorch
  - dataset
  - dataloader
  - collation
  - padding
description: Separate single-example data access (Dataset and IterableDataset) from sampling, variable-length batch collation with pad_sequence, multiprocessing workers, and deterministic seeding in DataLoader.
publish: true
---

> [!abstract] Central idea
> **Separate *what* one example is (`Dataset`) from *how* examples become batches (`DataLoader`).** Your `Dataset` fetches one item at a time, while `DataLoader` owns shuffling, sampling, variable-length padding (`collate_fn`), background prefetching (`num_workers`), and reproducible seeding.
>
> **You will be able to:** implement map-style `Dataset`, streaming `IterableDataset`, and `TensorDataset`, configure `DataLoader` with `batch_size`, `shuffle`, `drop_last`, and custom `Sampler`s, build custom `collate_fn` pipelines with `pad_sequence` and Boolean attention masks, configure `num_workers`/`persistent_workers`/`prefetch_factor`/`pin_memory`, and guarantee deterministic shuffling and worker RNG seeding.

## Why this matters

In Chapter 07, our entire training dataset `X_train` sat in one pre-built tensor. Real datasets don't look like that:
- Millions of images or documents live on disk or object storage and cannot fit in RAM all at once.
- Text sequences have **different lengths** — you cannot naively stack a 5-token sentence and a 19-token sentence into one rectangular tensor.
- If your training loop reads and preprocesses files synchronously on the main thread, your model sits idle waiting for data.

PyTorch solves all three problems cleanly by splitting data loading into two orthogonal abstractions: **`Dataset`** (single-item access) and **`DataLoader`** (batch orchestration).

## Map-style `Dataset`, `TensorDataset`, and `IterableDataset`

PyTorch supports two flavors of `Dataset`:

| Flavor | Base class | Required methods | Random access & `shuffle=True`? | When to use |
| --- | --- | --- | --- | --- |
| **Map-style** | `torch.utils.data.Dataset` | `__len__`, `__getitem__(idx)` | Yes | Indexed files, tables, in-memory tensors (95% of tasks) |
| **Iterable / Streaming** | `torch.utils.data.IterableDataset` | `__iter__` | No (stream order) | Massive sharded logs, network streams, web-scale text corpora |

### Quick start: `TensorDataset` and custom map-style `Dataset`

When your tensors already live in memory, `TensorDataset(X, y)` wraps them in one line (`ds[i]` returns `(X[i], y[i])`). When you want custom logic (lazy parsing, per-example normalization, returning dicts), subclass `Dataset` and implement `__len__` and `__getitem__`:

```python
import torch
from torch.utils.data import Dataset, TensorDataset

# 1. Built-in TensorDataset for aligned in-memory tensors
X = torch.arange(20, dtype=torch.float32).reshape(10, 2)
y = torch.arange(10, dtype=torch.long)
tds = TensorDataset(X, y)
print("TensorDataset len:", len(tds), "item 3:", tds[3])
# TensorDataset len: 10 item 3: (tensor([6., 7.]), tensor(3))


# 2. Custom map-style Dataset for variable-length token sequences
class TokenSequenceDataset(Dataset):
    def __init__(self, sequences: list[list[int]], labels: list[int]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "tokens": torch.tensor(self.sequences[idx], dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


seq_ds = TokenSequenceDataset(
    sequences=[[4, 9, 2], [7, 1, 8, 5, 3], [6, 2]],
    labels=[1, 0, 1],
)
print("custom item 1:", seq_ds[1])
# custom item 1: {'tokens': tensor([7, 1, 8, 5, 3]), 'label': tensor(0)}
```

### Streaming data with `IterableDataset` (and worker sharding)

When data arrives as a stream (e.g., reading line-by-line from giant shards), subclass `IterableDataset` and yield examples from `__iter__`.

One critical rule for `IterableDataset`: if you later run with `num_workers > 0`, **every worker runs `__iter__` independently!** Without sharding by `torch.utils.data.get_worker_info()`, 4 workers would yield the *exact same* data 4 times. Always partition the stream using `worker_info.id` and `worker_info.num_workers`:

```python
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class ShardedRangeStream(IterableDataset):
    def __init__(self, start: int, end: int):
        super().__init__()
        self.start = start
        self.end = end

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            # Single-process loading (num_workers=0): yield full range
            iter_start, iter_end = self.start, self.end
            step = 1
        else:
            # Multi-worker loading: stripe cleanly so workers never duplicate items!
            iter_start = self.start + worker_info.id
            iter_end = self.end
            step = worker_info.num_workers

        for val in range(iter_start, iter_end, step):
            yield torch.tensor(val, dtype=torch.long)


stream_loader = DataLoader(ShardedRangeStream(0, 7), batch_size=3, num_workers=0)
print("stream batches:", [b.tolist() for b in stream_loader])
# stream batches: [[0, 1, 2], [3, 4, 5], [6]]
```

## `DataLoader`: batching, shuffling, `drop_last`, and `Sampler`

`DataLoader` wraps any `Dataset` and orchestrates four stages on every epoch:
1. **Sampler** picks the sequence of indices (e.g., `SequentialSampler` when `shuffle=False`, `RandomSampler` when `shuffle=True`).
2. **BatchSampler** groups those indices into lists of size `batch_size` (dropping the trailing partial batch if `drop_last=True`).
3. **Fetcher** calls `dataset[idx]` for each index in the batch (optionally across background worker processes).
4. **Collate (`collate_fn`)** merges the list of single examples into one batched tensor (or dict of batched tensors).

```python
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

X = torch.arange(10, dtype=torch.float32).unsqueeze(1)
# Imbalanced labels: eight 0s and two 1s
y = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.long)
ds = TensorDataset(X, y)

# 1. drop_last=False vs drop_last=True on 10 items with batch_size=4
keep_tail = DataLoader(ds, batch_size=4, shuffle=False, drop_last=False)
drop_tail = DataLoader(ds, batch_size=4, shuffle=False, drop_last=True)
print("drop_last=False batch sizes:", [xb.shape[0] for xb, _ in keep_tail])  # [4, 4, 2]
print("drop_last=True  batch sizes:", [xb.shape[0] for xb, _ in drop_tail])  # [4, 4]

# 2. Custom Sampler: WeightedRandomSampler to oversample minority class 1
class_weights = torch.tensor([1.0 / 8, 1.0 / 2])
sample_weights = class_weights[y]  # per-example sampling weight
g = torch.Generator().manual_seed(0)  # isolated RNG stream (details below)
sampler = WeightedRandomSampler(sample_weights, num_samples=100, replacement=True, generator=g)

# Note: pass sampler= WITHOUT shuffle=True (they are mutually exclusive!)
balanced_loader = DataLoader(ds, batch_size=25, sampler=sampler)
all_y = torch.cat([yb for _, yb in balanced_loader])
print(f"sampled class counts -> 0: {(all_y == 0).sum().item()}, 1: {(all_y == 1).sum().item()}")
# Roughly balanced ~50 / ~50 despite 80/20 dataset imbalance!
```

When should you set `drop_last=True`?
- **Training with `BatchNorm`**: a trailing 1-sample batch crashes `BatchNorm1d` in `train()` mode (zero variance), and tiny tail batches inject noisy statistics. Setting `drop_last=True` on the **training** loader avoids both.
- **Validation / Testing**: always keep **`drop_last=False`** and **`shuffle=False`** so every single validation example is evaluated once and deterministically!

## Custom `collate_fn`, `pad_sequence`, and attention padding masks

By default, `DataLoader` calls `default_collate`, which stacks tensors along a new batch dimension `dim=0`. That works effortlessly for fixed-size images `(3, 224, 224)`, and **crashes immediately** with `RuntimeError: stack expects each tensor to be equal size` on variable-length token sequences!

To batch variable-length sequences cleanly, supply a **`collate_fn(batch)`** that receives the raw Python `list` of examples returned by `dataset[idx]` and pads them with **`torch.nn.utils.rnn.pad_sequence(..., batch_first=True, padding_value=...)`**.

Even better: pair `pad_sequence` with a **Boolean attention padding mask** (`True` on valid tokens, `False` on padding) and `-100`-padded targets so your batch plugs directly into Chapter 07's `F.cross_entropy(..., ignore_index=-100)`!

```python
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class NextTokenDataset(Dataset):
    """Variable-length token sequences paired with next-token targets."""

    def __init__(self, corpus: list[list[int]]):
        self.corpus = corpus

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.corpus[idx]
        inp = torch.tensor(seq[:-1], dtype=torch.long)
        tgt = torch.tensor(seq[1:], dtype=torch.long)
        return inp, tgt


def pad_collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int = 0,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    inputs, targets = zip(*batch)
    lengths = torch.tensor([len(x) for x in inputs], dtype=torch.long)

    # Pad inputs with pad_id=0 and targets with ignore_index=-100 -> shape (B, T_max)
    padded_inputs = pad_sequence(inputs, batch_first=True, padding_value=pad_id)
    padded_targets = pad_sequence(targets, batch_first=True, padding_value=ignore_index)

    # Boolean validity mask: True for real tokens, False for padding -> shape (B, T_max)
    max_len = padded_inputs.shape[1]
    attention_mask = torch.arange(max_len)[None, :] < lengths[:, None]

    return {
        "input_ids": padded_inputs,
        "targets": padded_targets,
        "attention_mask": attention_mask,
        "lengths": lengths,
    }


ds = NextTokenDataset([
    [11, 12, 13, 14, 15],  # length 4 input/target
    [21, 22],              # length 1 input/target
    [31, 32, 33],          # length 2 input/target
])

loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=pad_collate_fn)
batch = next(iter(loader))

print("input_ids:\n", batch["input_ids"])
# [[11, 12, 13, 14],
#  [21,  0,  0,  0],
#  [31, 32,  0,  0]]
print("targets:\n", batch["targets"])
# [[  12,   13,   14,   15],
#  [  22, -100, -100, -100],
#  [  32,   33, -100, -100]]
print("attention_mask:\n", batch["attention_mask"])
# [[ True,  True,  True,  True],
#  [ True, False, False, False],
#  [ True,  True, False, False]]

# Plugs straight into F.cross_entropy(ignore_index=-100) with zero padding leakage!
vocab_size = 50
dummy_logits = torch.randn(3, 4, vocab_size)
loss = F.cross_entropy(
    dummy_logits.reshape(-1, vocab_size),
    batch["targets"].reshape(-1),
    ignore_index=-100,
)
print("masked CE loss is finite:", torch.isfinite(loss).item())  # True
```

Look at the symmetry with NumPy Chapter 08: `torch.arange(max_len)[None, :] < lengths[:, None]` builds the exact `(B, T_max)` Boolean mask in one broadcasted comparison, while `padding_value=-100` ensures padding tokens are completely invisible to the loss.

> [!tip] Always pass `batch_first=True` to `pad_sequence`!
> `pad_sequence`'s legacy default is `batch_first=False`, which returns `(T_max, B)` instead of `(B, T_max)`. Forgetting `batch_first=True` silently transposes batch and sequence axes and causes baffling shape mismatches downstream.

## Parallel prefetching: why CPython's GIL forces OS multiprocessing

With `num_workers=0` (the default), `DataLoader` loads, decodes, and collates every batch synchronously on the main Python thread — so your model sits completely idle waiting on disk I/O and CPU preprocessing:

```text
num_workers=0 (sync) : [CPU load B1][Model step 1][CPU load B2][Model step 2]  <- model stalls on I/O!
num_workers>0 (async): Workers: [load B1][load B2][load B3] ──▶ Queue
                       Model  :          [step 1][step 2][step 3]              <- compute & I/O overlap!
```

To overlap loading with training, PyTorch needs background workers running in parallel. **Why couldn't `DataLoader` just use lightweight Python threads?** Because **CPython's GIL (Global Interpreter Lock)** allows only one thread to execute Python bytecode at a time — so pure-Python transforms, tokenization, and dataset indexing inside threads would still serialize!

PyTorch therefore spawns **separate OS worker processes** (`num_workers > 0`), and that **single architectural decision** causally produces all four `DataLoader` behaviors that otherwise feel like disconnected quirks:

1. **`if __name__ == "__main__":` guard on macOS/Windows:** Those platforms create processes via `spawn`, which re-imports your script inside every worker; without the guard, child workers recursively spawn more workers.
2. **`persistent_workers=True`:** Spawning fresh OS processes at every epoch boundary wastes seconds; keeping the worker pool alive across epochs removes that respawn stall.
3. **`worker_init_fn` seeding (next section):** Separate worker processes can inherit identical Python/NumPy RNG states unless each worker seeds from its unique `torch.initial_seed()`.
4. **`get_worker_info()` sharding in `IterableDataset` (above):** Because each OS process executes `__iter__` independently, unsharded streams duplicate every example `num_workers×`.

> [!note]- Reference: `DataLoader` parallel-prefetch arguments
> | Argument | Default | What it controls | Caveats |
> | --- | --- | --- | --- |
> | `num_workers` | `0` | Number of parallel OS worker processes | On macOS/Windows (`spawn`), scripts MUST guard top-level code with `if __name__ == "__main__":` |
> | `persistent_workers` | `False` | Keeps worker processes alive between epochs (avoids respawn overhead) | Raises `ValueError` if `num_workers == 0` |
> | `prefetch_factor` | `2` | Batches queued *per worker* ahead of time (total queued = `num_workers * prefetch_factor`) | Raises `ValueError` if explicitly set while `num_workers == 0` |
> | `pin_memory` | `False` | Allocates output batch tensors in **page-locked (pinned)** host RAM | Enables direct async DMA transfers to CUDA VRAM ([Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)) |

Here is a clean, device-aware factory that wires these flags safely (automatically guarding `persistent_workers` and `prefetch_factor` so `num_workers=0` never triggers a `ValueError`):

```python
import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(dataset, batch_size: int = 32, num_workers: int = 0, pin_memory: bool = False) -> DataLoader:
    kwargs: dict = dict(batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


ds = TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,)))
loader = make_loader(ds, batch_size=4, num_workers=0)
xb, yb = next(iter(loader))
print("batch shapes:", tuple(xb.shape), tuple(yb.shape), "| persistent_workers:", loader.persistent_workers)
# batch shapes: (4, 4) (4,) | persistent_workers: False
```

*(Why does `pin_memory=True` speed up transfers to an accelerator? Normally, the OS can swap ordinary host RAM pages to disk, so the accelerator driver must first copy your batch into a temporary pinned staging buffer before DMA transfer. Setting `pin_memory=True` allocates the batch directly in page-locked RAM — a concept we will connect directly to device memory and transfers in [Chapter 09](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md).)*

## Reproducible shuffling and worker seeding

Setting `torch.manual_seed(42)` at the top of your script is **not enough** for full data-pipeline reproducibility when you have multiple loaders or background workers:
1. **Deterministic shuffling**: pass a dedicated **`torch.Generator().manual_seed(seed)`** into `DataLoader(..., generator=g)`. Re-creating the loader with the same seed yields the exact same batch order every run!
2. **Deterministic worker RNGs**: if `__getitem__` calls Python's `random` module (or NumPy) for data augmentation, PyTorch gives every worker a unique base seed accessible via `torch.initial_seed()`, but Python's `random` and NumPy may inherit identical seeds across forked workers unless you pass a **`worker_init_fn`**.

```python
import random
import torch
from torch.utils.data import DataLoader, TensorDataset


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a distinct, deterministic Python RNG seed."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    # If your Dataset uses NumPy RNG inside __getitem__, also seed np.random.seed(worker_seed)


X = torch.arange(12, dtype=torch.float32).unsqueeze(1)
y = torch.arange(12, dtype=torch.long)
ds = TensorDataset(X, y)


def run_epoch(seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=True,
        generator=g,
        worker_init_fn=seed_worker,
        num_workers=0,
    )
    return [yb.tolist() for _, yb in loader]


epoch_a = run_epoch(seed=123)
epoch_b = run_epoch(seed=123)
epoch_c = run_epoch(seed=999)

print("seed 123 (run 1):", epoch_a)
print("seed 123 (run 2):", epoch_b)
print("same seed identical:", epoch_a == epoch_b)      # True
print("different seed differs:", epoch_a != epoch_c)   # True
```

Pairing `generator=torch.Generator().manual_seed(seed)` with `worker_init_fn=seed_worker` guarantees both reproducible batch order and non-duplicate augmentations across workers.

## Common pitfalls

### Pitfall 1: Passing both `shuffle=True` and `sampler=...`

`DataLoader` raises `ValueError: sampler option is mutually exclusive with shuffle`. A `Sampler` *defines* the iteration order (including any randomness), so leave `shuffle=False` whenever you provide `sampler=`.

### Pitfall 2: Setting `persistent_workers=True` or `prefetch_factor=2` when `num_workers=0`

PyTorch raises `ValueError` immediately if you pass `persistent_workers=True` or an explicit `prefetch_factor` while `num_workers=0` (there are no background workers to keep alive or prefetch!). Only enable them when `num_workers > 0`.

### Pitfall 3: Returning Python `list`s instead of tensors, or forgetting `if __name__ == "__main__":` on macOS/Windows

On macOS and Windows, Python multiprocessing uses **`spawn`**, which re-imports your script inside every worker process. If `DataLoader(..., num_workers=4)` executes at top level without `if __name__ == "__main__":`, workers recursively spawn more workers until `RuntimeError` aborts the process. Always guard multi-worker scripts with `if __name__ == "__main__":`.

## Check your understanding

Predict each answer before opening the reveal.

> [!question] Exercise 1 — Why did `DataLoader` crash on my text dataset?
> You wrote a map-style `Dataset` whose `__getitem__` returns a 1D `torch.Tensor` of token IDs whose length varies from 3 to 18. You wrap it in `DataLoader(ds, batch_size=4)` with no `collate_fn`, and the very first `next(iter(loader))` raises `RuntimeError: stack expects each tensor to be equal size`. What is happening, and how do you fix it?

> [!example]- Reveal answer
> `DataLoader`'s `default_collate` calls `torch.stack` across the 4 tensors in the batch, which requires identical shapes. Fix it by writing a custom **`collate_fn`** using `pad_sequence(seqs, batch_first=True, padding_value=pad_id)` and returning a Boolean `attention_mask` alongside the padded tensor.

> [!question] Exercise 2 — Duplicate data in `IterableDataset`
> You write a custom `IterableDataset` reading 1,000 lines from a file in `__iter__`, and run `DataLoader(ds, batch_size=10, num_workers=4)`. Suddenly each epoch sees **4,000** examples instead of 1,000! Why?

> [!example]- Reveal answer
> Unlike map-style `Dataset` (where the main process slices indices and hands disjoint indices to each worker), an `IterableDataset` runs `__iter__` **independently inside every worker**. Without inspecting `torch.utils.data.get_worker_info()` and partitioning the stream by `worker_info.id` / `worker_info.num_workers`, all 4 workers read the entire file!

> [!question] Exercise 3 — Training vs validation `DataLoader` settings
> Compare the recommended settings for `(shuffle, drop_last)` on a **training** `DataLoader` (for a BatchNorm model) versus a **validation** `DataLoader`.

> [!example]- Reveal answer
> - **Training**: `shuffle=True` (breaks ordering correlation across epochs) and `drop_last=True` (avoids tiny 1-sample tail batches that crash or destabilize BatchNorm).
> - **Validation**: `shuffle=False` (deterministic evaluation order) and `drop_last=False` (never silently discard validation examples from your metric!).

> [!question] Exercise 4 — `pad_sequence` shape surprise
> You pass a batch of 8 token sequences (lengths between 3 and 12) into `pad_sequence(seqs, padding_value=0)` *without* specifying `batch_first=True`. What shape do you get back?

> [!example]- Reveal answer
> **`(12, 8)`** — `(T_max, B)` instead of `(8, 12)`! Because `pad_sequence` defaults to `batch_first=False`, always pass **`batch_first=True`** explicitly.

## Key takeaways

> [!summary] Mental model capsule
> - **`Dataset`** owns single-example access: map-style (`__len__`, `__getitem__`), `TensorDataset` for aligned in-memory tensors, or `IterableDataset` (`__iter__` + `get_worker_info()` sharding for multi-worker streams).
> - **`DataLoader`** owns batch orchestration: `batch_size`, `shuffle` (mutually exclusive with custom `Sampler` like `WeightedRandomSampler`), `drop_last` (`True` for BatchNorm training, `False` for validation), and `collate_fn`.
> - For variable-length sequences, write a custom `collate_fn` using `pad_sequence(..., batch_first=True, padding_value=...)`, pad targets with `-100` for `F.cross_entropy(ignore_index=-100)`, and construct a Boolean `attention_mask` via `torch.arange(T_max)[None, :] < lengths[:, None]`.
> - Scale data throughput with `num_workers > 0`, `persistent_workers=True`, `prefetch_factor`, and `pin_memory=True` (guarding scripts with `if __name__ == "__main__":` on macOS/Windows).
> - Guarantee reproducible data pipelines by passing `generator=torch.Generator().manual_seed(seed)` and `worker_init_fn` seeding from `torch.initial_seed() % 2**32`.

---

[← Previous: 07. Losses, Optimizers, and the Canonical Training Loop](07%20-%20Losses,%20Optimizers,%20and%20the%20Canonical%20Training%20Loop.md) · [↑ Course Roadmap](index.md) · [Next: 09. Devices, Accelerators, and Asynchronous Execution →](09%20-%20Devices,%20Accelerators,%20and%20Asynchronous%20Execution.md)
