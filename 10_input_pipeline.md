---
title: "The Input Pipeline"
description: "Keeping the GPU fed: how to tell whether the loader is the bottleneck, how PyTorch's DataLoader overlaps work (workers, prefetching, pinned memory, non-blocking copies), DistributedSampler and set_epoch, storage formats from JPEG folders to sharded streams, shuffle buffers, GPU decoding, and the LLM pipeline — pre-tokenised memory-mapped shards, data mixtures and resumable, deterministic loaders."
related:
  - { id: lm-data, why: "What goes into the token shards: filtering, deduplication, mixtures." }
  - { id: lm-tokenization, why: "Tokenising the corpus offline." }
  - { id: chips-memory, why: "Host memory, PCIe and storage bandwidth." }
---

[← Back to Contents](./README.md)

# The Input Pipeline

> **The one-sentence version:** The GPU should never wait for data — so decode and augment in parallel worker processes, prefetch into pinned memory and copy asynchronously, store data in large sequential shards rather than millions of small files, and for LLMs tokenise everything offline so that loading a batch is a slice of a memory-mapped array.

A training step that takes 100 ms on the GPU is only 100 ms if the next batch is ready when the step ends. Vision training at high throughput is often limited by the CPU's ability to decode JPEGs; LLM training almost never is, but has its own data problems — mixtures, determinism and resuming exactly where a crashed run left off.

## Is the loader the bottleneck?

Time the step with and without data loading. The quickest test: grab one batch, then train on it repeatedly. If throughput jumps, the loader is the bottleneck.

```python
# no-run: sketch of the standard diagnosis
batch = next(iter(loader))
t = time.perf_counter()
for _ in range(50):
    train_step(batch)                      # same batch every time: no loading
torch.cuda.synchronize(); compute_only = (time.perf_counter() - t) / 50
t = time.perf_counter()
for i, batch in zip(range(50), loader):
    train_step(batch)
torch.cuda.synchronize(); with_loading = (time.perf_counter() - t) / 50
print(f"loader overhead: {with_loading / compute_only - 1:.0%}")
```

The profiler (Chapter 13) shows the same thing as gaps on the GPU timeline between steps, with `DataLoader.__next__` running on the CPU. A back-of-envelope check: a ResNet-50 trains at a few thousand images per second on one modern GPU in mixed precision, while one CPU core decodes and augments on the order of a hundred or two ImageNet JPEGs per second with PIL — so a single GPU needs well over ten cores of decode, and an 8-GPU node more than it usually has.

## How DataLoader overlaps work

`torch.utils.data.DataLoader` with `num_workers > 0` starts worker processes that each build whole batches (index → load → decode → augment → collate) and put them in a queue. The main process takes batches from the queue while the GPU runs the previous step.

| Argument | What it does | Typical value |
|---|---|---|
| `num_workers` | Parallel processes producing batches | 4–16 per GPU, up to the CPU cores available |
| `prefetch_factor` | Batches queued per worker | 2 (default); raise if batch times are uneven |
| `pin_memory=True` | Puts batches in page-locked host memory, so the copy to the GPU is DMA and can be asynchronous | Always on GPU |
| `.to(dev, non_blocking=True)` | Starts the host-to-device copy without waiting | With pinned memory |
| `persistent_workers=True` | Keeps workers alive between epochs (no restart cost) | On |
| `drop_last=True` | Drops the ragged final batch (a tiny batch upsets BatchNorm and recompiles under `torch.compile`) | On for training |

{% include tech.html id="async-loading" %}

Two traps. Each worker is a separate process with its own copy of the Python random state: augmentations based on NumPy's global generator can repeat across workers unless seeded per worker (`worker_init_fn`, or use `torch.randint`, which PyTorch seeds per worker). And a dataset that holds a big Python list of filenames gets copied page by page into every forked worker as reference counts are touched — store such metadata in NumPy arrays or Arrow tables instead.

## Splitting data across GPUs: DistributedSampler

In data-parallel training (Chapter 16) every rank must see a different slice of the data each epoch. `DistributedSampler` shuffles the indices with a seed shared by all ranks, then gives rank $r$ every $W$-th index starting at $r$. The shuffle depends on the epoch number — which you must tell it:

```python
import torch
from torch.utils.data import DistributedSampler
ds = list(range(12))
for rank in range(2):
    s = DistributedSampler(ds, num_replicas=2, rank=rank, shuffle=True, seed=0)
    epochs = []
    for epoch in range(2):
        s.set_epoch(epoch)                    # forget this and every epoch has the same order
        epochs.append(list(s))
    print(f"rank {rank}: epoch 0 {epochs[0]}   epoch 1 {epochs[1]}")
s = DistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=0)
print(f"rank 0 without set_epoch: {list(s)} then {list(s)}")
```

```text
rank 0: epoch 0 [8, 5, 7, 2, 3, 11]   epoch 1 [1, 6, 11, 5, 2, 10]
rank 1: epoch 0 [0, 9, 4, 10, 1, 6]   epoch 1 [4, 8, 0, 3, 9, 7]
rank 0 without set_epoch: [8, 5, 7, 2, 3, 11] then [8, 5, 7, 2, 3, 11]
```

The two ranks' slices are disjoint and together cover the dataset; without `set_epoch`, the "shuffle" is the same permutation every epoch. When the dataset size is not divisible by the number of ranks, the sampler pads by repeating a few samples (or drops them with `drop_last=True`), so evaluation metrics computed this way can count some examples twice.

## Storage formats

Millions of small files are slow on every file system — each open is a metadata operation, and network file systems and object stores charge latency per request. Large-scale pipelines pack samples into **shards** of 100 MB to a few GB that are read sequentially:

| Format | What it is | Used for |
|---|---|---|
| Folder of JPEGs (ImageFolder) | One file per sample | Small datasets on local NVMe |
| WebDataset | Tar files of samples; streamed sequentially | Images, audio, multimodal at scale |
| MosaicML Streaming (MDS) | Binary shards with an index; deterministic, resumable, elastic | Multi-node streaming from object storage |
| FFCV (`.beton`) | Pre-decoded/compressed samples in one memory-mapped file with a JIT-compiled pipeline | Fast ImageNet-style training |
| Arrow / Parquet (Hugging Face `datasets`) | Columnar, memory-mapped | Text and tabular data, fine-tuning sets |
| Flat token arrays (`.bin`, `.npy`) | Pre-tokenised uint16/uint32 tokens | LLM pre-training |

{% include tech.html id="streaming-shards" %}

## Shuffling a stream

Sequential reads rule out a true random permutation. Streaming loaders instead shuffle the **order of shards**, read several shards in parallel, and pass samples through a **shuffle buffer**: keep $K$ samples in memory and emit a random one each time a new one arrives. How well that shuffles depends on $K$:

```python
import numpy as np
def shuffle_buffer(stream, size, rng):
    buf = []
    for item in stream:
        buf.append(item)
        if len(buf) >= size:
            yield buf.pop(rng.integers(len(buf)))
    while buf:
        yield buf.pop(rng.integers(len(buf)))

N = 10_000
for size in (1, 10, 100, 1_000, 10_000):
    order = np.array(list(shuffle_buffer(range(N), size, np.random.default_rng(0))))
    print(f"buffer {size:6,d}: first 1,000 outputs drawn from items 0..{order[:1000].max():5d}   "
          f"mean displacement {np.abs(order - np.arange(N)).mean():5.0f}")
```

```text
buffer      1: first 1,000 outputs drawn from items 0..  999   mean displacement     0
buffer     10: first 1,000 outputs drawn from items 0.. 1007   mean displacement     7
buffer    100: first 1,000 outputs drawn from items 0.. 1093   mean displacement    73
buffer  1,000: first 1,000 outputs drawn from items 0.. 1980   mean displacement   694
buffer 10,000: first 1,000 outputs drawn from items 0.. 9981   mean displacement  3334
```

A buffer of size $K$ moves samples only about $K$ positions: the first thousand outputs of a 1,000-sample buffer all come from the first two thousand inputs. If a stream is sorted — by source, by date, by class — a small buffer leaves it sorted at every scale larger than the buffer, and the loss curve will show it as a sawtooth. The fix is to **shuffle once offline** when writing the shards, then rely on shard-order shuffling and a buffer for epoch-to-epoch variety.

## Decoding on the GPU

When the CPUs cannot keep up, move the work. **NVIDIA DALI** runs decoding (nvJPEG, partly on dedicated hardware decoders on A100/H100) and augmentation on the GPU; `torchvision.io.decode_jpeg(..., device="cuda")` decodes batches of JPEGs on the GPU from inside an ordinary loop. **FFCV** attacks the problem from the storage side, storing images resized and in a fast-to-decode form in one memory-mapped file. A cheaper first step is often to store training images at the resolution you train at rather than full camera resolution.

{% include tech.html id="gpu-decode" %}

## The LLM pipeline

Text is small and tokens are cheap to move: a GPU processing 10,000 tokens per second needs 20 KB/s of uint16 tokens. The work moves offline, and the online part becomes trivial and exactly reproducible:

1. **Offline**: filter, deduplicate and mix the corpus (see the companion book on language modelling), tokenise it, and write each source as a flat array of token ids with an end-of-document token between documents — uint16 when the vocabulary is below 65,536, uint32 above.
2. **Online**: memory-map the arrays and slice windows of $T+1$ tokens; the input is the first $T$, the target the last $T$ (shifted by one).

```python
import numpy as np, os, tempfile, torch
rng = np.random.default_rng(0)
path = os.path.join(tempfile.mkdtemp(), "train.bin")
rng.integers(0, 50257, size=1_000_000, dtype=np.uint16).tofile(path)    # stands in for a tokenised corpus
data = np.memmap(path, dtype=np.uint16, mode="r")                        # nothing is read until sliced
print(f"{len(data):,} tokens, {os.path.getsize(path) / 1e6:.1f} MB on disk")

def get_batch(step, B=4, T=8, seed=1234):
    g = np.random.default_rng([seed, step])                              # batch is a pure function of (seed, step)
    ix = g.integers(0, len(data) - T - 1, size=B)
    x = torch.from_numpy(np.stack([data[i:i + T].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([data[i + 1:i + T + 1].astype(np.int64) for i in ix]))
    return x, y

x, y = get_batch(step=17)
print("input :", x[0].tolist())
print("target:", y[0].tolist())
print("same batch when step 17 is replayed after a restart:", torch.equal(get_batch(step=17)[0], x))
```

```text
1,000,000 tokens, 2.0 MB on disk
input : [48051, 2061, 22511, 34023, 35642, 29961, 16276, 44492]
target: [2061, 22511, 34023, 35642, 29961, 16276, 44492, 48636]
same batch when step 17 is replayed after a restart: True
```

Making the batch a pure function of the seed and the step number is the simplest way to make the data loader **resumable**: after a crash, restart at step $s$ and the run sees exactly the data it would have seen. Production loaders get the same property with explicit state: `torchdata`'s `StatefulDataLoader` adds `state_dict()` and `load_state_dict()` to a DataLoader, MosaicML Streaming records the position per shard, and Megatron builds precomputed index files that map each global sample to a document and offset. The loader state goes into the checkpoint alongside the model and optimizer (Chapter 22).

Three further pieces complete the LLM pipeline:

- **Mixtures.** Sources (web, code, maths, books, multilingual) are sampled with weights rather than concatenated, and the weights change between phases — a high-quality mix for the final annealing (Chapter 26).
- **Packing.** Variable-length documents are packed into fixed-length sequences to avoid padding, with attention masked at document boundaries (Chapter 24).
- **Per-rank slicing.** Each data-parallel rank draws a different part of the global batch; tensor- and pipeline-parallel ranks of the same replica must receive the *same* data (Chapter 21).

For fine-tuning datasets — thousands to millions of chat conversations — Arrow tables via Hugging Face `datasets`, tokenised with the chat template once and cached, are the norm (Chapter 27).

## Key Takeaways

- Diagnose first: train on one repeated batch; if throughput jumps, the loader is the bottleneck.
- `num_workers`, `pin_memory`, `non_blocking` copies and `persistent_workers` overlap loading with compute; seed augmentations per worker.
- Call `DistributedSampler.set_epoch(epoch)` every epoch.
- Use large sequential shards, shuffle offline once, then shuffle shards and use a buffer; a buffer of $K$ moves samples only about $K$ positions.
- Move decode to the GPU (DALI, nvJPEG) or pre-process into fast formats (FFCV) when CPUs cannot keep up.
- LLM data is tokenised offline into memory-mapped arrays; make the loader's position part of the checkpoint so a restart replays exactly.

## Check Yourself

<details class="check"><summary>Training throughput is 40 % lower than benchmark numbers and GPU utilisation oscillates between 100 % and 0 %. What do you check first?</summary><p>The data loader: train on a single repeated batch to see if throughput recovers, check CPU utilisation of the workers, increase num_workers, make sure pin_memory and non_blocking are on, and look for expensive per-sample work (full-resolution JPEG decode, Python loops) that could be moved offline or to the GPU.</p></details>

<details class="check"><summary>Your streaming dataset was written source by source (all of Wikipedia, then all of GitHub, …) and the loss curve shows slow waves. Why?</summary><p>The shuffle buffer is much smaller than the length of each source run, so the model sees long stretches of one source at a time and the loss tracks the source. Re-write the shards with a global offline shuffle, or interleave sources by weighted sampling.</p></details>

<details class="check"><summary>Why is resuming an LLM run from a checkpoint not exact unless the loader state is saved?</summary><p>Without the loader's position, the restarted run either repeats data it has seen (a mild form of multi-epoch training) or skips data, and with shuffling the order differs from the original run. Saving the step or sample index (or making batches a function of the step) restores the exact data order.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| torch.utils.data documentation | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/data.html) | DataLoader, workers, samplers, pinned memory |
| FFCV: Accelerating Training by Removing Data Bottlenecks | Leclerc et al., 2023 | [arXiv:2306.12517](https://arxiv.org/abs/2306.12517) | Pre-processed, memory-mapped data loading |
| WebDataset | webdataset project | [GitHub](https://github.com/webdataset/webdataset) | Tar-shard streaming |
| MosaicML Streaming | Databricks / MosaicML | [GitHub](https://github.com/mosaicml/streaming) | Deterministic, resumable streaming shards |
| NVIDIA DALI | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/) | GPU decoding and augmentation |
| torchdata StatefulDataLoader | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/data/beta/torchdata.stateful_dataloader.html) | Checkpointable data loaders |
| nanoGPT | Karpathy | [GitHub](https://github.com/karpathy/nanoGPT) | Memory-mapped token arrays and random windows |
| Megatron-LM | NVIDIA | [GitHub](https://github.com/NVIDIA/Megatron-LM) | Indexed datasets and blended mixtures |

---

**Next:** [Chapter 11 — Mixed Precision Training](11_mixed_precision.md) — doing the arithmetic in 16 bits without losing the model.

[← Back to Contents](./README.md)
