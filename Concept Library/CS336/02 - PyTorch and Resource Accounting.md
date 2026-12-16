---
title: "02. PyTorch and Resource Accounting"
aliases:
  - CS336 Lecture 2
  - What does one token cost
topic: CS336
status: Ready
tags:
  - cs336
  - pytorch
  - resource-accounting
  - attention
description: How can 14 GB of weights run out of room on an 80 GB GPU? Trace a tensor from strides to a training step, then change the assumptions in five interactive experiments.
publish: true
---

You have an 80 GB GPU and a language model with seven billion parameters. Each weight takes two bytes. Fourteen gigabytes. Plenty of room.

You load it. You ask it a question. It answers.

Now you want to teach it something. You set up full fine-tuning with FP32 parameters and AdamW. With a short enough example, you might even make it through backward. Then the first `optimizer.step()` asks for more memory than the entire card has left.

**Where did the other 66 GB go?** Walk through the four snapshots below. The last one shows what the optimizer *wants* to allocate.

<iframe class="note-explorer cs336-lab" title="Compare weight, gradient and AdamW storage against an 80 GB GPU" src="../Media/CS336/resource-accounting.htm#fit" sandbox="allow-scripts allow-same-origin"></iframe>

There is a second puzzle hiding in that first, successful run. The GPU can read a long prompt remarkably quickly, then it seems to type the answer with one finger. It's the same model. What changed?

We can solve both puzzles by following a single tensor. Keep three quantities separate as we go.

| Question | What to count | Unit |
| --- | --- | --- |
| Will it fit? | Bytes that must be alive **at the same time** | GB |
| What must move? | Reads and writes **across a chosen boundary** | GB per step |
| What must be calculated? | Floating-point operations | FLOPs per step |

A FLOP is one floating-point operation. FLOP/s is a rate. Divide work by a rate and you get seconds. We'll do the same with bytes.

*Independent companion to [CS336 Lecture 2](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py). The eight sections build on each other. Attention, sharding and low-rank fine-tuning are applications of the lecture's ideas. The small Python experiments run on CPU with PyTorch and einops.*

Here for a refresher? Jump to the [cache experiment](#twelve-heads-how-many-memories), the [roofline](#6-how-fast-could-this-possibly-run), the [eight-layer puzzle](#the-eight-layer-puzzle) or the [cold recall questions](#cold-recall).

## 1. Where does a tensor live?

Imagine writing twelve numbers on a strip of paper. Someone wants to see them as three rows of four. You can cut the paper and stack the rows. Or you can leave it alone and tell them, “To get to the next row, move four places to the right.”

That instruction is a **stride**. A tensor is a multidimensional array. A view lets you change how you index the array while sharing the same strip of storage. Its *shape* says which coordinates are legal. Its *strides* tell you how to turn those coordinates into an address.

Try tracing the third token's first feature through the three layouts. When does the number actually move?

<iframe class="note-explorer cs336-lab" title="Trace one value through a head split, transpose and contiguous copy" src="../Media/CS336/resource-accounting.htm#stride" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

### The 12 MiB question

Scale up the strip. Four sequences ($B$), 1,024 tokens each ($T$), 768 features per token ($C$). Split each token into 12 heads ($H$) with 64 features each ($d$), so $C=Hd$.

```python
import torch

B, T, H, d = 4, 1024, 12, 64
x = torch.arange(B*T*H*d, dtype=torch.float32).view(B, T, H*d)
y = x.view(B, T, H, d)
z = y.transpose(1, 2)
w = z.contiguous()

for t in (x, y, z, w):
    shared = t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    print(tuple(t.shape), t.stride(), shared)
assert x[2, 17, 197] == z[2, 3, 17, 5] == w[2, 3, 17, 5]
```

| Tensor | Axes | Strides in elements | Shares storage with x? |
| --- | --- | --- | --- |
| `x` | B T C | 786432, 768, 1 | Yes |
| `y` | B T H d | 786432, 768, 64, 1 | Yes |
| `z` | B H T d | 786432, 64, 768, 1 | Yes |
| `w` | B H T d | 786432, 65536, 64, 1 | No |

Why 197? Skip three heads of 64 features and walk five steps into the next head. For `z[2,3,17,5]` the element offset from the start of storage is

$$
\begin{aligned}
o &= o_0 + \sum_i \text{index}_i\,\text{stride}_i \\
  &= 0 + 2(786432)+3(64)+17(768)+5 \\
  &= 1{,}586{,}117.
\end{aligned}
$$

Multiply by four to get a **byte** offset. Now read the same coordinate in `w`. The token stride is 64. The 64 features belonging to head 3 of token 18 now sit right after head 3 of token 17. In `z`, eleven other heads occupied the gap.

Here $o_0$ is the view’s starting offset. It can be nonzero after slicing.

The original holds $4 \times 1024 \times 768 \times 4 = 12{,}582{,}912$ bytes, or **12 MiB**. The transpose swaps two pieces of metadata. Making this particular transposed tensor contiguous needs a second 12 MiB allocation. Counting one logical read and one write gives **24 MiB of copy traffic and zero floating-point arithmetic**. Actual traffic seen at high-bandwidth memory (HBM) depends on caches and the implementation.

> [!question]- Does every non-contiguous tensor fail at view?
> Try `a = torch.arange(24).view(4, 6)[:, ::2]`. Its strides are (6, 2). `a.view(12)` works because the selected elements still form a regular walk of stride 2. To merge neighboring axes in the usual non-singleton case, the outer stride must equal the inner size times the inner stride. In `z`, merging the head and time axes fails this test. `reshape` may silently copy. `contiguous()` can return the original when the layout already matches.

### The illusion of a bigger tensor

Suppose you want a running average of the tokens up to each position. The cumulative sum has shape $(B,T,C)$. The divisors $1,2,\ldots,T$ have shape $(T,)$. Where will PyTorch line them up?

```python
import torch

x = torch.tensor([[[2., 4.], [6., 8.], [10., 12.]]])
counts = torch.arange(1, x.size(1) + 1).view(1, -1, 1)
print(counts.expand_as(x).stride())   # (3, 1, 0) here
print(x.cumsum(dim=1) / counts)        # [[2,4], [4,6], [6,8]] in batch 0
```

Broadcasting aligns dimensions from the **right**. A plain $(T,)$ tries to match $C$. When $T=C$, the mistake runs without complaining and divides by feature number. A zero stride lets all features at one position read the same divisor. You saved storage for the repeated counts. You still owe one division per output.

That distinction will return when twelve heads want to read the same keys.

## 2. Can a weight ignore a thousand updates?

Try this before looking at the answer. Start at 1. Subtract 0.0001 a thousand times. The answer on paper is 0.9. How badly can a 16-bit computer miss?

```python
import torch

for dtype in (torch.float32, torch.bfloat16):
    weight = torch.tensor(1., dtype=dtype)
    for _ in range(1000):
        weight.sub_(1e-4)
    print(dtype, weight.item())
```

> [!example]- Reveal the two answers
> FP32 gives about **0.89998**. BF16 gives **1.0**. Each subtraction rounds right back to the point it started from. Update number 1,000 has no way of knowing about the previous 999 attempts.

Think of a floating-point number as a movable ruler. The exponent chooses a neighborhood. The fraction places tick marks inside it. For a normal binary number with sign bit $s$, fraction bits $f$ and unbiased exponent $e$, the value is $(-1)^s(1.f)_2\,2^e$.

| Format | Sign / exponent / fraction bits | Gap immediately above 1 |
| --- | --- | --- |
| FP32 | 1 / 8 / 23 | $2^{-23}$ |
| FP16 | 1 / 5 / 10 | $2^{-10}$ |
| BF16 | 1 / 8 / 7 | $2^{-7}$ |

BF16 can reach roughly the same magnitudes as FP32. Zoom in and its ruler is coarse. Just **below** 1 the exponent falls by one, so the previous BF16 value is $1-2^{-8}=0.99609375$. The midpoint is $0.998046875$. Our proposed $0.9999$ is firmly on the side of 1.

![The BF16 number line just below one. An update of 0.0001 covers only 2.56 percent of the gap to the previous representable number.](../Media/CS336/bf16-gap.svg)

This is why a training loop might keep an accurate weight for updates while handing the matrix multiplier a cheaper copy. Halving element width can halve the bytes moved for those elements. Suitable hardware also has fast low-precision matrix units. The accumulation inside a dot product can use a wider type than either input.

### Which tensor gets which precision?

```python
import torch
from torch import nn

layer = nn.Linear(64, 64)                  # FP32 parameters
x = torch.randn(16, 64)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = layer(x)
    p = y.softmax(dim=-1, dtype=torch.float32)
loss = p.square().sum()
loss.backward()
print(layer.weight.dtype, y.dtype, p.dtype, layer.weight.grad.dtype)
```

Read the four results as four different decisions. The parameter lives in FP32. The eligible linear operation produces BF16 here. We asked softmax for FP32 explicitly because autocast policy depends on the operation and device. The gradient accumulates into an FP32 parameter's FP32 `.grad`.

With this setup the parameter itself is already the accurate copy. Don't add a second persistent FP32 “master” just because the words *mixed precision* appeared. Temporary casts can still cost memory. FP16's narrower exponent range also makes tiny gradients vulnerable to underflow. Loss scaling enlarges them during backward and unscales them before the update. That solves a different problem from rounding away a small update at 1.

## 3. Which token is asking?

Consider “the cat sat”. For the last token I want three scores, one against *each* possible key. Writing $T$ on both axes tells me their sizes but conceals that one is the question and the other is a candidate answer.

Give them separate names, $i$ for the query position and $j$ for the key position. Freeze the batch and head for a moment.

$$
S_{ij} = \sum_r Q_{ir}K_{jr}
\qquad
O_{ir} = \sum_j P_{ij}V_{jr}
$$

In the first equation, the features $r$ disappear into a dot product. In the second, candidate positions $j$ disappear into a weighted average. **Read the output indices first.** They name the coordinates for which you want one number. Sum over the input indices you left out.

```python
import torch
from einops import rearrange, reduce

torch.manual_seed(7)
B, T, H, d = 2, 4, 3, 8
def split(x):
    return rearrange(x, "b t (h d) -> b h t d", h=H)

q, k, v = [split(torch.randn(B, T, H*d)) for _ in range(3)]
scores = torch.einsum("bhir,bhjr->bhij", q, k) / d**0.5
future = torch.ones(T, T, dtype=torch.bool).triu(1)
p = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
out = torch.einsum("bhij,bhjr->bhir", p, v)
joined = rearrange(out, "b h t d -> b t (h d)")
mass = reduce(p, "b h i j -> b h i", "sum")
assert joined.shape == (B, T, H*d)
torch.testing.assert_close(mass, torch.ones_like(mass))
torch.testing.assert_close(out[:, :, 0], v[:, :, 0])
```

`rearrange` describes a change of axes, `reduce` collapses an axis, and `einsum` ties axes of different inputs together. Writing `btd,btd->btt` repeats an output label illegally. Writing `btd,btd->bt` is legal but asks each token to meet only itself.

Why divide by $\sqrt d$? If the individual products are independent, centered and have variance one, summing $d$ of them gives variance $d$. Dividing by the standard deviation keeps the logits on a comparable scale as we grow the head. Then we exclude future keys before normalizing across $j$. At position zero only one key survives. That gives the last assertion above, a useful test even if all your shapes already look perfect.

### Twelve heads, how many memories?

One head with 768 features computes a 768-term dot product per token pair. Twelve heads of width 64 compute twelve shorter ones. The total number of products is identical. What did we buy? Twelve different probability distributions. A single wide head has to use the same mixing weights for all 768 value features.

During generation, old keys and values can be saved so we don't have to project the whole prefix again. For one layer, one sequence position needs one key and one value per **KV head**. Let $s$ be bytes per element and $L$ be layers. A compact cache costs

$$
M_{\rm KV}=2LBT H_{\rm kv}d\,s.
$$

In multi-head attention (MHA), each query head has its own KV head. In grouped-query attention (GQA), a group of queries shares one KV head. Multi-query attention (MQA) takes sharing all the way to one. Try keeping all twelve questions but giving every four the same set of notes.

<iframe class="note-explorer cs336-lab" title="Connect twelve query heads to twelve, three or one KV heads and measure cache size" src="../Media/CS336/resource-accounting.htm#heads" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

With $B=4$, $T=1024$, $d=64$ and BF16, **one layer** stores 12 MiB, 3 MiB or 1 MiB. There are still twelve queries and twelve score rows per new token. K and V projections get narrower, and an efficient kernel can reuse the shared KV data. Physically duplicating those tensors can give back the memory saving. Sharing also constrains what the model can represent, so it's an architectural choice.

We just found a way to change memory by a factor of twelve while keeping the core attention dot products. Let's count them.

## 4. How much work is one token?

Draw a dot in a blank $M\times N$ output matrix. Computing that one entry means taking a row of the left matrix and a column of the right, multiplying $K$ pairs and adding the products. Strictly, that's $K$ multiplies and $K-1$ additions. The standard hardware convention counts a fused multiply-add as two FLOPs.

$$
(M\times K) @ (K\times N)
\quad\longrightarrow\quad 2MKN\ \text{FLOPs}.
$$

Set $M=N=1000$. Whether $K$ is 1 or 4,096, the output has a million entries. The second job asks for 4,096 times as many multiply-adds.

### One attention layer, itemized

Flatten the batch and time axes into $BT$ rows for each linear projection. For ordinary MHA use $C=Hd$. Count the full square of query–key pairs, even the ones a causal mask will later hide.

| Calculation | How many times? | Leading forward FLOPs |
| --- | --- | --- |
| Project to Q, K and V | Three $(BT,C)@(C,C)$ products | $6BTC^2$ |
| Make scores | $BH$ products of $(T,d)@(d,T)$ | $2BT^2C$ |
| Mix values | $BH$ products of $(T,T)@(T,d)$ | $2BT^2C$ |
| Project the joined heads | One $(BT,C)@(C,C)$ product | $2BTC^2$ |

Our example spends **19.33 billion FLOPs** on projections and **12.88 billion** on the two attention contractions. We left out softmax, scaling, masks, bias, normalization and the feed-forward network. A kernel that skips the masked triangle can roughly halve the pair work for long causal sequences.

Here is a useful surprise. People say “attention is quadratic.” At $T=1024$, the **linear-in-time** projections are the bigger item here. When do they break even?

> [!example]- Cancel everything you can
> Set $8BTC^2=4BT^2C$. Divide by $4BTC$ and you get $T=2C$, or **1,536 tokens**. That's the crossover in this full-square MHA arithmetic model. Causal skipping, GQA and the other parts of a Transformer block move it. The crossover in *seconds* also depends on how fast the machine runs each kernel.

### Why backward costs about two forwards

Take $Y=XW$. Someone hands you the derivative of the loss with respect to $Y$, which we'll call $G$. Which earlier values do you need to change?

Look at a single product $y=xw$. One small change in $x$ changes $y$ in proportion to $w$. Change $w$ instead and you need $x$. In a matrix, add the contributions of every output that used that input.

$$
\begin{aligned}
Y &= XW & (M,N)\\
\nabla_X \mathcal L &= GW^\top & (M,K)\\
\nabla_W \mathcal L &= X^\top G & (K,N)
\end{aligned}
$$

Three matrix products. Each uses $M,K,N$ exactly once in its cost. So if one forward costs $F$, training that layer costs about $F+2F=3F$. This also explains **why autograd saves activations**. By the time we receive $G$, we still need $X$ to form $X^\top G$.

For a dense matrix every weight participates in one multiply-add per token in the forward pass. Let $N$ now denote the number of dense parameters used per token and $D$ the total tokens processed. Two operations per weight, three products, $D$ tokens.

$$
F_{\rm train}\approx 6ND.
$$

This is an estimate for dense, fully trained weights. A lookup table only visits selected rows. A frozen weight may still need an input gradient. And $QK^\top$ costs real work even though neither matrix is a learned parameter. At long context, add the missing attention terms explicitly. Keep any extra recomputation separate.

## 5. Why would the GPU wait?

Imagine a very fast cook with a tiny counter. There is a storeroom down the hall. One recipe asks for a single stir of each bowl and sends it straight back. Another brings two trays to the counter and combines every item on the first with every item on the second.

The second recipe can keep the cook busy for an awfully long time per trip. That is the value of **reuse**.

Inside a GPU, HBM is the large store. L2 cache can serve repeated requests. A streaming multiprocessor (SM) gives a thread block a smaller, fast shared memory and its threads registers. Arithmetic units, including Tensor Cores for supported matrix operations, work on data brought close to them. A good matrix kernel brings in small rectangles called *tiles*, keeps partial sums nearby and reuses the tiles before fetching more.

### Two arrays walk into a GPU

Count at the HBM boundary, assuming cold inputs, one read per input element and one write per output. This is an optimistic traffic model. Compare two FP32 operations on $n\times n$ arrays.

| Operation | FLOPs | Logical bytes | FLOPs per byte |
| --- | --- | --- | --- |
| Multiply each entry by 2 | $n^2$ | $8n^2$ | $1/8$ |
| Add two arrays | $n^2$ | $12n^2$ | $1/12$ |
| Matrix multiply | $2n^3$ | $12n^2$ | $n/6$ |

Pick out $A_{2,5}$ in the matrix multiply. It contributes to **every** output in row 2, once for each column of $B$. An elementwise add uses it once. The last two rows move the same minimum bytes, yet the ratio of useful work grows with $n$.

Call this ratio **arithmetic intensity**, $I=F/M$, with $M$ the bytes moved across the boundary we chose. Repeated tile loads increase $M$. Reuse from cache can reduce traffic at a different boundary. Always name the boundary.

### A way to avoid writing an enormous answer

Consider the naïve sequence `scores = Q @ K.T`, `p = softmax(scores)`, `out = p @ V` for one head. Separate kernels may put the entire score matrix in HBM, read it back, write probabilities and read those back too. Across our batch and heads, **one** BF16 score tensor costs

$$
4 \times 12 \times 1024^2 \times 2 = 96\ \text{MiB}.
$$

At 8,192 positions, that's **6 GiB** for one such tensor. Yet the next layer only asks for the weighted sums. Could we throw away scores as soon as we see them?

The awkward part is softmax. Suppose two scores are $0,0$ with values $2,4$. Our weighted answer so far is 3. Then a late score of $\ln 2$ arrives with value 10. It deserves twice the weight of either old item. How do we repair the answer without rereading them?

Keep three numbers for each query row, with a vector in the last slot when values are vectors.

- $m$ is the largest score seen.
- $\ell=\sum_j e^{s_j-m}$ is the denominator in those units.
- $u=\sum_j e^{s_j-m}v_j$ is the corresponding numerator.

After the first two entries, $(m,\ell,u)=(0,2,6)$. Our new maximum is $\ln 2$. Measured against that new maximum, every old weight shrinks by $e^{0-\ln 2}=1/2$. Scale **both** old sums, then add the new entry.

$$
\ell'=\tfrac12(2)+1=2,\qquad
u'=\tfrac12(6)+10=13.
$$

The answer is $13/2=6.5$. Check it directly with weights $(1,1,2)$.

That's the trick behind online softmax. **FlashAttention** does this for tiles of queries, keys and values on chip. It avoids materializing a full $T\times T$ score or probability matrix in HBM and can recompute local probabilities during backward. Dense attention still has quadratic pair work. The mathematical result is the same up to floating-point effects.

![Separate attention kernels write the full score and probability matrices. Tiled attention updates three running quantities per row and writes the final output.](../Media/CS336/attention-tiles.svg)

> [!tip] Two different kinds of attention memory
> FlashAttention changes how temporary scores and probabilities are handled. GQA changes the number of distinct keys and values that must persist for later decoding. You can use both. For a step-by-step implementation, visit [Online Softmax and Tiled FlashAttention](../PyTorch%20Foundations/12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md).

## 6. How fast could this possibly run?

Give our imaginary GPU two speed limits. It can perform $P=1{,}000$ trillion BF16 FLOPs per second and move $W=3$ trillion bytes per second from or to HBM. These are round numbers for reasoning. They don't describe a measured device.

For a job requiring $F$ FLOPs and $M$ bytes, arithmetic alone needs $F/P$ seconds. Moving data alone needs $M/W$ seconds. Even with perfect overlap the slower clock still has to finish.

$$
t\ \ge\ \max\left(\frac{F}{P},\frac{M}{W}\right).
$$

Divide $F$ by that minimum time to get the **roofline**, an upper bound on achieved performance.

$$
\frac{F}{t}\ \le\ \min(P,\,IW).
$$

The sloped line says each byte delivered buys $I$ operations. The flat line says we've run out of arithmetic units. At their intersection the machine needs $P/W\approx333.3$ FLOPs per byte. This is the *ridge point*.

For a BF16 square matrix multiply our traffic estimate halves, so intensity doubles from $n/6$ to $n/3$. Predict which side of the ridge a size of 1,000 lands on. Then change from a square product to a projection with **one** token row.

<iframe class="note-explorer cs336-lab" title="Move a square matrix or a token projection across a GPU roofline" src="../Media/CS336/resource-accounting.htm#roof" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

A tiny kernel may leave most of the GPU idle. Scheduling, launch latency, synchronization, extra traffic and shapes that tile poorly can all put actual performance well below the roof. A 3 GHz clock by itself tells us neither the number of parallel lanes nor how much useful work they retire on a cycle.

### Why the prompt flies and the reply crawls

Here is the second puzzle from the opening. Flatten $m$ tokens into rows and apply one BF16 projection $(m,C)@(C,C)$. Counting inputs and output once gives

$$
I=\frac{2mC^2}{2(C^2+2mC)}
=\frac{m}{1+2m/C}.
$$

With $C=4096$, one row yields about **one FLOP per byte**. Give it 1,024 rows together and it jumps to **683 FLOPs per byte**. The weights have become useful hundreds of times per trip.

During *prefill*, all the prompt tokens are already known. Even with a causal mask we can project their rows together. During *decode*, the next token for one sequence is unknown until the previous one has been sampled. The projection often sees just one new row per active sequence. Batching independent sequences restores some reuse.

A rough sanity check for a single stream with 7B dense BF16 weights, assuming one full read of those weights from HBM per token, gives

$$
\frac{14\ \text{GB}}{3{,}000\ \text{GB/s}}
\approx 4.67\ \text{ms per token}.
$$

That's a bandwidth ceiling of about **214 tokens/s** under these assumptions. The $14$ billion forward FLOPs would take just **14 microseconds** at peak. Faster multipliers alone barely touch the bigger number. Real decoding also reads the growing KV cache, launches kernels and samples. At long context the cache can become the dominant bill.

### How much of peak did the model use?

Suppose the full training job takes 100 ms per step on one such GPU and processes 1,024 tokens per step with 7B dense parameters. Model FLOPs utilization (MFU) answers a particular question.

$$
\mathrm{MFU}=\frac{\text{useful model FLOPs per step}}
{\text{step seconds}\times\text{GPU count}\times P}
$$

Using $6ND$ gives $43.008$ trillion model FLOPs per step. The machine could nominally do 100 trillion in that time. MFU is about **43%**. Use the dense peak for the precision actually being compared. Include attention consistently when it's material. Extra work from rematerialization belongs in elapsed time and hardware work, outside this useful-work numerator.

To measure a real CUDA step, warm up first. GPU calls return before their queued work necessarily finishes. Synchronize before starting and after ending a block of steps, then divide its elapsed time by the number of steps. For a multi-GPU run, include the slowest participating worker. Timing only a Python call can measure queue submission.

## 7. Where did the other 98 GB come from?

Back to the 80 GB GPU. Our 14 GB download stored one BF16 number for every weight. Full training asks three extra questions about each of those numbers.

1. **What direction did the loss point this time?** The gradient $g$.
2. **Which way has it generally pointed?** Adam's moving average $m$.
3. **How large have those signals been?** A moving average $v$ of squared gradients.

The last two quantities must survive the step. If they disappeared every time we freed the computation graph, the optimizer would have no memory.

$$
\begin{aligned}
m_t &= \beta_1m_{t-1} + (1-\beta_1)g_t\\
v_t &= \beta_2v_{t-1} + (1-\beta_2)g_t^2
\end{aligned}
$$

Adam uses a bias-corrected direction scaled by the square root of the corrected second moment plus a small stabilizer. AdamW also applies weight decay separately. For memory accounting, the key fact is that **both moving averages have the shape of the parameter**. SGD without momentum needs neither. AdaGrad keeps one running sum of squared gradients.

| Snapshot | Weights | Gradients | Two moments | Total |
| --- | --- | --- | --- | --- |
| BF16 weights alone | 14 GB | — | — | 14 GB |
| FP32 training weights | 28 GB | — | — | 28 GB |
| After backward | 28 GB | 28 GB | — | 56 GB |
| First AdamW update, state required | 28 GB | 28 GB | 56 GB | **112 GB** |

The extra 98 GB is $14+28+56$. We were only 66 GB below the limit to begin with. Even if we could make every activation vanish, the requested state would exceed capacity by **32 GB**. AdamW commonly initializes moments on the first step, which explains the timing of the surprise.

These are decimal GB ($10^9$ bytes). The earlier MiB are $2^{20}$ bytes each. We're counting a snapshot when gradients are present. Setting gradients to `None` can free their storage between steps. Allocator reservations, workspaces, casts and peak activations need their own accounting.

> [!question]- Why does the lecture also use 12 bytes per parameter?
> With BF16 weights and gradients and FP32 moments, the count is $2+2+4+4=12$ bytes, or **84 GB** for 7B parameters. This assumes an optimizer configured for that layout, with no separate full-precision master. If it also keeps an FP32 master, add 4. The opening example uses $4+4+4+4=16$ for a different reason. Inspect the actual tensors and count each storage once.

### A training step under a microscope

Wrapping a tensor as `nn.Parameter` registers it with the module. `model.parameters()` lets the optimizer find it. A registered buffer, like a fixed causal mask, can move with the module without becoming a trainable parameter. An ordinary tensor attribute doesn't automatically get those services.

Run this miniature version of the opening. The layer has just eight trainable scalars. Guess when the last column changes.

```python
import torch
from torch import nn

torch.manual_seed(42)
model = nn.Linear(4, 2, bias=False)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
w = model.weight

def size(t):
    return 0 if t is None else t.numel() * t.element_size()

def snapshot():
    state = opt.state.get(w, {})
    moments = sum(size(state.get(k)) for k in ("exp_avg", "exp_avg_sq"))
    print(size(w), size(w.grad), moments)

opt.zero_grad(set_to_none=True)
snapshot()                                  # 32  0  0
loss = model(torch.randn(3, 4)).square().mean()
loss.backward()
snapshot()                                  # 32 32  0
opt.step()
snapshot()                                  # 32 32 64
opt.zero_grad(set_to_none=True)
snapshot()                                  # 32  0 64
```

We deliberately count just the three columns, excluding the scalar step counter. During backward, autograd traverses the graph in reverse, adds contributions from every use of a parameter to its gradient, and normally frees saved intermediates as they become unnecessary. The leaf gradients remain available to the optimizer. That difference in lifetime is useful.

### Escape route A · Train fewer numbers

Suppose the update to a $4096\times4096$ weight could be described by a handful of directions. For example, a rank-one update is an outer product. Every row changes by a different amount along the **same** direction. Allow $r$ directions and a row can choose a mixture of them.

In row-vector notation, low-rank adaptation (LoRA) freezes $W$ and trains two thin matrices.

$$
Y=XW + \frac{\alpha}{r}(XA)B,\quad
A\in\mathbb R^{4096\times r},\quad B\in\mathbb R^{r\times4096}.
$$

At $r=8$, we update $2(4096)(8)=65{,}536$ numbers instead of $16{,}777{,}216$. That's **256 times fewer trainable parameters for this matrix**. The factor $\alpha/r$ controls the update scale in this parameterization. Only the adapters need gradients and optimizer state here. We still need $W$ to compute $XW$, and often to send gradients back to earlier layers. Making the base frozen doesn't make the whole forward pass disposable.

**Quantized LoRA (QLoRA)** also compresses the frozen base, typically with 4-bit NormalFloat (NF4) codes and block scales. The original method uses double quantization for the scales and paged optimizers to manage memory spikes. Kernels can dequantize into a higher compute precision as needed. Seven billion 4-bit codes alone take 3.5 GB. Add metadata, unquantized components, adapters, gradients, optimizer and activations before buying a 4 GB card.

The price of this route is a constraint on the possible updates. What if every weight really must be trainable?

### Escape route B · Divide the ownership

Ordinary distributed data parallel training (DDP) gives each worker a different batch and a complete replica of the training state. Eight GPUs can process eight batches, but each still faces that 112 GB problem. The Zero Redundancy Optimizer (ZeRO) splits the replicas, one kind of state at a time.

| Eight workers | What each worker owns | Ideal GB per worker |
| --- | --- | --- |
| DDP | All four FP32 arrays | 112 |
| ZeRO-1 | Replicated weights and gradients, sharded moments | $28+28+56/8=63$ |
| ZeRO-2 | Replicated weights, sharded gradients and moments | $28+84/8=38.5$ |
| ZeRO-3 | Shards of all four arrays | $112/8=14$ |

The last 14 GB happens to match the weight file in the opening. This time it's one eighth of four FP32 arrays. The coincidence makes a good trap.

How do you multiply by a matrix you only own one eighth of? In a typical fully sharded data parallel (FSDP) schedule, workers **all-gather** parameter shards for the next unit, use the full parameters locally, and release the temporary full copy. If the parameters are sharded again after forward, they gather again for backward. A **reduce-scatter** sums the workers' gradient contributions and leaves each worker the slice it will update. Scaling gives the intended global mean. This is the same broad sharding idea as ZeRO-3. The actual peak includes materialized units and communication buffers.

We have moved the problem to a new boundary. **NVLink** is a high-bandwidth path between supported GPUs. HBM bandwidth describes access to the GPU's own memory. To estimate how much time an all-gather needs, use the interconnect.

Suppose an eight-way shard belongs to a 2 GB unit. Each worker already has 0.25 GB. To reconstruct it, each must receive 1.75 GB. At an assumed effective receive rate of 350 GB/s that alone takes **5 ms**. Four milliseconds of independent computation could hide at most four of them. The remaining millisecond is exposed even with ideal scheduling. Latency, topology and competing transfers can add more.

That is why sharding can make a job possible and still make the next question “Can we get the next layer here in time?”

### Escape route C · Keep fewer examples alive at once

What if the state fits and doubling the batch causes the crash? Suppose we need the mean gradient of 128 examples. Split them into four groups of 32. At the **same weights**, the gradient of the mean is the mean of the gradients.

$$
\nabla\mathcal L_{128}
=\frac{1}{4}\sum_{k=1}^{4}\nabla\mathcal L^{(k)}_{32}.
$$

Call backward after each small forward. The graph from that microbatch can go away while the gradient buffers keep the running sum. Step only once, after the fourth backward.

```python
import torch
from torch import nn

torch.manual_seed(12)
model = nn.Linear(3, 1)
x, y = torch.randn(128, 3), torch.randn(128, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)

def loss(a, b):
    return (model(a) - b).square().mean()

# A full batch gives us a reference for this experiment.
reference = torch.autograd.grad(loss(x, y), tuple(model.parameters()))
opt.zero_grad(set_to_none=True)
for a, b in zip(x.split(32), y.split(32)):
    (loss(a, b) / 4).backward()
for p, expected in zip(model.parameters(), reference):
    torch.testing.assert_close(p.grad, expected)
opt.step()
```

The division belongs **once** in the gradient calculation. You can scale the loss before backward or divide the accumulated gradients before the step. Printing a divided loss changes no gradients. Adding four losses to a live tensor and waiting to backpropagate until the very end can keep all four graphs alive.

For unequal groups use their share of the total examples. For language modeling with masked targets, weight by the number of valid targets when the objective is a mean per valid token. Batch-dependent statistics, randomness, gradient clipping per microbatch and floating-point order can also change the comparison.

This can cut the batch-dependent activation term by about four. The weights and moments are still there. And the smaller matrix multiplies may make less efficient use of the GPU. What if even **one** example is too much?

## 8. What if we remember less?

Return to $Y=XW$. Backward will eventually want $X$. We can keep it until then. Or, if we know how to get back to $X$, we could keep an earlier boundary and replay the missing computation.

This is **activation checkpointing**. A checkpoint here is a saved input to a region of the graph. It lasts for part of a training step. A checkpoint file you resume from tomorrow serves a different purpose.

### The eight-layer puzzle

Let every layer cost $F$ for forward and $2F$ for backward. Each normally saves $A$ bytes of internal activations. Checkpoint the last four layers individually and assume each replay costs one forward. Ignore boundary inputs, gradients, workspaces and all other memory for the moment.

**Before you touch the figure**, write down three numbers. How much work does training require without checkpointing? How much with it? What's the largest amount of internal activation memory alive at any instant?

<iframe class="note-explorer cs336-lab" title="Replay an eight-layer training step and compare saved activations, peak memory and extra FLOPs" src="../Media/CS336/resource-accounting.htm#replay" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

> [!example]- Why 28F is right even if the percentage is wrong
> All eight layers do the original forward **and** backward. That's $8(F+2F)=24F$. Only four forwards are replayed, so the new total is $24F+4F=28F$. The overhead is $4/24=16.7\%$. A tempting calculation, $16F+12F$, happens to land on 28 too. It counted only two units per original layer and then charged each replay for another backward. Its 75% overhead gives away the error.

At the end of forward, four layers' internals are live. Replaying layer 8 creates one more set before freeing it. That's a peak of **$5A$ instead of $8A$** in this schedule. Had we checked only at the end of forward, we would have missed the extra $A$. Real checkpoints retain boundary tensors, may replay whole segments, and may stop recomputation early. Estimate the peak by drawing lifetimes, then measure it.

For a long chain of $L$ similar layers, imagine saving a boundary every $k$ layers. You keep roughly $L/k$ boundaries and may rebuild a segment of size $k$. If each unit costs about the same to store, minimize $L/k+k$ by balancing the two terms, giving $k\approx\sqrt L$. This simple model explains why grouping layers can matter just as much as choosing how many to checkpoint.

### Does the saved memory raise MFU?

Maybe. It buys room for a larger microbatch, a longer sequence or a larger model. Spending it on a larger microbatch might improve reuse. A longer sequence can sharply increase attention work. If the useful work stays fixed and only elapsed time grows, MFU **falls**, even while the GPU keeps busy replaying layers.

Make the decision measurable. Run the same useful token count, record peak allocated memory, elapsed time and tokens per second, then try a larger microbatch at the same effective batch size. Keep whichever feasible setup meets the goal.

## Back at the 80 GB GPU

The error message told us how many bytes the allocator wanted. It couldn't tell us which idea to try. Now we can ask **when** the problem appeared.

| Observation | First calculation | Change to investigate |
| --- | --- | --- |
| Crash at the first optimizer step | Count gradients and moments, including their dtypes | Shard full training state or train adapters |
| Crash only with a larger microbatch | Separate fixed state from saved activations | Accumulate gradients in smaller groups |
| A single long sequence breaks training | Look for $BHT^2$ intermediates and long-lived activations | Tiled attention and checkpointing |
| The cache grows as replies get longer | Calculate $2LBTH_{\rm kv}ds$ | Fewer KV heads in a suitable model |
| Decode is slow with one stream | Divide weight and KV traffic by effective bandwidth | Batch streams or reduce bytes read |
| Sharding fits but workers wait | Compare gather time with available overlap | Tune unit sizes, prefetch and placement |

> [!summary] Rebuild the argument on a blank page
> Draw one element and its address. Draw one output and its dot product. Ask what backward will need to keep. Draw a time line of those lifetimes. Finally, put a boundary around the machine part you're studying and count what crosses it. These five sketches recover most of the equations above.

## Cold recall

Try these tomorrow without scrolling up. In a week, change a dimension or a dtype and solve them again.

**1 · The silent broadcast.** A batch has shape $(2,3,3)$. You divide its prefix sums by `torch.arange(1, 4)`. What does the final feature of token 0 get divided by? How do you repair it?

> [!example]- Check the coordinate
> The last axis wins, so feature 2 gets divided by **3** at every position. At token 0 the correct divisor is 1. Use `.view(1, 3, 1)` so the middle index selects the divisor.

**2 · The memory bet.** A 32-layer decoder serves two sequences of 4,096 tokens each. It has 32 query heads, 8 KV heads, width 128 per head and BF16 storage. Can its compact KV cache fit in 1 GiB? Would FlashAttention alone change that answer?

> [!example]- Check the factors of two
> $2(32)(2)(4096)(8)(128)(2)=1{,}073{,}741{,}824$ bytes, exactly **1 GiB** before any allocation overhead. The first 2 counts K and V. The last counts bytes. FlashAttention doesn't shrink those stored tensors. With 32 KV heads it would take 4 GiB.

**3 · The faster chip.** Our imaginary accelerator doubles peak arithmetic while bandwidth stays fixed. Does the ideal time for one BF16 row times a $4096\times4096$ matrix halve?

> [!example]- Compare the clocks
> The ridge doubles to about 667 FLOPs/byte. The operation is still near one. The same number of bytes has to cross the same bus. The bandwidth time bound barely notices the upgrade.

**4 · The suspicious average.** Two microbatches contain 30 and 10 valid target tokens. Their mean losses are 2 and 6. What loss should a single token-averaged update represent?

> [!example]- Count targets before averaging
> $(30\times2+10\times6)/40=3$. An unweighted mean of the two means gives 4. Multiply each mean loss by its own fraction of the total valid tokens before backward.

**5 · The research budget.** Use the lecture's scale of 70B dense parameters, 15T tokens, 1,024 GPUs, 989.5 TFLOP/s per GPU and 50% MFU. Is this closer to a weekend, a month or half a year?

> [!example]- Cancel FLOPs, then convert seconds to days
> $6ND=6.3\times10^{24}$ FLOPs. The effective rate is $1024\times0.5\times989.5\times10^{12}$ FLOP/s. Divide once for seconds and by 86,400 for **about 144 days**. This is a planning estimate. It assumes sustained utilization and the dense approximation throughout.

## Sources and further experiments

- **Lecture.** [Stanford's executable Lecture 2](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py) includes the scale estimates, resource accounting and training loop. The [Spring 2025 recording](https://www.youtube.com/watch?v=msHyYioAyNE) and [matching code](https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_02.py) cover the earlier version.
- **PyTorch behavior.** Check the contracts for [views](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html), [autocast](https://docs.pytorch.org/docs/stable/amp.html), [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html) and [fully sharded parameters](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html).
- **Performance.** NVIDIA's [matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/) and [NVLink overview](https://www.nvidia.com/en-us/data-center/nvlink/) describe the two bandwidth questions. [PaLM](https://arxiv.org/abs/2204.02311) discusses model FLOPs utilization.
- **Original papers.** [FlashAttention](https://arxiv.org/abs/2205.14135), [GQA](https://arxiv.org/abs/2305.13245), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314) and [ZeRO](https://arxiv.org/abs/1910.02054).
- **Inside this library.** Trace [reverse-mode autograd](../PyTorch%20Foundations/03%20-%20How%20Autograd%20Works%20-%20Computation%20Graphs%20and%20Reverse-Mode%20AD.md), build a [compact KV cache](../PyTorch%20Foundations/11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) or step through [distributed collectives](../PyTorch%20Foundations/16%20-%20Distributed%20Collectives%20and%20Scaling%20Beyond%20One%20GPU.md).

---

[← CS336 lecture notes](index.md) · [Concept Library](../index.md)
