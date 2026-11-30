---
title: "01. Attention as Differentiable Memory"
aliases:
  - Attention as Differentiable Memory
  - Scaled Dot-Product Attention
topic: ML Foundations
status: Ready
tags:
  - ml
  - attention
  - transformers
  - linear-algebra
  - differentiable-memory
description: A first-principles geometric derivation of Transformer attention — from why discrete dictionaries break backpropagation to Q/K/V projections, convex-hull softmax, the drunkard's walk proof of 1/sqrt(d_k), outer-product matrix memory, multi-head subspaces, and permutation equivariance.
publish: true
---

> [!abstract] Central idea
> **Attention is a differentiable, content-addressable associative memory with a learnable retrieval geometry and a learnable payload representation.** Start from a single seed — retrieve a value in proportion to how well a query aligns with its key:
>
> $$
> \boxed{y = v\,(q^\top k)}
> $$
>
> Every piece of modern Transformer attention — the three projections $(W_Q, W_K, W_V)$, softmax normalization, the $1/\sqrt{d_k}$ scaling factor, multi-head splitting, causal masking, and positional encoding — is forced into existence by fixing one concrete mathematical failure of this seed.
>
> **You will be able to:** explain why discrete lookup breaks gradient descent, why raw $XX^\top X$ fails without learned $(W_Q, W_K, W_V)$ projections, why $d_k$ and $d_v$ are independent, why dot-product variance grows as $d_k$ (random-walk proof) and saturates softmax without $1/\sqrt{d_k}$, how attention unifies outer-product matrix memory, data-dependent operators, and kernel smoothing, why multi-head attention beats one giant head, and why pure attention is blind to word order.

---

## The paradox: why a dictionary cannot learn

Consider two nearly identical sentences:

> *The trophy didn't fit in the suitcase because **it** was too big.*
> *The trophy didn't fit in the suitcase because **it** was too small.*

When your brain reads the word **it**, you don't process **it** in isolation. Depending on the single word *big* or *small* at the end, you reach back into working memory and retrieve either *trophy* or *suitcase*.

In ordinary software, reaching back into memory is effortless: you use a **hash table** (`memory[key]`). You hand in an exact address, an `argmax` or hash match fires on one slot, and out pops the stored value.

Now try putting that hash table inside a neural network and training it with backpropagation. **It dies instantly.**

Why? A discrete lookup is a staircase function: small nudges to your query vector either leave the chosen key completely unchanged (derivative $= 0$) or suddenly jump to a different bucket (derivative undefined). Gradient descent has zero slope to climb — it is completely blind to *which* memory slot would have lowered the loss!

To let a neural network **learn** what to retrieve, we need a lookup rule that is **smooth everywhere**: slightly improving how well a query matches a key must slightly increase how much of that key's value gets returned.

That single constraint forces us to invent **differentiable associative memory**.

---

## 01. Why three spaces? ($W_Q, W_K, W_V$ vs. the raw $XX^\top$ trap)

Suppose every token in a sentence is already represented by a vector $x_i \in \mathbb{R}^{d_{\mathrm{model}}}$. Your first instinct might be: *why add extra matrices at all? Just measure similarity directly with $x_i^\top x_j$, and blend the raw vectors $x_j$!*

Try it mentally on `"Alice gave Bob a book. He read it."`, and three fatal flaws appear immediately:

1. **The self-similarity trap:** For any vector $x_i$, its dot product with itself is $\|x_i\|^2$ — almost always larger than its dot product with any *other* word. Every token overwhelmingly attends to itself, starving cross-token routing.
2. **Forced symmetry:** Raw dot products satisfy $x_i^\top x_j = x_j^\top x_i$. Language is *not* symmetric! **He** desperately wants to query **Bob** to learn who the subject is; **Bob** does not equally need to query **He** (and in causal generation, **Bob** cannot even see **He** yet).
3. **Coupled address and payload:** The features that make **Bob** *findable* to a pronoun (its "tag": *singular, animate, male noun*) are not the same features you want to *copy* into the verb or pronoun (its "payload": *identity/role of Bob in this clause*).

The clean escape is to let the model learn **three separate linear projections** from the same representation $x \in \mathbb{R}^{d_{\mathrm{model}}}$:

$$
\begin{aligned}
q &= W_Q x \in \mathbb{R}^{d_k} && \text{(Query: what information am I looking for?)} \\
k &= W_K x \in \mathbb{R}^{d_k} && \text{(Key: under what conditions should I be retrieved?)} \\
v &= W_V x \in \mathbb{R}^{d_v} && \text{(Value: what payload do I provide when retrieved?)}
\end{aligned}
$$

![Three learned linear projections into Q, K, and V spaces alongside the asymmetric QK matching circuit and OV payload circuit.](../Media/ML/attention-three-spaces-and-circuits.svg)

> [!important] Crucial dimension correction: $d_k$ vs. $d_v$
> **Query and Key must share the same dimension $d_k$** because we take their inner product $q^\top k$. **Key and Value need *not* share a dimension** — they share an *association*, not a coordinate space. Just as a Python dictionary maps a short string key to a 1,000-element vector, $k \in \mathbb{R}^{d_k}$ only produces a single scalar weight that scales $v \in \mathbb{R}^{d_v}$. (Standard Transformers often set $d_k = d_v$ for architectural convenience, not mathematical necessity.)

Notice what happens when you expand the query–key match back in terms of the original token vectors $x_q$ and $x_k$:

$$
q^\top k = (W_Q x_q)^\top (W_K x_k) = x_q^\top \underbrace{(W_Q^\top W_K)}_{\text{Learned relationship operator}} x_k
$$

Because $W_Q \neq W_K$, the composite matrix $W_Q^\top W_K$ is a **learned, generally asymmetric bilinear form**: how strongly token $A$ queries token $B$ can be completely different from how strongly $B$ queries $A$. In mechanistic interpretability (the *Transformer Circuits* view), attention factors cleanly into two decoupled circuits:

- **The QK Circuit ($W_Q^\top W_K$):** decides *where* information flows (routing / addressing).
- **The OV Circuit ($W_O W_V$):** decides *what* information gets written back into the residual stream once a source token is selected (payload).

---

## 02. Retrieval geometry: a single dot product

Before scaling to a whole sequence, freeze the lens on **one query $q$** and **one key–value pair $(k, v)$**. How should a query and key produce a smooth matching score?

Geometrically, the dot product measures **directional alignment** (the signed shadow of $q$ projected onto $k$), modulated by their magnitudes:

$$
q^\top k = \|q\|\,\|k\|\cos\theta
$$

Multiply that single scalar score by the associated value vector $v \in \mathbb{R}^{d_v}$. The key decides *how much* of the value to pull out:

$$
\boxed{y = v\,(q^\top k)}
$$

With unit vectors ($\|q\| = \|k\| = 1$), this tiny operator already acts like a rudimentary differentiable memory:
- **$\theta = 0^\circ$ (aligned):** $q^\top k = +1 \implies y = v$ (retrieve the whole value).
- **$\theta = 90^\circ$ (orthogonal):** $q^\top k = 0 \implies y = 0$ (ignore this entry completely).
- **$\theta = 180^\circ$ (opposite):** $q^\top k = -1 \implies y = -v$ (reverse the value's direction — a property of the *raw* linear operator, before softmax normalization!).

Now scale from one memory to $n$ stored key–value pairs $\mathcal{M} = \{(k_1, v_1), \dots, (k_n, v_n)\}$. Apply the exact same rule to every slot and sum the retrieved vectors:

$$
\boxed{y = \sum_{i=1}^{n} v_i\,(q^\top k_i)}
$$

Unlike a traditional hashmap, retrieval is no longer forced to pick a single slot: if $q^\top k_1 = 0.9$, $q^\top k_2 = 0.2$, and $q^\top k_3 = 0.0$, the operator smoothly returns $0.9 v_1 + 0.2 v_2 + 0.0 v_3$.

Explore both the **single-key raw geometry** and the **3-key softmax convex hull** (introduced next) in the interactive visualizer below — switch modes and rotate $q$ to see how the output vector $y$ moves in Value Space:

<iframe class="note-explorer ml-attention-lab" title="Retrieval geometry and convex hull lab" src="../Media/ML/attention-memory-lab.htm#geometry-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the retrieval geometry & convex hull lab](../Media/ML/attention-memory-lab.htm#geometry-only)

---

## 03. Softmax: competition, convex hulls, and temperature

The raw sum $y = \sum_i v_i (q^\top k_i)$ is smooth and differentiable, but three practical pathologies break it inside a deep network:

1. **Negative weights invert values:** an unrelated key with $q^\top k_i < 0$ doesn't just stay quiet — it actively *subtracts* its value from the output.
2. **Unbounded scale across sequence length:** if a document grows from $10$ tokens to $10{,}000$ tokens, summing $n$ unnormalized terms can explode the output norm $\|y\|$.
3. **No competition between keys:** raising key 1's score does nothing to quiet keys 2 and 3.

The fix is to make all keys **compete for a fixed retrieval budget of $1$** using **softmax** (with a scaling temperature $\tau$, which we will derive as $\tau = \sqrt{d_k}$ in Section 04):

$$
\alpha_i = \frac{\exp\!\left(q^\top k_i / \tau\right)}{\sum_{j=1}^{n} \exp\!\left(q^\top k_j / \tau\right)}, \qquad \boxed{y = \sum_{i=1}^{n} \alpha_i v_i}
$$

Three geometric facts make softmax extraordinary:

- **Convex-hull geometry:** Because every unmasked weight satisfies $\alpha_i > 0$ and $\sum_i \alpha_i = 1$, the output $y$ is a **convex combination** of the stored values. Geometrically, $y$ is strictly *trapped inside the convex hull* (the triangle, tetrahedron, or polytope) spanned by $\{v_1, \dots, v_n\}$. Attention can *blend* stored values anywhere inside that hull, never explode outside it (extrapolation and new feature synthesis happen later through $W_O$ and the feed-forward MLP).
- **Shift invariance:** Adding any constant $c$ to every score leaves $\alpha$ mathematically identical, because $e^{z_i + c}$ factors out $e^c$ from both numerator and denominator. Only **differences** between logits matter — raising one score automatically pulls weight away from every other entry.
- **Temperature $\tau$ interpolates continuously between Mean and `argmax`:**
  - As $\tau \to \infty$, all scaled scores shrink toward $0$, so $\alpha_i \to 1/n$ (a uniform bag-of-words average).
  - As $\tau \to 0^+$, the single largest logit dominates exponentially, so $\alpha$ collapses to a one-hot vector — recovering the **hard discrete dictionary (`argmax`)** we started from!
  - In between lies the **differentiable sweet spot**, where the model can be selective *and* still receive clean gradients.

Drag the logit sliders, sweep the **Temperature $\tau$**, and press **Shift `+3`** below to watch competition, shift invariance, and live self-gradients $p_i(1-p_i)$ react in real time:

<iframe class="note-explorer ml-attention-lab" title="Softmax competition and temperature lab" src="../Media/ML/attention-memory-lab.htm#softmax-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the softmax & temperature lab](../Media/ML/attention-memory-lab.htm#softmax-only)

Stacking $n_q$ query rows into $Q \in \mathbb{R}^{n_q \times d_k}$ and $n_k$ key/value rows into $K \in \mathbb{R}^{n_k \times d_k}$ and $V \in \mathbb{R}^{n_k \times d_v}$ (applying the matrix contractions covered in [NumPy Ch 11](../Tensor%20Foundations/11%20-%20Linear%20Algebra%20and%20Tensor%20Contractions.md)) gives the celebrated Transformer attention equation in one line:

$$
\boxed{\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V}
$$

*(Softmax is applied row-wise across keys for each query. Full Transformer blocks wrap this core operator with multi-head output projections $W_O$, residual connections, normalization, and feed-forward networks.)*

---

## 04. Why divide by $\sqrt{d_k}$? A drunkard's random-walk view

Every Transformer tutorial mentions dividing $Q K^\top$ by $\sqrt{d_k}$, and most wave their hands with *"to keep gradients from vanishing."* Let's actually **see** why the exponent is *specifically* $\tfrac{1}{2}$ — not $1$ (no scaling) and not $d_k$!

> [!tip] Central intuition
> Imagine a dot product not as a dry matrix operation, but as a **1D random walk** — a drunkard taking $d_k$ random steps along a number line. Random steps accumulate in **variance** ($d_k$), not typical distance; the typical displacement grows as $\sqrt{d_k}$. Divide by $\sqrt{d_k}$ to keep retrieval logits dimension-independent across head sizes.

### 1. The drunkard's walk

A dot product adds $d_k$ coordinate products:

$$
q^\top k = \sum_{i=1}^{d_k} q_i k_i
$$

Consider an idealized initialization model where all coordinates $q_i$ and $k_i$ are mutually independent with mean $0$ and variance $1$. Then each term $q_i k_i$ has:

$$
\mathbb{E}[q_i k_i] = \mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0
$$

$$
\operatorname{Var}(q_i k_i) = \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] - \bigl(\mathbb{E}[q_i]\,\mathbb{E}[k_i]\bigr)^2 = 1 \cdot 1 - 0 = 1
$$

Each product $q_i k_i$ is one random step: positive products step right, negative products step left. They mostly cancel, **but not completely**. If every unit step pointed the same way, total distance would grow linearly as $d_k$. For independent random steps, **variances add**:

$$
\operatorname{Var}(q^\top k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = \underbrace{1 + 1 + \cdots + 1}_{d_k \text{ terms}} = d_k
$$

Variance lives in squared units; taking the square root gives the typical scale (one standard deviation) of the raw dot product:

$$
\boxed{\sigma_{q^\top k} = \sqrt{d_k}}
$$

| Head dimension $d_k$ | Raw score SD ($\sqrt{d_k}$) | Scaled score SD ($\div \sqrt{d_k}$) | Over-scaled SD ($\div d_k$) |
| --- | --- | --- | --- |
| `4` | `2.00` | `1.00` | `0.500` |
| `64` | `8.00` | `1.00` | `0.125` |
| `512` | `22.63` | `1.00` | `0.044` |
| `1,024` | `32.00` | `1.00` | `0.031` |

Dividing by $\sqrt{d_k}$ cancels this variance growth cleanly:

$$
\boxed{\operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right) = \frac{\operatorname{Var}(q^\top k)}{(\sqrt{d_k})^2} = \frac{d_k}{d_k} = 1}
$$

> [!note] Assumption check (epistemic hygiene)
> This is an idealized **initialization** model, not a universal law about trained attention heads. `LayerNorm` / `RMSNorm` normalizes the input $x$, not every projected $q_i, k_i$ independently, and trained heads routinely develop correlations, self-matches, and non-unit variances (which is why some architectures also use QK-Norm or learned temperatures). Still, $1/\sqrt{d_k}$ guarantees that widening a head from $d_k=64$ to $d_k=512$ does not silently blow up initial softmax temperature.

### 2. Why not divide by $d_k$?

If you divide by the full dimension $d_k$, you over-correct:

$$
\operatorname{SD}\!\left(\frac{q^\top k}{d_k}\right) = \frac{\sqrt{d_k}}{d_k} = \frac{1}{\sqrt{d_k}}
$$

At $d_k = 512$, typical logits shrink to $\pm 0.044$. Every entry looks nearly identical to softmax, collapsing retrieval toward a flat uniform average and attenuating score sensitivity by an extra $1/\sqrt{d_k}$ factor in the chain rule.

### 3. The 6.5-billion-to-1 saturation shock & softmax Jacobian

Because softmax **exponentiates** its inputs, multiplying logits by $10$ radically concentrates retrieval even though the relative ranking did not change at all:

$$
[1,\; 0.5,\; -0.5] \;\xrightarrow{\;\mathrm{softmax}\;}\; [0.547,\; 0.331,\; 0.122]
$$

$$
[10,\; 5,\; -5] \;\xrightarrow{\;\mathrm{softmax}\;}\; [0.993,\; 0.007,\; 0.000]
$$

Now picture an **unscaled** head with $d_k = 512$. Typical random dot products at initialization differ by $\sim \sqrt{512} \approx 22.6$. Exponentiating that single standard deviation produces $e^{22.6} \approx \mathbf{6.5 \times 10^9}$ — random initialization noise locks softmax into a **6.5-billion-to-1** one-hot spike before training has even begun!

Why does that freeze query and key learning? Differentiate $p_i = \operatorname{softmax}(z)_i$ with respect to every logit $z_j$:

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j) \implies
\begin{cases}
\dfrac{\partial p_i}{\partial z_i} = p_i(1 - p_i) & \text{(self-sensitivity, max } 0.25 \text{ at } p_i = 0.5\text{)} \\[8pt]
\dfrac{\partial p_i}{\partial z_j} = -p_i p_j & (i \neq j,\text{ cross-sensitivity})
\end{cases}
$$

When one probability $p_i \to 1$ and every other $p_j \to 0$, **both** $p_i(1-p_i)$ and $-p_i p_j$ collapse toward $0$ (at $6.5\text{B}:1$, $p(1-p) \approx 10^{-10}$!). The entire softmax Jacobian vanishes, starving the gradients flowing back into $W_Q$ and $W_K$ so the head stays trapped on whichever arbitrary key won the random initialization lottery.

*(Precision note: this is a **local** gradient argument through the attention weights $\alpha$ into $W_Q, W_K$ — not a claim that all network gradients die, since value paths $W_V$, residual skip connections, and other heads still carry signal.)*

Watch all three phenomena live below: resample 8 Box-Muller drunkard's walks across $d_k = 4 \dots 1{,}024$, compare `No scaling`, `÷√dₖ`, and `÷dₖ` side by side, and track the gradient dot sliding along the $p(1-p)$ parabola:

<iframe class="note-explorer ml-attention-lab" title="Drunkard's random walk and sqrt(d_k) scaling saturation lab" src="../Media/ML/attention-memory-lab.htm#scaling-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the random walk & scaling lab](../Media/ML/attention-memory-lab.htm#scaling-only)

---

## 05. Three mathematical lenses on the exact same equation

Once you see attention from one angle, step back and view it through **three complementary lenses**. Every major research frontier in sequence modeling — from Hopfield networks to FlashAttention to Mamba/Linear Attention — lives at the intersection of these three views.

### Lens 1: Linear outer-product associative memory ($M = \sum_i v_i k_i^\top$)

Return for a moment to our pre-softmax equation, and simply **re-associate the parentheses** (since $q^\top k_i = k_i^\top q$ is a scalar):

$$
\begin{aligned}
y &= \sum_{i=1}^{n} v_i (q^\top k_i) \\
  &= \sum_{i=1}^{n} v_i k_i^\top q \\
  &= \underbrace{\left(\sum_{i=1}^{n} v_i k_i^\top\right)}_{\text{Memory matrix } M \in \mathbb{R}^{d_v \times d_k}} q
\end{aligned}
$$

$$
\boxed{M = \sum_{i=1}^{n} v_i k_i^\top, \qquad y = M q}
$$

Look at what just happened — the entire memory bank collapsed into a **single fixed-size matrix $M$**:
- **Write to memory:** Each outer product $v_i k_i^\top$ superposes a key–value association into $M$.
- **Read from memory:** Multiplying $M q$ queries every stored association in one matrix–vector product!

If the stored keys $\{k_1, \dots, k_n\}$ are **orthonormal** ($k_i^\top k_j = \delta_{ij}$), querying with an exact key retrieves its value with **zero error**:

$$
M k_j = \sum_{i=1}^{n} v_i \underbrace{(k_i^\top k_j)}_{\delta_{ij}} = v_j
$$

What is the catch? In $d_k$ dimensions, you can have at most $d_k$ mutually orthogonal keys! Once you store more memories ($n > d_k$) or use non-orthogonal keys, cross-terms $k_i^\top k_j \neq 0$ bleed into the sum and cause **retrieval interference**.

Standard **softmax attention** refuses to collapse into a fixed query-independent matrix $M$ because $\alpha_i(q)$ depends *nonlinearly* on $q$ and all keys simultaneously — paying $O(n^2 d)$ compute (and an $O(n)$ KV-cache) to suppress cross-term interference sharply even when $n \gg d_k$.

### Lens 2: A data-dependent linear operator ($Y = A(X)\, X W_V$)

In a standard MLP layer $Y = X W$, the weight matrix $W$ is **frozen** after training — every input passes through the exact same mixing matrix.

In self-attention, write $A(X) = \operatorname{softmax}(X W_Q W_K^\top X^\top / \sqrt{d_k}) \in \mathbb{R}^{n \times n}$. Then:

$$
Y = A(X)\,(X W_V)
$$

Attention is a **dynamic, input-synthesized mixing matrix**: at inference time, the input tokens themselves *construct* the routing graph $A(X)$ on the fly! That is why a single set of frozen Transformer weights can parse code on one prompt, resolve pronouns on the next, and execute in-context learning without changing a single parameter.

### Lens 3: A Nadaraya–Watson kernel smoother

In classical nonparametric statistics, to estimate an unknown function $v(q)$ from observed pairs $\{(k_i, v_i)\}$, the **Nadaraya–Watson kernel estimator** takes a similarity-weighted average using a positive kernel $\kappa(q, k_i)$:

$$
\hat{v}(q) = \frac{\sum_{i=1}^{n} \kappa(q, k_i)\, v_i}{\sum_{j=1}^{n} \kappa(q, k_j)}
$$

Plug in the exponential kernel $\kappa(q, k) = \exp(q^\top k / \sqrt{d_k})$ and you recover **scaled dot-product softmax attention identically**! This also reveals the exact bridge to **Linear Attention** (explored further in Stage I, Chapter 04): if you approximate $\kappa(q, k) \approx \phi(q)^\top \phi(k)$ using a positive feature map $\phi$, you can re-associate the sum back into the fixed-size associative matrix $M = \sum_i v_i \phi(k_i)^\top$, slashing complexity from $O(n^2 d)$ to $O(n d^2)$ at the cost of fixed memory capacity.

---

## 06. Multi-head attention & learned geometry

So far we have built a **single** attention head. Now ask a classic Veritasium-style design question:

> Suppose your model width is $d_{\mathrm{model}} = 512$. Why do Transformers split that width into **$h = 8$ separate heads of $d_k = 64$**, rather than using **one giant head of $d_k = 512$**?

Notice that the parameter count is **identical** ($W_Q, W_K, W_V, W_O$ are all $512 \times 512$, totaling $4 d_{\mathrm{model}}^2$ parameters) and the matrix-multiply FLOPs are virtually identical! So why split?

Because a single softmax outputs **one single probability distribution** per query token. Consider the sentence:

> *Alice gave Bob a book. **He** read it.*

When processing the token **read**, the model simultaneously needs to retrieve *multiple* kinds of information:
- **Coreference / subject:** Who is doing the reading? (*He* $\to$ *Bob*)
- **Direct object:** What is being read? (*it* $\to$ *book*)
- **Tense & clause structure:** What preceded this verb? (*gave*, punctuation)

If one giant head tries to attend to *Bob*, *book*, and *gave* at the same time, it must blur all three into a single average! Splitting into $h$ parallel heads gives the model **$h$ independent low-rank subspaces** $(W_Q^{(r)}, W_K^{(r)}, W_V^{(r)})$ for $r = 1, \dots, h$:

$$
\operatorname{head}_r = \operatorname{Attention}\!\left(X W_Q^{(r)},\; X W_K^{(r)},\; X W_V^{(r)}\right) \in \mathbb{R}^{n \times d_v}
$$

$$
\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\, W_O
$$

Each head runs its own private softmax over its own learned $d_k$-dimensional question — one head can sharpen onto $(W_Q x_{\text{He}})^\top (W_K x_{\text{Bob}})$ to resolve a pronoun, while a sibling head tracks syntax — and the output projection $W_O$ weaves all $h$ retrieved payloads back into the shared $d_{\mathrm{model}}$ residual stream. *(Note: pronoun resolution is an illustrative possible specialization, not a guarantee that any single head in a trained network maps cleanly to one linguistic rule.)*

![Linear outer-product associative memory versus softmax convex-hull attention and multi-head parallel subspace factorization.](../Media/ML/attention-memory-and-subspaces.svg)

Putting the learned geometry side by side with a software hash table shows why the analogy illuminates *and* where it ends:

| Dimension | Traditional hashmap | Transformer attention |
| --- | --- | --- |
| **Keys** | Explicit, hand-designed keys | Learned, contextualized key projections $W_K x$ |
| **Matching rule** | Exact equality (`==`) | Continuous asymmetric bilinear score $x_q^\top W_Q^\top W_K x_k$ |
| **Index function** | Fixed hash function | Learned subspace geometry optimized via gradients |
| **Retrieved output** | Single discrete slot (`argmax`) | Convex blend $\sum_i \alpha_i v_i$ across parallel heads |
| **Cost & limits** | $O(1)$ lookup with collision resolution | Evaluates all accessible keys ($O(n^2)$ dense); no discrete hashing |

---

## 07. The hidden blind spot: permutation equivariance

Pause for a surprising sanity check. Look back at the full attention equation:

$$
y_i = \sum_{j=1}^{n} \operatorname{softmax}_j\!\left(\frac{q_i^\top k_j}{\sqrt{d_k}}\right) v_j
$$

Search that formula for the token index $i$ or $j$ anywhere *inside* the math. **It is not there.** Addition is commutative!

That exposes a profound geometric property: **pure unmasked self-attention is permutation-equivariant.** If you shuffle the input rows by any permutation matrix $P$:

$$
\operatorname{Attention}(P X) = P\,\operatorname{Attention}(X)
$$

Feed `"Dog bites man"` and `"Man bites dog"` into a raw attention layer with no masks and no positional encodings, and the vector computed for `"bites"` is **bit-for-bit identical** in both sentences — attention treats the sequence as an **unordered set**, completely blind to word order!

This single symmetry forces two essential mechanisms into every real Transformer:

1. **Causal masking (autoregressive arrow of time):** During next-token generation, position $i$ must never peek at future tokens $j > i$. We enforce this by adding a mask $M_{ij} = -\infty$ for $j > i$ **before** softmax. Because $e^{-\infty} = 0$, future weights become *exact* zeros while the remaining past weights still sum cleanly to $1.0$. *(Setting logits to $0$ instead of $-\infty$ is a classic bug: $e^0 = 1$, which gives future tokens substantial nonzero weight!)*
2. **Positional geometry:** To tell `"Dog bites man"` apart from `"Man bites dog"`, we must inject position into the geometry — either by adding sinusoidal signals to embeddings or, in modern LLMs (Llama, Qwen, Mistral), by **rotating** $q_m$ and $k_n$ in 2D planes using **Rotary Position Embeddings (RoPE)** so that $q_m^\top k_n$ depends purely on relative distance $m - n$.

![Permutation equivariance of unmasked attention on Dog bites man versus Man bites dog and pre-softmax minus-infinity causal masking.](../Media/ML/attention-symmetry-and-masking.svg)

> [!tip] Ready for the production PyTorch implementation?
> Once you feel the geometry here, jump to [**PyTorch Foundations · Ch 11: Attention Internals — RoPE, GQA, and Compact KV-Caching**](../PyTorch%20Foundations/11%20-%20Attention%20Internals%20-%20RoPE,%20GQA,%20and%20Compact%20KV-Caching.md) to build half-split RoPE, Grouped-Query Attention, and offset-aware KV-caches from scratch, and [**Ch 12: Online Softmax and Tiled FlashAttention**](../PyTorch%20Foundations/12%20-%20Online%20Softmax%20and%20Tiled%20FlashAttention.md) to see how GPUs compute exact softmax attention without ever materializing the $n \times n$ matrix in HBM.

Test every idea from Sections 06–07 interactively below: switch between the **Raw $XX^\top$ Identity Trap**, **Head 1 (Coreference)**, and **Head 2 (Action/Syntax)** on `"Alice gave Bob a book . He read"`, toggle the **Causal Mask ($-\infty$)**, and hit **Shuffle Word Order** to watch permutation equivariance happen before your eyes:

<iframe class="note-explorer ml-attention-lab" title="Multi-head attention, permutation equivariance, and causal mask sandbox" src="../Media/ML/attention-memory-lab.htm#sentence-only" loading="lazy" sandbox="allow-scripts allow-same-origin"></iframe>

[Open the multi-head & causal mask sandbox](../Media/ML/attention-memory-lab.htm#sentence-only)

---

## Verify the math in NumPy

Don't take any theorem on faith — unfold the 25-line standalone NumPy script below to empirically verify (1) the random-walk variance law $\operatorname{Var}(q^\top k) = d_k$, (2) exact outer-product recall $M k_j = v_j$ vs. non-orthogonal interference, and (3) exact permutation equivariance $\operatorname{Attn}(PX) = P\operatorname{Attn}(X)$.

> [!example]- Unfold: Verify all three mathematical theorems in 25 lines of NumPy
> ```python
> import numpy as np
>
> rng = np.random.default_rng(42)
>
> # 1. Drunkard's Walk Law: Var(q · k) == d_k, Var(q · k / sqrt(d_k)) == 1
> for d_k in (64, 512):
>     q, k = rng.standard_normal((20_000, d_k)), rng.standard_normal((20_000, d_k))
>     raw = np.sum(q * k, axis=-1)
>     scaled = raw / np.sqrt(d_k)
>     print(f"d_k={d_k:3d} | raw SD={raw.std():.2f} (theory {np.sqrt(d_k):.2f}) | scaled SD={scaled.std():.2f}")
>
> # 2. Outer-Product Memory M = sum(v_i k_i^T): exact recall for orthonormal keys vs interference
> Q_ortho, _ = np.linalg.qr(rng.standard_normal((4, 4)))  # 4 orthonormal keys in R^4
> V = rng.standard_normal((4, 6))                         # 4 values in R^6 (d_v != d_k!)
> M_ortho = V.T @ Q_ortho                                 # sum_i v_i k_i^T, shape (6, 4)
> err_ortho = np.max(np.abs(M_ortho @ Q_ortho[2] - V[2]))
>
> K_corr = Q_ortho + 0.4 * Q_ortho[0:1]                   # correlated (non-orthogonal) keys
> M_corr = V.T @ K_corr
> err_corr = np.max(np.abs(M_corr @ K_corr[2] - V[2]))
> print(f"Orthonormal recall error: {err_ortho:.2e} | Correlated interference error: {err_corr:.2f}")
>
> # 3. Permutation Equivariance: Attn(P @ X) == P @ Attn(X) ("Dog bites man" vs "Man bites dog")
> def self_attn(X, Wq, Wk, Wv):
>     Q, K, V_ = X @ Wq, X @ Wk, X @ Wv
>     scores = (Q @ K.T) / np.sqrt(Q.shape[-1])
>     weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
>     weights /= weights.sum(axis=-1, keepdims=True)
>     return weights @ V_
>
> X = rng.standard_normal((3, 8))                         # 3 tokens: [Dog, bites, man]
> Wq, Wk, Wv = [rng.standard_normal((8, 4)) for _ in range(3)]
> perm = np.array([2, 1, 0])                              # [man, bites, Dog]
> diff = np.max(np.abs(self_attn(X[perm], Wq, Wk, Wv) - self_attn(X, Wq, Wk, Wv)[perm]))
> print(f"Permutation equivariance max diff: {diff:.2e}")
> assert err_ortho < 1e-12 and err_corr > 0.5 and diff < 1e-12
> ```

---

## Check your understanding

Predict each answer before unfolding the reveal.

> [!question] Exercise 1 — Random-walk scaling under head widening
> If a Transformer head's key dimension grows from $d_k = 64$ to $d_k = 256$, what happens to the typical raw dot-product scale under the independent unit-variance initialization model — and what happens after dividing by $\sqrt{d_k}$?

> [!example]- Reveal answer
> The raw standard deviation **doubles** from $\sqrt{64} = 8$ to $\sqrt{256} = 16$ (variance quadruples from $64$ to $256$). Dividing by $\sqrt{d_k}$ keeps the scaled standard deviation pinned at **$1.0$** regardless of head dimension.

> [!question] Exercise 2 — Why unscaled logits starve learning vs. why dividing by $d_k$ is too strong
> Contrast the failure mode of **no scaling** against **dividing by $d_k$** when $d_k = 512$.

> [!example]- Reveal answer
> - **No scaling ($\sigma = \sqrt{512} \approx 22.6$):** Exponential gaps ($e^{22.6} \approx 6.5 \times 10^9$) saturate softmax into a near one-hot spike where $p_i(1-p_i) \approx 0$ and $-p_i p_j \approx 0$, starving gradients back into $W_Q$ and $W_K$ at initialization.
> - **Dividing by $d_k$ ($\sigma = 1/\sqrt{512} \approx 0.044$):** Logits collapse tightly around zero, making initial weights nearly uniform (unselective) and shrinking score-to-weight sensitivity via an extra $1/\sqrt{d_k}$ chain-rule factor.

> [!question] Exercise 3 — Identical scores and key–value dimension mismatch
> 1. What does softmax attention return if every unmasked key receives the **exact same** scaled score $c$?
> 2. Why is it completely valid for $k \in \mathbb{R}^{64}$ and $v \in \mathbb{R}^{256}$ to have different dimensions?

> [!example]- Reveal answer
> 1. Every unmasked key gets equal weight $\alpha_i = 1/n$, so the output is the **arithmetic mean** $\frac{1}{n}\sum_i v_i$ (the centroid of the convex hull).
> 2. Because $k$ is only dotted with $q \in \mathbb{R}^{64}$ to produce a **scalar** weight $\alpha_i$, and that scalar can multiply a value vector $v$ of any dimension $d_v$. Keys and values share an *association*, not a vector space.

> [!question] Exercise 4 — Linear matrix memory vs. softmax attention
> Why can the raw linear operator $y = \sum_i v_i (q^\top k_i)$ be collapsed into a single fixed matrix $M = \sum_i v_i k_i^\top$ ($y = M q$), whereas standard softmax attention cannot?

> [!example]- Reveal answer
> Because raw retrieval is **linear in $q$**, allowing us to factor $q$ outside the sum. Softmax weights $\alpha_i(q) = \exp(q^\top k_i/\sqrt{d_k}) / \sum_j \exp(q^\top k_j/\sqrt{d_k})$ depend **nonlinearly** on $q$ and all keys jointly, so there is no fixed query-independent matrix $M$ that reproduces $\sum_i \alpha_i(q) v_i$ for arbitrary queries.

> [!question] Exercise 5 — Why not raw $X X^\top X$?
> Give two concrete geometric reasons why using $q = k = v = x$ (dropping $W_Q, W_K, W_V$) cripples self-attention.

> [!example]- Reveal answer
> 1. **Self-similarity & forced symmetry:** $x_i^\top x_i = \|x_i\|^2$ tends to dominate so every token copies itself, and $x_i^\top x_j = x_j^\top x_i$ forbids asymmetric directional matching (such as *pronoun $\to$ antecedent*).
> 2. **Coupled address & payload:** The features that identify *when* a token should be matched (key) are conflated with the information it should *write* when retrieved (value). Separate $W_Q, W_K, W_V$ decouple the asymmetric **QK routing circuit** ($W_Q^\top W_K$) from the **OV payload circuit**.

> [!question] Exercise 6 — Multi-head subspaces vs. one giant head
> Both an 8-head attention layer ($d_k = 64$) and a 1-head layer ($d_k = 512$) on $d_{\mathrm{model}} = 512$ have the **same parameter count** ($4 d_{\mathrm{model}}^2$). What can the 8-head layer represent in a single forward pass that the 1-head layer cannot?

> [!example]- Reveal answer
> **Eight independent, simultaneous probability distributions** per query token. A single head produces only one softmax distribution, forcing unrelated cues (coreference, syntax, local context) to compete and blur together; 8 heads project into 8 low-rank subspaces, retrieve sharply along 8 distinct criteria in parallel, and recombine via $W_O$.

> [!question] Exercise 7 — The $0$ vs. $-\infty$ causal mask trap & word-order blindness
> 1. If you remove positional encodings and causal masks, how do the attention outputs of `"Dog bites man"` and `"Man bites dog"` compare?
> 2. To block future tokens in causal attention, a teammate zeroes out the upper triangle of $QK^\top/\sqrt{d_k}$ (`scores[future] = 0.0`) before softmax. What goes wrong?

> [!example]- Reveal answer
> 1. They contain the **exact same three output vectors**, just permuted in row order — because unmasked attention is **permutation-equivariant** (a set operator).
> 2. Because $e^0 = 1 \neq 0$, zeroing future logits gives every future token a **positive** attention weight (potentially *larger* than past tokens with negative dot products!). You must set masked logits to **$-\infty$** before softmax so $e^{-\infty} = 0$ exactly.

---

## Key takeaways

> [!summary] Mental model capsule
> - **Differentiable memory:** Attention softens discrete hashmap lookup (`argmax`, zero gradient) into smooth retrieval built from $y = v(q^\top k) \to \sum_i \alpha_i v_i$.
> - **Decoupled geometry:** $(W_Q, W_K, W_V)$ separate an asymmetric **QK routing circuit** ($x_q^\top W_Q^\top W_K x_k$, sharing $d_k$) from an independent **OV payload circuit** ($d_v$ arbitrary).
> - **Convex hull & temperature:** Softmax traps $y$ inside the convex hull of $\{v_i\}$, is shift-invariant, and smoothly interpolates between uniform mean ($\tau \to \infty$) and hard `argmax` ($\tau \to 0^+$).
> - **Drunkard's walk proof of $1/\sqrt{d_k}$:** Summing $d_k$ independent unit-variance products yields $\operatorname{Var}(q^\top k) = d_k$ ($\sigma = \sqrt{d_k}$). Dividing by $\sqrt{d_k}$ prevents $e^{\sqrt{d_k}}$ saturation and vanishing softmax Jacobians $p_i(\delta_{ij} - p_j)$ without flattening logits like $\div d_k$.
> - **Three lenses, one operator:** Attention is simultaneously a nonlinear **associative memory** (generalizing $M = \sum v_i k_i^\top$), a **data-dependent mixing matrix** $A(X)$, and a **Nadaraya–Watson kernel smoother**.
> - **Subspaces & symmetry:** Multi-head attention runs $h$ independent queries in parallel subspaces; pure attention is **permutation-equivariant**, forcing causal masking ($-\infty$ pre-softmax) and positional geometry (like RoPE).

---

[↑ ML Foundations Roadmap](index.md)
