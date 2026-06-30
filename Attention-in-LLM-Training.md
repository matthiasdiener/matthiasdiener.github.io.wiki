# Attention in LLM Training

## Attention in LLM Training: From GEMMs to FlashAttention, Fused Kernels, and RoPE

This page explains the attention stack used in modern LLM training, assuming only
familiarity with GEMM operations. The goal is to connect the mathematical definition
of attention to the kernels, memory layouts, numerical tricks, and training-time
implementation choices that make it practical at scale.

The central idea: attention is mostly a sequence of matrix multiplications plus a
row-wise softmax. The hard part is not the GEMMs themselves, but the size of the
intermediate attention matrix, the numerical behavior of softmax, and the need to
move as little data as possible between HBM and on-chip memory.

Based on:

- "Attention Is All You Need" [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- "FlashAttention-2" [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)
- "RoFormer: Enhanced Transformer with Rotary Position Embedding" [https://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)
- "Grouped-Query Attention" [https://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)

Main implementations and references:

- [https://github.com/Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- [https://github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine)
- [https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/flash_attn](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/flash_attn)
- [https://github.com/ROCm/aotriton](https://github.com/ROCm/aotriton)
- [https://github.com/triton-lang/triton](https://github.com/triton-lang/triton)

## First Concepts: Tokens, Batches, Sequences, and Activations

Before attention, text has already been converted into token IDs and then into vectors.
A token is a discrete item from the model vocabulary. It may correspond to a word,
part of a word, punctuation, whitespace, or a special marker such as beginning-of-text.

A sequence is an ordered list of tokens processed together:

```text
sequence = [token_0, token_1, token_2, ..., token_{S-1}]
```

The sequence length is usually written as `S`. If `S = 2048`, each training example
contains 2048 token positions.

A token position is the index of a token inside the sequence. Position `0` is the
first token, position `1` is the next token, and so on up to position `S-1`. Attention
usually asks, for every query position `i`, which key/value positions `j` should be
read from.

A batch is a group of sequences processed in one training step. Batch size is usually
written as `B`.

```text
B = number of sequences in the batch
S = number of token positions in each sequence
```

For example, `B = 4` and `S = 2048` means the model processes:

```text
4 sequences * 2048 tokens/sequence = 8192 token positions
```

At each layer, every token position is represented by a vector of length `H`, called
the hidden size. The collection of these vectors is the activation tensor.

```text
X: [B, S, H]

B = batch dimension
S = sequence/time dimension
H = hidden/vector dimension
```

One entry `X[b, s, :]` is the current activation vector for token position `s` in
batch element `b`.

Attention also splits the hidden vector into heads. A head is one independent
attention subspace. If the model has `N_h` heads, each head usually works on a smaller
vector of length `D`, where `H = N_h * D`.

```text
X before attention heads: [B, S, H]
Q/K/V after head split:   [B, N_h, S, D]

N_h = number of attention heads
D   = dimension per head
```

So an entry like `Q[b, h, s, :]` means: batch element `b`, attention head `h`, token
position `s`, and all `D` channels for that head.

Example:

```text
B = 2
S = 4
H = 8

X has shape [2, 4, 8]

X[0, 0, :] = 8 numbers for token 0 of sequence 0
X[0, 1, :] = 8 numbers for token 1 of sequence 0
X[1, 3, :] = 8 numbers for token 3 of sequence 1
```

The word activation simply means an intermediate value produced by the model during
the forward pass. Activations are saved or recomputed during training so gradients can
be calculated in the backward pass.

## First Concepts: Projections

A projection is a learned linear transformation. In GEMM terms, it is just a matrix
multiplication between an activation matrix and a learned weight matrix.

If we temporarily flatten batch and sequence together:

```text
X_flat: [B*S, H]
W:      [H, H_out]
Y:      [B*S, H_out]

Y = X_flat @ W
```

Then `Y` can be reshaped back to `[B, S, H_out]`.

Attention uses projections to make three different views of the same input activation:

<p><strong>Q</strong> = X &times; W<sub>Q</sub></p>
<p><strong>K</strong> = X &times; W<sub>K</sub></p>
<p><strong>V</strong> = X &times; W<sub>V</sub></p>

In ASCII notation, the same equations are:

```text
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
```

The `@` symbol means matrix multiplication. The matrices `W_Q`, `W_K`, and `W_V` are
learned during training, just like other neural-network weights.

Why three projections? The model benefits from separating three roles:

- `Q` asks a matching question for each token position
- `K` describes what each token position can be matched against
- `V` contains the information that will be mixed into the output

This separation lets the model learn one representation for matching and another
representation for content retrieval.

## First Concepts: Queries, Keys, Values, and Scores

For each token, attention creates:

- Query vector `q`: what this token is looking for
- Key vector `k`: what this token offers as a match target
- Value vector `v`: what this token contributes if it is attended to

The score between one query and one key is a dot product:

<p><strong>score</strong>(i, j) = q<sub>i</sub> &middot; k<sub>j</sub></p>

Where:

- `i` is the query token position
- `j` is the key token position
- A larger score means token `i` considers token `j` more relevant

For all query positions and all key positions, the scores are computed by a GEMM:

<p><strong>scores</strong> = Q &times; K<sup>T</sup></p>

ASCII notation:

```text
scores = Q @ K.T
```

For one head with `S` tokens and head dimension `D`:

```text
Q:      [S, D]
K:      [S, D]
K.T:    [D, S]
scores: [S, S]
```

Each row of the score matrix answers one question:

```text
scores[i, :] = how much token i wants to attend to every token j
```

Scores are also called attention logits. Logit means "the number before softmax".
Scores are not probabilities yet. They can be negative, positive, large, small, or
masked out.

## First Concepts: Softmax

Softmax converts a row of scores into a row of probabilities.

For one row:

```text
scores = [2.0, 1.0, -1.0]
```

Softmax produces nonnegative values that sum to 1:

```text
softmax(scores) ~= [0.705, 0.259, 0.035]
```

The largest score gets the largest probability, but the other positions can still
receive some attention.

Formula:

$$
\mathrm{softmax}(x_i) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}
$$

In attention, softmax is applied row by row:

<p><strong>P</strong> = softmax(scores)</p>

```text
P[i, j] = probability that query token i attends to key/value token j
```

After softmax, each row of `P` sums to 1. The final attention output is a weighted
sum of value vectors:

<p><strong>O</strong> = P &times; V</p>

ASCII notation:

```text
O = P @ V
```

So attention can be read as:

```text
1. Make Q, K, V from X using learned projection GEMMs.
2. Compare Q to K to get scores.
3. Use softmax to turn scores into probabilities.
4. Use those probabilities to average/mix V.
```

## First Concepts: Heads

A head is one independent attention subspace. Instead of doing one attention operation
over the full hidden size `H`, the model splits the hidden dimension into multiple
smaller chunks.

```text
H = N_h * D

N_h = number of attention heads
D   = dimension per head
```

Example:

```text
H = 4096
N_h = 32
D = 128

4096 = 32 * 128
```

Each head gets its own `Q`, `K`, and `V` vectors of length `D`. The heads run attention
in parallel, then their outputs are concatenated back into a vector of length `H`.

Why heads help:

- Different heads can learn different relationship patterns
- One head may track local syntax, another may track long-range references, another
   may track formatting or delimiter structure
- Smaller per-head dot products are easier to scale and optimize
- Heads map naturally to GPU parallelism

The output projection after attention mixes information across heads, so the heads do
not remain isolated forever.

## Motivation: Why Attention Is Expensive

A Transformer block contains several compute-heavy pieces:

- Linear projections that produce queries, keys, and values: GEMMs
- Attention score computation: GEMM
- Softmax over attention scores: row-wise reduction and normalization
- Attention-value multiplication: GEMM
- Output projection: GEMM
- MLP/feed-forward layers: GEMMs

The attention-specific bottleneck is the score matrix.

For a batch of sequences:

- Batch size: `B`
- Sequence length: `S`
- Hidden size: `H`
- Number of query heads: `N_h`
- Per-head dimension: `D = H / N_h`

For each head, attention forms an `S x S` matrix:

```text
scores = Q K^T

Q:      [S, D]
K:      [S, D]
K^T:    [D, S]
scores: [S, S]
```

That `S x S` matrix grows quadratically with sequence length.

| Sequence length `S` | Scores per head | FP16/BF16 storage per head |
|---:|---:|---:|
| 2,048 | 4.2M | 8 MiB |
| 8,192 | 67.1M | 128 MiB |
| 32,768 | 1.07B | 2 GiB |
| 128,000 | 16.4B | 32 GiB |

This is per head before accounting for batch size, layers, gradients, dropout masks,
and optimizer state. Long-context LLM training is therefore dominated by attention's
memory traffic unless the implementation avoids materializing the full score matrix.

## Attention Dataflow Overview

A standard self-attention layer starts from an input activation tensor `X`:

```text
X: [B, S, H]
```

It applies learned projection matrices:

<p><strong>Q</strong> = X &times; W<sub>Q</sub></p>
<p><strong>K</strong> = X &times; W<sub>K</sub></p>
<p><strong>V</strong> = X &times; W<sub>V</sub></p>

ASCII fallback:

```text
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
```

Then per attention head:

<p><strong>P</strong> = softmax((Q &times; K<sup>T</sup>) / sqrt(D) + mask)</p>
<p><strong>O</strong> = P &times; V</p>

ASCII fallback:

```text
P = softmax((Q @ K.T) / sqrt(D) + mask)
O = P @ V
```

Finally all heads are concatenated and projected:

<p><strong>Y</strong> = concat(O<sub>0</sub>, O<sub>1</sub>, ..., O<sub>N_h-1</sub>) &times; W<sub>O</sub></p>

ASCII fallback:

```text
Y = concat(O_0, O_1, ..., O_{N_h-1}) @ W_O
```

Diagram:

```mermaid
flowchart LR
    X[Input X<br/>B x S x H] --> QKV[QKV projection GEMM]
    QKV --> Q[Q<br/>B x heads x S x D]
    QKV --> K[K<br/>B x kv_heads x S x D]
    QKV --> V[V<br/>B x kv_heads x S x D]
    Q --> RoPEQ[Position transform<br/>often RoPE]
    K --> RoPEK[Position transform<br/>often RoPE]
    RoPEQ --> Scores[Q K^T GEMM<br/>B x heads x S x S]
    RoPEK --> Scores
    Scores --> Mask[Add mask / bias]
    Mask --> Softmax[Row-wise softmax]
    Softmax --> PV[P V GEMM]
    V --> PV
    PV --> OutProj[Output projection GEMM]
    OutProj --> Y[Output Y<br/>B x S x H]
```

Key point: the two attention GEMMs are not ordinary isolated GEMMs. They are wrapped
around softmax, masking, dropout, positional transforms, and backward-pass state.
Efficient kernels fuse these pieces to reduce memory traffic.

## Tensor Shapes and Notation

Most LLM implementations reshape `X` into separate heads before attention.

Common shapes:

| Tensor | Logical shape | Meaning |
|---|---|---|
| `X` | `[B, S, H]` | Input activations |
| `W_Q` | `[H, N_h * D]` | Query projection weights |
| `W_K` | `[H, N_kv * D]` | Key projection weights |
| `W_V` | `[H, N_kv * D]` | Value projection weights |
| `Q` | `[B, N_h, S, D]` | Query vectors |
| `K` | `[B, N_kv, S, D]` | Key vectors |
| `V` | `[B, N_kv, S, D]` | Value vectors |
| `scores` | `[B, N_h, S_q, S_k]` | Raw attention logits |
| `P` | `[B, N_h, S_q, S_k]` | Softmax probabilities |
| `O` | `[B, N_h, S_q, D]` | Per-head outputs |

For self-attention during training, usually `S_q = S_k = S`. For inference with a
KV cache, `S_q` may be small while `S_k` grows with generated length.

Terminology:

- `Q` = query: what each token is looking for
- `K` = key: what each token offers for matching
- `V` = value: information retrieved after matching
- `D` = per-head dimension, commonly 64, 80, 96, 128, or 256
- `N_h` = number of query heads
- `N_kv` = number of key/value heads

## Scaled Dot-Product Attention

For one batch item and one head:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{D}} + M\right)V
$$

Where:

- $Q \in \mathbb{R}^{S_q \times D}$
- $K \in \mathbb{R}^{S_k \times D}$
- $V \in \mathbb{R}^{S_k \times D}$
- $M \in \mathbb{R}^{S_q \times S_k}$ is an additive mask or bias

The scale factor $1 / \sqrt{D}$ keeps dot products from growing too large as `D`
increases. Without the scale, softmax often saturates early in training: one logit
dominates, probabilities become nearly one-hot, and gradients through softmax shrink.

Procedure:

1. Compute raw logits:

   $$
   S = QK^T
   $$

2. Apply scaling:

   $$
   S' = S / \sqrt{D}
   $$

3. Add mask or bias:

   $$
   L = S' + M
   $$

4. Apply row-wise softmax:

   $$
   P_{ij} = \frac{\exp(L_{ij})}{\sum_k \exp(L_{ik})}
   $$

5. Multiply by values:

   $$
   O = PV
   $$

## A Tiny Worked Example

Assume a single head with `S = 3`, `D = 2`:

```text
Q = | 1  0 |
    | 0  1 |
    | 1  1 |

K = | 1  0 |
    | 1  1 |
    | 0  1 |

V = | 10  0 |
    |  0 10 |
    | 10 10 |
```

The score GEMM is:

```text
Q K^T = | 1  1  0 |
        | 0  1  1 |
        | 1  2  1 |
```

With scale $1/\sqrt{2}$:

```text
scaled scores ~= | 0.707  0.707  0.000 |
                 | 0.000  0.707  0.707 |
                 | 0.707  1.414  0.707 |
```

Softmax turns each row into a probability distribution. The final output is a
weighted average of rows of `V`. If the first token attends equally to token 1 and
token 2, its output is roughly a mix of `V[0]` and `V[1]`.

This is all attention is at the math level: a similarity GEMM, row-wise
normalization, and a weighted-sum GEMM.

## Why Softmax Needs Special Numerical Handling

Softmax is numerically unstable if implemented directly:

$$
\mathrm{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

If any $x_i$ is large, $e^{x_i}$ can overflow. The standard stable form subtracts
the row maximum:

$$
m = \max_j x_j
$$

$$
\mathrm{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}
$$

Because subtracting a constant from every element in a row does not change the
softmax result.

In attention kernels, each row needs:

- Row maximum `m`
- Row sum of exponentials `l`
- Output accumulator `O`

FlashAttention uses these quantities in a streaming way, updating them block by
block without storing the full `S x S` score matrix.

## Masking and Biases

Attention masks are usually additive masks applied before softmax.

Common masks:

| Mask type | Used in | Effect |
|---|---|---|
| Causal mask | Decoder-only LLMs | Token `i` cannot attend to future tokens `j > i` |
| Padding mask | Variable-length batches | Padding tokens receive probability zero |
| Sliding-window mask | Long-context models | Token attends only to nearby tokens |
| Prefix/document mask | Packed training | Prevents attention across document boundaries |
| ALiBi / relative bias | Positional method | Adds distance-dependent bias to logits |

Causal mask for `S = 5`:

```text
Allowed entries are x, masked entries are -inf before softmax:

      K0  K1  K2  K3  K4
Q0    x  -inf -inf -inf -inf
Q1    x    x  -inf -inf -inf
Q2    x    x    x  -inf -inf
Q3    x    x    x    x  -inf
Q4    x    x    x    x    x
```

Important implementation detail: kernels generally do not literally write `-inf`
into a full matrix. They test whether a tile position is masked and skip or overwrite
those logits before the softmax update.

## Multi-Head Attention

Multi-head attention runs several smaller attentions in parallel.

Instead of one large head of dimension `H`, it uses `N_h` heads of dimension `D`:

```text
H = N_h * D
```

For each head `h`:

$$
O_h = \mathrm{softmax}\left(\frac{Q_hK_h^T}{\sqrt{D}} + M\right)V_h
$$

Then concatenate and project:

$$
Y = [O_0, O_1, ..., O_{N_h-1}] W_O
$$

Why multiple heads?

- Different heads can specialize in different token relationships
- Smaller `D` keeps per-head softmax logits numerically manageable
- Parallel heads map naturally to GPU work decomposition
- The output projection mixes information across heads

However, heads are not free. The attention score memory scales with `B * N_h * S^2`.
That is why GQA and MQA reduce the number of key/value heads.

## MHA, MQA, and GQA

Modern LLMs often distinguish query heads from key/value heads.

| Variant | Query heads | Key/value heads | Main benefit | Trade-off |
|---|---:|---:|---|---|
| MHA | `N_h` | `N_h` | Maximum per-head flexibility | Largest K/V memory and bandwidth |
| MQA | `N_h` | 1 | Smallest KV cache and K/V bandwidth | Can reduce quality for large models |
| GQA | `N_h` | `N_kv`, where `1 < N_kv < N_h` | Good quality/performance balance | Some heads share K/V |

In grouped-query attention, multiple query heads share one key head and one value head.

Example: `N_h = 32`, `N_kv = 8`:

```text
Q heads:   Q0 Q1 Q2 Q3 | Q4 Q5 Q6 Q7 | ... | Q28 Q29 Q30 Q31
K/V heads: K0 V0       | K1 V1       | ... | K7  V7
```

Each group of 4 query heads attends to the same K/V head.

Impact:

- Training compute for `QK^T` and `PV` remains proportional to query heads
- K/V projection output size drops from `2 * N_h * D` to `2 * N_kv * D`
- Inference KV cache size drops by `N_h / N_kv`
- Memory bandwidth for reading cached K/V drops by the same factor

GQA is especially important for inference, but it is baked into the training graph
because the model must learn with shared K/V heads.

## Projection GEMMs and QKV Fusion

The Q, K, and V projections are often implemented as one fused GEMM:

```text
QKV = X W_QKV
```

Where:

```text
W_QKV: [H, (N_h + 2 * N_kv) * D]
QKV:   [B, S, (N_h + 2 * N_kv) * D]
```

This single GEMM is usually faster than three separate GEMMs because it improves
launch overhead, input reuse, and library autotuning opportunities.

For MHA:

```text
W_QKV columns = 3 * H
```

For GQA:

```text
W_QKV columns = (N_h + 2 * N_kv) * D
```

Example with `H = 4096`, `N_h = 32`, `D = 128`, `N_kv = 8`:

```text
MHA QKV columns = (32 + 2*32) * 128 = 12288
GQA QKV columns = (32 + 2*8)  * 128 =  6144
```

GQA halves the QKV projection output width in this example.

## Position Information: Why Attention Needs It

Plain attention is permutation-equivariant. If token embeddings are shuffled and no
position signal is provided, attention has no inherent way to know token order.

Position information can be introduced in several ways:

| Method | Where applied | Common in LLMs? | Notes |
|---|---|---|---|
| Learned absolute embeddings | Added to token embeddings | Older models | Fixed maximum sequence length |
| Sinusoidal embeddings | Added to token embeddings | Original Transformer | Extrapolates better than learned absolute embeddings |
| Relative position bias | Added to attention logits | Some encoder/decoder models | Directly biases pairwise positions |
| ALiBi | Added to attention logits | Some long-context models | Linear distance penalty, extrapolates well |
| RoPE | Applied to Q and K | Very common | Encodes relative position through rotations |

Modern decoder-only LLMs commonly use RoPE or a RoPE variant.

## RoPE: Rotary Position Embedding

RoPE applies a position-dependent rotation to query and key vectors before the
`QK^T` GEMM. It does not modify values.

Split each head vector into pairs:

```text
q = [q0, q1, q2, q3, ..., q_{D-2}, q_{D-1}]
```

For each pair `(q_{2i}, q_{2i+1})`, apply a 2D rotation based on token position `p`
and frequency `theta_i`:

$$
\begin{bmatrix}
q'_{2i} \\
q'_{2i+1}
\end{bmatrix}
=
\begin{bmatrix}
\cos(p\theta_i) & -\sin(p\theta_i) \\
\sin(p\theta_i) & \cos(p\theta_i)
\end{bmatrix}
\begin{bmatrix}
q_{2i} \\
q_{2i+1}
\end{bmatrix}
$$

The same rotation is applied to keys.

In code-like form:

```text
x_even' = x_even * cos - x_odd * sin
x_odd'  = x_even * sin + x_odd * cos
```

Diagram for one pair:

```mermaid
flowchart LR
    Pair[Two channels<br/>x_even, x_odd] --> Pos[Position p<br/>frequency theta]
    Pos --> CosSin[cos(p theta), sin(p theta)]
    CosSin --> Rot[2D rotation]
    Pair --> Rot
    Rot --> PairOut[Rotated pair<br/>x_even', x_odd']
```

Why this works:

- Dot products between rotated `Q` and `K` depend on relative position
- No learned position table is required
- The operation is cheap: elementwise multiply/add using precomputed sin/cos values
- It fits naturally before the `QK^T` GEMM

## RoPE and Relative Position

The key property of RoPE is that the dot product between a query at position `p` and
a key at position `t` can be expressed as a function of the relative offset `p - t`.

For one 2D pair, let `R_p` be the rotation matrix at position `p`.

RoPE computes:

$$
(R_p q)^T (R_t k)
$$

Because rotations are orthogonal:

$$
R_p^T R_t = R_{t-p}
$$

Therefore:

$$
(R_p q)^T (R_t k) = q^T R_{t-p} k
$$

So the score naturally depends on relative distance.

This is why RoPE is applied to `Q` and `K`, not `V`: attention scores need position
information, while values are the content being mixed after scores are computed.

## RoPE Frequencies and Scaling Variants

Standard RoPE uses frequencies:

$$
\theta_i = \mathrm{base}^{-2i/D}
$$

Common base values include `10000`, though many LLM families adjust the base for
long context.

Long-context RoPE variants modify the effective frequencies or positions:

| Variant | Idea | Why used |
|---|---|---|
| Linear scaling | Divide positions by a scale factor | Extends context with simple interpolation |
| NTK-aware scaling | Increase RoPE base | Preserves high-frequency behavior better |
| YaRN | Piecewise/interpolated scaling | Better long-context fine-tuning behavior |
| LongRoPE | Non-uniform dimension-wise scaling | Extends context while preserving short-context quality |

Implementation details that matter:

- RoPE is usually applied only to part or all of each head dimension, depending on
  the model family
- Sin/cos tables are often cached in BF16/FP32
- Some kernels fuse RoPE into Q/K layout conversion or attention pre-processing
- In tensor-parallel models, RoPE must use the logical head dimension after sharding

## ALiBi and Attention Biases

ALiBi adds a head-specific linear distance penalty to attention logits:

$$
L_{ij} = \frac{q_i k_j^T}{\sqrt{D}} - m_h (i - j)
$$

For causal attention, `j <= i`, so `i - j` is the distance into the past. Larger
distances receive more negative logits.

Advantages:

- No position embedding table
- Cheap to apply inside attention kernels
- Often extrapolates to longer contexts than trained length

Trade-offs:

- Less common than RoPE in current decoder-only LLMs
- Bias design is model-specific
- Can interact with sliding-window or packed-sequence masks

## Training-Time Forward Pass

For one Transformer block, attention forward roughly does:

1. Normalize input, usually RMSNorm or LayerNorm
2. Run QKV projection GEMM
3. Reshape/split Q, K, V into heads
4. Apply RoPE or another positional method to Q and K
5. Run attention:

   $$
   O = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{D}} + M\right)V
   $$

6. Merge heads
7. Run output projection GEMM
8. Add residual connection

In pseudocode:

```text
x_norm = norm(x)
qkv = gemm(x_norm, W_qkv)
q, k, v = split_and_reshape(qkv)
q, k = apply_rope(q, k)
attn_out = attention(q, k, v, mask)
attn_out = reshape_heads(attn_out)
y = gemm(attn_out, W_o)
x = x + y
```

The naive implementation materializes `scores` and `P`. FlashAttention avoids this.

## Training-Time Backward Pass

Backward attention computes gradients for `Q`, `K`, and `V` from upstream gradient
`dO`.

Forward:

$$
S = QK^T / \sqrt{D}
$$

$$
P = \mathrm{softmax}(S)
$$

$$
O = PV
$$

Backward:

$$
dV = P^T dO
$$

$$
dP = dO V^T
$$

For softmax, each row has:

$$
dS_i = P_i \odot \left(dP_i - \sum_j dP_{ij}P_{ij}\right)
$$

Then:

$$
dQ = dS K / \sqrt{D}
$$

$$
dK = dS^T Q / \sqrt{D}
$$

Naively, backward needs `P` or `scores` from forward. FlashAttention stores compact
softmax statistics and recomputes tiles instead, trading extra compute for much lower
memory traffic.

## What Gets Saved for Backward

Autograd needs enough information to compute gradients.

Naive attention may save:

- `Q`, `K`, `V`
- Full attention probabilities `P`
- Dropout mask, if attention dropout is used
- Mask metadata

FlashAttention-style attention saves:

- `Q`, `K`, `V` or references to them
- Output `O`
- Per-row log-sum-exp or equivalent softmax statistics
- RNG seed/offset for dropout, if dropout is enabled
- Mask/dropout/causal metadata

The expensive object avoided is `P: [B, N_h, S, S]`.

## Naive Attention: Memory Traffic Problem

Naive attention typically performs these high-level steps:

```text
1. scores = Q @ K^T              # write S x S to HBM
2. scores += mask                # read/write S x S
3. P = softmax(scores)           # read/write S x S
4. P = dropout(P)                # read/write S x S, maybe store mask
5. O = P @ V                     # read S x S, write S x D
```

The problem is not just arithmetic. It is the repeated HBM traffic for the `S x S`
matrix.

For one head at `S = 8192`:

```text
scores has 8192 * 8192 = 67,108,864 elements
BF16 scores alone are 128 MiB
```

With many heads and multiple saved tensors for backward, this becomes enormous.

## FlashAttention: Main Idea

FlashAttention computes exact attention while avoiding materialization of the full
attention matrix. It tiles the computation and keeps intermediate blocks in on-chip
memory.

Instead of:

```text
write full QK^T -> read full QK^T -> write full softmax -> read full softmax
```

It does:

```text
for blocks of Q:
  keep output accumulator O_block on chip
  keep running softmax max/sum for each row
  for blocks of K,V:
    compute score tile Q_block @ K_block^T
    update online softmax statistics
    update O_block using V_block
  write final O_block once
```

Diagram:

```mermaid
flowchart TD
    QB[Load Q tile] --> Init[Initialize per-row m, l, O]
    Init --> KB[Load K/V tile]
    KB --> TileScores[Compute score tile<br/>Q_tile K_tile^T]
    TileScores --> Online[Online softmax update<br/>m, l]
    Online --> Accum[Update O accumulator<br/>using V_tile]
    Accum --> More{More K/V tiles?}
    More -- yes --> KB
    More -- no --> Store[Store final O tile]
```

This is exact attention, not an approximation. The difference is the order of
operations and where intermediates live.

## Online Softmax in FlashAttention

FlashAttention relies on online softmax, which combines partial softmax results from
tiles.

For a row, suppose the current running state is:

- `m_old`: maximum logit seen so far
- `l_old`: sum of exponentials relative to `m_old`
- `O_old`: accumulated output numerator relative to `m_old`

For a new tile of logits `x`, compute:

$$
m_{tile} = \max(x)
$$

$$
m_{new} = \max(m_{old}, m_{tile})
$$

Rescale old and new contributions:

$$
\alpha = e^{m_{old} - m_{new}}
$$

$$
\beta_j = e^{x_j - m_{new}}
$$

Update denominator:

$$
l_{new} = \alpha l_{old} + \sum_j \beta_j
$$

Update numerator/output accumulator:

$$
O_{new} = \alpha O_{old} + \sum_j \beta_j V_j
$$

At the end:

$$
O = O_{final} / l_{final}
$$

This produces the same result as full softmax, up to floating-point rounding.

## FlashAttention Memory Complexity

Naive attention stores `P` or `scores`, which is `O(S^2)` per head.

FlashAttention stores only per-row statistics and output:

- `O(S * D)` for output
- `O(S)` for log-sum-exp or softmax stats
- tiles in on-chip memory

High-level comparison:

| Implementation | Materializes `S x S`? | Forward memory | Backward memory | Exact? |
|---|---:|---:|---:|---:|
| Naive attention | Yes | High | Very high | Yes |
| Memory-efficient attention | No | Low | Low | Yes |
| FlashAttention | No | Low | Low | Yes |
| Sparse/local attention | Usually no/full depends | Lower | Lower | No, if sparsity changes pattern |

FlashAttention reduces HBM reads/writes dramatically. This often matters more than
raw FLOP count.

## FlashAttention-1 vs FlashAttention-2 vs FlashAttention-3

The FlashAttention family has evolved mostly by improving work partitioning and GPU
utilization.

| Version | Main focus | Practical impact |
|---|---|---|
| FlashAttention-1 | IO-aware tiling and online softmax | Removes full attention matrix from HBM |
| FlashAttention-2 | Better parallelism, less non-matmul work, improved backward | Higher throughput, especially for long sequences |
| FlashAttention-3 | Hopper-focused optimizations, async/TMA/WGMMA usage | Better utilization on NVIDIA H100/Hopper-class GPUs |

The underlying mathematical result is still exact scaled dot-product attention.
The improvements are kernel engineering: tile scheduling, warp/block partitioning,
pipeline overlap, and using newer hardware instructions.

## Fused Attention

"Fused attention" means multiple operations around attention are combined into one
or a small number of GPU kernels.

Commonly fused pieces:

- Scaling by `1 / sqrt(D)`
- Mask application
- Bias addition
- Softmax
- Dropout
- `P @ V`
- Sometimes RoPE, Q/K layout transforms, or output layout conversion

Unfused attention might do:

```text
GEMM(Q, K^T) -> scale kernel -> mask kernel -> softmax kernel -> dropout kernel -> GEMM(P, V)
```

Fused attention does something closer to:

```text
attention_kernel(Q, K, V, mask, scale, dropout) -> O
```

Benefits:

- Fewer kernel launches
- Less HBM traffic
- Better cache/shared-memory reuse
- Fewer large intermediate tensors
- Easier to combine masking and online softmax correctly

Trade-offs:

- More specialized kernels
- More shape/layout constraints
- More complicated backward pass
- More difficult debugging and numerical comparison

## Fused Attention vs FlashAttention

The terms overlap but are not identical.

| Term | Meaning |
|---|---|
| Fused attention | Combines attention sub-operations into fewer kernels |
| FlashAttention | A specific IO-aware exact attention algorithm using tiling and online softmax |
| Memory-efficient attention | Broad category of methods that avoid storing full `S x S` attention |
| SDPA | Scaled dot-product attention API; backend may be math, memory-efficient, or flash |

FlashAttention is fused, but not every fused attention kernel is FlashAttention.
Some fused kernels still materialize attention probabilities for certain shapes,
dropout modes, or hardware backends.

## PyTorch SDPA Backend Selection

PyTorch exposes scaled dot-product attention as:

```python
torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None,
                                                 dropout_p=0.0,
                                                 is_causal=False)
```

Depending on device, dtype, shape, mask, dropout, and configuration, PyTorch may
select different backends:

| Backend | Typical behavior |
|---|---|
| Math | Straightforward reference-style implementation |
| Memory-efficient | Avoids materializing full attention, broader shape support |
| Flash | FlashAttention-style optimized kernel |

Practical gotchas:

- Non-standard masks may force a slower backend
- Some head dimensions are unsupported by some flash kernels
- Dropout support depends on backend and training/eval mode
- Boolean masks and additive masks can trigger different code paths
- Layout and contiguity matter

When performance changes unexpectedly, inspect which backend is being selected.

## Attention Dropout

During training, attention probabilities may use dropout:

$$
P' = \mathrm{dropout}(P)
$$

Then:

$$
O = P'V
$$

Dropout is usually applied after softmax and before multiplying by `V`.

Implementation concerns:

- The dropout mask is conceptually `S x S`, but fused kernels avoid storing it fully
- Backward must reproduce the same random mask
- Kernels usually store RNG seed and offset rather than the full mask
- Determinism settings can force slower paths

Many modern large-scale pretraining runs use little or no attention dropout, but it
remains important for some model sizes and datasets.

## Causal Attention in Training

Decoder-only LLMs use causal self-attention. Token `i` attends only to tokens `0..i`.

For training, all positions are processed in parallel, but the causal mask prevents
future-token leakage.

This is different from inference:

- Training: `S_q = S_k = full sequence length`; compute all tokens in parallel
- Inference prefill: process prompt in parallel, often with causal attention
- Inference decode: `S_q = 1` or small, `S_k = cached length`

Training causal attention still has quadratic work in sequence length. KV cache does
not remove that cost during normal full-sequence training.

## Packed Sequences and Document Masks

Training data is often packed to reduce padding. A single sequence can contain
multiple documents:

```text
[doc A tokens][doc B tokens][doc C tokens]
```

Causal masking alone is not enough. Tokens in doc B should not attend backward into
doc A unless the training recipe intentionally allows cross-document context.

Packed document mask:

```text
Sequence: A A A B B C C C C

Allowed attention:
  A tokens attend within A only
  B tokens attend within B only
  C tokens attend within C only
```

Efficient kernels represent this using sequence lengths, cumulative sequence offsets,
or block tables rather than a dense mask.

## Variable-Length Attention

Variable-length attention avoids wasting compute on padding tokens.

Instead of a dense batch:

```text
Q: [B, S_max, H]
```

Implementations may flatten all real tokens:

```text
Q: [total_tokens, H]
cu_seqlens: [B + 1]
```

Where:

```text
cu_seqlens = [0, len_0, len_0 + len_1, ...]
```

The attention kernel uses `cu_seqlens` to determine which tokens belong to each
sequence.

Benefits:

- Less wasted compute on padding
- Natural support for packed documents
- Better training efficiency for uneven sequence lengths

Costs:

- More complicated indexing
- More constraints on layouts and sorted lengths
- More specialized kernels

## Sliding-Window and Local Attention

Full attention lets every token attend to every previous token. Sliding-window
attention restricts each token to a local window.

For causal sliding-window size `W`:

```text
token i attends to tokens max(0, i-W+1) ... i
```

Complexity changes from:

```text
O(S^2 * D)
```

to:

```text
O(S * W * D)
```

This is not mathematically equivalent to full attention, but it is useful for long
context models where local dependencies dominate or where global tokens/layers are
combined with local attention.

Common variants:

- Sliding-window attention
- Dilated attention
- Block-sparse attention
- Global + local hybrid patterns
- Ring attention / sequence-parallel attention for distributed long context

## Cross-Attention

Decoder-only LLMs mostly use self-attention, but encoder-decoder and multimodal
models often use cross-attention.

Self-attention:

```text
Q, K, V all come from the same sequence X
```

Cross-attention:

```text
Q comes from decoder states
K, V come from encoder or external modality states
```

Formula is unchanged:

$$
O = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{D}} + M\right)V
$$

But `S_q` and `S_k` differ. Example:

```text
Q: [decoder tokens, D]
K: [image patches or encoder tokens, D]
V: [image patches or encoder tokens, D]
scores: [decoder tokens, encoder tokens]
```

Cross-attention is common in image-text, speech-text, and retrieval-augmented models.

## Attention FLOP Estimates

For one layer, approximate forward FLOPs for self-attention:

QKV projection:

$$
2 \cdot B \cdot S \cdot H \cdot (N_h + 2N_{kv})D
$$

For MHA, this is:

$$
6 \cdot B \cdot S \cdot H^2
$$

Attention score GEMM `QK^T`:

$$
2 \cdot B \cdot N_h \cdot S^2 \cdot D
$$

Attention-value GEMM `PV`:

$$
2 \cdot B \cdot N_h \cdot S^2 \cdot D
$$

Output projection:

$$
2 \cdot B \cdot S \cdot H^2
$$

Total attention core GEMM cost:

$$
4 \cdot B \cdot N_h \cdot S^2 \cdot D = 4 \cdot B \cdot S^2 \cdot H
$$

Observation:

- Projection FLOPs scale as `O(S * H^2)`
- Attention matrix FLOPs scale as `O(S^2 * H)`
- For short sequences, projections and MLPs dominate
- For long sequences, attention dominates

## Attention Arithmetic Intensity

GEMM performance depends on arithmetic intensity: FLOPs per byte moved.

Naive attention has poor effective intensity because it writes and rereads large
intermediate matrices. FlashAttention improves effective intensity by keeping score
tiles and softmax state on chip.

Conceptual comparison:

```text
Naive:
  compute QK^T tile -> write scores to HBM
  later read scores -> softmax -> write P to HBM
  later read P -> compute P V

Flash:
  compute QK^T tile -> keep tile on chip
  update softmax stats -> immediately accumulate P V contribution
  write only final O
```

This is why FlashAttention can be faster even if it recomputes some quantities in
backward: HBM traffic is the real limiting factor.

## Attention Layouts

Attention kernels are sensitive to memory layout.

Common layouts:

| Name | Shape | Notes |
|---|---|---|
| BSH | `[B, S, H]` | Convenient model-level activation layout |
| SBH | `[S, B, H]` | Used in some distributed/training stacks |
| BNSD | `[B, N_h, S, D]` | Natural per-head attention layout |
| BSND | `[B, S, N_h, D]` | Often contiguous after QKV projection |
| THD | `[total_tokens, N_h, D]` | Common for variable-length packed attention |

Kernels may require specific strides or contiguous dimensions. A hidden performance
cost in attention stacks is layout conversion:

```text
QKV projection output -> split Q,K,V -> transpose/reshape -> attention kernel
```

Optimized systems fuse or avoid these transposes where possible.

## Head Dimension Constraints

Flash and fused attention kernels often specialize for head dimension `D`.

Common supported values:

```text
D = 32, 64, 80, 96, 128, 160, 192, 256
```

Why `D` matters:

- It determines tile shapes
- It affects register pressure
- It controls the scale of QK dot products
- It influences which GPU matrix instructions can be used efficiently
- Larger `D` makes softmax rows more expensive to compute and store

Many LLMs use `D = 128` because it balances quality and kernel efficiency.

## Precision in Attention

Attention uses mixed precision carefully.

Typical choices:

| Quantity | Common dtype | Why |
|---|---|---|
| Q, K, V activations | BF16/FP16/FP8 | Tensor Core throughput and memory reduction |
| QK accumulation | FP32 or mixed accumulator | Dot-product accuracy |
| Softmax max/sum | FP32 | Stability |
| Softmax probabilities | Often not stored, or FP16/BF16 if stored | Memory |
| O accumulation | FP32 or mixed accumulator | Accuracy |
| Output O | BF16/FP16/FP8 depending on recipe | Layer interface dtype |

Important: even when inputs are BF16 or FP16, softmax statistics are usually kept in
FP32. This is a major reason fused attention kernels are more than just two GEMMs.

## FP8 Attention

Some training stacks use FP8 for parts of attention.

Common FP8 formats:

- E4M3: more mantissa precision, smaller range
- E5M2: larger range, less precision

Typical FP8 attention strategy:

- Store/compute Q, K, V in FP8 where possible
- Accumulate dot products in higher precision
- Keep softmax in FP32 or BF16/FP32-like internal precision
- Use per-tensor or per-block scaling
- Cast output back to model activation dtype

Attention is numerically sensitive because softmax amplifies logit errors. Small
changes in logits can change probabilities, especially when competing logits are
close. For this reason, FP8 recipes may use more conservative scaling or leave some
attention components in BF16.

## Quantization Sensitivity of Attention

Attention has several sensitive spots:

1. QK logits:

   Small relative errors in Q or K can move logits across softmax decision boundaries.

2. Softmax:

   Saturated rows produce tiny gradients. Noisy rows may distribute probability
   incorrectly.

3. Causal mask boundary:

   Off-by-one or mask precision errors can leak future information.

4. Long context:

   RoPE scaling and logit magnitudes can behave differently far beyond trained length.

5. Dropout reproducibility:

   Backward must use the same dropout mask as forward.

6. Packed sequences:

   Incorrect sequence boundaries create silent data contamination.

## FlashAttention Forward Procedure

For each batch/head and Q tile:

1. Load `Q_tile` into on-chip memory/registers
2. Initialize per-row:

   ```text
   m = -inf
   l = 0
   O = 0
   ```

3. For each K/V tile:

   ```text
   S_tile = Q_tile @ K_tile^T
   S_tile = S_tile * scale + mask_or_bias
   m_new = max(m, rowmax(S_tile))
   exp_old = exp(m - m_new)
   exp_tile = exp(S_tile - m_new)
   l_new = l * exp_old + rowsum(exp_tile)
   O = O * exp_old + exp_tile @ V_tile
   m = m_new
   l = l_new
   ```

4. Normalize:

   ```text
   O = O / l
   ```

5. Store `O_tile` and softmax statistics needed for backward

This is the core algorithm. Real kernels add pipelining, warp-level reductions,
vectorized loads, boundary checks, dropout, causal masking, and layout handling.

## FlashAttention Backward Procedure

Backward recomputes attention probabilities tile by tile rather than loading a saved
`P` matrix.

Inputs:

- `Q`, `K`, `V`
- Forward output `O`
- Upstream gradient `dO`
- Saved softmax statistics such as log-sum-exp

Outputs:

- `dQ`
- `dK`
- `dV`

High-level procedure:

1. Compute per-row correction term:

   $$
   D_i = \sum_j dO_{ij} O_{ij}
   $$

2. Recompute score tile:

   $$
   S_{tile} = Q_{tile}K_{tile}^T / \sqrt{D} + M
   $$

3. Reconstruct probability tile using saved log-sum-exp:

   $$
   P_{tile} = \exp(S_{tile} - \mathrm{LSE})
   $$

4. Accumulate:

   $$
   dV += P_{tile}^T dO
   $$

5. Compute:

   $$
   dP = dO V^T
   $$

6. Softmax backward:

   $$
   dS = P \odot (dP - D)
   $$

7. Accumulate:

   $$
   dQ += dS K
   $$

   $$
   dK += dS^T Q
   $$

Backward is usually more complex than forward because it must produce gradients for
three inputs and handle reductions into `dK` and `dV` across Q blocks.

## Dropout in FlashAttention Backward

If attention dropout is enabled, forward computes:

$$
P' = \frac{\mathrm{mask}_{drop} \odot P}{1 - p}
$$

Backward must use the same dropout mask.

Fused kernels typically avoid saving the full mask by saving RNG information:

```text
seed + offset + algorithm-specific counter mapping
```

Then backward regenerates the mask tile by tile.

This means deterministic dropout depends on:

- Consistent tile traversal
- Stable RNG counter assignment
- Same kernel/backend selection in forward and backward
- Correct handling of sequence lengths and masks

## Attention Kernel Selection Checklist

Fast attention kernels may require:

- GPU backend support
- BF16/FP16/FP8-compatible dtype
- Supported head dimension
- Supported mask type
- Supported dropout setting
- Contiguous or expected strides
- Sequence length alignment constraints
- No unsupported bias shape
- Correct causal flag instead of a dense causal mask

Common performance failure mode:

```text
The model calls a high-level attention API, but a subtle mask/layout/dtype choice
forces a fallback to a slower math backend.
```

When debugging, check the selected backend and inspect tensor shapes/strides.

## Sequence Parallelism and Context Parallelism

Long-context training can exceed single-GPU memory even with FlashAttention.
Distributed attention strategies split work across GPUs.

Tensor parallelism splits model dimensions. Sequence/context parallelism splits the
sequence dimension.

Challenge:

```text
Attention for token i may need K/V from tokens stored on other GPUs.
```

Common approaches:

- All-gather K/V across sequence shards
- Ring attention: circulate K/V blocks around GPUs and accumulate online softmax
- Ulysses-style sequence parallelism: redistribute heads/sequences with all-to-all
- Hybrid context parallelism: combine ring and all-gather patterns

Ring-style attention works naturally with online softmax because each GPU can update
partial softmax statistics as remote K/V blocks arrive.

## Ring Attention Concept

Suppose sequence is split across 4 GPUs:

```text
GPU0: tokens 0..S/4-1
GPU1: tokens S/4..S/2-1
GPU2: tokens S/2..3S/4-1
GPU3: tokens 3S/4..S-1
```

Each GPU owns a block of Q and initially a block of K/V. In ring attention:

1. Each GPU computes attention contribution from local K/V
2. K/V block is sent to the next GPU
3. Each GPU updates online softmax with the received K/V block
4. Repeat until all GPUs have seen all K/V blocks needed by their Q block

Diagram:

```mermaid
flowchart LR
    G0[GPU0<br/>Q0 K0 V0] --> G1[GPU1<br/>Q1 K1 V1]
    G1 --> G2[GPU2<br/>Q2 K2 V2]
    G2 --> G3[GPU3<br/>Q3 K3 V3]
    G3 --> G0
```

The key is that partial softmax states can be combined exactly, so each GPU does not
need all K/V resident at once.

## KV Cache: Mostly Inference, Still Relevant to Training

KV cache stores keys and values from previous tokens so autoregressive inference does
not recompute them every generated token.

During decode:

```text
Q: [B, N_h, 1, D]
K_cache: [B, N_kv, S_seen, D]
V_cache: [B, N_kv, S_seen, D]
```

Attention cost per generated token is:

```text
O(B * N_h * S_seen * D)
```

KV cache is not normally used in full-sequence training because all positions are
processed in parallel and gradients must flow through the sequence. However, training
choices such as MQA/GQA and RoPE determine inference KV cache shape and behavior.

## Paged Attention

Paged attention is mainly an inference serving technique, but it is useful context.

It stores KV cache in fixed-size blocks, similar to virtual memory pages:

```text
logical sequence -> block table -> physical KV blocks
```

Benefits:

- Reduces KV cache fragmentation
- Supports continuous batching
- Allows efficient memory reuse as requests start and finish

It does not change the attention math. It changes memory management for K/V during
autoregressive decoding.

## Multi-Query and Grouped-Query Attention in Training

Even though MQA/GQA are motivated heavily by inference, they affect training:

- `W_K` and `W_V` have fewer output channels
- K/V gradients are shared across groups of query heads
- Attention kernels must map query heads to K/V heads
- Checkpoint conversion must preserve the grouping convention

Mapping from query head to KV head:

```text
kv_head = query_head // (N_h / N_kv)
```

For `N_h = 32`, `N_kv = 8`:

```text
Q heads  0.. 3 -> KV head 0
Q heads  4.. 7 -> KV head 1
...
Q heads 28..31 -> KV head 7
```

## Attention and Normalization

Most modern decoder-only LLMs use pre-norm blocks:

```text
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

RMSNorm is common:

$$
\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{H}\sum_i x_i^2 + \epsilon}} \odot w
$$

Normalization affects attention because it controls the magnitude of Q and K. If Q/K
magnitudes drift too high, logits saturate softmax. If too low, probabilities become
too uniform.

Some models also use QK normalization, applying normalization directly to queries and
keys before attention. This can improve long-context stability, especially when RoPE
scaling is aggressive.

## Attention Logit Soft-Capping

Some models cap attention logits before softmax, often with a `tanh` transform:

$$
L' = c \cdot \tanh(L / c)
$$

Where `c` is a cap value.

Why it helps:

- Prevents extremely large logits
- Reduces softmax saturation
- Can stabilize long-context training

Costs:

- Adds nonlinearity inside attention
- Requires kernel support for efficient fused implementation
- Changes model behavior and must be part of the training recipe

## Attention Sinks

Attention sinks are tokens that receive high attention from many positions, often
early special tokens or beginning-of-sequence tokens.

Why this matters:

- It affects long-context extrapolation
- It influences streaming attention methods
- It can interact with sliding-window attention

Some streaming LLM methods preserve a small set of sink tokens plus a recent local
window:

```text
attend to: [sink tokens] + [recent W tokens]
```

This is mostly an inference/long-context adaptation topic, but training data and mask
design influence whether the model learns such behavior.

## Attention Variants Overview

| Variant | Complexity | Exact full attention? | Common use |
|---|---:|---:|---|
| Standard full attention | `O(S^2D)` | Yes | General LLM training |
| FlashAttention | `O(S^2D)` compute, lower IO | Yes | Efficient training/inference |
| Sliding-window attention | `O(SWD)` | No | Long-context/local models |
| Block-sparse attention | Pattern-dependent | No | Long context with structured sparsity |
| Linear attention | `O(SD^2)` or similar | No | Research/long sequence alternatives |
| Ring attention | `O(S^2D)` global, distributed | Yes | Multi-GPU long context |
| Paged attention | Same math | Yes | Inference KV cache management |

The most widely used training optimization is not approximate attention. It is exact
attention implemented with better memory behavior.

## Common Implementation Stack

A modern training stack might implement attention as:

```text
Python model code
  -> framework attention API or custom module
  -> QKV projection GEMM via cuBLAS/hipBLASLt/cutlass/triton
  -> RoPE kernel or fused RoPE/layout kernel
  -> Flash/fused attention kernel
  -> output projection GEMM
  -> distributed collectives if tensor/context parallel
```

Examples of backend layers:

| Layer | NVIDIA stack | AMD/ROCm stack | Portable/custom stack |
|---|---|---|---|
| GEMM | cuBLASLt, CUTLASS | hipBLASLt, rocBLAS | Triton |
| Fused attention | cuDNN, Transformer Engine, FlashAttention | AOTriton, CK, Transformer Engine ROCm | Triton kernels |
| FP8 support | Transformer Engine | Transformer Engine ROCm | Framework-dependent |
| Distributed | NCCL | RCCL | MPI/Gloo/custom |

## Kernel Fusion Around QKV

Fusions near attention include:

- Bias + QKV projection output
- QKV split + reshape
- RoPE + transpose
- Q/K normalization + RoPE
- Attention output reshape + output projection input layout
- Residual + dropout + norm in surrounding block

Not every fusion is worth it. Fusing too much can reduce flexibility or hurt compiler
autotuning. The best fusions remove large memory round trips or expensive layout
transposes.

## Causal Mask Alignment Gotchas

Causal masks become tricky when `S_q != S_k`, such as inference decode, chunked
prefill, or packed attention.

For a single query token at absolute position `p`, allowed keys are:

```text
key_position <= p
```

If a kernel only sees local tile indices, it needs enough metadata to map local
indices to absolute positions.

Common bugs:

- Off-by-one at the diagonal
- Treating chunk-local positions as sequence-global positions
- Applying top-left vs bottom-right causal mask alignment incorrectly
- Ignoring document boundaries in packed batches
- Combining sliding-window and causal masks in the wrong order

Mask bugs can silently improve training loss by leaking future tokens, so they are
especially dangerous.

## Attention With Packed Documents

Packed training improves token utilization but complicates attention.

Example:

```text
sequence length S = 12
documents: [0..3], [4..8], [9..11]
```

Allowed attention matrix:

```text
      0 1 2 3 4 5 6 7 8 9 A B
0     x . . . . . . . . . . .
1     x x . . . . . . . . . .
2     x x x . . . . . . . . .
3     x x x x . . . . . . . .
4     . . . . x . . . . . . .
5     . . . . x x . . . . . .
6     . . . . x x x . . . . .
7     . . . . x x x x . . . .
8     . . . . x x x x x . . .
9     . . . . . . . . . x . .
A     . . . . . . . . . x x .
B     . . . . . . . . . x x x
```

Dense masks can express this but are expensive. Efficient implementations pass
document boundaries or cumulative sequence lengths into variable-length attention.

## Attention and Gradient Checkpointing

Gradient checkpointing trades compute for memory by not saving some activations in
forward. During backward, it recomputes them.

Attention already uses recomputation in FlashAttention backward. With full-block
checkpointing, the training stack may recompute:

- Normalized inputs
- QKV projection outputs
- RoPE-applied Q/K
- Attention outputs
- MLP activations

Trade-off:

- Lower activation memory
- More compute in backward
- More sensitivity to deterministic kernels and dropout RNG handling

For long-context training, checkpointing plus FlashAttention is often required.

## Attention and Tensor Parallelism

Tensor parallelism splits weight matrices across GPUs.

For attention:

- QKV projection is often column-parallel: each GPU produces a subset of heads
- Attention runs independently per local head
- Output projection is often row-parallel and followed by a reduction

Simplified layout for 4-way tensor parallelism with 32 heads:

```text
GPU0: heads  0.. 7
GPU1: heads  8..15
GPU2: heads 16..23
GPU3: heads 24..31
```

Since attention heads are independent until the output projection, this maps well to
tensor parallelism.

GQA detail: K/V heads must be sharded consistently. If `N_kv` is smaller than tensor
parallel size, implementations may replicate K/V heads or use special grouping.

## Attention and Pipeline Parallelism

Pipeline parallelism splits layers across GPUs. Attention itself is local to a layer,
but pipeline scheduling affects:

- Activation memory for Q/K/V and attention outputs
- Recomputation strategy
- Microbatch size
- Overlap between communication and compute

Attention layers with long sequence lengths can become pipeline bottlenecks because
their runtime grows quadratically with `S` while MLP runtime grows linearly with `S`.

## Attention and Expert Parallelism

Mixture-of-Experts models usually keep attention dense and apply expert routing in
the MLP block. Attention still matters because:

- Attention cost is paid for every token regardless of expert sparsity
- Long-context MoE models can become attention-bound
- Expert parallel all-to-all can compete with attention for network bandwidth

In MoE LLMs, optimizing attention remains essential even when MLP FLOPs are sparse.

## Performance Regimes

Which part dominates depends on sequence length.

| Regime | Typical bottleneck | Notes |
|---|---|---|
| Short sequence, large hidden | GEMMs in MLP/projections | Attention not dominant |
| Medium sequence | Balanced | FlashAttention helps but MLP still large |
| Long sequence | Attention | Quadratic `S^2` term dominates |
| Very long sequence distributed | Attention + communication | Context parallelism needed |
| Inference decode | KV bandwidth | MQA/GQA/paged attention matter |

Rule of thumb: increasing sequence length eventually makes attention the center of
the performance problem, even if MLPs dominate at shorter context.

## FlashAttention Tile Shapes

FlashAttention operates on tiles such as:

```text
Q tile: [B_q, D]
K tile: [B_k, D]
V tile: [B_k, D]
Score tile: [B_q, B_k]
```

Example tile sizes might be `B_q = 64`, `B_k = 64` or `128`, depending on hardware,
dtype, head dimension, and kernel version.

Tile size trade-offs:

- Larger tiles improve GEMM efficiency
- Larger tiles use more shared memory/registers
- Larger `D` increases register pressure
- Causal masking wastes work in tiles above the diagonal unless handled carefully
- Backward needs reductions into `dK` and `dV`, affecting scheduling

The best tile shape is hardware- and shape-dependent.

## Causal Tiling

For causal attention, tiles above the diagonal are masked out.

Tile view:

```text
K/V tiles ->

         K0   K1   K2   K3
Q0       x    .    .    .
Q1       x    x    .    .
Q2       x    x    x    .
Q3       x    x    x    x
```

Efficient kernels skip fully masked tiles and handle diagonal tiles with per-element
masking.

This saves work compared with computing all `S x S` logits and then masking half of
them.

## Attention Bias Fusion

Attention logits may include additive bias:

```text
logits = QK^T * scale + bias + mask
```

Bias examples:

- ALiBi slopes
- Relative position bias
- Segment/document bias
- Soft-capping transform after bias

Dense bias tensors can break flash kernel eligibility because they require reading an
`S x S` tensor. Efficient bias forms are generated analytically inside the kernel.

Good kernel-friendly bias:

```text
bias(i, j) = function(i, j, head)
```

Less kernel-friendly bias:

```text
bias = dense tensor [B, heads, S, S]
```

## Attention API Design

A robust attention API needs more than `q, k, v`.

Typical arguments:

```text
q, k, v
causal flag
attention mask or sequence metadata
dropout probability
softmax scale
window size
alibi slopes or bias metadata
deterministic flag
return softmax stats / return attention probabilities
```

Returning attention probabilities is useful for debugging, but it often forces a
slower path because the kernel must materialize `P`.

## Training Stability Considerations

Attention can destabilize training when:

- Q/K norms grow and softmax saturates
- Position scaling produces extreme long-context logits
- Masks are wrong and leak future information
- Low precision introduces logit noise
- Gradient clipping or optimizer settings interact with attention spikes
- Distributed reductions introduce unexpected precision loss

Mitigations:

- RMSNorm or LayerNorm before attention
- QK normalization in some architectures
- Attention logit soft-capping
- Conservative FP8 scaling for Q/K
- BF16 fallback for sensitive layers or operations
- Careful RoPE scaling validation
- Mask tests with small deterministic examples

## Debugging Attention Correctness

Useful small tests:

1. Causal mask test:

   Change a future token and verify earlier outputs do not change.

2. Dense vs flash comparison:

   Compare fused attention output to a high-precision reference for small shapes.

3. Backward gradient check:

   Compare `dQ`, `dK`, `dV` against reference attention.

4. Packed sequence boundary test:

   Pack two documents and verify no cross-document attention.

5. RoPE offset test:

   Verify chunked prefill with position offsets matches full prefill.

6. GQA mapping test:

   Verify each query head uses the intended K/V head.

7. Dropout determinism test:

   Verify forward/backward reproduce masks under deterministic settings.

## Debugging Attention Performance

Checklist:

- Is the flash/fused backend actually selected?
- Are tensors contiguous in the expected layout?
- Is head dimension supported?
- Is the mask forcing dense fallback?
- Is dropout enabled unnecessarily?
- Are sequence lengths too small to amortize kernel overhead?
- Are there extra transposes around QKV and output projection?
- Is GQA configured to reduce K/V heads?
- Are context-parallel collectives overlapping with compute?
- Are CUDA/HIP graphs or persistent kernels being used where appropriate?

Symptoms:

| Symptom | Possible cause |
|---|---|
| Sudden memory blow-up | Attention probabilities materialized |
| Slow attention despite flash installed | Backend fallback due to mask/layout/dtype |
| Numerical mismatch only at long context | RoPE scaling or mask offset issue |
| Good forward, bad backward | Dropout RNG or softmax backward issue |
| Loss suspiciously low | Future-token leakage |

## Minimal Reference Implementation

Reference attention in Python-like pseudocode:

```python
def attention_reference(q, k, v, mask=None, scale=None):
    # q: [B, heads, S_q, D]
    # k: [B, heads_or_kv_heads, S_k, D]
    # v: [B, heads_or_kv_heads, S_k, D]
    if scale is None:
        scale = 1.0 / sqrt(q.shape[-1])

    scores = matmul(q, transpose_last_two_dims(k)) * scale


    if mask is not None:
        scores = scores + mask

    scores = scores - max(scores, axis=-1, keepdims=True)
    probs = exp(scores) / sum(exp(scores), axis=-1, keepdims=True)
    out = matmul(probs, v)
    return out
```

This is a correctness reference, not a high-performance implementation.

## Minimal FlashAttention-Like Pseudocode

One row-block version:

```python
def flash_attention_forward(q_block, k_blocks, v_blocks, scale):
    # q_block: [Bq, D]
    m = full([Bq], -inf)
    l = zeros([Bq])
    acc = zeros([Bq, D])

    for k_block, v_block in zip(k_blocks, v_blocks):
        scores = matmul(q_block, transpose(k_block)) * scale
        scores = apply_mask_if_needed(scores)

        m_new = maximum(m, rowmax(scores))
        alpha = exp(m - m_new)
        p = exp(scores - m_new[:, None])

        l = l * alpha + rowsum(p)
        acc = acc * alpha[:, None] + matmul(p, v_block)
        m = m_new

    return acc / l[:, None]
```

This shows the algorithmic idea but omits GPU tiling details.

## Common Shape Example: 7B-Class LLM

Assume:

```text
B = 4
S = 4096
H = 4096
N_h = 32
D = 128
N_kv = 8   # GQA
```

Q shape:

```text
[4, 32, 4096, 128]
```

K/V shape:

```text
[4, 8, 4096, 128]
```

Attention score shape if materialized:

```text
[4, 32, 4096, 4096]
```

Number of score elements:

```text
4 * 32 * 4096 * 4096 = 2,147,483,648
```

BF16 storage for scores alone:

```text
~4 GiB
```

This is for one layer's forward scores only. It explains why materializing attention
probabilities is not viable for large training runs.

## Common Shape Example: Long Context

Assume:

```text
B = 1
S = 32768
H = 8192
N_h = 64
D = 128
```

Score elements:

```text
1 * 64 * 32768 * 32768 = 68,719,476,736
```

BF16 storage:

```text
~128 GiB
```

One layer cannot store this score tensor on a single GPU. FlashAttention avoids
storing it, but compute is still quadratic:

```text
QK^T + PV ~= 4 * B * S^2 * H
          ~= 35 trillion FLOPs per layer forward
```

Long context requires both memory-efficient kernels and often distributed sequence
parallelism.

## Attention in Transformer Block Cost

For a dense decoder-only Transformer block:

- Attention projections and output projection: roughly `8 * B * S * H^2` FLOPs for MHA
- MLP with expansion factor 4: roughly `16 * B * S * H^2` FLOPs
- Attention core: roughly `4 * B * S^2 * H` FLOPs

Set attention core equal to MLP cost:

$$
4 B S^2 H \approx 16 B S H^2
$$

Cancel `4 B S H`:

$$
S \approx 4H
$$

So for `H = 4096`, attention core FLOPs become comparable to a 4x MLP around:

```text
S ~= 16384
```

This is a rough estimate. Real performance depends on kernel efficiency, memory
traffic, activation checkpointing, and parallelism.

## Attention and Activation Memory

Training stores activations for backward. Important attention activations:

- Input to QKV projection
- Q, K, V or QKV packed tensor
- RoPE-transformed Q/K, unless recomputed
- Attention output
- Softmax stats for FlashAttention
- Dropout RNG metadata
- Output projection input/output

Activation memory scales with:

```text
O(B * S * H * layers)
```

for stored activations, plus attention-specific saved state. Naive saved attention
probabilities add:

```text
O(B * heads * S^2 * layers)
```

which is usually unacceptable.

## Attention in FP8/FP4 Training Recipes

Low-precision training recipes often treat attention more conservatively than MLP
GEMMs.

Reasons:

- Softmax is sensitive to logit perturbations
- QK dot products can have outliers
- Masked logits need exact semantic behavior
- Long-context RoPE can change logit distributions
- Backward gradients through softmax can be small

Common strategies:

- FP8 QKV and output projection GEMMs, but BF16/FP32 softmax stats
- BF16 attention core for early recipes
- Per-tensor or per-channel scaling for Q/K/V
- Delayed scaling with amax history
- Layer-specific fallback to BF16 if training diverges

## Attention and Loss Spikes

Attention-related loss spikes can come from:

- Incorrect masks
- RoPE position offset bugs after sequence packing or chunking
- FP8 scale overflow/underflow in Q or K
- Backend changes between runs
- Non-deterministic dropout or checkpoint recomputation mismatch
- Distributed communication race or incorrect reduce-scatter/all-gather shapes

Debug order:

1. Reproduce on a tiny model/sequence
2. Disable dropout
3. Compare math attention vs flash attention
4. Disable packed sequences
5. Disable low precision for attention
6. Check RoPE positions and causal masks
7. Re-enable features one at a time

## Implementation: Naive Attention Decomposition

Naive attention can be decomposed into familiar GEMM operations:

```text
# QKV projection
QKV = GEMM(X, W_QKV)

# Per head
S = GEMM(Q, K^T)
S = scale_and_mask(S)
P = softmax(S)
O = GEMM(P, V)

# Output projection
Y = GEMM(concat_heads(O), W_O)
```

If you understand GEMM, attention adds four concepts:

1. Reshaping into heads
2. Row-wise softmax
3. Masks/biases before softmax
4. Avoiding storage of the huge intermediate `S` and `P`

## Implementation: Fused QKV Projection

Instead of three GEMMs:

```text
Q = GEMM(X, W_Q)
K = GEMM(X, W_K)
V = GEMM(X, W_V)
```

Use one GEMM:

```text
QKV = GEMM(X, [W_Q | W_K | W_V])
```

Then split the output along the last dimension.

Benefits:

- One read of `X` instead of three
- One kernel/library call instead of three
- Better chance of efficient large GEMM shape

Potential issue:

- The resulting QKV layout may not be the exact layout attention kernels want
- Extra reshape/transposes can eat some benefits

High-performance training stacks often choose QKV weight layout and attention kernel
layout together.

## Implementation: RoPE Placement

RoPE can be implemented:

1. As a separate kernel after Q/K projection
2. Fused with QKV split and layout conversion
3. Fused into the attention kernel's Q/K loading path

Separate RoPE is easiest to debug:

```text
q, k = apply_rope(q, k, positions)
o = attention(q, k, v)
```

Fused RoPE can reduce memory traffic:

```text
load q/k -> rotate in registers -> use in QK^T tile
```

But fused RoPE must handle:

- Position offsets
- Packed sequences
- Partial rotary dimensions
- Interleaved vs non-interleaved pair conventions
- Long-context scaling variants

## RoPE Pairing Conventions

There are two common ways to pair dimensions.

Interleaved pairing:

```text
(0,1), (2,3), (4,5), ...
```

Split-half pairing:

```text
(0,D/2), (1,D/2+1), (2,D/2+2), ...
```

Both are valid if training and inference agree. Mixing conventions breaks model
quality.

This is a common checkpoint conversion bug between model families.

## Implementation: GQA Head Mapping

For GQA, the attention kernel sees more Q heads than K/V heads.

Mapping:

```text
queries_per_kv = num_query_heads // num_kv_heads
kv_head = query_head // queries_per_kv
```

The kernel must use:

```text
Q[b, query_head, :, :]
K[b, kv_head, :, :]
V[b, kv_head, :, :]
```

This mapping must match:

- Model config
- QKV projection weight layout
- Checkpoint conversion scripts
- Inference KV cache layout
- Tensor-parallel sharding

## Implementation: Attention Output Projection

Attention output per head has shape:

```text
O: [B, N_h, S, D]
```

Before output projection, it is usually viewed as:

```text
[B, S, N_h * D] = [B, S, H]
```

Then:

```text
Y = GEMM(O_merged, W_O)
```

Output projection mixes information across heads. Without it, each head would remain
isolated except through later layers.

## Implementation: Backward GEMMs Around Attention

QKV projection backward:

```text
dX_qkv = dQKV @ W_QKV^T
dW_qkv = X^T @ dQKV
```

Output projection backward:

```text
dO_merged = dY @ W_O^T
dW_O = O_merged^T @ dY
```

Attention core backward produces `dQ`, `dK`, `dV`, which are merged into `dQKV` for
the projection backward.

For GQA, multiple query heads contribute gradients to shared K/V heads.

## Exactness and Approximation

FlashAttention is exact attention in the sense that it computes the same mathematical
operation as standard attention, up to normal floating-point differences.

Not exact full attention:

- Sliding-window attention
- Block-sparse attention
- Linear attention
- Low-rank attention
- Some recurrent/state-space replacements

Exact but optimized:

- FlashAttention
- Memory-efficient attention
- Fused SDPA kernels
- Ring attention with exact online softmax accumulation

This distinction matters when comparing model quality. FlashAttention should not
change the model architecture; sparse/local attention does.

## Common Attention Features by Model Family

Broad trends:

| Feature | Common in current LLMs? | Notes |
|---|---:|---|
| Causal self-attention | Yes | Decoder-only training objective |
| RoPE | Yes | Often with long-context scaling variants |
| GQA | Yes | Especially for larger/inference-oriented models |
| FlashAttention | Yes | Training efficiency standard |
| Attention dropout | Sometimes low/zero | Depends on data/model scale |
| Sliding-window attention | Model-specific | Used in some long-context architectures |
| QK normalization | Increasingly common | Stabilizes logits in some models |
| ALiBi | Less common now | Still useful and simple |

Always check the specific model config. Attention details are not interchangeable.

## Common Bugs and Failure Modes

| Bug | Symptom | Check |
|---|---|---|
| Wrong causal mask alignment | Suspiciously good loss or bad generation | Future-token perturbation test |
| RoPE offset wrong | Chunked prefill differs from full prefill | Compare full vs chunked outputs |
| RoPE pairing mismatch | Model quality collapse after conversion | Inspect rotate-half convention |
| GQA mapping wrong | Quality drop, head artifacts | Test Q head to KV head mapping |
| Dense mask fallback | Slow training, high memory | Check selected attention backend |
| Saving attention probs | Memory explosion | Inspect autograd saved tensors/API flags |
| Dropout RNG mismatch | Backward mismatch/nondeterminism | Disable dropout, compare gradients |
| Packed sequence leakage | Low loss, poor eval | Document boundary test |
| FP8 scale issue | Loss spikes | Run BF16 attention ablation |

## Reference Tests

Tiny deterministic causal mask test:

```text
1. Build q,k,v for S=4, D=2 with fixed values.
2. Compute causal attention output.
3. Change V[future] for token 3.
4. Verify outputs for tokens 0,1,2 do not change.
```

RoPE offset test:

```text
1. Run attention on a full sequence positions [0..S-1].
2. Run the same sequence in two chunks with positions [0..C-1] and [C..S-1].
3. Verify the second chunk matches the corresponding full-sequence outputs when
   given the same K/V context.
```

Flash vs reference test:

```text
1. Use small B,S,H and FP32 reference attention.
2. Run fused/flash attention in BF16/FP16.
3. Compare output and gradients with expected tolerances.
```

Packed document test:

```text
1. Pack two documents A and B into one sequence.
2. Change tokens in A.
3. Verify outputs for B do not change when document masking is enabled.
```

## Practical Recommendations

For LLM training:

1. Use FlashAttention or equivalent fused SDPA whenever shapes allow it.
2. Prefer GQA for large decoder-only models unless architecture requirements say otherwise.
3. Keep softmax statistics in FP32-like precision even when Q/K/V are low precision.
4. Treat masks as correctness-critical, not just performance details.
5. Use RoPE consistently across training, checkpoint conversion, and inference.
6. Avoid dense `S x S` masks/biases when an analytic or variable-length representation works.
7. Validate packed sequence boundaries with explicit tests.
8. Inspect backend selection after changing masks, dtypes, head dimensions, or dropout.
9. For long context, combine FlashAttention with activation checkpointing and context parallelism.
10. When debugging low-precision training, temporarily run attention in BF16 to isolate precision issues.

## Key Takeaways

1. Attention is GEMM plus softmax

   The core computation is `QK^T`, row-wise softmax, and `PV`, wrapped by projection
   GEMMs and output projection.

2. The `S x S` attention matrix is the central scaling problem

   Sequence length makes attention memory and compute grow quadratically.

3. FlashAttention is exact attention with better IO behavior

   It tiles Q/K/V, uses online softmax, avoids writing the full score/probability
   matrix, and stores compact statistics for backward.

4. Fused attention reduces memory traffic and launch overhead

   Scaling, masking, softmax, dropout, and `PV` are often combined into one kernel.

5. RoPE injects position through rotations of Q and K

   It makes attention scores depend on relative position while leaving values unchanged.

6. GQA reduces K/V heads

   It keeps many query heads but shares keys and values across groups, reducing K/V
   projection size and inference KV cache bandwidth.

7. Masks are part of model semantics

   Causal, packed-document, sliding-window, and padding masks must be correct. Bugs can
   silently leak future or cross-document information.

8. Precision choices matter

   Q/K/V may use BF16/FP16/FP8, but softmax statistics and reductions need careful
   handling to avoid instability.

9. Long-context training needs multiple techniques together

   FlashAttention handles local memory traffic, checkpointing handles activation
   memory, and context/ring parallelism handles sequence lengths beyond one GPU.

## Current Status and Future Work

Current practical state:

- FlashAttention-style exact attention is standard for serious LLM training.
- PyTorch SDPA, Transformer Engine, FlashAttention, cuDNN, Triton, and ROCm kernels
  provide optimized paths for common shapes.
- RoPE and GQA are default architectural choices for many modern decoder-only LLMs.
- Long-context training increasingly combines FlashAttention with sequence/context
  parallelism.

Active areas:

- Better FP8/FP4 attention recipes
- More robust long-context RoPE scaling
- Faster variable-length and packed attention kernels
- Better support for arbitrary masks without falling back to dense attention
- Distributed attention with lower communication overhead
- Hardware-specific kernels using newer matrix and memory movement instructions

## Glossary

| Term | Meaning |
|---|---|
| Attention logits | Raw `QK^T / sqrt(D)` scores before softmax |
| Attention probabilities | Softmax-normalized scores |
| Causal mask | Mask preventing tokens from attending to future tokens |
| FlashAttention | IO-aware exact attention algorithm using tiling and online softmax |
| Fused attention | Kernel implementation that combines multiple attention operations |
| GQA | Grouped-query attention, where groups of Q heads share K/V heads |
| Head dimension | Per-head vector size `D` |
| KV cache | Stored K/V tensors used during autoregressive inference |
| MHA | Multi-head attention with separate K/V per query head |
| MQA | Multi-query attention with one shared K/V head |
| Online softmax | Method for computing softmax over streamed tiles using running max/sum |
| RoPE | Rotary position embedding applied to Q and K |
| SDPA | Scaled dot-product attention |

## Additional Links

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [FlashAttention repository](https://github.com/Dao-AILab/flash-attention)
- [RoFormer / RoPE](https://arxiv.org/abs/2104.09864)
- [Grouped-Query Attention](https://arxiv.org/abs/2305.13245)
- [PyTorch scaled_dot_product_attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine)
- [Triton language](https://github.com/triton-lang/triton)
