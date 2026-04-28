# GEMM: The Computational Heart of LLM Training

## What is GEMM?

GEMM stands for **General Matrix Multiply**. In its textbook form, it computes:

$$D = \alpha \cdot \text{op}(A) \times \text{op}(B) + \beta \cdot C$$

where $A$, $B$, $C$, $D$ are matrices, $\alpha$ and $\beta$ are scalar coefficients, and $\text{op}()$ is optionally a transpose. When $\alpha = 1$, $\beta = 0$, and neither matrix is transposed, this reduces to ordinary matrix multiplication $D = A \times B$.

GEMM is the single most important numerical operation in deep learning. Nearly every layer in a large language model — every linear projection, every attention head computation, every feed-forward block — eventually boils down to a GEMM call. When you train a model like GPT or LLaMA, the GPU spends the overwhelming majority of its time inside GEMM kernels.

Understanding GEMM deeply is the key to understanding why GPU hardware is designed the way it is, why certain numerical formats exist, and why training frameworks are structured the way they are.

## Why Does Everything Reduce to GEMM?

A neural network's fundamental operation is the **linear transformation**: take an input vector $x$ of dimension $K$, multiply it by a weight matrix $W$ of shape $N \times K$, and produce an output vector $y$ of dimension $N$:

$$y = W \cdot x$$

In practice, we process many inputs at once (a **batch** of $M$ tokens), so $x$ becomes a matrix $X$ of shape $M \times K$, and the operation becomes:

$$Y = X \cdot W^T$$

This is a GEMM: two matrices ($X$ and $W^T$) multiplied together. Every single linear layer, in every single transformer block, performs exactly this operation.

A modern LLM like LLaMA-70B has dozens of transformer blocks, each containing multiple linear layers (for Q, K, V projections, the output projection, and two feed-forward layers). Training requires three GEMM calls per linear layer per training step (forward pass, input gradient, weight gradient). For a 70B-parameter model, this means **hundreds of GEMMs per training iteration**, each involving matrices with dimensions in the thousands to tens of thousands.

## The Three GEMMs of a Linear Layer

Every linear layer in training performs three distinct matrix multiplications. Understanding their shapes and layouts is essential.

### Forward pass (fprop)

$$Y = X \cdot W^T$$

- $X$: activations, shape $M \times K$ (M tokens, K input features)
- $W$: weights, shape $N \times K$ (N output features, K input features)
- $Y$: output, shape $M \times N$

### Backward data gradient (dgrad)

Given the gradient of the loss with respect to the output ($dY$, shape $M \times N$), compute the gradient with respect to the input:

$$dX = dY \cdot W$$

### Backward weight gradient (wgrad)

Compute the gradient with respect to the weights:

$$dW = dY^T \cdot X$$

Each of these three operations is a GEMM, but with different transpose patterns. Training frameworks typically label these patterns using two-letter codes describing how each input matrix is accessed:

| Operation | Layout | Meaning |
|-----------|--------|---------|
| Forward   | **TN** | First operand transposed, second not |
| dgrad     | **NN** | Neither operand transposed |
| wgrad     | **NT** | First not transposed, second transposed |

These layout codes come from the BLAS (Basic Linear Algebra Subprograms) convention, where "T" means transposed and "N" means non-transposed. The choice of layout affects memory access patterns and, consequently, which GPU kernels can be used and how efficiently they run.

## Row-Major vs. Column-Major: Memory Layout Fundamentals

Before diving deeper, we need to understand how matrices are stored in memory.

A matrix is a 2D object, but computer memory is 1D — a flat sequence of bytes. There are two standard conventions for linearizing a 2D matrix:

- **Row-major** (C-style): Elements of each row are contiguous in memory. A 3×3 matrix is stored as `[row0_col0, row0_col1, row0_col2, row1_col0, ...]`.
- **Column-major** (Fortran-style): Elements of each column are contiguous. The same matrix is stored as `[row0_col0, row1_col0, row2_col0, row0_col1, ...]`.

PyTorch, NumPy, and most modern ML frameworks use **row-major** layout by default. However, the BLAS standard (and therefore cuBLAS) uses **column-major** layout. This mismatch is important: when you call cuBLAS from a row-major framework, the library sees your rows as columns and vice versa. The training framework must account for this when specifying transpose operations and leading dimensions.

### Leading Dimension

The **leading dimension** (LD) tells the BLAS library how far apart consecutive columns (in column-major) or consecutive rows (in row-major) are in memory. For a row-major matrix of shape $M \times N$:

- LD = N (the stride between rows)

For a column-major matrix of shape $M \times N$:

- LD = M (the stride between columns)

When matrices are padded for alignment (which is common in GPU computing), the leading dimension may be larger than the logical matrix dimension.

## How a GEMM Kernel Works on a GPU

A GEMM kernel on a modern GPU is one of the most carefully optimized pieces of code in existence. Understanding its structure helps explain many design decisions in training frameworks.

### Tiling

The output matrix $D$ is divided into **tiles** (also called blocks). Each tile is computed by one thread block (CUDA block) on the GPU. A typical tile size might be 128×128 or 256×128 elements. Each thread block:

1. Loads a tile-sized strip of $A$ and a tile-sized strip of $B$ from global memory into shared memory.
2. Each thread within the block computes a small sub-tile (e.g., 8×8) of the output using registers.
3. The strips are loaded in chunks along the $K$ dimension, and partial products are accumulated.
4. The final result is written back to global memory.

### The Memory Hierarchy

GEMM performance is governed by the GPU memory hierarchy:

| Level | Capacity (typical) | Bandwidth | Latency |
|-------|-------------------|-----------|---------|
| **HBM** (global memory) | 40–192 GB | 1–4 TB/s | ~400 cycles |
| **L2 cache** | 40–100 MB | ~10 TB/s | ~100 cycles |
| **Shared memory (SMEM)** | 128–228 KB per SM | ~20 TB/s | ~30 cycles |
| **Registers** | 256 KB per SM | ~100 TB/s | 1 cycle |

The goal of a GEMM kernel is to maximize **data reuse**: load each element from HBM as few times as possible, keep it in fast on-chip memory, and reuse it across many multiply-accumulate operations. The ratio of computation to memory access is called **arithmetic intensity**. For large GEMMs, arithmetic intensity is high and the kernel is compute-bound. For small GEMMs (small $M$), it becomes memory-bound.

### Tensor Cores

Modern NVIDIA GPUs (Volta and later) have **Tensor Cores** — specialized hardware units that perform small matrix multiplies (e.g., 16×16×16 or 8×16×16) in a single instruction. Tensor Cores are dramatically faster than standard CUDA cores for matrix math:

| GPU Generation | Tensor Core Operation | Peak Throughput |
|---------------|----------------------|-----------------|
| Volta (V100)  | FP16 16×16×16 MMA | 125 TFLOPS |
| Ampere (A100) | BF16/FP16, TF32, INT8, FP64 | 312 TFLOPS (BF16) |
| Hopper (H100) | + FP8 (E4M3, E5M2) | 990 TFLOPS (FP8) |
| Blackwell (B200) | + MXFP8, NVFP4, block scaling | ~2500 TFLOPS (FP4) |

Every modern GEMM kernel for LLM training uses Tensor Cores. The entire software stack — from data layout to quantization format — is designed around their requirements.

### Warp-Level Matrix Operations

Tensor Cores are programmed through **warp-level matrix operations** (WMMA or MMA instructions). A warp (32 threads) collectively holds fragments of the input and output matrices distributed across its threads' registers. The `mma` (matrix multiply-accumulate) instruction tells all 32 threads to cooperatively multiply their fragments and accumulate the result.

This means that the data layout in registers matters enormously. The mapping from logical matrix positions to thread registers follows specific patterns defined by the hardware. GEMM libraries like cuBLAS and CUTLASS handle this mapping automatically.

## cuBLAS and CUTLASS: The Two GEMM Engines

### cuBLAS / cuBLASLt

**cuBLAS** is NVIDIA's closed-source, vendor-optimized BLAS library. **cuBLASLt** (lightweight) is its modern variant with an extended API that exposes:

- Explicit control over data types and compute types
- Epilogue fusion (bias addition, activation functions)
- Algorithm selection and autotuning (heuristic or exhaustive search)
- FP8 support with scaling descriptors

cuBLASLt is the **primary GEMM backend** for most training frameworks. It provides near-peak performance for standard GEMM shapes and handles the complexity of Tensor Core programming, memory layout, and hardware-specific optimizations.

When you call a linear layer in PyTorch with Transformer Engine or similar libraries, the call chain typically looks like:

```
nn.Linear.forward()
  → framework GEMM wrapper (handles quantization, layout)
    → cublasLtMatmul() (the actual kernel launch)
      → Tensor Core MMA instructions on the GPU
```

### CUTLASS

**CUTLASS** (CUDA Templates for Linear Algebra Subroutines) is NVIDIA's open-source, header-only C++ template library for GEMM and related operations. Unlike cuBLAS, CUTLASS:

- Is open-source, so you can read, modify, and extend it
- Uses C++ templates for compile-time specialization
- Supports advanced use cases like grouped GEMM, custom epilogues, and novel data types
- Provides building blocks at multiple abstraction levels (device, kernel, warp, thread)

CUTLASS is typically used for specialized GEMM variants that cuBLAS doesn't support natively, such as grouped GEMM for Mixture-of-Experts models. Its architecture is built around the concept of **tiles** and **iterators**:

- **Threadblock tile**: the chunk of output computed by one CUDA block (e.g., 128×128)
- **Warp tile**: the chunk computed by one warp (e.g., 64×64)
- **Instruction tile**: the native Tensor Core operation size (e.g., 16×8×16)

CUTLASS 3.x (for Hopper and later) introduces the **CuTe** layout algebra, which provides a unified way to describe and manipulate tensor layouts, thread mappings, and memory access patterns.

### AMD Equivalents

On AMD GPUs (MI250X, MI300X), the equivalents are:

- **hipBLAS / hipBLASLt**: AMD's BLAS library (wraps rocBLAS)
- **Composable Kernel (CK)**: AMD's equivalent of CUTLASS — a template library for fused GPU kernels
- **Triton**: A portable kernel language that can target both NVIDIA and AMD GPUs

## Numerical Formats and Precision

### Why Lower Precision?

GEMM throughput on Tensor Cores scales inversely with the bit width of the operands. FP8 GEMMs run roughly 2× faster than FP16 GEMMs on the same hardware, and FP4 roughly 2× faster again. Since GEMM dominates training time, using lower precision for GEMM operands directly translates to faster training.

The challenge is that lower precision means less dynamic range and fewer representable values, which can cause training instability if not managed carefully.

### The Precision Landscape

| Format | Bits | Exponent | Mantissa | Dynamic Range | Use Case |
|--------|------|----------|----------|---------------|----------|
| FP32   | 32   | 8        | 23       | ±3.4×10³⁸    | Master weights, accumulation |
| TF32   | 19   | 8        | 10       | ±3.4×10³⁸    | Ampere Tensor Core internal |
| BF16   | 16   | 8        | 7        | ±3.4×10³⁸    | Default training format |
| FP16   | 16   | 5        | 10       | ±65504        | Training (needs loss scaling) |
| FP8 E4M3 | 8  | 4        | 3        | ±448          | Forward pass activations/weights |
| FP8 E5M2 | 8  | 5        | 2        | ±57344        | Backward pass gradients |
| MXFP8  | 8+scale | 4/5   | 3/2      | Block-scaled   | Blackwell Tensor Cores |
| NVFP4  | 4+scale | —     | —        | Block-scaled   | Blackwell inference/training |

### FP8 Training

FP8 training uses 8-bit floating-point numbers for GEMM operands while keeping the master weights and optimizer state in higher precision (FP32 or BF16). The key challenge is **scaling**: FP8 has very limited dynamic range, so tensors must be scaled to fit within the representable range.

There are several scaling strategies, each with different trade-offs:

#### Tensor-wise scaling (delayed scaling)

A single scale factor is applied to the entire tensor. The scale is computed based on the maximum absolute value observed in **previous** iterations (hence "delayed"). This works because tensor statistics tend to change slowly during training.

- **Pro**: Simple, low overhead
- **Con**: A single outlier can waste dynamic range for the entire tensor
- **Con**: The delayed nature means the scale may be stale

#### Block scaling

The tensor is divided into blocks (e.g., every 128 elements along a dimension), and each block gets its own scale factor. This allows different parts of the tensor to use different dynamic ranges, improving utilization of the FP8 representable range.

- **1D block scaling**: Blocks are defined along one dimension (e.g., blocks of 128 along $K$)
- **2D block scaling**: Blocks are defined as 2D tiles (e.g., 128×128)

Block scaling requires the GEMM kernel to handle per-block scale factors, which is more complex but provides better numerical accuracy.

#### Microscaling (MXFP8)

MXFP8 uses a block size of 32 elements with a shared 8-bit exponent (the "scale"). The format is standardized by the OCP Microscaling specification. On NVIDIA Blackwell GPUs, MXFP8 is natively supported by the Tensor Cores, meaning the hardware can directly consume block-scaled data without software intervention.

### Accumulation Precision

Even when inputs are in FP8, the **accumulation** (the running sum of partial products) should be in higher precision to avoid catastrophic rounding errors. Tensor Cores on Hopper and later accumulate in FP32 internally, but there is a subtlety: within a single Tensor Core MMA instruction, intermediate results may be accumulated in reduced precision.

The **split accumulator** technique addresses this by breaking the $K$-dimension summation into smaller chunks, accumulating each chunk in FP32, and then summing the chunk results. This trades some performance for significantly better numerical accuracy and is commonly used in FP8 training.

## Epilogue Fusion

After the core matrix multiply, additional operations often need to be applied to the output — adding a bias vector, applying an activation function like GELU or ReLU, or quantizing the output to a lower precision format.

Naively, each of these would require a separate kernel launch and a separate round-trip through HBM:

```
GEMM kernel: D = A × B       → write D to HBM
Bias kernel: D = D + bias     → read D, write D to HBM  
GELU kernel: D = GELU(D)      → read D, write D to HBM
```

**Epilogue fusion** performs these operations inside the GEMM kernel itself, immediately after the matrix multiply, while the output tile is still in registers:

```
Fused GEMM kernel: D = GELU(A × B + bias)  → write D to HBM once
```

This eliminates the extra memory round-trips, which can significantly improve performance — especially for memory-bound cases (small $M$).

Common fused epilogues include:

| Epilogue | Operation | Used In |
|----------|-----------|---------|
| Bias | $D = AB + \text{bias}$ | Forward pass |
| Bias + GELU | $D = \text{GELU}(AB + \text{bias})$ | Forward (feed-forward layers) |
| Bias + ReLU | $D = \text{ReLU}(AB + \text{bias})$ | Forward |
| dGELU | $D = dY \odot \text{GELU}'(\text{pre\_gelu})$ | Backward (feed-forward layers) |
| Bias gradient | $d\text{bias} = \text{colsum}(dY)$ | Backward |
| Output quantization | $D = \text{quantize}(AB)$ | FP8 forward/backward |

cuBLASLt natively supports many of these fused epilogues. For custom epilogues, CUTLASS provides a flexible epilogue visitor pattern that allows arbitrary post-processing.

## Grouped GEMM

### The Problem

In standard transformer architectures, each linear layer has one weight matrix, and the GEMM operates on the entire batch of tokens. This produces large, efficient GEMMs.

**Mixture-of-Experts (MoE)** architectures break this pattern. In MoE, a router assigns each token to one or more "experts," each of which is a separate feed-forward network with its own weight matrices. This means instead of one large GEMM, you need many small GEMMs — one per expert — each operating on a different (and unpredictable) number of tokens.

Launching many small GEMMs sequentially is inefficient because:

1. **Kernel launch overhead**: Each GEMM kernel launch has fixed overhead (~5–10 μs). With 64 or 128 experts, this adds up.
2. **Low GPU utilization**: Small GEMMs may not generate enough work to fill the GPU's thousands of cores.
3. **Wasted parallelism**: The experts are independent and could run concurrently.

### The Solution: Grouped GEMM

Grouped GEMM (also called batched-varying or array GEMM) takes a **list** of independent GEMM problems and executes them in a single kernel launch. The kernel distributes thread blocks across all the problems, balancing load automatically.

```
Individual GEMMs:              Grouped GEMM:
Expert 0: Y₀ = X₀ × W₀ᵀ      ┌─────────────────────┐
Expert 1: Y₁ = X₁ × W₁ᵀ  →   │ Single kernel launch │
Expert 2: Y₂ = X₂ × W₂ᵀ      │ handles all experts  │
...                            │ simultaneously       │
Expert N: Yₙ = Xₙ × Wₙᵀ      └─────────────────────┘
```

Each problem in the group can have **different $M$ dimensions** (different numbers of tokens per expert), but they typically share $N$ and $K$ (all experts have the same architecture).

### Implementation Approaches

There are several ways to implement grouped GEMM:

**1. Pointer-array approach (CUTLASS)**

An array of pointers to each problem's $A$, $B$, $C$, $D$ matrices and their dimensions is passed to the kernel. The kernel uses persistent thread blocks that iterate over problems, picking up new ones as they finish previous ones. This achieves good load balancing even when problem sizes vary widely.

CUTLASS 3.x on Hopper uses the `PtrArrayTmaWarpSpecializedPingpong` schedule, which leverages TMA (Tensor Memory Accelerator) for efficient data loading and uses a pingpong strategy to overlap computation with data movement.

**2. Multi-stream approach (cuBLASLt)**

Each GEMM is launched on a different CUDA stream, allowing the GPU to execute them concurrently. This is simpler but has higher overhead and less control over load balancing. Some frameworks use this as a fallback when CUTLASS grouped GEMM is not available.

**3. Triton-based approach**

Triton (a Python-based GPU kernel language) can implement grouped GEMM with dynamic problem dispatch. This is particularly common on AMD GPUs where CUTLASS is not available.

## Batched GEMM

**Batched GEMM** is a special case where all problems have the **same shape** ($M$, $N$, $K$) and the matrices are laid out at regular stride offsets in memory. This allows even more efficient implementation because the kernel doesn't need to handle variable sizes.

Classic use case: multi-head attention computes $Q \cdot K^T$ and $\text{attn} \cdot V$ across multiple heads simultaneously. Each head has the same dimensions, making this a natural batched GEMM:

$$\text{head}_i = \text{softmax}\left(\frac{Q_i \cdot K_i^T}{\sqrt{d_k}}\right) \cdot V_i \quad \text{for } i = 1, \ldots, h$$

In practice, modern training frameworks use **fused attention kernels** (FlashAttention, cuDNN fused attention) rather than explicit batched GEMM calls for attention. These fused kernels implement the entire attention mechanism — $QK^T$, softmax, dropout, $\text{attn} \cdot V$ — in a single kernel, with careful memory management to avoid materializing the full $M \times M$ attention matrix.

However, batched GEMM remains relevant for other multi-instance computations and is supported directly by cuBLAS via `cublasGemmBatched()` and `cublasGemmStridedBatched()`.

### Grouped vs. Batched: Summary

| Property | Batched GEMM | Grouped GEMM |
|----------|-------------|--------------|
| Problem shapes | All identical | Can vary (at least $M$) |
| Memory layout | Strided (regular offsets) | Pointer array (arbitrary) |
| Kernel complexity | Simpler | More complex dispatch |
| Use case | Multi-head attention, parallel heads | MoE, variable-length sequences |

## Preswizzling and Preshuffling

### What is Swizzling?

When using block-scaled FP8 or MXFP8 formats, each block of data elements has an associated scale factor. These scale factors are small arrays (e.g., one FP8 exponent per 32 or 128 elements) that the Tensor Core needs to access during computation.

The problem is that Tensor Cores expect these scale factors in a specific **interleaved layout** that matches their internal data flow — not in the straightforward linear order that is natural for software. If scale factors are stored linearly (block 0's scale, block 1's scale, block 2's scale, ...), the hardware would need to perform expensive gather operations during computation.

**Swizzling** transforms the scale factor array from its natural linear layout into the interleaved layout that the hardware expects. This is a permutation of the scale factors — the same values, rearranged in memory.

The swizzle pattern is typically a combination of:
- **Byte transpositions**: Rearranging bytes within groups to match the hardware's register-to-matrix mapping
- **Bit-level shuffles**: Using warp shuffle instructions to exchange data between threads in the pattern the Tensor Core expects

Swizzling is done **once** (when weights are quantized or at the start of a GEMM) and the swizzled layout can be cached and reused across iterations. For weights, which don't change between inference calls, swizzling during model loading amortizes the cost entirely.

Requirements for swizzled scale factors (for cuBLASLt on NVIDIA GPUs):
- Row scales must be padded to multiples of 128 rows × 4 columns
- Column scales must be padded to multiples of 4 rows × 128 columns

### What is Preshuffling?

**Preshuffling** is the AMD/ROCm equivalent of swizzling. On AMD GPUs using hipBLASLt, weight matrices for FP8 GEMM need to be rearranged into a specific layout that the Matrix Cores (AMD's equivalent of Tensor Cores) expect.

The term "preshuffle" specifically refers to reordering the **weight data itself** (not just the scale factors) into a hardware-friendly layout before the GEMM. Like swizzling, this can be done once at model load time for static weights.

### Why "Pre-"?

Both operations are prefixed with "pre-" because they happen **before** the GEMM kernel runs. The alternative — performing the rearrangement inside the GEMM kernel — would add overhead to every GEMM call. By doing it ahead of time, the GEMM kernel can assume data is already in the optimal layout and skip the rearrangement step entirely.

This is especially important for weights during inference: the weights are static, so preshuffling/preswizzling during model loading means zero overhead during the actual forward pass.

## Communication-GEMM Overlap

In distributed training across multiple GPUs, the main communication operations — **AllGather** (collecting weight shards from all GPUs) and **ReduceScatter** (distributing gradient shards across GPUs) — must happen alongside GEMM computation. Naively running communication and GEMM sequentially wastes time because while communication is happening, the GPU's compute units are idle, and vice versa.

**Communication-GEMM overlap** techniques run both simultaneously:

### Split-pipelining

The GEMM is split into chunks along one dimension. As each chunk of data arrives via AllGather, the corresponding GEMM chunk is launched immediately without waiting for the full AllGather to complete:

```
Time →
GPU:     [AllGather chunk 0][AllGather chunk 1][AllGather chunk 2]...
Compute: [  idle  ][GEMM chunk 0][GEMM chunk 1][GEMM chunk 2]...
```

### Atomic GEMM

A variant where the GEMM kernel itself uses atomic operations and counters to coordinate between chunks. Thread blocks signal completion via atomics, allowing dependent GEMM chunks and communication to proceed as soon as their inputs are ready, without explicit synchronization barriers. This enables finer-grained overlap and better resource utilization.

## GEMM Autotuning

For a given GEMM problem ($M$, $N$, $K$, data types, layout), there are often dozens of possible kernel configurations (tile sizes, pipeline stages, number of warps, split-K factor). The best configuration depends on the specific dimensions and the GPU architecture.

**Autotuning** (also called algorithm selection) tries multiple configurations and picks the fastest one:

1. **Heuristic selection**: cuBLASLt uses built-in heuristics to pick a good algorithm based on problem parameters. This is fast but may not find the optimal choice.
2. **Exhaustive search**: All available algorithms are benchmarked on the actual problem, and the fastest is selected. This gives better results but takes time. Frameworks like Transformer Engine support this via `cublasLtMatmulAlgoGetHeuristic()` with exhaustive search mode.
3. **Offline tuning**: GEMM problems are profiled offline, and the results are stored in a lookup table. At runtime, the framework looks up the best algorithm for the current problem. This amortizes the search cost.

For production training runs that execute the same GEMM shapes millions of times, autotuning is worth the upfront cost.

## GEMM in the Transformer Architecture

Let's trace how GEMMs appear in a single transformer block to make the picture concrete.

### Self-Attention Block

```
Input x (shape: [seq_len, hidden_dim])
  │
  ├─ Q = x × W_Q^T    ← GEMM 1 (or fused QKV projection)
  ├─ K = x × W_K^T    ← GEMM 2
  ├─ V = x × W_V^T    ← GEMM 3
  │
  ├─ attn = softmax(Q × K^T / √d) × V   ← Fused attention kernel
  │                                          (internally 2 batched GEMMs + softmax)
  │
  └─ out = attn × W_O^T  ← GEMM 4
```

The QKV projections are often fused into a single GEMM by concatenating $W_Q$, $W_K$, $W_V$ into one large weight matrix.

### Feed-Forward Block (MLP)

```
Input x (shape: [seq_len, hidden_dim])
  │
  ├─ h = GELU(x × W_1^T + b_1)   ← GEMM 5 (with fused bias + GELU epilogue)
  │
  └─ out = h × W_2^T + b_2        ← GEMM 6 (with fused bias epilogue)
```

For gated architectures (SwiGLU, as used in LLaMA), the first linear layer is split into two projections with an element-wise product:

```
  ├─ gate = x × W_gate^T   ← GEMM 5a
  ├─ up   = x × W_up^T     ← GEMM 5b
  ├─ h = SiLU(gate) ⊙ up
  └─ out = h × W_down^T    ← GEMM 6
```

### Count

In a single transformer block with SwiGLU MLP and fused QKV, the forward pass alone involves **4–5 GEMMs** (QKV, output projection, gate, up, down). The backward pass triples this (dgrad + wgrad for each), giving **12–15 GEMMs per block per training step**. A 70B model with 80 layers means roughly **1,000+ GEMMs per training iteration**.

## GEMM Performance: When It's Fast and When It Isn't

### Compute-bound vs. Memory-bound

A GEMM is **compute-bound** when the matrices are large enough that the GPU spends most of its time doing arithmetic rather than waiting for data. This is the ideal regime — Tensor Cores are fully utilized, and you approach peak FLOPS.

A GEMM is **memory-bound** when the matrices are small (particularly small $M$), and the GPU spends most of its time loading data from HBM rather than computing. This happens during:

- **Inference with small batch sizes**: $M$ = 1 for single-token generation
- **MoE with many experts**: Each expert might get only a handful of tokens
- **Sequence parallelism**: Splitting across devices reduces per-device $M$

The arithmetic intensity of a GEMM scales as:

$$\text{Arithmetic Intensity} \approx \frac{M \cdot N \cdot K}{M \cdot K + K \cdot N + M \cdot N}$$

For large square matrices ($M = N = K$), this approaches $M/3$, which is large. For small $M$ (e.g., $M = 1$, inference), it approaches ~1, making the operation entirely memory-bound.

### Alignment Requirements

Tensor Cores have strict alignment requirements. For FP8 GEMM on Hopper:

- $M$ must be a multiple of 8
- $K$ must be a multiple of 16
- The leading dimension must be a multiple of 16 bytes

If matrices don't meet these requirements, they must be padded, wasting memory and computation. Training frameworks typically ensure alignment by choosing hidden dimensions that are multiples of 64 or 128.

### The Split-K Technique

When $M$ is small but $K$ is large, a single GEMM kernel might not generate enough output tiles to fill the GPU. **Split-K** addresses this by partitioning the $K$ dimension across multiple thread blocks, which each compute a partial result that is then reduced:

```
Standard:     Thread block computes C[tile] = Σ_{k} A[tile, k] × B[k, tile]

Split-K (2):  Thread block 0: C_partial[tile] = Σ_{k=0..K/2} A[tile, k] × B[k, tile]
              Thread block 1: C_partial[tile] = Σ_{k=K/2..K} A[tile, k] × B[k, tile]
              Reduction: C[tile] = C_partial_0 + C_partial_1
```

This increases parallelism at the cost of an extra reduction step.

## Putting It All Together: The GEMM Call Stack

When you call `model(input)` in a training framework, here's the chain of events for a single linear layer:

1. **Framework layer** (e.g., `nn.Linear`): Decides precision, checks if FP8 is enabled.
2. **Quantization**: If using FP8, the input activations and weights are quantized to FP8 format. Scale factors are computed (delayed, block, or microscaling). For block-scaled formats, scale factors are swizzled/preshuffled into hardware-friendly layout.
3. **GEMM dispatch**: The framework selects the appropriate backend (cuBLASLt for standard GEMM, CUTLASS for grouped GEMM) and configures the epilogue (bias, activation, output quantization).
4. **Algorithm selection**: cuBLASLt heuristic (or cached autotuning result) selects the best kernel configuration.
5. **Kernel launch**: The GEMM kernel runs on the GPU. Tensor Cores execute MMA instructions. If epilogue fusion is enabled, bias/activation/quantization are applied before writing output.
6. **Communication overlap** (if distributed): AllGather/ReduceScatter may be running concurrently on the NVLink/network, with the GEMM chunked to enable pipelining.
7. **Output**: The result matrix is in HBM, ready for the next layer (or for the backward pass).

This entire sequence happens hundreds of times per training iteration, and the efficiency of each step directly impacts total training time and cost.
