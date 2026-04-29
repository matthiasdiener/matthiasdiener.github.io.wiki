# NVFP4 on ROCm


## NVFP4 Support on ROCm

Implementing NVIDIA's 4-bit Floating Point Training in Transformer Engine for AMD GPUs

Based on: "Pretraining Large Language Models with NVFP4" https://arxiv.org/abs/2509.25149

Main PRs:
- https://github.com/ROCm/TransformerEngine/pull/472 (NVFP4 cast/transpose)
- https://github.com/ROCm/TransformerEngine/pull/505 (Aristotle's NVFP4 dequant)
- https://github.com/ROCm/TransformerEngine/pull/509 (Random Hadamard Transform)
- https://github.com/ROCm/TransformerEngine/pull/518 (NVFP4 recipe+GEMM)

## Motivation: Why FP4?

Training frontier LLMs today requires tens to hundreds of yottaflops of compute,
representing a massive investment of time, energy, and hardware.

8-bit floating point (FP8) training is now widely adopted (DeepSeek-V3, Nemotron-H),
but transitioning to 4-bit floating point (FP4) could unlock further gains:

- ~2x higher math throughput compared to FP8
- ~50% memory reduction for operands compared to FP8

The challenge: quantization at 4-bit precision poses serious risks to training
stability and convergence.

This presentation covers the NVFP4 format, the training methodology that makes
it work, and how we implemented it on ROCm without native hardware support.


## Microscaling Formats Overview

Microscaling (MX) formats address the limited dynamic range of narrow
floating-point types by grouping data elements into blocks that share a common
scale factor.

| Property         | MXFP4 (OCP)               | NVFP4 (NVIDIA)             |
|------------------|----------------------------|----------------------------|
| Data format      | E2M1 (4-bit)              | E2M1 (4-bit)              |
| Scale format     | UE8M0 (power-of-2 only)   | E4M3 (fractional precision)|
| Block size       | 32 elements                | 16 elements                |
| Per-tensor scale | None                       | FP32 amax                  |
| Standard         | OCP (open)                 | NVIDIA (proprietary)       |
| HW support       | Blackwell, gfx950 (AMD)    | Blackwell only             |

Key differences: NVFP4 uses smaller blocks (16 vs 32), more precise scale
factors (E4M3 vs UE8M0), and a two-level scaling scheme (per-block E4M3 +
per-tensor FP32), giving it better numerical properties.


## FP4 (E2M1) Value Enumeration

FP4 (E2M1) has 1 sign bit, 2 exponent bits, and 1 mantissa bit. This is the
first floating-point size where listing all possible values is practical (
there are only 16, including +/-0):

```
Positive:  +0.0   +0.5   +1.0   +1.5   +2.0   +3.0   +4.0   +6.0
Negative:  -0.0   -0.5   -1.0   -1.5   -2.0   -3.0   -4.0   -6.0
```

Bit layout examples:
- 0 00 0 = +0.0
- 0 00 1 = +0.5
- 0 01 0 = +1.0
- 0 01 1 = +1.5
- 0 10 0 = +2.0
- 0 10 1 = +3.0
- 0 11 0 = +4.0
- 0 11 1 = +6.0  (max representable)

With only 16 values, lookup-table-based dequantization is natural: store all 16
decoded BF16 values in a table and index by the 4-bit nibble.


## NVFP4 Format: Two-Level Scaling

NVFP4 uses a two-level scaling scheme to fit high-precision values into FP4 range:

**Level 1: Global (per-tensor) FP32 scale**
- Computed from the tensor's absolute maximum: $s_{enc} = \frac{6 \times \text{fp8\_max}}{\text{amax}_x}$
  - $6$ = max representable in E2M1 (fp4_max)
  - $\text{fp8\_max}$ = max representable in E4M3 (448 for OCP, 240 for FNUZ)
- Remaps the entire tensor so that block scale factors fit in E4M3 range
- Stored as FP32; applied after GEMM to decode back to original range

**Level 2: Local (per-block) E4M3 scale**
- One E4M3 scale factor per block of 16 contiguous elements
- $s_{dec,b} = \frac{\text{amax}_b}{6}$ (maps block's largest value to FP4 max)
- Quantized to E4M3 after multiplying by global encode scale
- Read by Tensor Cores to descale partial dot-products

This two-level approach encodes at least 6.25% of values (the block amax values)
at near-FP8 precision, while the remaining values are stored in FP4.

[IMAGE: Reproduce paper Fig. 1 -- 16x32 matrix diagram showing FP4 data blocks
(gray), block amax elements (green), and E4M3 scale factors (yellow)]


## NVFP4 vs MXFP4: Scale Factor Precision

**MXFP4 scale factors (UE8M0) are powers of two only:**
- The block amax often falls between two powers of two
- Scale is rounded up to prevent saturation, but this wastes FP4 samples
- Example: block $\text{amax} = 3+\delta$
  - Ideal scale $= (3+\delta)/6 \approx 0.5+\delta/6$
  - Rounds up to UE8M0 $= 1.0$
  - After scaling, amax becomes $3+\delta$, quantizes to FP4 value $3$
  - FP4 values $\pm 4$ and $\pm 6$ are never used in this block
  - Dynamic range reduced from $\log_2(6/0.5) = 3.58$ to $\log_2(3/0.5) = 2.58$ binades (loses ~1 binade)

**NVFP4 scale factors (E4M3) have fractional precision:**
- 3 mantissa bits allow the scale to closely match the ideal value
- Block amax maps much closer to FP4 max representable (6.0)
- All 16 FP4 values are effectively utilized
- Full dynamic range of 3.58 binades is preserved

Result: NVFP4 gives consistently better quantization fidelity and training
convergence than MXFP4.


## NVFP4 Quantization Procedure

Given a high-precision tensor x, quantization to NVFP4 proceeds as follows:

**Step 1: Global amax**

$$\text{amax}_x = \max_i(|x_i|)$$

Single pass over entire tensor.

**Step 2: Global encode scale**

$$s_{enc} = \frac{6 \times \text{fp8\_max}}{\text{amax}_x}$$

This remaps all values into the representable range of FP4 $\times$ FP8.

**Step 3: Per-block scaling** (for each block $b$ of 16 elements)

$$\text{amax}_b = \max_{i \in b}(|x_i|)$$
$$s_{dec,b} = \frac{\text{amax}_b}{6}$$
$$s_{dec,b,e4m3} = \text{round\_to\_e4m3}(s_{dec,b} \cdot s_{enc})$$
$$s_{enc,b} = \frac{1}{\text{float32}(s_{dec,b,e4m3}) \cdot s_{dec}}$$

**Step 4: Quantize elements**

$$\hat{x}_i = q_{\text{fp4}}(x_i \cdot s_{enc,b})$$

Round to nearest E2M1 value.

**Stored data:**
  - Packed FP4 elements (2 per byte)
  - E4M3 block scale factors (1 per 16 elements)
  - FP32 global decode scale (1 per tensor)

Note: the global amax induces an extra pass through device memory -- once to
compute amax, once to scale and quantize. Delayed scaling (using previous
iteration's amax) avoids this overhead.


## Training Methodology Overview

The NVFP4 paper identifies four techniques that are each essential for stable
training of the 12B model on 10T tokens. Removing any single component degrades
convergence:

1. **Mixed precision** -- Keep ~15% of numerically sensitive layers in BF16
   (first 2 + last 8 blocks for the 12B model)

2. **Random Hadamard Transforms (RHT)** -- Apply 16x16 orthogonal rotations
   to Wgrad inputs to smooth outliers before quantization

3. **2D block scaling** -- Use 16x16 block scales for weights to ensure the
   same quantized representation in both forward and backward passes

4. **Stochastic rounding** -- Use probabilistic rounding for gradients to
   eliminate quantization bias; use round-to-nearest-even for weights
   and activations

[IMAGE: Reproduce paper Fig. 4 -- ablation chart showing relative loss
difference when removing each technique from the 12B/10T training]


## Mixed Precision Strategy

Each linear layer involves three GEMMs:
- **Fprop**: $y = Wx$ (forward pass)
- **Dgrad**: $\partial x = W^T \partial y$ (activation gradients)
- **Wgrad**: $\partial W = \partial y \cdot x^T$ (weight gradients)

Most linear layers run all three GEMMs in FP4. However:

**Sensitive layers kept in BF16:**
- First 2 blocks + last 8 blocks = 16% of 12B model's linear layers
- Last layers have the largest quantization errors in weight gradients
- Training diverges if every linear layer is quantized to FP4
- Ablation shows even just the last 4 blocks in BF16 is sufficient

**Always in original precision (BF16/FP32):**
- Attention components (softmax, Q*K^T, attn_scores * V)
- Embeddings and output projection head
- Normalization layers (RMSNorm) and non-linearities
- Optimizer states and master weights (FP32)
- Tensor parallel reductions (BF16)

[IMAGE: Reproduce paper Fig. 5 -- compute flow diagram for an NVFP4 linear
layer showing Fprop/Dgrad/Wgrad with FP4 inputs and BF16/FP32 outputs]


## Random Hadamard Transform (RHT)

**Problem:** Outliers in tensors can have a disproportionate impact on FP4 formats.
A single large value in a block of 16 forces the scale factor high, pushing
all smaller values toward zero.

**Solution:** Random Hadamard transforms redistribute outliers into an
approximately Gaussian distribution, making them easier to represent in FP4.

**How it works:**
- $x' = q(x \cdot H \cdot s)$, where $H$ is a $d \times d$ Hadamard matrix, $s$ is a random sign vector
- Orthogonality ensures the transform cancels in the dot product: $(AH)(H^T B) = AB$
- Tiled approach: each $d \times d$ tile of the tensor is multiplied by $H$
- Cost: $mkd$ multiply-adds + $d^2$ reads for $H$ (small when $d \ll m, k$)

**Design choices for 12B model:**
- Applied to Wgrad inputs only (Fprop/Dgrad: no measurable benefit or harmful)
- Matrix size $d=16$ ($d=4$ too small at scale; $d=128$ only marginal gain)
- Single random sign vector shared across all layers throughout training
- Not applied to weights (would break 2D scaling consistency)

[IMAGE: Reproduce paper Fig. 11 -- impact of RHT on different GEMMs, and
Fig. 12 -- effect of varying Hadamard matrix size]


## 2D Block Scaling for Weights

**The problem: chain rule violation**

During training, scaling operates along the dot-product dimension. The backward
pass transposes tensors, changing the dot-product dimension. This means the same
weight tensor gets quantized differently in forward vs backward:

$$y_{\text{fprop}} = w_{\text{fprop}} \cdot x \quad \text{(scaled along rows)}$$
$$\partial x = w_{\text{bprop}}^T \cdot \partial y \quad \text{(scaled along columns after transpose)}$$

When $w_{\text{fprop}} \neq w_{\text{bprop}}$, the backward pass computes gradients for a different
function than was used in the forward pass -- violating the chain rule.

**The solution: 2D block scales**

- Weights: $16 \times 16$ block scales (16 input channels $\times$ 16 output channels)
  - The same 2D block scale applies regardless of transpose
  - Same quantized weight in both forward and backward passes
- Activations/gradients: standard $1 \times 16$ blocks along dot-product dimension
  - Less sensitive to inconsistency (ablation confirms this)
  - Finer-grained scaling improves quantization accuracy

Hadamard transforms are NOT applied to weights -- they operate along the
dot-product dimension and would introduce the same inconsistency.


## Stochastic Rounding

**The problem: quantization bias in gradients**

Deterministic rounding (round-to-nearest-even) introduces systematic bias:
- Mantissa distributions may favor rounding in one direction
- Small values underflow to zero consistently
- Large values saturate to FP4 max consistently
- Bias is most pronounced in gradient tensors and compounds over training

**The solution: stochastic rounding**

For a value $v$ between two representable FP4 values $v_{lo}$ and $v_{hi}$:
- Round down to $v_{lo}$ with probability $\frac{v_{hi} - v}{v_{hi} - v_{lo}}$
- Round up to $v_{hi}$ with probability $\frac{v - v_{lo}}{v_{hi} - v_{lo}}$
- Expected value $E[\text{round}(v)] = v$ (unbiased)

**Where to apply:**
- Gradients: stochastic rounding is ESSENTIAL (12B model diverges without it)
- Weights and activations: use round-to-nearest-even (RNE)
  - SR on activations/weights CAUSES DIVERGENCE -- more quantization error
    than RNE, and the additional noise is detrimental in the forward pass
- Must apply to gradients in both Dgrad and Wgrad for proper convergence

Blackwell GPUs have native hardware support for stochastic rounding in FP4
conversion instructions.


## Training Results: 12B Model on 10T Tokens

The paper validates NVFP4 by training a 12B-parameter hybrid Mamba-Transformer
(Nemotron-H architecture) on 10 trillion tokens.

**Validation loss:**
- NVFP4 closely tracks FP8 throughout the entire 10T-token training run
- Relative loss error stays below 1% during the stable (constant LR) phase
- Widens to slightly above 1.5% during the learning rate decay phase
- Small jump at 9T tokens is due to dataset blend change, not precision

**Downstream task accuracy (FP8 vs NVFP4):**

| Category          | FP8    | NVFP4  |
|-------------------|--------|--------|
| MMLU-Pro 5-shot   | 62.62% | 62.58% |
| GSM8k CoT         | 89.08% | 92.27% |
| MATH              | 83.32% | 81.48% |
| ARC Challenge     | 91.81% | 91.81% |
| HellaSwag         | 83.83% | 83.09% |
| HumanEval (Code)  | 59.93% | 57.43% |
| Global MMLU       | 74.00% | 74.94% |

NVFP4 matches or is within noise of FP8 across knowledge, math, commonsense,
and multilingual tasks. Coding (HumanEval/MBPP) shows a small gap, likely
due to evaluation noise.

[IMAGE: Reproduce paper Fig. 2 -- validation loss curves for NVFP4 vs FP8,
and Fig. 3 -- task accuracy comparison throughout training]


## NVFP4 vs MXFP4 Training Comparison

Side-by-side comparison using an 8B hybrid Mamba-Transformer on 1T tokens,
with BF16 as the baseline.

**Relative loss error vs BF16:**
- NVFP4: ~1.5% relative error
- MXFP4: ~2.5% relative error
- NVFP4 is consistently better throughout training

**Token efficiency:**
- MXFP4 needs 36% more tokens (1.36T vs 1.0T) to match NVFP4's final loss
- This translates to a considerable increase in training time and cost

**Why NVFP4 wins:**
- Smaller blocks (16 vs 32): narrower dynamic range within each block,
  better fit of values into FP4 range
- More precise scales (E4M3 vs UE8M0): fractional precision avoids wasting
  FP4 samples and losing dynamic range
- Two-level scaling: FP32 per-tensor scale retains range that E4M3 cannot cover

[IMAGE: Reproduce paper Fig. 6a -- relative loss difference between BF16 and
NVFP4/MXFP4, and Fig. 6b -- final validation loss vs number of tokens]


## Switching to Higher Precision

For applications where minimizing the loss gap is critical, switching from
NVFP4 to higher precision during the final training phase can close the gap.

**Key findings:**
- Switching at 8.2T/10T tokens (onset of LR decay): loss matches FP8 baseline
- Most of the gap comes from quantizing tensors in the FORWARD pass
  - Switching only forward pass to BF16 at 8.2T: reduces gap from 1.5% to 0.5%
  - Switching only backward pass: no improvement
- Only ~6% of total compute needs to be in higher precision
  (roughly 1/3 of the final 18% of training)

**Recommendation:**
- Switch to BF16 (or MXFP8) shortly before the onset of learning rate decay
  for full loss recovery
- Or switch at the very end for notable improvements with minimal runtime impact

This means the vast majority of training (>80%) can run in NVFP4, with a
small tail in higher precision to match FP8 quality.

[IMAGE: Reproduce paper Fig. 7 -- validation loss curves showing different
precision switching points and their effect on the final loss]


## Why AMD HW Supports MXFP4 but Not NVFP4

**MXFP4 is an open standard (OCP Microscaling Formats v1.0):**
- Defined by the Open Compute Project with broad industry participation
- AMD gfx950 (MI325X / MI350X) has native WMMA instructions for MXFP4
- Uses UE8M0 scales (power-of-2) and 32-element blocks
- Hardware decodes FP4 data + UE8M0 scales natively in matrix cores

**NVFP4 is NVIDIA proprietary:**
- Different scale format: E4M3 (has mantissa bits) vs UE8M0 (power-of-2 only)
- Different block size: 16 elements vs 32 elements
- Different scaling architecture: two-level (FP32 + E4M3) vs single-level (UE8M0)
- Only NVIDIA Blackwell GPUs have native Tensor Core support for NVFP4

**Consequence for ROCm:**
- No hardware path to run NVFP4 GEMMs natively on AMD GPUs
- Must use a software emulation approach: dequantize to wider format, then GEMM
- MXFP4 can run natively on gfx950 but has worse convergence properties
- Trade-off: native HW speed (MXFP4) vs better numerics (NVFP4, emulated)


## E4M3 on AMD: The FNUZ Issue

NVFP4 block scales are stored in E4M3 format. But AMD and NVIDIA implement
different variants of E4M3, and this directly affects the NVFP4 scaling math.

**Two E4M3 variants:**

| Property              | E4M3 (OCP/NVIDIA)       | E4M3FNUZ (AMD)           |
|-----------------------|-------------------------|--------------------------|
| Exponent bias         | 7                       | 8                        |
| Max representable     | 448                     | 240                      |
| Min normal            | $2^{-6} = 0.015625$    | $2^{-7} = 0.0078125$     |
| Min subnormal         | $2^{-9} = 0.001953125$ | $2^{-10} = 0.000976563$  |
| NaN                   | Yes (0xFF, 0x7F)       | No (only 0x80 is NaN)    |
| Negative zero         | Yes (-0.0 exists)      | No (0x80 = NaN instead)  |
| Encoding of 0x80      | -0.0                   | NaN                      |

FNUZ = "Finite, No Unsigned Zero" -- every bit pattern except 0x80 is a
finite number, giving one extra usable value but changing the entire range.

**Impact on NVFP4 global scale formula:**

The paper defines: $s_{enc} = \frac{6 \times 448}{\text{amax}_x}$

- $448$ is the max representable in OCP E4M3 (NVIDIA)
- On AMD with E4M3FNUZ, this must become: $s_{enc} = \frac{6 \times 240}{\text{amax}_x}$
- The fp8_max constant (448 vs 240) flows through all scale computations:
  global encode scale, block scale quantization, and decode scale inversion

**Practical consequences:**
- Block scales in E4M3FNUZ have ~47% less headroom (240 vs 448)
- Tensors with very large amax values may see more values underflow to zero
  in the block scales
- The smaller exponent range (bias 8 vs 7) shifts the representable window
- All code paths that reference fp8_max or FP8_E4M3_MAX must be parameterized
  by the actual E4M3 variant in use
- Transformer Engine already handles this via fp8_max detection, but it is a
  subtle source of numerical differences between NVIDIA and AMD NVFP4 results

**gfx950 uses FNUZ; gfx1250 uses OCP E4M3 (same as NVIDIA).**


## NVFP4 GEMM on ROCm: Approach

Since AMD has no native NVFP4 Tensor Core support, we implement NVFP4 GEMMs
as a two-step process:

**Step 1: Dequantize FP4 -> BF16**
- Custom HIP kernel performs the dequantization
- LUT-based: 16-entry table indexed by 4-bit nibble value
- Each thread processes 2 FP4 elements (1 packed byte)
- For each pair: extract high/low nibbles, look up BF16 values from table,
  multiply by the E4M3 block scale (1 scale per 16 elements)
- Output: full BF16 matrix ready for GEMM

**Step 2: BF16 GEMM via hipBLASLt**
- Standard BF16 matrix multiplication using hipBLASLt
- Alpha device vector (not scalar) carries the per-tensor amax correction
  - Each output row/column scaled by the product of the two input tensors'
    global decode scales
- Accumulation in FP32, output in BF16

**Trade-off:** No hardware FP4 speedup, but preserves the numerical benefits
of NVFP4's format (smaller blocks, precise scales). The dequant kernel adds
overhead but is memory-bound and relatively fast.


## Dequant Precision: Why Not FP8?

A natural question: can we dequant NVFP4 to FP8 instead of BF16, and use a
faster FP8 GEMM? The answer depends on the scale format.

**MXFP4 -> FP8 is LOSSLESS:**
- E8M0 scales are pure powers of 2 (no mantissa bits)
- Multiplying FP4 E2M1 by a power-of-2 only shifts the exponent
- FP4 has at most 1 mantissa bit -> always fits in E4M3's 3 mantissa bits
- Example: FP4 $1.5 \times$ E8M0 scale $2^3 = 8 \to 12.0$ $\to$ FP8 exact

**NVFP4 -> FP8 is LOSSY:**
- E4M3 scales have 3 mantissa bits
- Product $\text{fp4} \times \text{e4m3\_scale}$ produces up to 4 effective mantissa bits
- FP8 E4M3 only has 3 mantissa bits $\to$ rounding error is unavoidable
- Examples:
  - FP4 $1.5 \times$ E4M3 scale $200 \to 300.0$ $\to$ nearest FP8: $288$ or $320$ (4-7% error)
  - FP4 $3.0 \times$ E4M3 scale $13.0 \to 39.0$ $\to$ nearest FP8: $40$ (2.6% error)
- Average per-element relative rounding error: ~12.5%
- Over $K=512$ dot product: absolute errors $\sim 1.0$, far above $8 \times 10^{-3}$ test tolerance

**E5M2 does not help either:** only 2 mantissa bits (worse than E4M3's 3).
Larger exponent range is irrelevant since overflow was already solved by scaling.

**Conclusion:** NVFP4 must dequant to BF16 (7 mantissa bits, ~0.8% error per
element) or FP16 (10 mantissa bits). FP8 is fundamentally too lossy.


## Workspace Management on ROCm

The NVFP4 GEMM path on ROCm requires careful workspace management to avoid
extra memory allocations.

**hipBLASLt workspace:**
- hipBLASLt already allocates a workspace buffer for GEMM internals
- We carve out additional space from this workspace for NVFP4-specific buffers

**Buffers carved from workspace:**

1. **Alpha device vector** (instead of scalar alpha)
   - Size: M floats (or N, depending on GEMM orientation)
   - Carries the per-tensor amax decode scale for each row/column
   - Computed as: $\alpha_i = s_{dec,x} \cdot s_{dec,y}$ (product of both operands'
     global decode scales)
   - hipBLASLt supports alpha as a device vector natively

2. **Dequantized BF16 buffers** for FP4 operands
   - Size: $M \times K \times \text{sizeof(BF16)}$ per operand (can be large)
   - Holds the dequantized BF16 matrix before passing to hipBLASLt
   - Buffer reuse: same buffer can be reused across GEMMs in the same layer

This approach avoids separate hipMalloc calls and reduces memory fragmentation.
The total workspace size is the max of hipBLASLt's internal need and our
dequant buffer requirements.


## RHT Implementation on ROCm

Random Hadamard Transforms are applied to Wgrad inputs before NVFP4 quantization,
consistent with the paper's methodology.

**Implementation details:**

- Hadamard matrix $H$ is $16 \times 16$ ($d=16$, matching paper's recommendation)
- Random sign vector $S$ is precomputed once at initialization
- Combined transform matrix: $H' = S \cdot H$ (diagonal sign matrix times Hadamard)

**Optimization -- precomputed transpose sign mask:**
- hadamard_matrix.scale stores the precomputed $H' = S \cdot H$
- Transposed version stored for the other operand
- Avoids recomputing the sign flip at each iteration

**Performance finding:**
- Initial approach: fused RHT + quantize kernel
- Faster approach: apply RHT to produce BF16 output into a reusable buffer,
  then call nvte_quantize_v2 separately
- The two-kernel approach is faster because nvte_quantize_v2 is highly optimized
  and the BF16 intermediate buffer is reused from the dequant workspace

**Applied to Wgrad only:**
- Wgrad inputs (activations and output gradients) are transformed
- Fprop and Dgrad inputs are NOT transformed (no benefit or harmful per ablations)
- Weights are NOT transformed (would break 2D scaling consistency)


## Recipe and Scaling Mode

NVFP4 training integrates with Transformer Engine's existing recipe infrastructure
for quantized training.

**Delayed tensor scaling:**
- The global per-tensor amax is computed from the PREVIOUS iteration's tensor
- Avoids an extra memory pass to compute amax before quantization
- The amax history is maintained and updated each iteration
- Scale factor: $s_{enc} = \frac{6 \times \text{fp8\_max}}{\text{amax\_history}}$
- Matches the approach used for FP8 delayed scaling in Transformer Engine

**NVFP scaling mode:**
- New scaling mode added alongside existing FP8 modes
- Selects NVFP4 quantization (E2M1 data + E4M3 block scales + FP32 tensor scale)
- Controls block size (16), scale format (E4M3), and rounding mode per tensor

**Per-tensor amax handling:**
- amax is tracked per tensor (weights, activations, gradients separately)
- Updated via exponential moving average or direct max across microbatches
- Shared across data-parallel replicas via allreduce

**Recipe configuration:**
- Which layers use FP4 vs BF16 (first N + last M blocks in BF16)
- Which GEMMs get RHT (Wgrad only)
- Which tensors get stochastic rounding (gradients only)
- 2D vs 1D scaling per tensor type (2D for weights, 1D for activations/gradients)


## Ablation Summary

The paper's ablation studies (Fig. 4, Appendix E) confirm that each technique
is essential for the 12B model at 10T tokens. Results from removing one
component at a time, starting from the full methodology at 3.43T tokens:

**Removing stochastic rounding (SR):**
- Gradient bias accumulates, causing significant divergence
- SR on gradients is the most critical single technique
- SR on activations/weights is harmful (increases quantization error)

**Removing Random Hadamard Transforms (RHT):**
- Loss worsens, especially at scale (12B >> 1.2B)
- Outliers in Wgrad inputs degrade weight gradient quality
- $d=16$ matrix sufficient; $d=4$ too small at 12B scale

**Removing 2D weight scaling:**
- Inconsistent weight quantization between fwd/bwd passes
- Chain rule violation causes backpropagation errors
- Weights more sensitive than activations to this inconsistency

**Reducing BF16 blocks:**
- Training diverges when all layers are FP4
- Last layers most sensitive (largest Wgrad quantization errors)
- 4 blocks sufficient for stability; 8 used conservatively

**Scale dependence:** Smaller models (1.2B on 1T tokens) are more forgiving --
some techniques show no measurable impact at small scale but become essential
at 12B / 10T tokens.

[IMAGE: Reproduce paper Fig. 8 -- combining techniques incrementally on 1.2B,
and Fig. 9 -- layer sensitivity analysis]


## Key Takeaways

1. **NVFP4 enables stable 4-bit pretraining at scale**
   - 12B-parameter model on 10 trillion tokens -- first public demonstration
     at this scale
   - Loss and downstream accuracy match FP8 baseline

2. **Four essential techniques work together**
   - Mixed precision, RHT, 2D scaling, stochastic rounding
   - Each is necessary; none is sufficient alone at large scale

3. **NVFP4 outperforms MXFP4**
   - 36% fewer tokens needed to reach the same loss
   - Smaller blocks + precise scales = better quantization fidelity

4. **Remaining gap can be closed**
   - Switch to BF16 during LR decay phase
   - Only ~6% of compute in higher precision

5. **ROCm implementation uses software emulation**
   - Dequant FP4 -> BF16, then BF16 GEMM via hipBLASLt
   - No native HW support, but preserves NVFP4's numerical advantages
   - LUT-based dequant kernel + alpha device vector for amax correction


## Current Status and Future Work

**Current ROCm status:**
- NVFP4 quantization, dequantization, and GEMM path implemented in
  Transformer Engine
- RHT, stochastic rounding, 2D scaling, delayed scaling all functional
- Integration with Megatron-LM training recipes

**Performance considerations:**
- Native Blackwell path: FP4 Tensor Cores, no dequant overhead
- ROCm emulated path: dequant + BF16 GEMM, no FP4 speedup on compute
- Memory savings from FP4 storage still apply on ROCm
- Alternative: MXFP4 native on gfx950 (faster HW path, worse numerics)

**Future directions (from the paper):**
- Quantize ALL linear layers (currently 15% kept in BF16)
- Extend FP4 to attention components and communication paths
- Evaluate on mixture-of-experts architectures
- Scale to larger models and longer token horizons
- Post-training FP4 applications (inference, fine-tuning)

**ROCm-specific future work:**
- Potential MXFP4 native path on gfx950 as a complementary option
- Fused dequant + GEMM kernels for reduced overhead
- Performance benchmarking vs FP8 and BF16 baselines


## References

**Primary:**
- "Pretraining Large Language Models with NVFP4" -- arXiv:2509.25149 (2025)
- OCP Microscaling Formats (MX) Specification v1.0 (2023)
- Transformer Engine NVFP4 support -- github.com/NVIDIA/TransformerEngine/pull/2177

**Related FP4 training work:**
- Castro et al., "Quartet: Native FP4 Training Can Be Optimal for LLMs" (2025)
- Chmiel et al., "FP4 All the Way: Fully Quantized Training of LLMs" (2025)
- Tseng et al., "Training LLMs with MXFP4" (2025)
- Wang et al., "Optimizing LLM Training Using FP4 Quantization" (2025)

**Foundations:**
- Micikevicius et al., "FP8 Formats for Deep Learning" (2022)
- Rouhani et al., "Microscaling Data Formats for Deep Learning" (2023)
- Ashkboos et al., "HALO: Hadamard-Assisted Lower-Precision Optimization" (2025)

**ROCm / AMD:**
- hipBLASLt documentation
- AMD Instinct MI325X / gfx950 architecture
