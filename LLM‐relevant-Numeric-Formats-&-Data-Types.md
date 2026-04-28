```mermaid
graph TD
    subgraph Training["Training (typical BF16/FP8 mixed precision)"]
        FP32["FP32\nmaster weights & optimizer states"]
        BF16["BF16\ncompute default"]
        TF32["TF32\nNVIDIA internal (Ampere+)"]
        FP8T["FP8 e4m3 / e5m2\nforward + backward (H100+)"]
        MXFP8T["MXFP8\nforward + backward (Blackwell / CDNA4)"]
    end
    subgraph Inference["Inference / Serving"]
        BF16I["BF16\nbaseline"]
        FP16I["FP16\nolder hardware"]
        INT8I["INT8\nquantized weights"]
        INT4I["INT4 / NF4\nquantized weights"]
        FP8I["FP8 e4m3\nweights + KV cache"]
        MXFP6I["MXFP6\nweight compression"]
        NVFP4I["NVFP4\nBlackwell inference"]
        MXFP4I["MXFP4\nBlackwell / CDNA4 inference"]
    end
    subgraph Rare["Rarely used in LLMs"]
        FP64["FP64"]
        INT2["INT2"]
        BF8["BF8 / FP8 e5m2\ngradient format alias"]
    end
```
 
---
 
## 1. FP64 (Double Precision)
 
64-bit IEEE 754 floating point. Standard precision for scientific computing and numerical
methods. Not used in LLM training or inference, the memory cost is prohibitive and the extra
precision is unnecessary. Occasionally appears in loss scaling bookkeeping or custom CUDA
kernels where numerical stability is critical, but this is rare.
 
---
 
## 2. FP32 (Single Precision)
 
32-bit IEEE 754 floating point: 1 sign bit, 8 exponent bits, 23 mantissa bits. The historical
default for deep learning and still the standard for **master weights** in mixed-precision
training, optimizer states (Adam moments) and weight copies are kept in FP32 to preserve
update fidelity, even when forward and backward passes run in lower precision.
 
| Property | Value |
|---|---|
| Format | `[S:1][E:8][M:23]` |
| Range | ~±3.4 × 10³⁸ |
| Precision | ~7 decimal digits |
 
Pure FP32 training is still used for small models or when numerical stability is paramount,
but for anything at scale it has been largely displaced by BF16 compute with FP32 master weights.
 
---
 
## 3. TF32 (TensorFloat-32)
 
An NVIDIA-proprietary format introduced with the Ampere architecture (A100). Not a true
storage format, it exists only inside Tensor Core compute units. TF32 uses the same 8-bit
exponent as FP32 (preserving dynamic range) but truncates the mantissa to 10 bits (matching
FP16's mantissa width).
 
| Property | Value |
|---|---|
| Format | `[S:1][E:8][M:10]` (19 bits total, stored/transferred as FP32) |
| Range | ~±3.4 × 10³⁸ (same as FP32) |
| Precision | ~3 decimal digits (same as FP16) |
 
The practical effect: on A100+, PyTorch matrix multiplications silently use TF32 by default
(`torch.backends.cuda.matmul.allow_tf32 = True`), giving roughly 8× the throughput of FP32
CUDA Core math with negligible accuracy loss for most training workloads. Users often
don't realize they're using it.
 
---
 
## 4. FP16 (Half Precision)
 
16-bit IEEE 754 floating point: 1 sign bit, 5 exponent bits, 10 mantissa bits.
 
| Property | Value |
|---|---|
| Format | `[S:1][E:5][M:10]` |
| Range | ~±65,504 |
| Precision | ~3 decimal digits |
 
FP16 was the dominant low-precision training format before BF16 became widespread. Its
critical weakness is its **narrow dynamic range**, the small exponent means values above
65,504 overflow to infinity, which frequently happens with large activations or gradients
during training. This necessitates loss scaling to shift gradient magnitudes into a
representable range.
 
FP16 remains common for **inference** on older hardware (pre-Ampere NVIDIA, many consumer
GPUs) where BF16 support is absent, and is still the default half-precision format on some
non-NVIDIA accelerators.
 
---
 
## 5. BF16 (BFloat16)
 
16-bit floating point developed by Google Brain. Shares the same **8-bit exponent as FP32**
but uses only 7 mantissa bits. This design choice is deliberate: BF16 can represent the same
range of values as FP32, making it trivially safe to truncate FP32 weights to BF16 without
overflow.
 
| Property | Value |
|---|---|
| Format | `[S:1][E:8][M:7]` |
| Range | ~±3.4 × 10³⁸ (same as FP32) |
| Precision | ~2–3 decimal digits |
 
BF16 has become the **default training precision** for large language models on modern
hardware. Virtually all major frameworks default to BF16 mixed precision when running on
A100, H100, AMD MI300X, or Google TPUs. The loss scaling machinery required for FP16 is
unnecessary with BF16.
 
```mermaid
graph LR
    subgraph fp32["FP32 — 32 bits"]
        A["S(1) | Exponent(8) | Mantissa(23)"]
    end
    subgraph bf16["BF16 — 16 bits"]
        B["S(1) | Exponent(8) | Mantissa(7)"]
    end
    subgraph fp16["FP16 — 16 bits"]
        C["S(1) | Exponent(5) | Mantissa(10)"]
    end
    fp32 -->|"truncate mantissa\nsame exponent range"| bf16
    fp32 -->|"narrow exponent\nmore mantissa bits"| fp16
```
 
The tradeoff versus FP16: BF16 has lower mantissa precision (more rounding error per
operation) but this rarely matters in practice, gradient noise in SGD-like optimizers
dwarfs rounding noise. The stability benefit of the wide exponent is decisive.
 
---
 
## 6. FP8 e4m3 (OCP)
 
8-bit floating point with 4 exponent bits and 3 mantissa bits, as defined in the OCP FP8
specification (co-authored by NVIDIA, Arm, and Intel). Prioritizes **precision over range**
and is the standard format for **weights and activations** in the forward pass.
 
| Property | Value |
|---|---|
| Format | `[S:1][E:4][M:3]` |
| Max value | 448 |
| NaN encoding | `S.1111.111` only — no infinities; all other max-exponent encodings are finite |
| Zeros | +0 and −0 both represented |
 
FP8 e4m3 delivers roughly **2× the throughput** of BF16 on H100 Tensor Cores. The narrow
range requires careful **per-tensor or per-channel scaling** to keep activations within
representable bounds, managed by NVIDIA's Transformer Engine library. The MXFP8 variant on
Blackwell and CDNA4 moves this scaling into hardware.
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| NVIDIA H100 / H200 | Native OCP e4m3 via Transformer Engine (software-managed scaling) |
| NVIDIA Blackwell (B100/B200/GB200+) | Native OCP e4m3 and MXFP8 |
| AMD MI300X / MI325X (CDNA3) | Not natively supported — uses FNUZ variant instead |
| AMD MI350X / MI355X (CDNA4) | Native OCP e4m3 supported alongside FNUZ |
 
---
 
## 7. FP8 e5m2 / BF8 (OCP)
 
8-bit floating point with 5 exponent bits and 2 mantissa bits. Prioritizes **range over
precision** and is used for **gradients** in the backward pass, where the wider dynamic range
better accommodates gradient tensors with varied magnitudes.
 
| Property | Value |
|---|---|
| Format | `[S:1][E:5][M:2]` |
| Max value | 57,344 |
| Zeros | +0 and −0 both represented |
| Special values | Infinities and NaN supported (IEEE-compatible) |
 
**BF8** is an alternate name for this E5M2 encoding, by analogy with the BF16 naming
convention, just as BF16 shares its exponent width with FP32, BF8/FP8-E5M2 shares its
5-bit exponent width with FP16, giving it the same dynamic range as FP16 in only 8 bits.
The BF8 name appears in Intel and some Arm documentation; NVIDIA uses E5M2. They are the
same format.
 
```mermaid
graph LR
    FWD["Forward Pass\nWeights + Activations"] -->|"FP8 e4m3\nhigh precision"| LOSS["Loss"]
    LOSS -->|"FP8 e5m2 / BF8\nhigh range"| BWD["Backward Pass\nGradients"]
    BWD --> OPT["Optimizer Step\nFP32 master weights"]
```
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| NVIDIA H100 / H200 | Native OCP e5m2 via Transformer Engine |
| NVIDIA Blackwell | Native OCP e5m2 and MXFP8 E5M2 |
| AMD MI300X / MI325X (CDNA3) | Uses E5M2FNUZ natively instead of OCP e5m2 |
| AMD MI350X / MI355X (CDNA4) | Native OCP e5m2 supported alongside FNUZ |
 
---
 
## 8. FP8 FNUZ Variants (E4M3FNUZ / E5M2FNUZ)
 
**FNUZ** stands for **Finite and NaN, Unsigned Zero**. It is an alternative FP8 encoding
that modifies the OCP specification in two ways:
 
1. **No infinities** — the bit patterns that would encode ±inf are instead used for
   additional finite numbers, expanding the representable range.
2. **No negative zero** — only a single zero representation exists (`0.000.0000`), freeing
   the −0 encoding (`1.000.0000`) to serve as the **sole NaN** representation.
The NaN encoding is therefore `1.000.0000` (sign bit set, all other bits zero) — the
opposite polarity from the OCP convention. This is a critical interoperability detail:
an OCP FP8 NaN bit pattern does not decode as NaN in FNUZ, and vice versa.
 
```mermaid
graph TD
    subgraph OCP["OCP FP8 E4M3"]
        O1["+0:  0.0000.000"]
        O2["-0:  1.0000.000  (valid negative zero)"]
        O3["NaN: S.1111.111  (two patterns)"]
        O4["No infinities"]
        O5["Max value: 448"]
    end
    subgraph FNUZ["FP8 E4M3FNUZ (AMD CDNA3)"]
        F1["+0 only: 0.0000.000"]
        F2["NaN:      1.0000.000  (was -0)"]
        F3["No infinities, no -0"]
        F4["Extra exponent value from freed -0"]
        F5["Max value: 240"]
    end
```
 
The FNUZ variants exist because **AMD CDNA3 hardware** (MI300X, MI300A, MI325X —
architecture codename `gfx94x`) implements FP8 with the FNUZ encoding natively. This was
AMD's hardware design choice before the OCP standard was finalized and broadly adopted.
 
The practical consequence is a **format incompatibility between H100 and MI300X**: a model
quantized to OCP FP8 for H100 cannot be directly deployed on MI300X without conversion.
Scaling factors must also be adjusted (multiplied by 2 for QuantizeLinear ops, divided by 2
for DequantizeLinear) because the maximum representable values differ between the two
encodings (OCP E4M3 max = 448, FNUZ E4M3 max = 240 — a factor of ~1.87×). In ROCm/HIP,
when running on a `gfx94x` device, `float8` types **default silently to FNUZ**, which can
surprise developers coming from CUDA. High-level frameworks like PyTorch with ROCm handle
the conversion largely transparently via ROCm libraries (MIGraphX, rocBLAS).
 
**Variants:**
 
| Format | Exponent | Mantissa | Max value | Typical use |
|---|---|---|---|---|
| E4M3FNUZ | 4 bits | 3 bits | 240 | Weights, activations (forward pass) |
| E5M2FNUZ | 5 bits | 2 bits | 57,344 | Gradients (backward pass) |
 
Note that E5M2FNUZ has the same max value as OCP E5M2, the extra exponent value gained
from removing −0 in the 5-exponent case does not increase the numerical maximum for this
particular encoding.
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| AMD MI300X, MI300A, MI325X (CDNA3 / gfx94x) | FNUZ only — native Matrix Core acceleration for E4M3FNUZ and E5M2FNUZ; OCP FP8 not natively accelerated |
| AMD MI350X / MI355X (CDNA4) | Both FNUZ and OCP FP8 natively supported |
| NVIDIA H100 / H200 / Blackwell | OCP only — FNUZ not supported in hardware |
 
---
 
## 9. INT8
 
8-bit signed integer. The workhorse format for **post-training quantization (PTQ)** of LLM
weights and activations for inference. Offers 2× memory reduction over FP16/BF16 and higher
throughput on hardware with native INT8 support (NVIDIA Turing+, AMD CDNA2+, all modern
accelerators).
 
Weights quantized to INT8 are typically **dequantized to FP16/BF16 just before the GEMM**
(weight-only quantization), or both weights and activations are kept as INT8 throughout the
matmul (activation quantization), depending on the serving stack.
 
The main challenge is **outlier activations**, certain dimensions of transformer hidden
states develop very large magnitudes during training, which destroy quantization precision.
SmoothQuant and LLM.int8() are the principal techniques for handling this.
 
---
 
## 10. INT4
 
4-bit signed integer. Enables 4× memory reduction over FP16, making it the key format for
running large models on consumer hardware. INT4 quantization is almost always **weight-only**
— activations remain in FP16/BF16. The low precision makes naive per-tensor quantization
lossy; group quantization (separate scale per 128 weights) is standard practice.
 
Major quantization methods targeting INT4: GPTQ, AWQ, AQLM.
 
---
 
## 11. NF4 (NormalFloat4)
 
A 4-bit data type introduced in QLoRA (Dettmers et al., 2023). Unlike uniform INT4, NF4
uses **quantile quantization**, its 16 discrete values are spaced to match the quantiles
of a standard normal distribution, which closely approximates the empirical distribution of
pretrained neural network weights. This gives lower quantization error than INT4 for the
specific case of normally-distributed weights.
 
NF4 is implemented in bitsandbytes and is the default weight format for QLoRA fine-tuning.
 
---
 
## 12. Microscaling (MX) Formats — Overview
 
The **Microscaling (MX)** format family is an open standard developed jointly by AMD, Arm,
Intel, Meta, Microsoft, NVIDIA, and Qualcomm and published through the Open Compute Project
(OCP MX Specification v1.0). The MX specification defines four concrete data types:
MXFP8, MXFP6, MXFP4, and MXINT8.
 
The central idea is **block floating point with a hardware-managed shared scale**. Rather
than assigning a scale factor per tensor (coarse) or per element (expensive), MX formats
assign one scale to every block of **32 contiguous elements**. The scale is stored in
**E8M0**, an 8-bit unsigned exponent representing a power of two, adding only 0.25 bits
of overhead per element.
 
```mermaid
graph TD
    subgraph "MX Block Structure (32 elements)"
        S["Shared Scale\nE8M0 — 8 bits\none power-of-two exponent"]
        E0["elem[0]\n4–8 bits"]
        E1["elem[1]\n4–8 bits"]
        ED["..."]
        E31["elem[31]\n4–8 bits"]
        S --> E0
        S --> E1
        S --> ED
        S --> E31
    end
```
 
This design is a deliberate middle ground: coarser than per-channel scaling (lower overhead,
hardware-friendly) but far finer than per-tensor scaling (much better accuracy for tensors
with rapidly varying local dynamic range). The key hardware benefit is that scale application
happens inside the matrix multiply unit without programmer intervention.
 
```mermaid
graph LR
    subgraph "MX format family"
        MXFP8["MXFP8\nE5M2 or E4M3\n8-bit elements"]
        MXFP6["MXFP6\nE3M2 or E2M3\n6-bit elements"]
        MXFP4["MXFP4\nE2M1\n4-bit elements"]
        MXINT8["MXINT8\nINT8\n8-bit elements"]
    end
    SC["E8M0 shared scale\n1 per 32 elements"]
    MXFP8 --- SC
    MXFP6 --- SC
    MXFP4 --- SC
    MXINT8 --- SC
```
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| NVIDIA Blackwell (B100/B200/GB200+) | Native MXFP8, MXFP6, MXFP4 in 5th-gen Tensor Cores |
| AMD MI350X / MI355X (CDNA4) | Native MXFP8 (OCP and FNUZ), MXFP6, MXFP4 with block exponent scaling |
| AMD MI300X / MI325X (CDNA3) | No native MX format support (FP8 only, FNUZ variant) |
| Qualcomm, Intel | Roadmap commitments as MX Alliance members |
 
---
 
## 13. MXFP8
 
The 8-bit member of the MX family. MXFP8 defines two element variants, **E4M3** and
**E5M2**, using the OCP FP8 encodings combined with the MX block scaling mechanism
(one E8M0 scale per 32 elements).
 
| Variant | Exponent | Mantissa | Typical use |
|---|---|---|---|
| MXFP8 E4M3 | 4 bits | 3 bits | Weights, activations (forward pass) |
| MXFP8 E5M2 | 5 bits | 2 bits | Gradients (backward pass) |
 
The critical difference from scalar FP8 (H100/Transformer Engine) is in **how scaling is
managed**. Scalar FP8 requires software-computed per-tensor scale factors via custom CUDA
kernels and amax history tracking. MXFP8 moves this into hardware: the Tensor Core / Matrix
Core reads the E8M0 block scale automatically during the GEMM, eliminating most of the
software complexity.
 
Research has confirmed MXFP8 enables LLM **pre-training at 8-bit precision** matching BF16
accuracy, provided the scale factor computation uses round-to-infinity rather than the
OCP-default round-to-nearest (which can cause divergence at large token horizons). NVIDIA's
Transformer Engine implements this recipe via cuDNN/cuBLAS conversion numerics.
 
```mermaid
graph LR
    BF16["BF16 tensor"] -->|"compute E8M0 scale\nper 32 elements"| MXFP8["MXFP8 blocks\nelement + shared scale"]
    MXFP8 -->|"hardware applies scale\nduring GEMM"| ACC["FP32 accumulator"]
    ACC --> OUT["BF16 output"]
```
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| NVIDIA H100 / H200 | Scalar OCP FP8 via Transformer Engine (software-managed) — not native MX |
| NVIDIA Blackwell | Native MXFP8 (OCP E4M3 and E5M2) |
| AMD MI350X / MI355X (CDNA4) | Native MXFP8 with block exponent scaling; supports OCP and FNUZ element encodings |
| AMD MI300X / MI325X (CDNA3) | Scalar FP8 FNUZ only — no MX block scaling hardware |
 
---
 
## 14. MXFP6
 
The 6-bit member of the MX family. MXFP6 is a novel precision point with no scalar
predecessor, it exists only within the MX framework. Two element variants are defined:
 
| Variant | Exponent | Mantissa | Notes |
|---|---|---|---|
| MXFP6 E3M2 | 3 bits | 2 bits | More range; better for training gradient tensors |
| MXFP6 E2M3 | 2 bits | 3 bits | More precision; better for direct-cast inference |
 
MXFP6 sits at a compelling accuracy-efficiency point. It delivers **25% memory savings over
FP8** and the OCP whitepaper reports that MXFP6 is the lowest-precision format at which
generative LLM training converges without changes to the training recipe, MXFP6 weights,
activations, and gradients can all replace BF16 with negligible loss penalty. MXFP6 E2M3
achieves close-to-parity with FP32 after quantization-aware finetuning.
 
For inference without native MXFP6 hardware, Qualcomm demonstrated software-emulated MXFP6
weight compression on their Cloud AI 100 accelerator, achieving up to 2× token throughput
improvement over FP16 with on-the-fly decompression running in parallel with weight fetching.
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| NVIDIA Blackwell | Native MXFP6 (E3M2 and E2M3) |
| AMD MI350X / MI355X (CDNA4) | Native MXFP6; FP6 runs at the same Matrix Core throughput rate as FP4, making it a particularly attractive accuracy-efficiency tradeoff on this hardware |
| AMD MI300X / MI325X (CDNA3) | No native FP6 support |
| Qualcomm Cloud AI 100 | Software emulation only |
 
---
 
## 15. MXFP4
 
The 4-bit member of the MX family. MXFP4 uses a single element format: **E2M1** (1 sign
bit, 2 exponent bits, 1 mantissa bit), giving only 16 distinct representable values. The
per-block E8M0 scale compensates by matching the local dynamic range of each 32-element group.
 
| Property | Value |
|---|---|
| Format | `[S:1][E:2][M:1]` — 16 representable values in range ≈ [−6, +6] |
| Block scale | E8M0, 1 per 32 elements |
| Effective overhead | 4.25 bits/element |
 
MXFP4 is primarily an **inference format**. The OCP whitepaper demonstrated that training
with MXFP4 weights and MXFP6 activations/gradients is feasible with only a minor loss
penalty. The main accuracy limitation versus NVFP4 is the coarser block size: 32 elements
per scale cannot track rapid changes in local dynamic range within a tensor. NVFP4 halves
this to 16 elements, which is the primary source of its accuracy advantage.
 
```mermaid
graph TD
    FP4["FP4 scalar\nE2M1, no block scale\nlowest accuracy"]
    MXFP4["MXFP4\nE2M1 + E8M0\nper 32 elements\nopen standard"]
    NVFP4["NVFP4\nE2M1 + FP8 E4M3\nper 16 elements\n+ global FP32 scale\nNVIDIA proprietary"]
    FP4 -->|"add block scaling"| MXFP4
    MXFP4 -->|"finer blocks +\nhierarchical scaling"| NVFP4
```
 
**Hardware support:**
 
| Accelerator | Support |
|---|---|
| NVIDIA Blackwell | Native MXFP4 |
| AMD MI350X / MI355X (CDNA4) | Native MXFP4; CDNA4 MFMA instruction supports independently selecting FP8, FP6, or FP4 element types for A and B input matrices |
| AMD MI300X / MI325X (CDNA3) | No native FP4 support |
 
---
 
## 16. NVFP4
 
NVIDIA's proprietary 4-bit floating point format, introduced with the Blackwell GPU
architecture. Like MXFP4, NVFP4 uses the **E2M1 element encoding** but improves on MXFP4
in two important ways:
 
**1. Finer block size: 16 elements instead of 32.**
Each group of 16 FP4 values shares one scale, giving twice as many scaling opportunities
per tensor. This is the primary accuracy improvement, tensors with rapidly varying local
magnitude benefit substantially from tighter grouping.
 
**2. Hierarchical (two-level) scaling.**
NVFP4 pairs a per-block **FP8 E4M3 scale** (one per 16 elements) with a global **FP32
scale** applied across the entire tensor. This two-level scheme allows per-block scales to
be stored compactly in FP8 without sacrificing overall dynamic range.
 
```mermaid
graph TD
    subgraph "NVFP4 two-level scaling hierarchy"
        G["Global FP32 scale\nper tensor"]
        B0["Block FP8 E4M3 scale\nper 16 elements"]
        B1["Block FP8 E4M3 scale\nper 16 elements"]
        BD["..."]
        V0["FP4 E2M1 values ×16"]
        V1["FP4 E2M1 values ×16"]
        G --> B0
        G --> B1
        G --> BD
        B0 --> V0
        B1 --> V1
    end
```
 
The Blackwell Tensor Core applies block scales automatically during GEMM. Two FP4 values
are packed per byte in memory.
 
**Performance on Blackwell:**
 
| Metric | Value |
|---|---|
| Throughput vs BF16 | 4× on GB200; 6× on GB300 |
| Memory vs FP16 | ~3.5× reduction |
| Memory vs FP8 | ~1.8× reduction |
| Inference accuracy | < 1% degradation on standard LLM benchmarks for most models |
 
NVFP4 is primarily a **weight quantization format for inference**, supported by TensorRT-LLM
via the TensorRT Model Optimizer (PTQ and QAT workflows). NVIDIA has also demonstrated
end-to-end **FP4 pre-training** of a 12B parameter model over 10 trillion tokens
(TetraJet-v2 recipe), the first known large-scale stable training run at 4-bit precision.
 
**NVFP4 vs MXFP4:**
 
| Property | MXFP4 | NVFP4 |
|---|---|---|
| Element format | E2M1 | E2M1 |
| Block size | 32 elements | 16 elements |
| Block scale | E8M0 (8-bit) | FP8 E4M3 (8-bit) |
| Global scale | None | FP32 |
| Standard | OCP open spec | NVIDIA proprietary |
| Hardware | Blackwell + CDNA4 + roadmap | Blackwell only |
 
---
 
## 17. Block Floating Point
 
A number representation where a **group of values shares a single exponent**, with each
value storing only a mantissa. Reduces memory and compute cost versus full floating point
while preserving more dynamic range than pure integer formats. The key tradeoff is block
size: smaller blocks track local dynamic range better (higher accuracy) but add more scale
storage overhead.
 
The MX format family (block size 32, E8M0 scale) and NVFP4 (block size 16, FP8 E4M3 scale)
are the most prominent modern applications in LLM compute. Earlier block-float research
(MSFP from Microsoft, SMX) explored different block sizes and scale encodings; the OCP MX
spec represents the industry convergence point.
 
---
 
## 18. Loss Scaling
 
A technique required for stable FP16 mixed-precision training. Gradients in FP16 frequently
**underflow to zero**, their true magnitudes fall below the smallest representable FP16
value (~6 × 10⁻⁵). Loss scaling multiplies the loss by a large scalar before the backward
pass, shifting gradient magnitudes upward into the representable FP16 range, then divides
the gradients back before the optimizer step.
 
**Dynamic loss scaling** (the standard approach) automatically increases the scale factor
when no overflow is detected and decreases it after an overflow, requiring no manual tuning.
Loss scaling is unnecessary with BF16 due to its wider exponent range, and is one of the
primary reasons the field migrated from FP16 to BF16 as the default.
 
---
 
## 19. Stochastic Rounding
 
A rounding mode where a value is rounded up or down **probabilistically**, with probability
proportional to proximity to each neighbor. A value 70% of the way between two representable
values rounds up 70% of the time. This produces **unbiased rounding in expectation**,
compared to the systematic bias of round-to-nearest-even.
 
Used in some low-precision training schemes (FP8, MXFP8) to prevent systematic
underrepresentation of small weight updates that would otherwise consistently round to zero.
Blackwell Tensor Cores support stochastic rounding natively. On older hardware it is
emulated in software. Note: the MXFP8 pre-training literature uses round-to-infinity for
scale factors as a separate technique, this is not stochastic rounding.
 
---
 
## 20. Subnormal Numbers
 
Floating point values smaller than the minimum normalized value, represented with a fixed
exponent and reduced mantissa precision. Subnormals extend the representable range near zero
but are handled in **software on most GPUs**, making operations on them dramatically slower
(10–100×). In LLM training, encountering subnormals usually signals a numerical problem.
Most frameworks and CUDA kernels flush subnormals to zero (`--ftz=true`) to avoid the
performance penalty.
 
---
 
## 21. Overflow / Underflow
 
**Overflow:** a value exceeds the maximum representable value for a format, producing `inf`
or saturating to max (format-dependent). Common in FP16 training with large activations or
gradient norms.
 
**Underflow:** a value is smaller than the minimum normalized value, becoming a subnormal or
flushing to zero. Common with small gradients in FP16.
 
Both are primary motivations for preferring BF16 over FP16 in modern training pipelines.
FP8 e4m3, with its maximum value of 448, is particularly vulnerable to overflow when handling
tensors with outlier values, which is why per-tensor or per-channel scaling is mandatory.
 
---
 
## 22. INT2
 
2-bit integer quantization. Extreme compression (16× vs FP32) with significant quality
degradation for most models. An active research area but not yet practical for general
production use. Primarily explored for very large models where even INT4 memory costs are
prohibitive. Some work combines INT2 weights with higher-precision activations to limit
accuracy loss.