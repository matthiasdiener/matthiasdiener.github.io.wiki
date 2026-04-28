<html>
<body>
<!--StartFragment--><html><head></head><body><h1>Numeric Formats &amp; Data Types</h1>
<pre><code class="language-mermaid">graph TD
    subgraph Training["Training (typical BF16/FP8 mixed precision)"]
        FP32["FP32\nmaster weights &amp; optimizer states"]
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
        BF8["BF8 / FP8 e5m2\n(gradient format alias)"]
    end
</code></pre>
<hr>
<h2>FP64 (Double Precision)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32">FP32</a></p>
<p>64-bit IEEE 754 floating point. Standard precision for scientific computing and numerical
methods. Not used in LLM training or inference — the memory cost is prohibitive and the extra
precision is unnecessary. Occasionally appears in loss scaling bookkeeping or custom CUDA
kernels where numerical stability is critical, but this is rare.</p>
<hr>
<h2>FP32 (Single Precision)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tf32">TF32</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling">Loss Scaling</a></p>
<p>32-bit IEEE 754 floating point: 1 sign bit, 8 exponent bits, 23 mantissa bits. The historical
default for deep learning and still the standard for <strong>master weights</strong> in mixed-precision
training — optimizer states (Adam moments) and weight copies are kept in FP32 to preserve
update fidelity, even when forward and backward passes run in lower precision.</p>
<p><strong>Format:</strong> <code>[S:1][E:8][M:23]</code><br>
<strong>Range:</strong> ~±3.4 × 10³⁸<br>
<strong>Precision:</strong> ~7 decimal digits</p>
<p>Pure FP32 training is still used for small models or when numerical stability is paramount,
but for anything at scale it has been largely displaced by BF16 compute with FP32 master weights.</p>
<hr>
<h2>TF32 (TensorFloat-32)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32">FP32</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tensor-core">Tensor Core</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#gemm">GEMM</a></p>
<p>An NVIDIA-proprietary format introduced with the Ampere architecture (A100). Not a true
storage format — it exists only inside Tensor Core compute units. TF32 uses the same 8-bit
exponent as FP32 (preserving dynamic range) but truncates the mantissa to 10 bits (matching
FP16's mantissa width).</p>
<p><strong>Format:</strong> <code>[S:1][E:8][M:10]</code> (19 bits total, stored/transferred as FP32)</p>
<p>The practical effect: on A100+, PyTorch matrix multiplications silently use TF32 by default
(<code>torch.backends.cuda.matmul.allow_tf32 = True</code>), giving roughly 8× the throughput of FP32
Tensor Core math with negligible accuracy loss for most training workloads. Users often
don't realize they're using it.</p>
<hr>
<h2>FP16 (Half Precision)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling">Loss Scaling</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a></p>
<p>16-bit IEEE 754 floating point: 1 sign bit, 5 exponent bits, 10 mantissa bits.</p>
<p><strong>Format:</strong> <code>[S:1][E:5][M:10]</code><br>
<strong>Range:</strong> ~±65,504 (max representable value)<br>
<strong>Precision:</strong> ~3 decimal digits</p>
<p>FP16 was the dominant low-precision training format before BF16 became widespread. Its
critical weakness is its <strong>narrow dynamic range</strong> — the small exponent means values above
65,504 overflow to infinity, which frequently happens with large activations or gradients
during training. This necessitates <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling">Loss Scaling</a> to shift gradient magnitudes
into a representable range.</p>
<p>FP16 remains common for <strong>inference</strong> on older hardware (pre-Ampere NVIDIA, many consumer
GPUs) where BF16 support is absent, and is still the default half-precision format on some
non-NVIDIA accelerators.</p>
<hr>
<h2>BF16 (BFloat16)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32">FP32</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision">FP16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tf32">TF32</a></p>
<p>16-bit floating point developed by Google Brain. Shares the same <strong>8-bit exponent as FP32</strong>
but uses only 7 mantissa bits. This design choice is deliberate: BF16 can represent the same
range of values as FP32, making it trivially safe to truncate FP32 weights to BF16 without
overflow.</p>
<p><strong>Format:</strong> <code>[S:1][E:8][M:7]</code><br>
<strong>Range:</strong> ~±3.4 × 10³⁸ (same as FP32)<br>
<strong>Precision:</strong> ~2–3 decimal digits</p>
<p>BF16 has become the <strong>default training precision</strong> for large language models on modern
hardware. Virtually all major frameworks default to BF16 mixed precision when running on
A100, H100, AMD MI300X, or Google TPUs. The loss scaling machinery required for FP16 is
unnecessary with BF16.</p>
<pre><code class="language-mermaid">graph LR
    subgraph fp32["FP32 — 32 bits"]
        A["S(1) | Exponent(8) | Mantissa(23)"]
    end
    subgraph bf16["BF16 — 16 bits"]
        B["S(1) | Exponent(8) | Mantissa(7)"]
    end
    subgraph fp16["FP16 — 16 bits"]
        C["S(1) | Exponent(5) | Mantissa(10)"]
    end
    fp32 --&gt;|"truncate mantissa\nsame exponent range"| bf16
    fp32 --&gt;|"narrow exponent\nmore mantissa bits"| fp16
</code></pre>
<p>The tradeoff versus FP16: BF16 has lower mantissa precision (more rounding error per
operation) but this rarely matters in practice — gradient noise in SGD-like optimizers
dwarfs rounding noise. The stability benefit of the wide exponent is decisive.</p>
<hr>
<h2>FP8 e4m3 (OCP)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e5m2--bf8-ocp">FP8 e5m2 / BF8 (OCP)</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz">FP8 FNUZ variants</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8">MXFP8</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#transformer-engine">Transformer Engine</a></p>
<p>8-bit floating point with 4 exponent bits and 3 mantissa bits, as defined in the OCP FP8
specification (co-authored by NVIDIA, Arm, and Intel). Prioritizes <strong>precision over range</strong>
and is the standard format for <strong>weights and activations</strong> in the forward pass.</p>
<p><strong>Format:</strong> <code>[S:1][E:4][M:3]</code><br>
<strong>Max value:</strong> 448<br>
<strong>NaN encoding:</strong> only <code>S.1111.111</code> — infinities are sacrificed for one extra representable value<br>
<strong>Zeros:</strong> both +0 and −0 are represented</p>
<p>FP8 e4m3 delivers roughly <strong>2× the throughput</strong> of BF16 on H100 Tensor Cores. The narrow
range requires careful <strong>per-tensor or per-channel scaling</strong> to keep activations within
representable bounds, managed by NVIDIA's Transformer Engine library. The <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8">MXFP8</a>
variant on Blackwell and CDNA4 moves this scaling into hardware.</p>
<p><strong>Hardware support:</strong></p>
<ul>
<li>NVIDIA H100 / H200: native OCP e4m3 via Transformer Engine (software-managed scaling)</li>
<li>NVIDIA Blackwell (B100/B200/GB200+): native OCP e4m3 and MXFP8</li>
<li>AMD MI300X / MI325X (CDNA3): <strong>not</strong> native OCP e4m3 — uses <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz">FNUZ variant</a> instead</li>
<li>AMD MI350X / MI355X (CDNA4): native OCP e4m3 supported alongside FNUZ</li>
</ul>
<hr>
<h2>FP8 e5m2 / BF8 (OCP)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp">FP8 e4m3 (OCP)</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz">FP8 FNUZ variants</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling">Loss Scaling</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8">MXFP8</a></p>
<p>8-bit floating point with 5 exponent bits and 2 mantissa bits. Prioritizes <strong>range over
precision</strong> and is used for <strong>gradients</strong> in the backward pass, where the wider dynamic range
better accommodates gradient tensors with varied magnitudes.</p>
<p><strong>Format:</strong> <code>[S:1][E:5][M:2]</code><br>
<strong>Max value:</strong> 57,344<br>
<strong>Zeros:</strong> both +0 and −0<br>
<strong>Infinities and NaN:</strong> supported (IEEE-compatible encoding)</p>
<p><strong>BF8</strong> is an alternate name for this E5M2 encoding, by analogy with the BF16 naming
convention — just as BF16 shares its exponent width with FP32, BF8/FP8-E5M2 shares its
5-bit exponent width with FP16, giving it the same dynamic range as FP16 in only 8 bits.
The BF8 name appears in Intel and some Arm documentation; NVIDIA uses E5M2. They are the
same format.</p>
<pre><code class="language-mermaid">graph LR
    FWD["Forward Pass\nWeights + Activations"] --&gt;|"FP8 e4m3\nhigh precision"| LOSS["Loss"]
    LOSS --&gt;|"FP8 e5m2 / BF8\nhigh range"| BWD["Backward Pass\nGradients"]
    BWD --&gt; OPT["Optimizer Step\nFP32 master weights"]
</code></pre>
<p><strong>Hardware support:</strong></p>
<ul>
<li>NVIDIA H100 / H200: native OCP e5m2 via Transformer Engine</li>
<li>NVIDIA Blackwell: native OCP e5m2 and MXFP8 E5M2</li>
<li>AMD MI300X / MI325X (CDNA3): uses <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz">E5M2FNUZ</a> natively instead of OCP e5m2</li>
<li>AMD MI350X / MI355X (CDNA4): native OCP e5m2 supported alongside FNUZ</li>
</ul>
<hr>
<h2>FP8 FNUZ Variants (E4M3FNUZ / E5M2FNUZ)</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp">FP8 e4m3 (OCP)</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e5m2--bf8-ocp">FP8 e5m2 / BF8 (OCP)</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#rocm">ROCm</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8">MXFP8</a></p>
<p><strong>FNUZ</strong> stands for <strong>Finite and NaN, Unsigned Zero</strong>. It is an alternative FP8 encoding
that modifies the OCP specification in two ways:</p>
<ol>
<li><strong>No infinities</strong> — the bit patterns that would encode ±inf in standard IEEE formats
are instead used for additional finite numbers, expanding the representable range.</li>
<li><strong>No negative zero</strong> — only a single zero representation exists (<code>0.000.0000</code>), freeing
the −0 encoding (<code>1.000.0000</code>) to serve as the <strong>sole NaN</strong> representation.</li>
</ol>
<p>The NaN encoding is therefore <code>1.000.0000</code> (sign bit set, all other bits zero) — the
opposite polarity from the OCP convention. This is a critical interoperability detail:
an OCP FP8 NaN bit pattern does not decode as NaN in FNUZ, and vice versa.</p>
<pre><code class="language-mermaid">graph TD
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
</code></pre>
<p>The FNUZ variants exist because <strong>AMD CDNA3 hardware</strong> (MI300X, MI300A, MI325X —
architecture codename <code>gfx94x</code>) implements FP8 with the FNUZ encoding natively. This was
AMD's hardware design choice before the OCP standard was finalized and broadly adopted.</p>
<p>The practical consequence is a <strong>format incompatibility between H100 and MI300X</strong>: a model
quantized to OCP FP8 for H100 cannot be directly deployed on MI300X without conversion.
Scaling factors must also be adjusted (multiplied by 2 for QuantizeLinear ops, divided by 2
for DequantizeLinear) because the maximum representable values differ between the two
encodings (OCP E4M3 max = 448, FNUZ E4M3 max = 240 — a factor of ~1.87×). In ROCm/HIP,
when running on a <code>gfx94x</code> device, <code>float8</code> types <strong>default silently to FNUZ</strong>, which can
surprise developers coming from CUDA. High-level frameworks like PyTorch with ROCm handle
the conversion largely transparently via ROCm libraries (MIGraphX, rocBLAS).</p>
<p><strong>Variants:</strong></p>

Format | Exponent | Mantissa | Max value | Typical use
-- | -- | -- | -- | --
E4M3FNUZ | 4 bits | 3 bits | 240 | Weights, activations (forward pass)
E5M2FNUZ | 5 bits | 2 bits | 57,344 | Gradients (backward pass)


<p><strong>Hardware support:</strong> NVIDIA Blackwell only. Not supported on AMD hardware.</p>
<hr>
<h2>Block Floating Point</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8">MXFP8</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp6">MXFP6</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp4">MXFP4</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4">NVFP4</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#post-training-quantization-ptq">Quantization</a></p>
<p>A number representation where a <strong>group of values shares a single exponent</strong>, with each
value storing only a mantissa. Reduces memory and compute cost versus full floating point
while preserving more dynamic range than pure integer formats. The key tradeoff is block
size: smaller blocks track local dynamic range better (higher accuracy) but add more scale
storage overhead.</p>
<p>The <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#microscaling-mx-formats--overview">MX format family</a> (block size 32, E8M0 scale) and
<a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4">NVFP4</a> (block size 16, FP8 E4M3 scale) are the most prominent modern applications
in LLM compute. Earlier block-float research (MSFP from Microsoft, SMX) explored different
block sizes and scale encodings; the OCP MX spec represents the industry convergence point.</p>
<hr>
<h2>Loss Scaling</h2>
<p><strong>Category:</strong> Numeric Formats / Training Techniques<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision">FP16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a></p>
<p>A technique required for stable FP16 mixed-precision training. Gradients in FP16 frequently
<strong>underflow to zero</strong> — their true magnitudes fall below the smallest representable FP16
value (~6 × 10⁻⁵). Loss scaling multiplies the loss by a large scalar before the backward
pass, shifting gradient magnitudes upward into the representable FP16 range, then divides
the gradients back before the optimizer step.</p>
<p><strong>Dynamic loss scaling</strong> (the standard approach) automatically increases the scale factor
when no overflow is detected and decreases it after an overflow, requiring no manual tuning.
Loss scaling is unnecessary with <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a> due to its wider exponent range, and
is one of the primary reasons the field migrated from FP16 to BF16 as the default.</p>
<hr>
<h2>Stochastic Rounding</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp">FP8 e4m3 (OCP)</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8">MXFP8</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training">Mixed Precision Training</a></p>
<p>A rounding mode where a value is rounded up or down <strong>probabilistically</strong>, with probability
proportional to proximity to each neighbor. A value 70% of the way between two representable
values rounds up 70% of the time. This produces <strong>unbiased rounding in expectation</strong>,
compared to the systematic bias of round-to-nearest-even.</p>
<p>Used in some low-precision training schemes (FP8, MXFP8) to prevent systematic
underrepresentation of small weight updates that would otherwise consistently round to zero.
Blackwell Tensor Cores support stochastic rounding natively. On older hardware it is
emulated in software. Note: the MXFP8 pre-training literature uses round-to-infinity for
scale factors as a separate technique — this is not stochastic rounding.</p>
<hr>
<h2>Subnormal Numbers</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32">FP32</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision">FP16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#overflow--underflow">Overflow / Underflow</a></p>
<p>Floating point values smaller than the minimum normalized value, represented with a fixed
exponent and reduced mantissa precision. Subnormals extend the representable range near zero
but are handled in <strong>software on most GPUs</strong>, making operations on them dramatically slower
(10–100×). In LLM training, encountering subnormals usually signals a numerical problem.
Most frameworks and CUDA kernels flush subnormals to zero (<code>--ftz=true</code>) to avoid the
performance penalty.</p>
<hr>
<h2>Overflow / Underflow</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling">Loss Scaling</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision">FP16</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#subnormal-numbers">Subnormal Numbers</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a></p>
<p><strong>Overflow:</strong> a value exceeds the maximum representable value for a format, producing <code>inf</code>
or saturating to max (format-dependent). Common in FP16 training with large activations or
gradient norms.<br>
<strong>Underflow:</strong> a value is smaller than the minimum normalized value, becoming a
<a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#subnormal-numbers">subnormal</a> or flushing to zero. Common with small gradients in FP16.</p>
<p>Both are primary motivations for preferring <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16">BF16</a> over FP16 in modern
training pipelines. FP8 e4m3, with its maximum value of 448, is particularly vulnerable to
overflow when handling tensors with outlier values, which is why per-tensor or per-channel
scaling is mandatory.</p>
<hr>
<h2>INT2</h2>
<p><strong>Category:</strong> Numeric Formats<br>
<strong>Also see:</strong> <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#int4">INT4</a>, <a href="https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#post-training-quantization-ptq">Quantization</a></p>
<p>2-bit integer quantization. Extreme compression (16× vs FP32) with significant quality
degradation for most models. An active research area but not yet practical for general
production use. Primarily explored for very large models where even INT4 memory costs are
prohibitive. Some work combines INT2 weights with higher-precision activations to limit
accuracy loss.</p></body></html><!--EndFragment-->
</body>
</html># Numeric Formats & Data Types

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
        BF8["BF8 / FP8 e5m2\n(gradient format alias)"]
    end
```

---

## FP64 (Double Precision)

**Category:** Numeric Formats  
**Also see:** [[FP32](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32)](#fp32)

64-bit IEEE 754 floating point. Standard precision for scientific computing and numerical
methods. Not used in LLM training or inference — the memory cost is prohibitive and the extra
precision is unnecessary. Occasionally appears in loss scaling bookkeeping or custom CUDA
kernels where numerical stability is critical, but this is rare.

---

## FP32 (Single Precision)

**Category:** Numeric Formats  
**Also see:** [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16), [[TF32](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tf32)](#tf32), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training), [[Loss Scaling](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling)](#loss-scaling)

32-bit IEEE 754 floating point: 1 sign bit, 8 exponent bits, 23 mantissa bits. The historical
default for deep learning and still the standard for **master weights** in mixed-precision
training — optimizer states (Adam moments) and weight copies are kept in FP32 to preserve
update fidelity, even when forward and backward passes run in lower precision.

**Format:** `[S:1][E:8][M:23]`  
**Range:** ~±3.4 × 10³⁸  
**Precision:** ~7 decimal digits

Pure FP32 training is still used for small models or when numerical stability is paramount,
but for anything at scale it has been largely displaced by BF16 compute with FP32 master weights.

---

## TF32 (TensorFloat-32)

**Category:** Numeric Formats  
**Also see:** [[FP32](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32)](#fp32), [[Tensor Core](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tensor-core)](#tensor-core), [[GEMM](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#gemm)](#gemm)

An NVIDIA-proprietary format introduced with the Ampere architecture (A100). Not a true
storage format — it exists only inside Tensor Core compute units. TF32 uses the same 8-bit
exponent as FP32 (preserving dynamic range) but truncates the mantissa to 10 bits (matching
FP16's mantissa width).

**Format:** `[S:1][E:8][M:10]` (19 bits total, stored/transferred as FP32)

The practical effect: on A100+, PyTorch matrix multiplications silently use TF32 by default
(`torch.backends.cuda.matmul.allow_tf32 = True`), giving roughly 8× the throughput of FP32
Tensor Core math with negligible accuracy loss for most training workloads. Users often
don't realize they're using it.

---

## FP16 (Half Precision)

**Category:** Numeric Formats  
**Also see:** [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16), [[Loss Scaling](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling)](#loss-scaling), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training)

16-bit IEEE 754 floating point: 1 sign bit, 5 exponent bits, 10 mantissa bits.

**Format:** `[S:1][E:5][M:10]`  
**Range:** ~±65,504 (max representable value)  
**Precision:** ~3 decimal digits

FP16 was the dominant low-precision training format before BF16 became widespread. Its
critical weakness is its **narrow dynamic range** — the small exponent means values above
65,504 overflow to infinity, which frequently happens with large activations or gradients
during training. This necessitates [[Loss Scaling](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling)](#loss-scaling) to shift gradient magnitudes
into a representable range.

FP16 remains common for **inference** on older hardware (pre-Ampere NVIDIA, many consumer
GPUs) where BF16 support is absent, and is still the default half-precision format on some
non-NVIDIA accelerators.

---

## BF16 (BFloat16)

**Category:** Numeric Formats  
**Also see:** [[FP32](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32)](#fp32), [[FP16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision)](#fp16-half-precision), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training), [[TF32](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tf32)](#tf32)

16-bit floating point developed by Google Brain. Shares the same **8-bit exponent as FP32**
but uses only 7 mantissa bits. This design choice is deliberate: BF16 can represent the same
range of values as FP32, making it trivially safe to truncate FP32 weights to BF16 without
overflow.

**Format:** `[S:1][E:8][M:7]`  
**Range:** ~±3.4 × 10³⁸ (same as FP32)  
**Precision:** ~2–3 decimal digits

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
operation) but this rarely matters in practice — gradient noise in SGD-like optimizers
dwarfs rounding noise. The stability benefit of the wide exponent is decisive.

---

## FP8 e4m3 (OCP)

**Category:** Numeric Formats  
**Also see:** [[FP8 e5m2 / BF8 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e5m2--bf8-ocp)](#fp8-e5m2--bf8-ocp), [[FP8 FNUZ variants](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz)](#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz), [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training), [[Transformer Engine](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#transformer-engine)](#transformer-engine)

8-bit floating point with 4 exponent bits and 3 mantissa bits, as defined in the OCP FP8
specification (co-authored by NVIDIA, Arm, and Intel). Prioritizes **precision over range**
and is the standard format for **weights and activations** in the forward pass.

**Format:** `[S:1][E:4][M:3]`  
**Max value:** 448  
**NaN encoding:** only `S.1111.111` — infinities are sacrificed for one extra representable value  
**Zeros:** both +0 and −0 are represented

FP8 e4m3 delivers roughly **2× the throughput** of BF16 on H100 Tensor Cores. The narrow
range requires careful **per-tensor or per-channel scaling** to keep activations within
representable bounds, managed by NVIDIA's Transformer Engine library. The [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8)
variant on Blackwell and CDNA4 moves this scaling into hardware.

**Hardware support:**
- NVIDIA H100 / H200: native OCP e4m3 via Transformer Engine (software-managed scaling)
- NVIDIA Blackwell (B100/B200/GB200+): native OCP e4m3 and MXFP8
- AMD MI300X / MI325X (CDNA3): **not** native OCP e4m3 — uses [[FNUZ variant](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz)](#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz) instead
- AMD MI350X / MI355X (CDNA4): native OCP e4m3 supported alongside FNUZ

---

## FP8 e5m2 / BF8 (OCP)

**Category:** Numeric Formats  
**Also see:** [[FP8 e4m3 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp)](#fp8-e4m3-ocp), [[FP8 FNUZ variants](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz)](#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz), [[Loss Scaling](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling)](#loss-scaling), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training), [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8)

8-bit floating point with 5 exponent bits and 2 mantissa bits. Prioritizes **range over
precision** and is used for **gradients** in the backward pass, where the wider dynamic range
better accommodates gradient tensors with varied magnitudes.

**Format:** `[S:1][E:5][M:2]`  
**Max value:** 57,344  
**Zeros:** both +0 and −0  
**Infinities and NaN:** supported (IEEE-compatible encoding)

**BF8** is an alternate name for this E5M2 encoding, by analogy with the BF16 naming
convention — just as BF16 shares its exponent width with FP32, BF8/FP8-E5M2 shares its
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
- NVIDIA H100 / H200: native OCP e5m2 via Transformer Engine
- NVIDIA Blackwell: native OCP e5m2 and MXFP8 E5M2
- AMD MI300X / MI325X (CDNA3): uses [[E5M2FNUZ](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz)](#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz) natively instead of OCP e5m2
- AMD MI350X / MI355X (CDNA4): native OCP e5m2 supported alongside FNUZ

---

## FP8 FNUZ Variants (E4M3FNUZ / E5M2FNUZ)

**Category:** Numeric Formats  
**Also see:** [[FP8 e4m3 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp)](#fp8-e4m3-ocp), [[FP8 e5m2 / BF8 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e5m2--bf8-ocp)](#fp8-e5m2--bf8-ocp), [[ROCm](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#rocm)](#rocm), [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8)

**FNUZ** stands for **Finite and NaN, Unsigned Zero**. It is an alternative FP8 encoding
that modifies the OCP specification in two ways:

1. **No infinities** — the bit patterns that would encode ±inf in standard IEEE formats
   are instead used for additional finite numbers, expanding the representable range.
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

Note that E5M2FNUZ has the same max value as OCP E5M2 — the additional exponent value
gained from removing −0 in the 5-exponent case does not increase the numerical maximum
for this particular encoding.

**Hardware support:**
- AMD MI300X, MI300A, MI325X (CDNA3 / gfx94x): **FNUZ only** — native Matrix Core acceleration for E4M3FNUZ and E5M2FNUZ; OCP FP8 is not natively accelerated
- AMD MI350X, MI355X (CDNA4): supports both FNUZ and OCP FP8 natively
- NVIDIA H100 / H200 / Blackwell: OCP only — FNUZ is not supported in hardware

---

## INT8

**Category:** Numeric Formats  
**Also see:** [[INT4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#int4)](#int4), [[Quantization](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#post-training-quantization-ptq)](#post-training-quantization-ptq), [[bitsandbytes](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bitsandbytes)](#bitsandbytes), [[SmoothQuant](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#smoothquant)](#smoothquant), [[LLM.int8()](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#llmint8)](#llmint8)

8-bit signed integer. The workhorse format for **post-training quantization (PTQ)** of LLM
weights and activations for inference. Offers 2× memory reduction over FP16/BF16 and higher
throughput on hardware with native INT8 support (NVIDIA Turing+, AMD CDNA2+, all modern
accelerators).

Weights quantized to INT8 are typically **dequantized to FP16/BF16 just before the GEMM**
(weight-only quantization), or both weights and activations are kept as INT8 throughout the
matmul (activation quantization), depending on the serving stack.

The main challenge is **outlier activations** — certain dimensions of transformer hidden
states develop very large magnitudes during training, which destroy quantization precision.
[[SmoothQuant](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#smoothquant)](#smoothquant) and [[LLM.int8()](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#llmint8)](#llmint8) are the principal techniques for
handling this.

---

## INT4

**Category:** Numeric Formats  
**Also see:** [[NF4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nf4-normalfloat4)](#nf4-normalfloat4), [[GPTQ](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#gptq)](#gptq), [[AWQ](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#awq)](#awq), [[QLoRA](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#qlora)](#qlora)

4-bit signed integer. Enables 4× memory reduction over FP16, making it the key format for
running large models on consumer hardware. INT4 quantization is almost always **weight-only**
— activations remain in FP16/BF16. The low precision makes naive per-tensor quantization
lossy; group quantization (separate scale per 128 weights) is standard practice.

Major quantization methods targeting INT4: [[GPTQ](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#gptq)](#gptq), [[AWQ](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#awq)](#awq), [[AQLM](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#aqlm)](#aqlm).

---

## NF4 (NormalFloat4)

**Category:** Numeric Formats  
**Also see:** [[INT4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#int4)](#int4), [[QLoRA](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#qlora)](#qlora), [[bitsandbytes](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bitsandbytes)](#bitsandbytes)

A 4-bit data type introduced in QLoRA (Dettmers et al., 2023). Unlike uniform INT4, NF4
uses **quantile quantization** — its 16 discrete values are spaced to match the quantiles
of a standard normal distribution, which closely approximates the empirical distribution of
pretrained neural network weights. This gives lower quantization error than INT4 for the
specific case of normally-distributed weights.

NF4 is implemented in [[bitsandbytes](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bitsandbytes)](#bitsandbytes) and is the default weight format for
QLoRA fine-tuning.

---

## Microscaling (MX) Formats — Overview

**Category:** Numeric Formats  
**Also see:** [[Block Floating Point](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#block-floating-point)](#block-floating-point), [[FP8 e4m3 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp)](#fp8-e4m3-ocp), [[FP8 FNUZ variants](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz)](#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz), [[NVFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4)](#nvfp4), [[NVIDIA Blackwell](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvidia-blackwell)](#nvidia-blackwell)

The **Microscaling (MX)** format family is an open standard developed jointly by AMD, Arm,
Intel, Meta, Microsoft, NVIDIA, and Qualcomm and published through the Open Compute Project
(OCP MX Specification v1.0). The MX specification defines four concrete data types:
MXFP8, MXFP6, MXFP4, and MXINT8.

The central idea is **block floating point with a hardware-managed shared scale**. Rather
than assigning a scale factor per tensor (coarse) or per element (expensive), MX formats
assign one scale to every block of **32 contiguous elements**. The scale is stored in
**E8M0** — an 8-bit unsigned exponent representing a power of two — adding only 0.25 bits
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
- NVIDIA Blackwell (B100/B200/GB200+): native MXFP8, MXFP6, MXFP4 in 5th-gen Tensor Cores
- AMD MI350X / MI355X (CDNA4): native MXFP8 (OCP and FNUZ), MXFP6, MXFP4 with block exponent scaling in Matrix Cores
- AMD MI300X / MI325X (CDNA3): no native MX format support (FP8 only, FNUZ variant)
- Qualcomm, Intel: roadmap commitments as MX Alliance members

---

## MXFP8

**Category:** Numeric Formats  
**Also see:** [[MX Formats Overview](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#microscaling-mx-formats--overview)](#microscaling-mx-formats--overview), [[FP8 e4m3 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp)](#fp8-e4m3-ocp), [[FP8 e5m2 / BF8 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e5m2--bf8-ocp)](#fp8-e5m2--bf8-ocp), [[FP8 FNUZ variants](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz)](#fp8-fnuz-variants-e4m3fnuz--e5m2fnuz), [[Transformer Engine](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#transformer-engine)](#transformer-engine), [[Block Floating Point](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#block-floating-point)](#block-floating-point)

The 8-bit member of the MX family. MXFP8 defines two element variants — **E4M3** and
**E5M2** — using the OCP FP8 encodings combined with the MX block scaling mechanism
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
- NVIDIA H100 / H200: scalar OCP FP8 via Transformer Engine (software-managed) — not native MX
- NVIDIA Blackwell: native MXFP8 (OCP E4M3 and E5M2)
- AMD MI350X / MI355X (CDNA4): native MXFP8 with block exponent scaling; supports both OCP and FNUZ element encodings
- AMD MI300X / MI325X (CDNA3): scalar FP8 FNUZ only — no MX block scaling hardware

---

## MXFP6

**Category:** Numeric Formats  
**Also see:** [[MX Formats Overview](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#microscaling-mx-formats--overview)](#microscaling-mx-formats--overview), [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8), [[MXFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp4)](#mxfp4), [[Block Floating Point](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#block-floating-point)](#block-floating-point)

The 6-bit member of the MX family, and the most technically interesting entry in the MX
lineup. MXFP6 is a novel precision point with no scalar predecessor — it exists only within
the MX framework. Two element variants are defined:

| Variant | Exponent | Mantissa | Notes |
|---|---|---|---|
| MXFP6 E3M2 | 3 bits | 2 bits | More range; better for training gradient tensors |
| MXFP6 E2M3 | 2 bits | 3 bits | More precision; better for direct-cast inference |

MXFP6 sits at a compelling accuracy-efficiency point. It delivers **25% memory savings over
FP8** and the OCP whitepaper reports that MXFP6 is the lowest-precision format at which
generative LLM training converges without changes to the training recipe — **MXFP6 weights,
activations, and gradients** can all replace BF16 with negligible loss penalty. MXFP6 E2M3
achieves close-to-parity with FP32 after quantization-aware finetuning.

For inference without native MXFP6 hardware, Qualcomm demonstrated software-emulated MXFP6
weight compression on their Cloud AI 100 accelerator, achieving up to 2× token throughput
improvement over FP16, with on-the-fly decompression running in parallel with weight fetching.

**Hardware support:**
- NVIDIA Blackwell: native MXFP6 (E3M2 and E2M3)
- AMD MI350X / MI355X (CDNA4): native MXFP6; notably, AMD's CDNA4 Matrix Cores run FP6 at **the same throughput rate as FP4**, making MXFP6 a particularly attractive accuracy-efficiency tradeoff on this hardware
- AMD MI300X / MI325X (CDNA3): no native FP6 support
- Qualcomm Cloud AI 100: software emulation only

---

## MXFP4

**Category:** Numeric Formats  
**Also see:** [[MX Formats Overview](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#microscaling-mx-formats--overview)](#microscaling-mx-formats--overview), [[MXFP6](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp6)](#mxfp6), [[NVFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4)](#nvfp4), [[INT4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#int4)](#int4), [[Block Floating Point](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#block-floating-point)](#block-floating-point)

The 4-bit member of the MX family. MXFP4 uses a single element format: **E2M1** (1 sign
bit, 2 exponent bits, 1 mantissa bit), giving only 16 distinct representable values. The
per-block E8M0 scale compensates by matching the local dynamic range of each 32-element group.

**Format:** `[S:1][E:2][M:1]` — 16 representable values in range ≈ [−6, +6]  
**Block scale:** E8M0, 1 per 32 elements  
**Effective overhead:** 4.25 bits/element

MXFP4 is primarily an **inference format**. The OCP whitepaper demonstrated that training
with MXFP4 weights and MXFP6 activations/gradients is feasible with only a minor loss
penalty. The main accuracy limitation versus [[NVFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4)](#nvfp4) is the coarser block size:
32 elements per scale cannot track rapid changes in local dynamic range within a tensor.
NVFP4 halves this to 16 elements, which is the primary source of its accuracy advantage.

```mermaid
graph TD
    subgraph "4-bit FP landscape"
        FP4["FP4 scalar\nE2M1, no block scale\nlowest accuracy"]
        MXFP4["MXFP4\nE2M1 + E8M0\nper 32 elements\nopen standard"]
        NVFP4["NVFP4\nE2M1 + FP8 E4M3\nper 16 elements\n+ global FP32 scale\nNVIDIA proprietary"]
        FP4 -->|"add block scaling"| MXFP4
        MXFP4 -->|"finer blocks +\nhierarchical scaling"| NVFP4
    end
```

**Hardware support:**
- NVIDIA Blackwell: native MXFP4
- AMD MI350X / MI355X (CDNA4): native MXFP4; the CDNA4 Matrix Core MFMA instruction supports independently selecting FP8, FP6, or FP4 element types for the A and B input matrices in a single operation
- AMD MI300X / MI325X (CDNA3): no native FP4 support

---

## NVFP4

**Category:** Numeric Formats  
**Also see:** [[MXFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp4)](#mxfp4), [[MX Formats Overview](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#microscaling-mx-formats--overview)](#microscaling-mx-formats--overview), [[FP8 e4m3 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp)](#fp8-e4m3-ocp), [[NVIDIA Blackwell](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvidia-blackwell)](#nvidia-blackwell), [[TensorRT-LLM](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tensorrt-llm)](#tensorrt-llm), [[Block Floating Point](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#block-floating-point)](#block-floating-point)

NVIDIA's proprietary 4-bit floating point format, introduced with the Blackwell GPU
architecture. Like MXFP4, NVFP4 uses the **E2M1 element encoding** but improves on MXFP4
in two important ways:

**1. Finer block size: 16 elements instead of 32.**  
Each group of 16 FP4 values shares one scale, giving twice as many scaling opportunities
per tensor. This is the primary accuracy improvement — tensors with rapidly varying local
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
- **4× throughput** over BF16 on GB200; **6×** on GB300
- **~3.5× memory reduction** versus FP16; **~1.8×** versus FP8
- Inference accuracy: less than 1% degradation on standard LLM benchmarks for most models
- Energy efficiency: up to 25× better perf/watt versus H100 (BF16 baseline)

NVFP4 is primarily a **weight quantization format for inference**, supported by
[[TensorRT-LLM](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#tensorrt-llm)](#tensorrt-llm) via the TensorRT Model Optimizer (PTQ and QAT workflows).
NVIDIA has also demonstrated end-to-end **FP4 pre-training** of a 12B parameter model over
10 trillion tokens (TetraJet-v2 recipe), the first known large-scale stable training run at
4-bit precision.

**NVFP4 vs MXFP4:**

| Property | MXFP4 | NVFP4 |
|---|---|---|
| Element format | E2M1 | E2M1 |
| Block size | 32 elements | 16 elements |
| Block scale | E8M0 (8-bit) | FP8 E4M3 (8-bit) |
| Global scale | None | FP32 |
| Standard | OCP open spec | NVIDIA proprietary |
| Hardware | Blackwell + CDNA4 + roadmap | Blackwell only |

**Hardware support:** NVIDIA Blackwell only. Not supported on AMD hardware.

---

## Block Floating Point

**Category:** Numeric Formats  
**Also see:** [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8), [[MXFP6](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp6)](#mxfp6), [[MXFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp4)](#mxfp4), [[NVFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4)](#nvfp4), [[Quantization](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#post-training-quantization-ptq)](#post-training-quantization-ptq)

A number representation where a **group of values shares a single exponent**, with each
value storing only a mantissa. Reduces memory and compute cost versus full floating point
while preserving more dynamic range than pure integer formats. The key tradeoff is block
size: smaller blocks track local dynamic range better (higher accuracy) but add more scale
storage overhead.

The [[MX format family](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#microscaling-mx-formats--overview)](#microscaling-mx-formats--overview) (block size 32, E8M0 scale) and
[[NVFP4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#nvfp4)](#nvfp4) (block size 16, FP8 E4M3 scale) are the most prominent modern applications
in LLM compute. Earlier block-float research (MSFP from Microsoft, SMX) explored different
block sizes and scale encodings; the OCP MX spec represents the industry convergence point.

---

## Loss Scaling

**Category:** Numeric Formats / Training Techniques  
**Also see:** [[FP16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision)](#fp16-half-precision), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training), [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16)

A technique required for stable FP16 mixed-precision training. Gradients in FP16 frequently
**underflow to zero** — their true magnitudes fall below the smallest representable FP16
value (~6 × 10⁻⁵). Loss scaling multiplies the loss by a large scalar before the backward
pass, shifting gradient magnitudes upward into the representable FP16 range, then divides
the gradients back before the optimizer step.

**Dynamic loss scaling** (the standard approach) automatically increases the scale factor
when no overflow is detected and decreases it after an overflow, requiring no manual tuning.
Loss scaling is unnecessary with [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16) due to its wider exponent range, and
is one of the primary reasons the field migrated from FP16 to BF16 as the default.

---

## Stochastic Rounding

**Category:** Numeric Formats  
**Also see:** [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16), [[FP8 e4m3 (OCP)](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp8-e4m3-ocp)](#fp8-e4m3-ocp), [[MXFP8](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mxfp8)](#mxfp8), [[Mixed Precision Training](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#mixed-precision-training)](#mixed-precision-training)

A rounding mode where a value is rounded up or down **probabilistically**, with probability
proportional to proximity to each neighbor. A value 70% of the way between two representable
values rounds up 70% of the time. This produces **unbiased rounding in expectation**,
compared to the systematic bias of round-to-nearest-even.

Used in some low-precision training schemes (FP8, MXFP8) to prevent systematic
underrepresentation of small weight updates that would otherwise consistently round to zero.
Blackwell Tensor Cores support stochastic rounding natively. On older hardware it is
emulated in software. Note: the MXFP8 pre-training literature uses round-to-infinity for
scale factors as a separate technique — this is not stochastic rounding.

---

## Subnormal Numbers

**Category:** Numeric Formats  
**Also see:** [[FP32](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp32)](#fp32), [[FP16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision)](#fp16-half-precision), [[Overflow / Underflow](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#overflow--underflow)](#overflow--underflow)

Floating point values smaller than the minimum normalized value, represented with a fixed
exponent and reduced mantissa precision. Subnormals extend the representable range near zero
but are handled in **software on most GPUs**, making operations on them dramatically slower
(10–100×). In LLM training, encountering subnormals usually signals a numerical problem.
Most frameworks and CUDA kernels flush subnormals to zero (`--ftz=true`) to avoid the
performance penalty.

---

## Overflow / Underflow

**Category:** Numeric Formats  
**Also see:** [[Loss Scaling](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#loss-scaling)](#loss-scaling), [[FP16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#fp16-half-precision)](#fp16-half-precision), [[Subnormal Numbers](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#subnormal-numbers)](#subnormal-numbers), [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16)

**Overflow:** a value exceeds the maximum representable value for a format, producing `inf`
or saturating to max (format-dependent). Common in FP16 training with large activations or
gradient norms.  
**Underflow:** a value is smaller than the minimum normalized value, becoming a
[[subnormal](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#subnormal-numbers)](#subnormal-numbers) or flushing to zero. Common with small gradients in FP16.

Both are primary motivations for preferring [[BF16](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#bf16-bfloat16)](#bf16-bfloat16) over FP16 in modern
training pipelines. FP8 e4m3, with its maximum value of 448, is particularly vulnerable to
overflow when handling tensors with outlier values, which is why per-tensor or per-channel
scaling is mandatory.

---

## INT2

**Category:** Numeric Formats  
**Also see:** [[INT4](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#int4)](#int4), [[Quantization](https://claude.ai/chat/1d2417b5-6cc6-4b62-a36e-a629a1e97a6f#post-training-quantization-ptq)](#post-training-quantization-ptq)

2-bit integer quantization. Extreme compression (16× vs FP32) with significant quality
degradation for most models. An active research area but not yet practical for general
production use. Primarily explored for very large models where even INT4 memory costs are
prohibitive. Some work combines INT2 weights with higher-precision activations to limit
accuracy loss.