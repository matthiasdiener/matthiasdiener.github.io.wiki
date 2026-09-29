# GroupedLinear low‑precision (MXFP4 / a8w4) support — PR #745

## Background: recipes, GroupedLinear, and MX formats

In Transformer Engine (TE), a **recipe** is the object that tells the library *how* to run a layer in low precision. It answers questions like: which number format the activations use, which format the weights use, how the scaling factors are computed, and whether the backward pass also runs in low precision. TE ships built‑in recipes (for example, block‑scaled FP8) and also exposes a **`CustomRecipe`** hook that lets us plug in our own quantizers. Everything we added rides on that hook.

**`GroupedLinear`** is TE's module for **Mixture‑of‑Experts (MoE)** layers. Instead of one weight matrix, an MoE layer has many "experts," each with its own linear weight, and every token is routed to a subset of them. Rather than looping over experts one matmul at a time, `GroupedLinear` does a single **grouped GEMM**: all the experts' matmuls are packed into one kernel launch, with a list called `m_splits` recording how many tokens landed on each expert (this varies per step, and some experts can get zero).

The number formats are **micro‑scaled (MX) formats**: the values are stored in a tiny float type (4‑bit `e2m1` or 8‑bit `e4m3`), and every block of 32 values along the contraction dimension shares one power‑of‑two scale factor (`E8M0`, one byte per block). Two combinations matter here:
- **a8w4** — 8‑bit activations × 4‑bit weights. This is the Kimi‑K3 post‑training recipe (SFT / RL fine‑tuning, not pretraining).
- **a4w4** — 4‑bit for both activations and weights.

## What already existed before this PR

The raw compute kernel was delivered earlier in **#723**. That PR gave us the **grouped MX GEMM itself** on the gfx950 (MI355X) GPU: a persistent grouped‑GEMM Triton kernel for both a8w4 and a4w4, using the CDNA4 scaled‑FP4/FP8 matrix instructions through Triton's `tl.dot_scaled`, in a plain (un‑shuffled) scale layout, with autotuning. It covered the forward matmul and the backward matmuls (`dgrad` and `wgrad`), and it was heavily benchmarked against AITER, CK, and Gluon. It also exposed thin Python wrapper functions you could call directly with already‑quantized tensors.

What it did **not** have was any connection to a real model. There was no recipe describing a8w4/a4w4 quantization, and the high‑level `te.GroupedLinear` module could not reach the kernel: on ROCm, `GroupedLinear` quantizes through a C++ path that ignores custom Python quantizers and then calls the generic grouped‑GEMM entry point, whose C++ backend rejects MXFP4 outright. So the fast kernel existed and was fast, but a normal MoE model using `te.GroupedLinear` had no way to actually use it. **PR #745 is the layer that closes that gap** — the recipe plus the module routing that make the #723 kernel usable end‑to‑end.

## What we pushed to PR #745

**A reference recipe.** We wrote a small, pure‑Python/Torch "reference" quantizer set that defines exactly how a8w4 and a4w4 quantize their tensors (the e4m3 activation rule, the e2m1 weight rule, and the E8M0 block‑scale rule). These are deliberately simple and easy to trust, and they double as the golden values our tests compare against. Factories turn them into a `CustomRecipe` you can pass to `te.autocast(...)`.

**Wiring `GroupedLinear` to the kernel ("Option B").** When a `GroupedLinear` forward runs under one of our custom recipes on the right GPU, it takes a dedicated, self‑contained path: the recipe's own quantizers produce the packed bytes and scales, and those are fed straight into the merged #723 kernel. Because the same quantizer produces the bytes that the kernel consumes, the fast path's numerical results match the simple reference exactly. A gate ensures this path only triggers for the plain (un‑shuffled) data layout the kernel expects, and falls back to normal behavior otherwise.

**Forward and backward semantics.** For **a4w4** we wired the full low‑precision path, including the low‑precision backward (`dgrad`/`wgrad`). For **a8w4** we did the forward only, on purpose: a8w4 is *quantization‑aware training* (QAT), where the forward runs in low precision but gradients flow in high precision (a "straight‑through" estimator). So a low‑precision a8w4 backward isn't needed and, by design, doesn't exist — the a8w4 backward cleanly raises rather than pretending to support it.

**Weight caching.** Re‑quantizing every expert's weights on every micro‑batch was a fixed, dominating cost. We hooked into TE's `is_first_microbatch` mechanism so the quantized weights are computed once and reused, turning the end‑to‑end path from a net loss into a solid win.

**Fused activation downcast (internally "GATE‑2").** The 8‑bit activation conversion was originally several Torch operations. We replaced it with a single fused GPU kernel pass (reusing an existing, already‑tested cast/transpose kernel), which is bit‑for‑bit identical to the reference but far cheaper — especially at larger token counts, where activation quantization had been the bottleneck.

**Scale swizzling for a8w4.** This one deserves a closer look, because "swizzle" can mean several things and we do a specific, narrow version of it.

- **It swizzles the *scales*, not the data.** The a8/w4 element bytes are left exactly as they are. We only change how the tiny one‑byte `E8M0` block‑scales are laid out in memory. That's why the change is numerically identical to before — bit‑for‑bit — and only affects speed.
- **The problem it removes.** Inside the GEMM's inner loop, `tl.dot_scaled` wants each scale tile shaped as `[tile_rows, K_blocks]`. The scales are naturally stored as `[rows, K/32]`, and the kernel used to load a tile in the "K‑contiguous" orientation (good for memory coalescing) and then **transpose it in registers on every K‑iteration** (`tl.trans`) to get the shape the matmul wants. That transpose runs over and over in the hot loop.
- **What we do instead.** We store the scale tensor already **pre‑transposed** — `[K/32, rows]` for the activation and `[K/32, N]` per expert for the weight — so the kernel can load the `[tile_rows, K_blocks]` tile **directly**, with no per‑iteration transpose, while still keeping the load well‑coalesced.
- **It applies to both operands.** A single kernel flag switches *both* the activation‑scale load and the weight‑scale load to this no‑transpose form; it's genuinely both‑or‑neither.
- **And it's free to produce.** The activation scale comes out pre‑transposed straight from the fused downcast (we just allocate the `[K/32, M]` buffer and swap the two store strides — the downcast kernel is stride‑driven, so no kernel change is needed). The weight scale is transposed once and then cached alongside the quantized weights, so it costs nothing on reuse.
- **Net effect.** One operation removed from every K‑iteration of the inner loop, for a consistent few‑percent GEMM speedup that carries into the real production path. We enable it **only for a8w4** (see the next section for why).

**Fixing a4w4's slow activation quantization.** The a4w4 module path had been quantizing activations through the reference quantizer, which does a CPU round‑trip (`.cpu().numpy()`) on every forward — making it about a thousand times slower than it should be. We routed the a4w4 module activation through the native GPU quantizer (the same one the kernel already used), which collapsed per‑call latency from hundreds of milliseconds to well under a millisecond, bringing a4w4 in line with a8w4.

**Tests and a benchmark.** We added correctness tests (fast path vs. reference, forward, a4w4 backward, the a8w4 "forward‑only" guard, weight‑cache consistency, fused‑downcast bit‑exactness, and native‑vs‑reference quantizer agreement), plus a K3‑shaped benchmark that reports the low‑precision speedup against a bf16 grouped GEMM across the realistic post‑training token‑count range.

The net result: both a8w4 and a4w4 grouped MoE layers now run through `GroupedLinear` at roughly **1.8×–2.7×** over bf16 in the production (weights‑cached) path.

## Things we tried that did not work out

**Scale swizzling for a4w4.** The same pre‑transposed‑scale trick that helps a8w4 actually *hurts* a4w4 by roughly 9–11%. The a4w4 GEMM is limited by the matrix‑multiply units rather than by loading data, so removing the per‑iteration transpose buys nothing, while the transposed scale layout's access pattern is slightly worse for that case. Our benchmark measured this cleanly and consistently across every shape (with a numerical‑difference check confirming it was purely a performance effect, not a correctness bug). So we made the swizzle **precision‑gated to a8w4 only** and deliberately left a4w4 on the original plain‑scale path.

**Reusing the existing "AITER‑style" scale shuffle.** TE already contained a scale‑"shuffle" layout used by another backend. We looked at reusing it, but that layout is tailored to a hand‑written matrix‑multiply intrinsic and isn't something Triton's `tl.dot_scaled` can consume directly — feeding it in would produce wrong results. We also confirmed that naively "just deleting the transpose" from the plain layout would hurt memory coalescing rather than help. That's why the version we kept uses a simple, `tl.dot_scaled`‑compatible **pre‑transpose** of the scales rather than the fancier hardware shuffle — it was the only variant that was both correct and faster, and only for a8w4.

---

## Condensed summary

- **Goal:** make the merged #723 grouped MX GEMM (a8w4, a4w4) usable end‑to‑end from `te.GroupedLinear`, which previously couldn't reach it.
- **Reference recipe:** simple Torch quantizers for a8w4 (e4m3 act × e2m1 weight) and a4w4 (e2m1 both), exposed as `CustomRecipe` factories; also the golden reference for tests.
- **GroupedLinear routing ("Option B"):** a dedicated fast path feeds the recipe's packed bytes straight to the kernel, so results match the reference exactly.
  - Gated to the plain scale/data layout; falls back otherwise.
- **Forward / backward:**
  - a4w4 — full low‑precision forward **and** backward (`dgrad`/`wgrad`).
  - a8w4 — forward‑only by design (QAT / straight‑through backward); backward raises.
- **Weight caching:** quantize each expert's weights once (`is_first_microbatch`) and reuse across micro‑batches.
- **Fused activation downcast (GATE‑2):** single GPU‑kernel pass for the 8‑bit activation cast, bit‑identical to the reference, big win at large token counts.
- **a8w4 scale swizzle:** store both operands' E8M0 scales pre‑transposed so the GEMM drops the per‑iteration `tl.trans`; free (downcast stride‑swap + cached weight‑scale transpose); a8w4‑only.
- **a4w4 activation fix:** route the module activation through the native GPU quantizer instead of the reference CPU round‑trip (~1000× faster).
- **Tests + benchmark:** correctness suite (fast‑path‑vs‑reference, forward, a4w4 backward, a8w4 forward‑only guard, weight‑cache consistency, fused‑downcast bit‑exactness, native‑vs‑reference) and a K3‑shaped speedup benchmark vs bf16.
- **Result:** both a8w4 and a4w4 run through `GroupedLinear` at ~**1.8×–2.7×** over bf16 in the weights‑cached path.