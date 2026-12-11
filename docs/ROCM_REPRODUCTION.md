# Running Kairos 3.2 WAM on AMD gfx1151 — an independent PyTorch/HIP reproduction

This implementation was built before the official 3.2 inference stack was
public (the model card's `kairos-model` link 404s; tracked in Issue #65). On
2026-12-12 the full official 3.2 code was located at
**kairos-agi/kairos32** (https://github.com/kairos-agi/kairos32), and the
independent implementation below was then verified **contract-by-contract
against the official 3.2 source — all 13 checked contracts match**
(`results/official_contract_comparison.md` in the linked repo). This document
summarizes the independent, from-scratch PyTorch/HIP implementation that runs
the official `Kairos3.2-WAM-14B-Generalist` checkpoint **end-to-end on an AMD
Radeon 8060S (gfx1151, Strix Halo iGPU)**: Wan2.2 VAE → Qwen3.5-9B text
encoder → joint video/action denoise loop → VAE decode.

Full code, per-number raw JSON measurements and the complete process log:
https://github.com/bobwei192-star/kairos32-rocm-repro (Apache-2.0).

## Environment

| Component | Version |
|---|---|
| GPU | AMD Radeon 8060S, `gfx1151` (GMKtec EVO-X2, Ryzen AI Max platform) |
| Kernel | 7.0.0-44-generic, `amdgpu.gpu_recovery=1 amdgpu.noretry=0` (7.0.0-48 wedges this workload — see Known limitations) |
| PyTorch | 2.14.0+rocm10.2.0 (official wheel, bundled HIP runtime 7.17.26434) |
| GDN kernels | flash-linear-attention 0.6.1 (same Triton operators as the FLA vendored in `kairos/third_party/fla/`) |
| Attention | PyTorch SDPA + torch `flex_attention` BlockMask for long sequences |
| Weights | ModelScope official sources, per-file SHA-256 verified |

## Contract alignment

Semantic fidelity is established in three steps: (1) structural parity against
the checkpoint — 1,965 tensors, zero missing/unexpected/shape mismatches;
(2) inference-contract alignment against the official 3.1 code, line by line:
the joint per-step loop (one video DiT forward with per-token timesteps + one
joint action forward consuming the step's video K/V),
`FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step, exponential_shift,
mu=1.609)` with the token/frame-dependent shift recomputation, the
GatedDeltaNet call
`chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)`
including the default `1/sqrt(256)` readout scale, the text-encoding contract
(chat template → last hidden state → drop the first 97 template tokens), and
CFG as the official non-merged branch (pure-video negative pass on pre-step
latents, `nega + cfg*(posi-nega)`, action not guided); (3) after the official
3.2 code went public (kairos-agi/kairos32, commit `76533f0`), all 13 contracts
were re-verified directly against the official 3.2 source — **all match**,
including the scheduler params, joint loop/CFG/history re-pinning, GDN call
and default scale, RoPE semantics, 97-token drop, `WanVideoVAE38` selection,
Head input contract, unpatchify reshape, and the flex_attention route. The
full mapping tables with official file:line references are in the linked repo
(`results/official_contract_comparison.md`). Official 3.2 features not present
in this implementation (FPS-RoPE action encoding, co-denoising, UAS-256 input
mask, Simple-WAM) are checkpoint-metadata-gated and default-off for this
Generalist checkpoint.

The test suite (8 tests) covers: FLA Triton kernel vs a sequential
python GDN reference (GPU, rtol/atol 1e-2), scheduler numerics hand-checked
against the official equations, the CFG contract, short-convolution weight
layout, and end-to-end finiteness.

## Performance (bf16, real weights, 5 denoise steps, median of 3, seed=0, all outputs finite)

| Contract | Tokens | GDN-python + SDPA baseline | FLA kernel + SDPA/flex (final) | Speedup |
|---|---|---|---|---|
| 2 latent frames, 16×28 | 224 | 2.79 s | 0.994 s | 2.81× |
| 9 latent frames, 16×28 | 1,008 | 10.671 s | 3.015 s | 3.54× |
| 480×832, 5 latent frames | 1,950 | 21.03 s | 6.055 s | 3.47× |
| 480×832, 21 latent frames (demo scale, 8,190 tokens) | 8,190 | 47.80 s | **39.17 s** | 1.22× (flex) |

Peak memory across all runs: 20.38–21.88 GB of the 62 GB GTT pool.
GDN state is float32 and RoPE is float64 complex by design; these do not
shrink with model dtype.

### Full-chain end-to-end (all components on GPU)

The bench above times `predict_action` alone. The full chain — Wan2.2 VAE
encode of a synthetic 9-frame history (480×832), Qwen3.5-9B text encoding
under the official chat-template contract, joint denoise of an
18-latent-frame future (8,190 tokens total with history), and VAE decode
back to 69 RGB frames — was run at official demo scale on
7.0.0-44-generic:

| Stage | Warm run (s) | Notes |
|---|---|---|
| Weight loads (VAE + Qwen + 14B DiT) | 9.65 | page-cache hot |
| Qwen3.5-9B prompt encoding | 1.37 | context [1, 23, 4096], finite |
| VAE encode (9 RGB → 3 latent frames) | 1.37 | |
| Joint denoise (5 steps, 8,190 tokens) | **38.07** | GPU busy ~92% (per-second sysfs timeline) |
| VAE decode (18 latent → 69 RGB frames) | 3.27 | |

All outputs finite, peak allocator usage 23.39 GB of the 62 GB GTT pool,
and zero GPU kernel-log events during the run. The warm steady-state
predict (38.07 s) matches the `predict_action` bench (39.17 s) within
run-to-run noise — the full e2e path adds no measurable overhead. A
cold-boot first run of the identical command measured 203.8 s for the
same predict: the per-second GPU-busy timeline shows the GPU starved at
10–24% busy for the first ~3 minutes (one-time Inductor tracing under
the powersave governor) and then 89% busy, with total GPU work matching
the warm run — a first-run environment artifact, recorded alongside the
steady-state number in the repo (`results/e2e_real_demo{,_warm}.json`).

## Two optimizations, different mechanisms

1. **GDN kernelization (2.8×–3.6× overall).** A profile of the 9-frame
   forward showed the sequential python GDN recurrence at 38.8% of video
   forward time. Switching to the official same-source FLA Triton chunk
   kernel cut one layer from 0.0815 s to 0.00171 s (47.6×); its share fell
   to ~2.7%. The python implementation is kept as the test reference.
2. **flex_attention BlockMask for long sequences.** Windowed attention under
   SDPA with a bool mask still computes all O(L²) scores — the window is a
   correctness constraint, not a compute saver. The official fast path uses
   flex block masks; measured single-cycle effect: neutral at 1,008 tokens,
   −3% at 1,950 tokens, **+22% at 8,190 tokens**. A gate at L ≥ 4096 keeps
   short sequences on SDPA (the exact crossover sits between the 1,950 and
   8,190 measured points and is not yet measured). Real-weight A/B at demo
   scale: step-0 velocity-field norm differs by ~7e-5 relative (bf16 kernel
   tolerance).

## Known limitations

- Numerical semantic correctness is not yet proven against official outputs
  (contract-level verification is complete; a run of the official
  `KairosPolicy` next to this implementation is the planned next step). The
  end-to-end visual check uses a synthetic gradient video since no robot
  dataset is available locally.
- ROCm/HIP stability note: on kernel 7.0.0-48-generic, large GTT
  reservations (~42 GB of 62 GB) during the 21.6 GB checkpoint load phase
  reproducibly wedge the GPU (`ring gfx timeout` → `Failed to evict queue
  3` → SMU unresponsive → display hang); the same workload ran 4 days
  without incident on 7.0.0-44, and after rolling back, the full demo-scale
  e2e completed cleanly twice on 7.0.0-44 — including the predict phase
  that previously triggered the timeout on 7.0.0-48. Reported upstream
  with logs: https://github.com/ROCm/TheRock/issues/10663. The e2e script
  in the repo frees the 9B text encoder before the DiT load to cut the
  load-time peak (~18 GB), and the demo-scale full-chain e2e numbers above
  were measured on 7.0.0-44 under this mitigation.
- `causal_conv1d` optimized kernel is not installed (ROCm build risk); FLA's
  PyTorch fallback is used.
- CFG implements the official non-merged branch; the merged (batch-doubled)
  branch is not implemented.

## Reproducing

```bash
# structural parity against the checkpoint (1,965 tensors)
PYTHONPATH=src python scripts/check_checkpoint.py results/checkpoint_header.json

# unit tests (8)
PYTHONPATH=src python tests/test_primitives.py

# GPU benchmark (real weights; contract recorded in the JSON)
PYTHONPATH=src python scripts/bench_gpu.py --checkpoint <ckpt> \
  --output results/gpu_bench_bf16.json --dtype bfloat16 \
  --latent-h 16 --latent-w 28 --history-frames 1 --future-frames 1 --steps 5

# full-component e2e / profile / flex A-B
PYTHONPATH=src python scripts/e2e_real.py
PYTHONPATH=src python scripts/profile_step.py
PYTHONPATH=src python scripts/ab_flex_vs_sdpa.py
```

Raw measurements for every number live in `results/*.json` in the linked
repository; `progress.md` there is the append-only process log including
failures and corrections.
