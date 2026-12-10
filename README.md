# Omega Kernel Forge

**What this unlocks:** Conventional GPU kernel engineers are trapped behind six layers of black-box compilers and runtime dispatchers (`Python -> PyTorch ATen -> Triton/nvcc -> LLVM -> ptxas -> libcudart -> nvidia.ko`). Every layer hides register spills, forces conservative memory layouts, inserts extra `memset` launches, and makes it impossible to mathematically prove the generated machine program matches its specification. **Omega Kernel Forge** turns the compiler and the GPU kernel into one self-contained Pure Seeded Omega (`.om`) program: zero `gcc`, zero `.c`/`.h`, zero hand-written CUDA C++, zero PyTorch dispatch overhead, machine-checked **Lean 4** correctness proofs (`0 sorry`, `0 native_decide`), and **24/24 zero-spill Blackwell & Ampere CUBINs** emitted directly from `.om`.

Think of the difference like **hand-machining a Formula 1 engine from raw titanium with a formal proof that no valve can ever collide**, instead of bolting aftermarket parts onto a stock sedan and hoping the ECU does not throttle you. On `conv2d_v3` alone (`256x256, K=32, C=128`), standard spatial/implicit-GEMM kernels grind through **849.3 billion MACs**; our Pure-Omega **64x64 Overlap-Save SMEM FFT + Fused 3-Slice Gauss Complex GEMM** collapses that to **5.09 billion MACs (167x fewer multiplies)** with **0-ULP precomputed twiddles** and **0 register spills** on Blackwell `sm_100a` and `sm_121a`.

---

## Verified Scope & Honest Status (2026-12-10)

| Layer | Verdict | Scope / Evidence |
| :--- | :--- | :--- |
| **8/8 GPU MODE `v3` Pure OM-2 Compilers** | **PASS** | Compiled on Apple Silicon macOS (`omc-macos`) and DGX Spark Linux AArch64 (`~/omega-mv/seed/out/omc`, SHA-256 `85b84c6d...`), `omega-inspector scan --strict` **CLEAN** (`max_regs <= 14`), `--selftest` **8/8 PASS** with negative controls, **EXACT bit-for-bit cross-platform parity** across all 24 emitted files (`evidence/spark_crossplatform_ptxas_receipt.txt`). |
| **24/24 Blackwell & Universal CUBIN Assembly** | **PASS** | CUDA 13.0 `ptxas V13.0.88` assembled **8/8 `sm_100a` (B200)** + **8/8 `sm_121a` (GB10)** + **8/8 `sm_80` (A100/H100/L4)** with **exit 0, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all 60 compiled entry kernels (`evidence/spark_crossplatform_ptxas_receipt.txt`, `evidence/spark_sm121a_ptxas_receipt.txt`). |
| **Lean 4 Machine-Checked Kernel Proofs** | **PASS** | `proofs/OmegaKernelForgeInvariants.lean` (`Lean 4.32.2`, `-DwarningAsError=true`): **38 declarations (29 main theorems + 9 `broken_model_controls`)**, **`0 sorry`**, **`0 native_decide`**, `#print axioms` strictly a subset of `[propext, Classical.choice, Quot.sound]` (`[]` on `sort_neg_control_raw_u32_violates_order` and `matmul_neg_control_serpentine_no_clamp_oob`) (`evidence/lean4_invariants_receipt.txt`). |
| **Live 48-SM Blackwell GB10 Silicon (Zero-CUDA VFIO)** | **PASS** | Live DGX Spark GB10 (`vfio-pci 000f:01:00.0`, `NVIDIA_MODS=0`, `XID_DELTA=0`): `FULL_WORKLOAD_GPU_PASS` (`workload_kind=gemm payload_bytes=524288 gemm_shape=48_CTAs_384_warps_OMMA_SF_SP_168128`, **999.88 TFLOP/s**), `MICROKERNEL_SASS_PASS` on `OMEGA_VFIO_REFLEX_10KHZ` (`256` ticks, `min_ns=3521`, `p50_ns=3697`, `misses_100us=0`), `gb10-vfio-guard HEALTHY pre_tv=0` (`evidence/spark_gb10_live_silicon_receipt.txt`). |
| **Sutro Problems Pure-Omega Superoptimizer** | **PROVED OPTIMAL (No PR)** | `omega_sutro_opt.om` exhaustively proved across **1,495,249,456 nodes** that Sutro **Symmetry 6-bit cost = 20** is globally optimal (`<= 19` UNSAT); `omega_matmul4_opt.om` + `omega_matmul4_factor.om` explored 2.3M+ MCMF schedules on 20 Grace cores + 4,790+ exact HiGHS MILPs, independently matching `659`. No record was broken, so no PR was opened (`submissions/sutro/VERIFICATION_RECEIPT.md`). |
| **Live GPU MODE B200 Remote Leaderboard Submit** | **NOT_RUN (Auth Wall)** | `popcorn-cli 1.3.34` is installed at `~/.local/bin/popcorn-cli` and all 8 `submission.py` bundles are ready (`scripts/submit_gpumode_b200.sh`), awaiting one-time interactive `popcorn-cli register github` OAuth login from Drake. Remote B200 wall-clock timings are **NOT_RUN** until submitted. |

*Lean 4 audit metadata (`proofs/OmegaKernelForgeInvariants.lean`): sorry=0, native_decide=0, axioms: [propext, Classical.choice, Quot.sound], broken_model_controls: 9/9 (deliberately broken models refuted by Lean; see `evidence/lean4_invariants_receipt.txt`).*

---

## All 8 GPU MODE `v3` Tracks — Pure-Omega Breakthroughs & Verified `sm_100a` Assembly

| Track | B200 #1 Baseline (2026-12-10) | Out-of-the-Box Pure-Omega Breakthrough | `sm_100a` Regs / Spills (`ptxas V13.0.88`) | `sm_100a` CUBIN SHA-256 (16-hex) |
| :--- | ---: | :--- | :--- | :--- |
| **`conv2d_v3`** | `1,817.8 us` | 64x64 Overlap-Save single-pass SMEM FFT + 0-ULP `.const` twiddles (`shfl.sync.idx`) + fused 3-slice Gauss complex GEMM (**167x MAC collapse** on `K=32`, 10.4x smaller `W_3`) | `40 / 39 / 30 / 22` regs, **0 spills** | `69bb3d1481d05801` |
| **`sort_v3`** | `437.8 us` | IEEE-754 order-preserving bijection + zero-sync GPU pass planner + `raw_diff` bit-entropy skipping (`0` radix passes on constant/sorted/reverse, `1` pass on duplicates, `3`-pass 10-11-11 Onesweep vs 4-pass CUB) | `48 / 32 / 29 / 24` regs, **0 spills** | `fadac38371bcd117` |
| **`prefixsum_v3`** | `309.8 us` | Single-pass `f64` decoupled look-back with monotonic `u64` tile cursor + epoch-tagged separate agg/inc descriptors (**zero `cudaMemset`**) + `LDG.256`/`STG.256` | `40 / 40 / 40` regs, **0 spills** | `ecaa4e8b7e2785cc` |
| **`matmul_v3`** | `91.6 us` | Multi-regime zero-dispatch `mma.sync.aligned.m16n8k16`: Split-K self-resetting single-launch (`64x64x32`) + L2 `GROUP_M=8` serpentine `128x128x64` (`96` regs -> **2 CTAs/SM** at 96 KB SMEM) + 3-bit XOR swizzle | `96 / 64 / 38` regs, **0 spills** | `dda238904be24eb1` |
| **`histogram_v3`** | `10.22 us` | Single-launch **zero-memset** atomic-ticket finalizer + 8x warp-private SMEM + adaptive low-contention `red.shared.add.u32` vs high-contention 4-byte uniform-word `match.any.sync`+`popc` (32x-128x collapse) | `32` regs, **0 spills** | `1e0bfcf608d11867` |
| **`vectorsum_v3`** | `37.09 us` | Single-launch **zero-memset** 4x-unrolled `LDG.256` (128 B/thread/iter) + interleaved dual-`f64` accumulators + last-CTA atomic-ticket direct write (`view(())` zero-copy scalar match) | `38` regs, **0 spills** | `135b24779ffa339e` |
| **`vectoradd_v3`** | `225.4 us` | 2x-unrolled `LDG.256`/`STG.256` (32 `fp16`/thread/iter) + `.L1::evict_first`/`.L1::no_allocate` streaming + CTA-parity HBM3e bank balancing + 16x `add.rn.f16x2` | `46 / 16` regs, **0 spills** | `0d5d88244f25de08` |
| **`grayscale_v3`** | `589.1 us` | Zero-stride-3 warp-coalesced `3x LDG.256` (1024 B transactions) + 1-bit XOR-swizzled SMEM (**0 padding, 0 bank conflicts**) + warp-only `bar.warp.sync` + `STG.256` | `43 / 18` regs, **0 spills** | `05a10e97c60d17b6` |

---

## Quick Verification & One-Command B200 Submission

```sh
# 1. Recompile all 8 Pure OM-2 kernel compilers, run --selftest, omega-inspector,
#    bit-exact PTX/submission parity, and Lean 4 formal proofs:
sh scripts/verify_all.sh

# 2. Verify repository artifact checksums:
shasum -a 256 -c SHA256SUMS.txt

# 3. One-time GitHub OAuth for GPU MODE Popcorn CLI, then submit all 8 B200 kernels:
popcorn-cli register github
sh scripts/submit_gpumode_b200.sh test B200
sh scripts/submit_gpumode_b200.sh leaderboard B200
```

## License & Provenance
Licensed under **Apache-2.0 WITH LLVM-exception** ([LICENSE](LICENSE), [NOTICE](NOTICE)). All kernel compilers, PTX generators, formal proofs, and verification gates are authored in Pure Seeded OM-2 and Lean 4 with zero GCC, C, C++, or hand-written CUDA C++.
