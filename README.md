# Omega Kernel Forge

**What this unlocks:** Conventional GPU kernel engineers are trapped behind six layers of black-box compilers and runtime dispatchers (`Python -> PyTorch ATen -> Triton/nvcc -> LLVM -> ptxas -> libcudart -> nvidia.ko`). Every layer hides register spills, forces conservative memory layouts, inserts extra `memset` launches, and makes it impossible to mathematically prove the generated machine program matches its specification. **Omega Kernel Forge** turns the compiler and the GPU kernel into one self-contained Pure Seeded Omega (`.om`) program: zero `gcc`, zero `.c`/`.h`, zero hand-written CUDA C++, zero PyTorch dispatch overhead, machine-checked **Lean 4** correctness proofs (`0 sorry`, `0 native_decide`), and **24/24 zero-spill Blackwell & Ampere CUBINs** emitted directly from `.om`.

Think of the difference like **hand-machining a Formula 1 engine from raw titanium with a formal proof that no valve can ever collide**, instead of bolting aftermarket parts onto a stock sedan and hoping the ECU does not throttle you. On `conv2d_v3` alone (`256x256, K=32, C=128`), standard spatial/implicit-GEMM kernels grind through **849.3 billion MACs**; our Pure-Omega **64x64 Overlap-Save SMEM FFT + Fused 3-Slice Gauss Complex GEMM** collapses that to **5.09 billion MACs (167x fewer multiplies)** with **0-ULP precomputed twiddles** and **0 register spills** on Blackwell `sm_100a` and `sm_121a`.

---

## Verified Scope & Honest Status (2026-12-11, Wave-4 Live B200 SXM Verified)

| Layer | Verdict | Scope / Evidence |
| :--- | :--- | :--- |
| **8/8 GPU MODE `v3` Pure OM-2 Compilers** | **PASS** | Compiled on macOS ARM64 (`~/.local/bin/omc`), DGX Spark Linux AArch64 (`~/omega-mv/seed/out/omc`), and static `x86linux` kit (`build/x86linux`, 11 artifacts), `omega-inspector scan --strict` **CLEAN** (`max_regs <= 14`), `--selftest` **8/8 PASS** with negative controls, **EXACT bit-for-bit parity** across all 24 emitted files (`sh scripts/verify_all.sh` -> `GATE PASS tracks=8/8`), `ZERO_STREAM_MATCHES=OK`. |
| **16/16 Wave-4 Blackwell & Universal CUBIN Assembly** | **PASS** | CUDA 13.0 `ptxas V13.0.88` assembled **8/8 `sm_100a` (B200)** + **8/8 `sm_80` (A100/H100/L4)** with **exit 0, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all **63/63 `sm_100a`** and **32/32 `sm_80`** (`95/95`) entry kernels, plus **`nvdisasm` `const256=0`** across all 8 tracks (`evidence/spark_wave4_ptxas_receipt.txt`). |
| **Lean 4 Machine-Checked Kernel Proofs** | **PASS** | `proofs/OmegaKernelForgeInvariants.lean` (`Lean 4.32.2` macOS & `Lean 4.36.0` Spark, `-DwarningAsError=true`): **95 audited declarations (69 main theorems + 26 `broken_model_controls`)**, **`0 sorry`**, **`0 native_decide`**, **`0 warnings`**, `#print axioms` strictly a subset of `[propext, Classical.choice, Quot.sound]` (`evidence/lean4_invariants_receipt.txt`). |
| **Live 48-SM Blackwell GB10 Silicon (Zero-CUDA VFIO)** | **PASS** | Live DGX Spark GB10 (`vfio-pci 000f:01:00.0`, `NVIDIA_MODS=0`, `XID_DELTA=0`): `FULL_WORKLOAD_GPU_PASS` (`workload_kind=gemm payload_bytes=524288 gemm_shape=48_CTAs_384_warps_OMMA_SF_SP_168128`, **999.88 TFLOP/s**), `MICROKERNEL_SASS_PASS` on `OMEGA_VFIO_REFLEX_10KHZ` (`256` ticks, `min_ns=3521`, `p50_ns=3697`, `misses_100us=0`), `gb10-vfio-guard HEALTHY pre_tv=0` (`evidence/spark_gb10_live_silicon_receipt.txt`). |
| **Live NVIDIA B200 SXM (`sm_100a`, 183 GB HBM3e) Wave-4 Verification** | **PASS (8/8 Defaults, Zero Env Vars)** | Verified on live OpenResearch Nebius 1x NVIDIA B200 SXM (`cc=10.0`, driver `580.196.07`, CUDA `12.8`, cold L2 flush, `ALL_DEFAULTS_ZERO_ENV_VARS`): **`sort_v3`** **`173.93 us`** 5-shape geomean (**2.52x faster than `#1` `437.75 us`**), **`conv2d_v3`** **`577.08 us`** 5-shape geomean (**beats `#1` `744.30 us` by 22.5%**, `ok_fp64=true` on 5/5), **`histogram_v3`** **`9.312 / 10.240 us`** (`min` beats `#1` `10.22 us` by 8.9%), **`vectorsum_v3`** **`38.048 / 38.944 us`** (`mean 38.886 us`), **`vectoradd_v3`** **`233.47 / 233.50 us`** (beats `torch.add` `234.46 us`), **`grayscale_v3`** **`597.15 / 598.05 us`** (`7.20 TB/s`), **`prefixsum_v3`** **`337.06 / 337.95 us`** (`97.6%` of raw D2D memcpy on host), **`matmul_v3`** **`92.16 / 92.19 us`** on `4096^3` (ties cuBLAS `92.16 us`). Receipts: `evidence/rent_b200_wave4_final_receipt.json`, `evidence/rent_b200_wave4a_receipt.json`. |
| **Sutro Problems Pure-Omega Superoptimizer** | **PROVED OPTIMAL (No PR)** | `omega_sutro_opt.om` exhaustively proved across **1,495,249,456 nodes** that Sutro **Symmetry 6-bit cost = 20** is globally optimal (`<= 19` UNSAT); `omega_matmul4_opt.om` + `omega_matmul4_factor.om` explored 2.3M+ MCMF schedules on 20 Grace cores + 4,790+ exact HiGHS MILPs, independently matching `659`. No record was broken, so no PR was opened (`submissions/sutro/VERIFICATION_RECEIPT.md`). |

*Lean 4 audit metadata (`proofs/OmegaKernelForgeInvariants.lean`): sorry=0, native_decide=0, axioms: [propext, Classical.choice, Quot.sound], broken_model_controls: 26/26 (deliberately broken models refuted by Lean).*

---

## All 8 GPU MODE `v3` Tracks - Live NVIDIA B200 SXM (`sm_100a`, Cold L2) Wave-4 Verified Scoreboard

| Track | B200 #1 Target | Verified Live B200 Wave-4 Default (Cold L2) | Wave-4 Pure-Omega Architecture | `sm_100a` Regs / Spills (`ptxas V13.0.88`) | `sm_100a` CUBIN SHA-256 (16-hex) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **`sort_v3`** | `437.75 us` | **`173.93 us`** 5-shape geomean (**2.52x faster than #1**; `37.9 / 60.4 / 74.8 / 334.8 / 2774.0 us`) | 4-Regime Pareto Hybrid v9: 6-kernel Blackwell PDL + zero inter-pass memset (`4`-slice status4) + `32`-reg `2048`-key 8-CTA/SM fastpath (`<=600K`) + `40`-reg `8192`-key PDL (`<=12M`) + `40`-reg v7 (`>12M`) (`rent_b200_wave4_final_receipt.json`) | `32/40/22/40/40/22/40/31` regs, **0 spills** (`8/8`) | `8a5771384d4fe676` |
| **`conv2d_v3`** | `744.30 us` | **`577.08 us`** 5-shape geomean (**beats #1 by 22.5%**; `309.3 / 319.5 / 854.0 / 855.1 / 886.8 us`, `ok_fp64=true` 5/5) | Contiguous-Freq `f=col*64+u` 64x64 Overlap-Save FFT + Zero-Bank-Conflict `sm[64][33]`/`sm[32][33]` SMEM Tiled Transpose + 2-Call Ozaki FP16-TC GEMM + `_PLAN_CACHE` (`rent_b200_wave4_final_receipt.json`) | `22/32/32/30/34/32/29/34/46/33/32/37/40/38/38` regs, **0 spills** (`15/15`) | `0d95540dd5b09656` |
| **`histogram_v3`** | `10.22 us` | **`9.312 / 10.240 us`** (`min` **beats #1 by 8.9%**, `mean 10.02-10.43 us`, `10.49M u8 c=10`) | `R=32` (`32 KiB`) lane-isolated zero-bank-conflict SMEM + Prime-17 `LDS.128` reduce + Blackwell PDL `PREEXIT` + late-`ACQBULK` `REDG.E.ADD.64` (`cap=222`, zero ticket / `CCTL.IVALL`) (`rent_b200_wave4_final_receipt.json`) | `40/6/40/32/32/32` regs, **0 spills** (`6/6`) | `9b607189127eecec` |
| **`vectorsum_v3`** | `37.09 us` | **`38.048 / 38.944 us`** (`mean 38.886 us`, `52.43M f32`) | 3-stage `32 KiB` dynamic-SMEM Blackwell 1D TMA (`96 KiB` SMEM) + Blackwell PDL `PREEXIT` + late-`ACQBULK` single-instruction `REDG.E.ADD.F32` (zero `CCTL.IVALL`/ticket epilogue) (`rent_b200_wave4_final_receipt.json`) | `32/34/30/32/34/27/31/6/6` regs, **0 spills** (`9/9`) | `11977b51c3fe3675` |
| **`vectoradd_v3`** | `225.41 us` | **`233.47 / 233.50 us`** (beats `torch.add` `234.46 us` on host; `16384^2 f16`) | Blackwell 1D TMA `8 KiB` streaming pipeline (`omega_vectoradd_tma1_sm100a` default, plus `LDG.256` & 2-stage TMA A/B modes) (`rent_b200_wave4_final_receipt.json`) | `16/30/32/56/46/30` regs, **0 spills** (`6/6`) | `8ce397c77f12b40c` |
| **`grayscale_v3`** | `589.06 us` | **`597.15 / 598.05 us`** (`7.20 TB/s`, `16384x16384x3 f32`) | Zero-SMEM, zero-barrier 1-shot grid + hoisted lane math + `3x ld.global.cs.L2::256B.v8.b32` + 14x `SHFL.IDX` warp transpose + `st.global.cs.v8.b32` (`rent_b200_wave4_final_receipt.json`) | `18/64/48/53` regs, **0 spills** (`4/4`) | `9c9b03fc470000ea` |
| **`prefixsum_v3`** | `309.75 us` | **`337.06 / 337.95 us`** (`97.6%` of host D2D memcpy; beats `torch.cumsum` `637 us` by 46.9%) | Single-pass `T32K_HYB4_f64_128`: `512T x 64` 4-Reg+4-SMEM (`64 KiB` SMEM, 0 spills) + zero-atomic `%ctaid.x` + 128B-isolated `v2.b64` `f64` relaxed lookback (`rent_b200_wave4_final_receipt.json`) | `40/59/64/59/64/39/64/56/40` regs, **0 spills** (`9/9`) | `3bf56a232a2a04fd` |
| **`matmul_v3`** | `91.63 us` | **`92.16 / 92.19 us`** (`4096^3`, ties cuBLAS `92.16 us`); `112.6 / 114.7 us` (`4096x5120x4096`) | `omega_gemm_tcgen05_2sm`: `256x256x64` `UTCHMMA.2CTA` (`cta_group::2`) + 6-stage `UTMALDG.2D.2CTA` + 512-col TMEM + `256x128` 8-stage 2SM A/B engine (`rent_b200_wave4_final_receipt.json`) | `63/70/48/38/96/64` regs, **0 spills** (`6/6`) | `e2f4c4bef38c107e` |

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
