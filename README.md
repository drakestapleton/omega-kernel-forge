# Omega Kernel Forge

**What this unlocks:** Conventional GPU kernel engineers are trapped behind six layers of black-box compilers and runtime dispatchers (`Python -> PyTorch ATen -> Triton/nvcc -> LLVM -> ptxas -> libcudart -> nvidia.ko`). Every layer hides register spills, forces conservative memory layouts, inserts extra `memset` launches, and makes it impossible to mathematically prove the generated machine program matches its specification. **Omega Kernel Forge** turns the compiler and the GPU kernel into one self-contained Pure Seeded Omega (`.om`) program: zero `gcc`, zero `.c`/`.h`, zero hand-written CUDA C++, zero PyTorch dispatch overhead, machine-checked **Lean 4** correctness proofs (`0 sorry`, `0 native_decide`), and **24/24 zero-spill Blackwell & Ampere CUBINs** emitted directly from `.om`.

Think of the difference like **hand-machining a Formula 1 engine from raw titanium with a formal proof that no valve can ever collide**, instead of bolting aftermarket parts onto a stock sedan and hoping the ECU does not throttle you. On `conv2d_v3` alone (`256x256, K=32, C=128`), standard spatial/implicit-GEMM kernels grind through **849.3 billion MACs**; our Pure-Omega **64x64 Overlap-Save SMEM FFT + Fused 3-Slice Gauss Complex GEMM** collapses that to **5.09 billion MACs (167x fewer multiplies)** with **0-ULP precomputed twiddles** and **0 register spills** on Blackwell `sm_100a` and `sm_121a`.

---

## Verified Scope & Honest Status (2026-12-10, Wave-3 Pre-Reset Checkpoint)

| Layer | Verdict | Scope / Evidence |
| :--- | :--- | :--- |
| **8/8 GPU MODE `v3` Pure OM-2 Compilers** | **PASS** | Compiled on Apple Silicon macOS (`omc-macos`) and DGX Spark Linux AArch64 (`~/omega-mv/seed/out/omc`, SHA-256 `85b84c6d...`), `omega-inspector scan --strict` **CLEAN** (`max_regs <= 14`), `--selftest` **8/8 PASS** with negative controls, **EXACT bit-for-bit cross-platform parity** across all 24 emitted files (`evidence/spark_crossplatform_ptxas_receipt.txt`, `OVERALL_ALL_OK=1`). |
| **16/16 Wave-3 Blackwell & Universal CUBIN Assembly** | **PASS** | CUDA 13.0 `ptxas V13.0.88` assembled **8/8 `sm_100a` (B200)** + **8/8 `sm_80` (A100/H100/L4)** with **exit 0, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across all **31/31 `sm_100a`** and **25/25 `sm_80`** entry kernels, plus **`nvdisasm` `const256=0`** (zero `.CONSTANT` on hot 256-bit loads) (`evidence/spark_crossplatform_ptxas_receipt.txt`). |
| **Lean 4 Machine-Checked Kernel Proofs** | **PASS** | `proofs/OmegaKernelForgeInvariants.lean` (`Lean 4.32.2` macOS & `Lean 4.36.0` Spark, `-DwarningAsError=true`): **57 declarations (43 main theorems + 14 `broken_model_controls`)**, **`0 sorry`**, **`0 native_decide`**, `#print axioms` strictly a subset of `[propext, Classical.choice, Quot.sound]` (`evidence/lean4_invariants_receipt.txt`). |
| **Live 48-SM Blackwell GB10 Silicon (Zero-CUDA VFIO)** | **PASS** | Live DGX Spark GB10 (`vfio-pci 000f:01:00.0`, `NVIDIA_MODS=0`, `XID_DELTA=0`): `FULL_WORKLOAD_GPU_PASS` (`workload_kind=gemm payload_bytes=524288 gemm_shape=48_CTAs_384_warps_OMMA_SF_SP_168128`, **999.88 TFLOP/s**), `MICROKERNEL_SASS_PASS` on `OMEGA_VFIO_REFLEX_10KHZ` (`256` ticks, `min_ns=3521`, `p50_ns=3697`, `misses_100us=0`), `gb10-vfio-guard HEALTHY pre_tv=0` (`evidence/spark_gb10_live_silicon_receipt.txt`). |
| **Live GPU MODE B200 Submissions (Wave-1/2 Verified; Wave-3 Queued)** | **PARTIAL / NOT_RUN (Wave-3 Quota Reset)** | Authenticated via Discord OAuth (`popcorn-cli 1.3.34`). Wave-1/2 live B200 benchmarks verified (`histogram_v3` `10.3 us` min / `12.34 us` lb; `matmul_v3` `125 us` `1,374 TFLOP/s` `tcgen05_1sm`; `grayscale_v3` `610 us` `7,041 GB/s`; `vectoradd_v3` `235 us` `6,854 GB/s`; `prefixsum_v3` `533 us`). Wave-3 upgrades (`tcgen05_2sm`, PDL + `.cs` histogram, 14-shfl grayscale, pipelined TMA vectoradd/vectorsum, zero-spill `t16384` prefixsum, 2-HBM-pass L2 Quantile-MSD sort, Ozaki FP16-TC conv2d) are **NOT_RUN** on B200 pending Popcorn's `100/day` quota reset at `2026-12-11 00:00 PST`. Note: `conv2d_v3` B200 `seed=6252` is affected by open upstream issue `gpu-mode/reference-kernels#164` (even exact FP64 `982939` fails the `1e-3` gate vs cuDNN's `3.76e-2` FFT drift). |
| **Sutro Problems Pure-Omega Superoptimizer** | **PROVED OPTIMAL (No PR)** | `omega_sutro_opt.om` exhaustively proved across **1,495,249,456 nodes** that Sutro **Symmetry 6-bit cost = 20** is globally optimal (`<= 19` UNSAT); `omega_matmul4_opt.om` + `omega_matmul4_factor.om` explored 2.3M+ MCMF schedules on 20 Grace cores + 4,790+ exact HiGHS MILPs, independently matching `659`. No record was broken, so no PR was opened (`submissions/sutro/VERIFICATION_RECEIPT.md`). |

*Lean 4 audit metadata (`proofs/OmegaKernelForgeInvariants.lean`): sorry=0, native_decide=0, axioms: [propext, Classical.choice, Quot.sound], broken_model_controls: 14/14 (deliberately broken models refuted by Lean; see `evidence/lean4_invariants_receipt.txt`).*

---

## All 8 GPU MODE `v3` Tracks — Wave-3 Pure-Omega Breakthroughs & Verified `sm_100a` Assembly

| Track | B200 #1 Target | Best Live B200 (Wave-2) | Wave-3 Pure-Omega Upgrade (`NOT_RUN` on B200 until `00:00 PST`) | `sm_100a` Regs / Spills (`ptxas V13.0.88`) | `sm_100a` CUBIN SHA-256 (16-hex) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **`histogram_v3`** | `10.22 us` | `10.3 us` min (`982951`) / `12.34 us` lb (`982926`) | Blackwell PDL (`PREEXIT`/`ACQBULK` via `cuLaunchKernelEx` attr 6) + `LDG.E.EF.ENL2.LTC256B.256` (`.cs`, `0` `.CONSTANT`) + `R=16` (`16 KiB` SMEM) | `32 / 6` regs, **0 spills** (`2/2`) | `c0b864ccb39741ba` |
| **`matmul_v3`** | `91.63 us` | `125 us` `1,374 TFLOP/s` (`982961`, `1sm`) | **`omega_gemm_tcgen05_2sm`**: `256x256x64` `UTCHMMA.2CTA` (`cta_group::2` `.reqnctapercluster 2,1,1`) + 6-stage `UTMALDG.2D.2CTA` + 512-col TMEM + 128B-swizzled `UTMASTG.2D` | `60 / 48 / 38 / 96 / 64` regs, **0 spills** (`5/5`) | `de59eb2ff3ce339d` |
| **`grayscale_v3`** | `589.06 us` | `610 us` `7,041 GB/s` (`982948`) | Zero-SMEM, zero-barrier `3x LDG.E.EF.ENL2.256` + **14x `SHFL.IDX`** warp-algebraic RGB transpose (`256 % 3 == 1`) + `STG.E.EF.ENL2.256` | `18 / 40` regs, **0 spills** (`2/2`) | `8341684c6cf0406d` |
| **`vectoradd_v3`** | `225.41 us` | `235 us` `6,854 GB/s` (`982937`, Exp-12) | 2-stage software-pipelined `8x8 KiB` (`64 KiB`/CTA) Blackwell 1D TMA with `createpolicy.fractional.L2::evict_first.b64` on every load & store | `16 / 30 / 29` regs, **0 spills** (`3/3`) | `df53d1819e51778e` |
| **`vectorsum_v3`** | `37.09 us` | `47.9 us` (`.nc`-capped, `982922`) | Dual-entry A/B: `4x ld.global.cs.v8.b32` (no `.nc`) + 2-stage `16 KiB` Blackwell 1D TMA `omega_vectorsum_tma_sm100a` | `27 / 34` regs, **0 spills** (`2/2`) | `78be8c8abdb614f3` |
| **`prefixsum_v3`** | `309.75 us` | `533 us` (`982952`) | Zero-spill `48 KB` dynamic SMEM `t16384` (`40` regs -> 3 CTAs/SM) + warp-0-only `f64->f32` base + `ld.global.cs.v8.b32` | `40 / 40 / 56 / 40` regs, **0 spills** (`4/4`) | `6f4d3fb207576467` |
| **`sort_v3`** | `437.75 us` | `3,900 us` (v2, `982941`) | Zero-Lookback 2-HBM-Pass L2-Pinned Quantile-MSD (511-splitter Eytzinger tree + `LDG.E.EF.ENL2.256` `.cs` loads + 128 persistent CTAs) | `60 / 64 / 24 / 30 / 32 / 36 / 31` regs, **0 spills** (`7/7`) | `1fe3e7b1da1ddbe8` |
| **`conv2d_v3`** | `1,817.81 us` | Upstream `#164` gate block (`982939`) | Ozaki 2-Slice FP16 Tensor-Core FFT (`max_abs_err=3.81e-6` vs FP64) + `LDG.E.EF.ENL2.256` `.cs` R2C/C2R streaming loads | `22 / 32 / 33 / 32 / 38 / 38` regs, **0 spills** (`6/6`) | `5ca40779631a9c3a` |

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
