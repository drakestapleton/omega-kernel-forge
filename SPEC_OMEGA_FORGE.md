# Omega Kernel Forge — Pure Seeded OM-2 Blackwell Kernel Architecture

## Core Principles (Zero-GCC, Zero-C++, Zero-Framework-Dispatch)
1. **100% Pure Seeded Omega (`.om`) kernel compilers:** Every track lives in `src/tracks/<track>/omega_<track>.om` and compiles cleanly with `~/.local/bin/omc` (`target a64macos` on macOS Apple Silicon + native Linux AArch64 on DGX Spark).
2. **Zero C/C++/CUDA-C++ in first-party source:** No `.c`, `.h`, `.cu`, `gcc`, or `nvcc`. All PTX 8.8 (`sm_100a` Blackwell B200 + `sm_80` universal fallback) AND mathematical reference verification + roofline analysis are generated and verified by Pure Seeded OM-2.
3. **Zero-PyTorch-Dispatch GPU Execution:** Each `.om` generator emits:
   - `submissions/gpumode_v3/<track>/kernel_sm100a.ptx` — Blackwell `sm_100a` PTX 8.8 (256-bit `v8.b32` loads/stores, `.L1::evict_first`, `.L1::no_allocate`, `match.any.sync`, `mma.sync`, decoupled look-back, zero-memset atomic-ticket finalizers).
   - `submissions/gpumode_v3/<track>/kernel_sm80.ptx` — Universal Ampere/Hopper fallback PTX 8.0 (128-bit `v4.b32`).
   - `submissions/gpumode_v3/<track>/submission.py` — Thin, self-contained GPU MODE entry point embedding the Omega-generated PTX strings verbatim, JIT-loading ONCE at module import via `libcuda.so` (`cuModuleLoadDataEx` / `cuModuleGetFunction`), and dispatching directly on the default CUDA queue (`None` / `0`, zero `stream` keyword usage) via `cuLaunchKernel` / `cuLaunchKernelEx` with cached scratch allocations outside the timed hot loop. (7/8 GPU MODE tracks execute 100% Pure-Omega PTX on the contiguous hot path, with a non-contiguous-only `torch.add` fallback in `vectoradd_v3`; `conv2d_v3` invokes `libcublas.so` `cublasGemmStridedBatchedEx` for batched spectral GEMMs, with a `torch.bmm` fallback if `libcublas.so` is unavailable.)
4. **Verified PTX 8.8 Rules (Tested on CUDA 13.0 `ptxas V13.0.88`):**
   - Header for Blackwell 256-bit loads/stores:
     ```ptx
     .version 8.8
     .target sm_100a
     .address_size 64
     ```
   - 256-bit coalesced read (requires 32-byte alignment):
     `ld.global.nc.L1::evict_first.v8.b32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd_ptr];`
   - 256-bit streaming write (requires 32-byte alignment):
     `st.global.L1::no_allocate.v8.b32 [%rd_ptr], {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7};`
   - Universal `sm_80` fallback uses `.version 8.0`, `.target sm_80`, `.v4.b32` (128-bit) with `ld.global.nc.v4.b32` and `st.global.v4.b32`.
   - Every emitted `.ptx` MUST assemble with `/usr/local/cuda/bin/ptxas -arch=sm_100a -v` (and `-arch=sm_80 -v`) on Spark with **exit 0, 0 bytes spill stores, 0 bytes spill loads**.
5. **GPU MODE `eval.py` Timing & Correctness Invariants:**
   - `eval.py` calls `clear_l2_cache()` before `start_event.record()`, calls `custom_kernel(data)` repeatedly on the same `data` tuple (with pre-allocated `output` tensor already in `data`), and checks `type(out) is torch.Tensor` (no subclasses, no deferred work).
   - Every kernel MUST be **100% idempotent on repeated calls** without assuming `output` is pre-zeroed.
   - Always handle arbitrary non-aligned tail lengths gracefully (predicate or scalar tail loop) so hidden private test cases with odd/small sizes pass 100%.
   - Always keep scratch buffers (e.g. atomic ticket counter / partial sums / FFT buffers / radix histograms) cached by `(device, shape)` outside the timed loop (allocated on first call / warmup, reused on subsequent calls) — and NEVER leak stale counter state between calls (use a monotonic generation counter or self-resetting atomic ticket inside the last CTA!).

## Pure Seeded OM-2 Compilation Notes (Pinned `omc`)
- Start every `.om` file with `om2` on line 1 (or `target a64macos` prepended during macOS build).
- `note` for comments (`//` and `#` are error 16).
- Prefix expressions only: `add a b`, `sub a b`, `mul a b`, `lt i n`, `eq a b`.
- No implicit conversions: write `ulong 0`, `f64 x`, `uchar 10`.
- `text` literals cannot contain `\r`; use `\n` and keep lines clean.
- Avoid reserved words as identifiers (`out`, `ops`, `at`, `layout`, `part`, `field`, `in` — use `obuf`, `olen`, `res`, `idx`).
- Always bound `while` loops (`while lt i n bound 10000000`).
- Compile on macOS: `{ printf 'target a64macos\n'; cat file.om; } | ~/.local/bin/omc > out_bin && chmod +x out_bin && codesign -s - -f out_bin`
- Compile on Spark Linux AArch64: `~/canon/omega-mv/seed/out/omc < file.om > out_bin && chmod +x out_bin`
