#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# bench_wave5_b200.py -- Exact GPU MODE v3 benchmarks[-1] Wave-5 A/B suite on live B200
import hashlib
import importlib.util
import json
import os
import sys
import time
import torch

L2_FLUSH = None

def flush_l2():
    global L2_FLUSH
    if L2_FLUSH is None:
        L2_FLUSH = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    L2_FLUSH.zero_()

def time_fn(fn, warmup=6, iters=30):
    for _ in range(warmup):
        flush_l2()
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        flush_l2()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    return {
        "min_us": round(ts[0], 3),
        "p50_us": round(ts[len(ts) // 2], 3),
        "mean_us": round(sum(ts) / len(ts), 3),
    }

def load_sub(sub_path, env_overrides):
    saved = {k: os.environ.get(k) for k in env_overrides}
    for k, v in env_overrides.items():
        os.environ[k] = str(v)
    try:
        sub_dir = os.path.dirname(sub_path)
        task_py = os.path.join(sub_dir, "task.py")
        if not os.path.exists(task_py):
            with open(task_py, "w") as f:
                f.write("from typing import Any\ninput_t = Any\noutput_t = Any\n")
        if sub_dir not in sys.path:
            sys.path.insert(0, sub_dir)
        mname = "w5_" + hashlib.md5((sub_path + str(sorted(env_overrides.items()))).encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(mname, sub_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/omega_w5"
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "tracks": {},
    }

    # 1. sort_v3: benchmarks[-1] = 100,000,000 f32 (#1 = 437.75 us)
    print("=== WAVE-5 SORT_V3 (100,000,000 f32, TARGET #1 = 437.75 us) ===", flush=True)
    ssub = f"{root}/submissions/gpumode_v3/sort_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(6252)
    sx = torch.randn((100000000,), dtype=torch.float32, device="cuda", generator=g)
    sy = torch.empty_like(sx)
    sref, _ = torch.sort(sx)
    sres = {}
    for label, env in [("m0_v9", {"OMEGA_SORT_MODE": "0"}), ("m5_eytz8k", {"OMEGA_SORT_MODE": "5"})]:
        try:
            m = load_sub(ssub, env)
            o1 = m.custom_kernel((sx, sy)); torch.cuda.synchronize()
            ok1 = bool(torch.equal(o1, sref))
            o2 = m.custom_kernel((sx, sy)); torch.cuda.synchronize()
            ok2 = bool(torch.equal(o2, sref))
            # Also check constant & duplicate safety on mode 5!
            ok_const = True
            if label == "m5_eytz8k":
                cx = torch.full((5000000,), 3.14159, dtype=torch.float32, device="cuda")
                cy = torch.empty_like(cx)
                co = m.custom_kernel((cx, cy)); torch.cuda.synchronize()
                ok_const = bool(torch.equal(co, cx))
                del cx, cy, co
            t = time_fn(lambda: m.custom_kernel((sx, sy)), warmup=4, iters=20)
            sres[label] = {"ok": ok1 and ok2 and ok_const, "ok1": ok1, "ok2": ok2, "ok_const": ok_const, **t}
        except Exception as e:
            sres[label] = {"error": str(e)[:240]}
    out["tracks"]["sort_v3"] = sres
    print(json.dumps(sres, indent=2), flush=True)
    del sx, sy, sref
    torch.cuda.empty_cache()

    # 2. conv2d_v3: benchmarks[-1] = B=1, C=128, H=256, K=32 (#1 = 744.30 us)
    print("=== WAVE-5 CONV2D_V3 (B=1, C=128, H=256, K=32, TARGET #1 = 744.30 us) ===", flush=True)
    csub = f"{root}/submissions/gpumode_v3/conv2d_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(6252)
    cx = torch.randn((1, 128, 256, 256), dtype=torch.float32, device="cuda", generator=g)
    cw = torch.randn((128, 128, 32, 32), dtype=torch.float32, device="cuda", generator=g)
    cref = torch.nn.functional.conv2d(cx.double(), cw.double()).float()
    cres = {}
    for label, env in [("m6_contig", {"OMEGA_CONV_MODE": "6"}), ("m7_gauss_pdl", {"OMEGA_CONV_MODE": "7"})]:
        try:
            m = load_sub(csub, env)
            o1 = m.custom_kernel((cx, cw)); torch.cuda.synchronize()
            ok1 = bool(torch.allclose(o1, cref, rtol=1e-3, atol=1e-3))
            err = float((o1.double() - cref.double()).abs().max().item())
            o2 = m.custom_kernel((cx, cw)); torch.cuda.synchronize()
            ok2 = bool(torch.allclose(o2, cref, rtol=1e-3, atol=1e-3))
            t = time_fn(lambda: m.custom_kernel((cx, cw)), warmup=5, iters=25)
            cres[label] = {"ok_fp64": ok1 and ok2, "max_err_fp64": round(err, 6), **t}
        except Exception as e:
            cres[label] = {"error": str(e)[:240]}
    out["tracks"]["conv2d_v3"] = cres
    print(json.dumps(cres, indent=2), flush=True)
    del cx, cw, cref
    torch.cuda.empty_cache()

    # 3. matmul_v3: benchmarks[-1] = 4096 x 5120 x 4096 (#1 = 91.63 us)
    print("=== WAVE-5 MATMUL_V3 (4096x5120x4096, TARGET #1 = 91.63 us) ===", flush=True)
    msub = f"{root}/submissions/gpumode_v3/matmul_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(123456)
    ma = torch.randn((4096, 4096), dtype=torch.float16, device="cuda", generator=g)
    mb = torch.randn((4096, 5120), dtype=torch.float16, device="cuda", generator=g)
    mc = torch.empty((4096, 5120), dtype=torch.float16, device="cuda")
    mref = torch.matmul(ma, mb)
    mres = {"cublas": time_fn(lambda: torch.matmul(ma, mb, out=mc), warmup=6, iters=30)}
    for label, env in [
        ("m0_g8", {"OMEGA_MATMUL_MODE": "0", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m0_g16", {"OMEGA_MATMUL_MODE": "0", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m4_v2_g8", {"OMEGA_MATMUL_MODE": "4", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m4_v2_g16", {"OMEGA_MATMUL_MODE": "4", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m3_st3_g8", {"OMEGA_MATMUL_MODE": "3", "OMEGA_MATMUL_STAIL": "3", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m3_st3_g16", {"OMEGA_MATMUL_MODE": "3", "OMEGA_MATMUL_STAIL": "3", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m3_st2_g8", {"OMEGA_MATMUL_MODE": "3", "OMEGA_MATMUL_STAIL": "2", "OMEGA_MATMUL_GROUP_M": "8"}),
    ]:
        try:
            m = load_sub(msub, env)
            o1 = m.custom_kernel((ma, mb, mc)); torch.cuda.synchronize()
            ok = bool(torch.allclose(o1, mref, rtol=1e-2, atol=1e-2))
            ok_strict = bool(torch.allclose(o1, mref, rtol=1e-5, atol=1e-8))
            err = float((o1.double() - mref.double()).abs().max().item())
            t = time_fn(lambda: m.custom_kernel((ma, mb, mc)), warmup=6, iters=30)
            mres[label] = {"ok": ok, "ok_strict": ok_strict, "max_err": round(err, 6), **t}
        except Exception as e:
            mres[label] = {"error": str(e)[:240]}
    out["tracks"]["matmul_v3"] = mres
    print(json.dumps(mres, indent=2), flush=True)
    del ma, mb, mc, mref
    torch.cuda.empty_cache()

    # 4. vectorsum_v3: benchmarks[-1] = 52,428,800 f32 (#1 = 37.09 us)
    print("=== WAVE-5 VECTORSUM_V3 (52,428,800 f32, TARGET #1 = 37.09 us) ===", flush=True)
    vsub = f"{root}/submissions/gpumode_v3/vectorsum_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(12345)
    vx = torch.randn((52428800,), dtype=torch.float32, device="cuda", generator=g)
    vy = torch.empty((), dtype=torch.float32, device="cuda")
    vref = vx.sum()
    vres = {}
    for label, env in [("m0_pdl", {"OMEGA_VSUM_MODE": "0"}), ("m7_1launch32", {"OMEGA_VSUM_MODE": "7"}), ("m8_1launch64", {"OMEGA_VSUM_MODE": "8"})]:
        try:
            m = load_sub(vsub, env)
            o1 = m.custom_kernel((vx, vy)); torch.cuda.synchronize()
            o2 = m.custom_kernel((vx, vy)); torch.cuda.synchronize()
            ok = bool(torch.allclose(o1, vref, rtol=1e-3, atol=1e-3) and torch.allclose(o2, vref, rtol=1e-3, atol=1e-3))
            err = float((o1.double() - vref.double()).abs().item())
            t = time_fn(lambda: m.custom_kernel((vx, vy)), warmup=8, iters=40)
            vres[label] = {"ok": ok, "err": round(err, 6), **t}
        except Exception as e:
            vres[label] = {"error": str(e)[:240]}
    out["tracks"]["vectorsum_v3"] = vres
    print(json.dumps(vres, indent=2), flush=True)
    del vx, vy, vref
    torch.cuda.empty_cache()

    # 5. prefixsum_v3: benchmarks[-1] = 268,435,456 f32 (#1 = 309.75 us)
    print("=== WAVE-5 PREFIXSUM_V3 (268,435,456 f32, TARGET #1 = 309.75 us) ===", flush=True)
    psub = f"{root}/submissions/gpumode_v3/prefixsum_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(91357)
    px = torch.randn((268435456,), dtype=torch.float32, device="cuda", generator=g)
    py = torch.empty_like(px)
    pref = torch.cumsum(px, dim=0)
    pres = {}
    for label, env in [("m0_hyb4", {"OMEGA_PSUM_MODE": "0"}), ("m6_tma64k", {"OMEGA_PSUM_MODE": "6"}), ("m7_tma128k", {"OMEGA_PSUM_MODE": "7"})]:
        try:
            m = load_sub(psub, env)
            o1 = m.custom_kernel((px, py)); torch.cuda.synchronize()
            o2 = m.custom_kernel((px, py)); torch.cuda.synchronize()
            ok = bool(torch.allclose(o1, pref, rtol=1e-3, atol=1e-3) and torch.allclose(o2, pref, rtol=1e-3, atol=1e-3))
            err = float((o1.double() - pref.double()).abs().max().item())
            t = time_fn(lambda: m.custom_kernel((px, py)), warmup=5, iters=25)
            pres[label] = {"ok": ok, "max_err": round(err, 6), **t}
        except Exception as e:
            pres[label] = {"error": str(e)[:240]}
    out["tracks"]["prefixsum_v3"] = pres
    print(json.dumps(pres, indent=2), flush=True)
    del px, py, pref
    torch.cuda.empty_cache()

    # 6. grayscale_v3: benchmarks[-1] = 16384x16384x3 f32 (#1 = 589.06 us)
    print("=== WAVE-5 GRAYSCALE_V3 (16384x16384x3 f32, TARGET #1 = 589.06 us) ===", flush=True)
    gsub = f"{root}/submissions/gpumode_v3/grayscale_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(54352)
    gx = torch.rand((16384, 16384, 3), dtype=torch.float32, device="cuda", generator=g)
    gy = torch.empty((16384, 16384), dtype=torch.float32, device="cuda")
    gw = torch.tensor([0.2989, 0.5870, 0.1140], device="cuda", dtype=torch.float32)
    gref = (gx * gw).sum(dim=-1)
    gres = {}
    for label, env in [("m0_shfl", {"OMEGA_GRAY_MODE": "0"}), ("m3_tma1", {"OMEGA_GRAY_MODE": "3"}), ("m4_tma2", {"OMEGA_GRAY_MODE": "4"})]:
        try:
            m = load_sub(gsub, env)
            o1 = m.custom_kernel((gx, gy)); torch.cuda.synchronize()
            ok = bool(torch.allclose(o1, gref, rtol=1e-4, atol=1e-4))
            err = float((o1.double() - gref.double()).abs().max().item())
            t = time_fn(lambda: m.custom_kernel((gx, gy)), warmup=5, iters=25)
            gres[label] = {"ok": ok, "max_err": err, **t}
        except Exception as e:
            gres[label] = {"error": str(e)[:240]}
    out["tracks"]["grayscale_v3"] = gres
    print(json.dumps(gres, indent=2), flush=True)
    del gx, gy, gref
    torch.cuda.empty_cache()

    # 7. vectoradd_v3: benchmarks[-1] = 16384x16384 f16 (#1 = 225.41 us)
    print("=== WAVE-5 VECTORADD_V3 (16384x16384 f16, TARGET #1 = 225.41 us) ===", flush=True)
    vasub = f"{root}/submissions/gpumode_v3/vectoradd_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(54352)
    va = torch.randn((16384, 16384), dtype=torch.float16, device="cuda", generator=g)
    vb = torch.randn((16384, 16384), dtype=torch.float16, device="cuda", generator=g)
    vc = torch.empty_like(va)
    varef = va + vb
    vares = {"torch_add": time_fn(lambda: torch.add(va, vb, out=vc), warmup=5, iters=30)}
    for label, env in [
        ("m4_tma8k", {"OMEGA_VADD_MODE": "4"}),
        ("m5_tma16k", {"OMEGA_VADD_MODE": "5"}),
        ("m6_tma32k", {"OMEGA_VADD_MODE": "6"}),
        ("m7_tma16k_ef", {"OMEGA_VADD_MODE": "7"}),
    ]:
        try:
            m = load_sub(vasub, env)
            o1 = m.custom_kernel((va, vb, vc)); torch.cuda.synchronize()
            ok = bool(torch.allclose(o1, varef, rtol=1e-3, atol=1e-3))
            err = float((o1.double() - varef.double()).abs().max().item())
            t = time_fn(lambda: m.custom_kernel((va, vb, vc)), warmup=5, iters=30)
            vares[label] = {"ok": ok, "max_err": err, **t}
        except Exception as e:
            vares[label] = {"error": str(e)[:240]}
    out["tracks"]["vectoradd_v3"] = vares
    print(json.dumps(vares, indent=2), flush=True)

    out_path = f"{root}/wave5_ab_receipt.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}", flush=True)

if __name__ == "__main__":
    main()
