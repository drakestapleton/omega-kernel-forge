#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# bench_wave7_b200.py -- Exact GPU MODE v3 Wave-7 A/B suite on live B200 (sort Q4096, matmul p5/sk6, conv2d m9/m10)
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
        mname = "w7_" + hashlib.md5((sub_path + str(sorted(env_overrides.items()))).encode()).hexdigest()[:12]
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
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/omega_w7"
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "tracks": {},
    }

    # 1. sort_v3: benchmarks[-1] = 100,000,000 f32 (#1 = 437.75 us)
    print("=== WAVE-7 SORT_V3 (100M f32, TARGET #1 = 437.75 us) ===", flush=True)
    ssub = f"{root}/submissions/gpumode_v3/sort_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(6252)
    sx = torch.randn((100000000,), dtype=torch.float32, device="cuda", generator=g)
    sy = torch.empty_like(sx)
    sref, _ = torch.sort(sx)
    sres = {}
    for label, env in [("m0_v9", {"OMEGA_SORT_MODE": "0"}), ("m3_q4096", {"OMEGA_SORT_MODE": "3"})]:
        try:
            m = load_sub(ssub, env)
            o1 = m.custom_kernel((sx, sy)); torch.cuda.synchronize()
            ok1 = bool(torch.equal(o1, sref))
            o2 = m.custom_kernel((sx, sy)); torch.cuda.synchronize()
            ok2 = bool(torch.equal(o2, sref))
            extra_ok = {}
            if label == "m3_q4096":
                for ename, tx in [
                    ("unif_10m", torch.rand((10000000,), dtype=torch.float32, device="cuda") * 200.0 - 100.0),
                    ("const_5m", torch.full((5000000,), 3.14159, dtype=torch.float32, device="cuda")),
                    ("rev_5m", torch.arange(5000000, 0, -1, dtype=torch.float32, device="cuda")),
                    ("small_1m", torch.randn((1000000,), dtype=torch.float32, device="cuda")),
                    ("negzero_5m", torch.where(torch.rand((5000000,), device="cuda") < 0.5, torch.tensor(-0.0, device="cuda"), torch.tensor(0.0, device="cuda"))),
                ]:
                    ty = torch.empty_like(tx)
                    tref, _ = torch.sort(tx)
                    to = m.custom_kernel((tx, ty)); torch.cuda.synchronize()
                    extra_ok[ename] = bool(torch.equal(to, tref))
                    del tx, ty, tref, to
            t = time_fn(lambda: m.custom_kernel((sx, sy)), warmup=5, iters=25)
            sres[label] = {
                "ok": ok1 and ok2 and all(extra_ok.values()),
                "ok1": ok1, "ok2": ok2, "extra_ok": extra_ok, **t
            }
        except Exception as e:
            sres[label] = {"error": str(e)[:300]}
    out["tracks"]["sort_v3"] = sres
    print(json.dumps(sres, indent=2), flush=True)
    del sx, sy, sref
    torch.cuda.empty_cache()

    # 2. conv2d_v3: benchmarks[-1] = B=1, C=128, H=256, K=32 (#1 = 744.30 us)
    print("=== WAVE-7 CONV2D_V3 (B=1, C=128, H=256, K=32, TARGET #1 = 744.30 us) ===", flush=True)
    csub = f"{root}/submissions/gpumode_v3/conv2d_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(6252)
    cx = torch.randn((1, 128, 256, 256), dtype=torch.float32, device="cuda", generator=g)
    cw = torch.randn((128, 128, 32, 32), dtype=torch.float32, device="cuda", generator=g)
    cref = torch.nn.functional.conv2d(cx.double(), cw.double()).float()
    cres = {}
    for label, env in [
        ("m8_base", {"OMEGA_CONV_MODE": "8"}),
        ("m9_gauss9", {"OMEGA_CONV_MODE": "9"}),
        ("m10_gauss10", {"OMEGA_CONV_MODE": "10"}),
    ]:
        try:
            m = load_sub(csub, env)
            o1 = m.custom_kernel((cx, cw)); torch.cuda.synchronize()
            ok1 = bool(torch.allclose(o1, cref, rtol=1e-3, atol=1e-3))
            err = float((o1.double() - cref.double()).abs().max().item())
            o2 = m.custom_kernel((cx, cw)); torch.cuda.synchronize()
            ok2 = bool(torch.allclose(o2, cref, rtol=1e-3, atol=1e-3))
            extra_ok = {}
            if label != "m8_base":
                for ename, (B, C, H, K) in [("odd7", (1, 16, 64, 7)), ("mid15", (2, 64, 128, 15))]:
                    tx = torch.randn((B, C, H, H), dtype=torch.float32, device="cuda")
                    tw = torch.randn((C, C, K, K), dtype=torch.float32, device="cuda")
                    tref = torch.nn.functional.conv2d(tx.double(), tw.double()).float()
                    to = m.custom_kernel((tx, tw)); torch.cuda.synchronize()
                    extra_ok[ename] = bool(torch.allclose(to, tref, rtol=1e-3, atol=1e-3))
                    del tx, tw, tref, to
            t = time_fn(lambda: m.custom_kernel((cx, cw)), warmup=5, iters=25)
            cres[label] = {
                "ok_fp64": ok1 and ok2 and all(extra_ok.values()),
                "max_err_fp64": round(err, 6), "extra_ok": extra_ok, **t
            }
        except Exception as e:
            cres[label] = {"error": str(e)[:300]}
    out["tracks"]["conv2d_v3"] = cres
    print(json.dumps(cres, indent=2), flush=True)
    del cx, cw, cref
    torch.cuda.empty_cache()

    # 3. matmul_v3: benchmarks[-1] = 4096 x 5120 x 4096 (#1 = 91.63 us) + 4096^3
    print("=== WAVE-7 MATMUL_V3 (4096x5120x4096, TARGET #1 = 91.63 us) ===", flush=True)
    msub = f"{root}/submissions/gpumode_v3/matmul_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(123456)
    ma = torch.randn((4096, 4096), dtype=torch.float16, device="cuda", generator=g)
    mb = torch.randn((4096, 5120), dtype=torch.float16, device="cuda", generator=g)
    mc = torch.empty((4096, 5120), dtype=torch.float16, device="cuda")
    mref = torch.matmul(ma, mb)
    mres = {"cublas": time_fn(lambda: torch.matmul(ma, mb, out=mc), warmup=6, iters=30)}
    for label, env in [
        ("m0_g8", {"OMEGA_MATMUL_MODE": "0", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m5_p5_g4", {"OMEGA_MATMUL_MODE": "5", "OMEGA_MATMUL_GROUP_M": "4"}),
        ("m5_p5_g8", {"OMEGA_MATMUL_MODE": "5", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m5_p5_g16", {"OMEGA_MATMUL_MODE": "5", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m6_sk6_g4", {"OMEGA_MATMUL_MODE": "6", "OMEGA_MATMUL_GROUP_M": "4"}),
        ("m6_sk6_g8", {"OMEGA_MATMUL_MODE": "6", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m6_sk6_g16", {"OMEGA_MATMUL_MODE": "6", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m6_sk6_st2_g8", {"OMEGA_MATMUL_MODE": "6", "OMEGA_MATMUL_GROUP_M": "8", "OMEGA_MATMUL_STAIL": "2"}),
    ]:
        try:
            m = load_sub(msub, env)
            o1 = m.custom_kernel((ma, mb, mc)); torch.cuda.synchronize()
            ok1 = bool(torch.allclose(o1, mref, rtol=1e-2, atol=1e-2))
            err1 = float((o1.double() - mref.double()).abs().max().item())
            o2 = m.custom_kernel((ma, mb, mc)); torch.cuda.synchronize()
            ok2 = bool(torch.allclose(o2, mref, rtol=1e-2, atol=1e-2))
            t = time_fn(lambda: m.custom_kernel((ma, mb, mc)), warmup=6, iters=30)
            mres[label] = {"ok": ok1 and ok2, "max_err": round(err1, 6), **t}
        except Exception as e:
            mres[label] = {"error": str(e)[:300]}

    # Also test 4096^3 on cublas, m0, m5, m6
    ga = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
    gb = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
    gc = torch.empty((4096, 4096), dtype=torch.float16, device="cuda")
    gref = torch.matmul(ga, gb)
    mres["4096cube_cublas"] = time_fn(lambda: torch.matmul(ga, gb, out=gc), warmup=6, iters=25)
    for label, env in [
        ("4096cube_m5_g8", {"OMEGA_MATMUL_MODE": "5", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("4096cube_m6_g8", {"OMEGA_MATMUL_MODE": "6", "OMEGA_MATMUL_GROUP_M": "8"}),
    ]:
        try:
            m = load_sub(msub, env)
            o1 = m.custom_kernel((ga, gb, gc)); torch.cuda.synchronize()
            ok = bool(torch.allclose(o1, gref, rtol=1e-2, atol=1e-2))
            err = float((o1.double() - gref.double()).abs().max().item())
            t = time_fn(lambda: m.custom_kernel((ga, gb, gc)), warmup=6, iters=25)
            mres[label] = {"ok": ok, "max_err": round(err, 6), **t}
        except Exception as e:
            mres[label] = {"error": str(e)[:300]}

    out["tracks"]["matmul_v3"] = mres
    print(json.dumps(mres, indent=2), flush=True)

    receipt_path = f"{root}/rent_b200_wave7_ab_receipt.json"
    with open(receipt_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {receipt_path}", flush=True)

if __name__ == "__main__":
    main()
