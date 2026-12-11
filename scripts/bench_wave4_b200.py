#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# bench_wave4_b200.py -- Exact GPU MODE v3 multi-shape A/B benchmark suite for OpenResearch B200
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import torch

TARGETS_US = {
    "histogram_v3": 10.22,
    "vectorsum_v3": 37.09,
    "grayscale_v3": 589.06,
    "vectoradd_v3": 225.41,
    "matmul_v3": 91.63,
    "prefixsum_v3": 309.75,
    "sort_v3": 437.75,
    "conv2d_v3": 744.30,
}

L2_FLUSH = None


def flush_l2():
    global L2_FLUSH
    if L2_FLUSH is None:
        L2_FLUSH = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    L2_FLUSH.zero_()


def time_fn(fn, data, warmup=5, iters=30):
    for _ in range(warmup):
        flush_l2()
        fn(data)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        flush_l2()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn(data)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    return {
        "min_us": round(ts[0], 3),
        "p50_us": round(ts[len(ts) // 2], 3),
        "mean_us": round(sum(ts) / len(ts), 3),
        "p90_us": round(ts[int(len(ts) * 0.9)], 3),
    }


def load_sub(sub_path, env_overrides):
    saved = {}
    for k, v in env_overrides.items():
        saved[k] = os.environ.get(k)
        os.environ[k] = str(v)
    try:
        sub_dir = os.path.dirname(sub_path)
        task_py = os.path.join(sub_dir, "task.py")
        if not os.path.exists(task_py):
            with open(task_py, "w") as f:
                f.write("from typing import Any\ninput_t = Any\noutput_t = Any\n")
        if sub_dir not in sys.path:
            sys.path.insert(0, sub_dir)
        mname = f"sub_{hashlib.md5((sub_path + str(env_overrides)).encode()).hexdigest()[:10]}"
        spec = importlib.util.spec_from_file_location(mname, sub_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def make_hist_data(size, contention, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n_hot = max(1, int(size * contention / 100.0))
    inp = torch.randint(0, 256, (size,), dtype=torch.uint8, device="cuda", generator=g)
    if contention > 0 and n_hot < size:
        inp[:n_hot] = 42
    out = torch.empty(256, dtype=torch.int64, device="cuda")
    ref = torch.bincount(inp.to(torch.int64), minlength=256)
    return (inp, out), ref


def bench_histogram(sub_path):
    res = {}
    data, ref = make_hist_data(10485760, 10, 8841)
    for mode in ["0", "1", "2"]:
        for cap in ["148", "185", "222", "296"]:
            if mode == "0" and cap != "148":
                continue
            key = f"m{mode}_c{cap}"
            try:
                mod = load_sub(sub_path, {"OMEGA_HIST_MODE": mode, "OMEGA_HIST_CAP": cap})
                out = mod.custom_kernel(data)
                torch.cuda.synchronize()
                ok = bool(torch.equal(out, ref))
                # Repeat check for self-resetting scratch
                out2 = mod.custom_kernel(data)
                torch.cuda.synchronize()
                ok2 = bool(torch.equal(out2, ref))
                t = time_fn(mod.custom_kernel, data, warmup=8, iters=40)
                res[key] = {"ok": ok and ok2, **t}
            except Exception as e:
                res[key] = {"error": str(e)[:200]}
    return res


def bench_vectorsum(sub_path):
    res = {}
    g = torch.Generator(device="cuda").manual_seed(12345)
    x = torch.randn((52428800,), dtype=torch.float32, device="cuda", generator=g)
    y = torch.empty((), dtype=torch.float32, device="cuda")
    ref = x.sum()
    for mode, sm_mult in [("0", None), ("1", None), ("2", None), ("2", "2"), ("3", None)]:
        key = f"m{mode}" if sm_mult is None else f"m{mode}_sm{sm_mult}"
        try:
            env = {"OMEGA_VSUM_MODE": mode}
            if sm_mult is not None:
                env["OMEGA_VSUM_SM_MULT"] = sm_mult
            mod = load_sub(sub_path, env)
            out = mod.custom_kernel((x, y))
            torch.cuda.synchronize()
            ok = bool(torch.allclose(out, ref, rtol=1e-3, atol=1e-3))
            err = float((out.double() - ref.double()).abs().item())
            out2 = mod.custom_kernel((x, y))
            torch.cuda.synchronize()
            ok2 = bool(torch.allclose(out2, ref, rtol=1e-3, atol=1e-3))
            t = time_fn(mod.custom_kernel, (x, y), warmup=8, iters=40)
            res[key] = {"ok": ok and ok2, "err": err, **t}
        except Exception as e:
            res[key] = {"error": str(e)[:200]}
    return res


def bench_grayscale(sub_path):
    res = {}
    g = torch.Generator(device="cuda").manual_seed(54352)
    x = torch.rand((16384, 16384, 3), dtype=torch.float32, device="cuda", generator=g)
    y = torch.empty((16384, 16384), dtype=torch.float32, device="cuda")
    w = torch.tensor([0.2989, 0.5870, 0.1140], device="cuda", dtype=torch.float32)
    ref = (x * w).sum(dim=-1)
    for mode in ["0", "1", "2"]:
        key = f"m{mode}"
        try:
            mod = load_sub(sub_path, {"OMEGA_GRAY_MODE": mode})
            out = mod.custom_kernel((x, y))
            torch.cuda.synchronize()
            ok = bool(torch.allclose(out, ref, rtol=1e-4, atol=1e-4))
            err = float((out.double() - ref.double()).abs().max().item())
            t = time_fn(mod.custom_kernel, (x, y), warmup=5, iters=25)
            res[key] = {"ok": ok, "max_err": err, **t}
        except Exception as e:
            res[key] = {"error": str(e)[:200]}
    return res


def bench_vectoradd(sub_path):
    res = {}
    g = torch.Generator(device="cuda").manual_seed(54352)
    a = torch.randn((16384, 16384), dtype=torch.float16, device="cuda", generator=g)
    b = torch.randn((16384, 16384), dtype=torch.float16, device="cuda", generator=g)
    c = torch.empty_like(a)
    ref = a + b
    for mode in ["0", "1", "2", "3", "4"]:
        key = f"m{mode}"
        try:
            mod = load_sub(sub_path, {"OMEGA_VADD_MODE": mode})
            out = mod.custom_kernel((a, b, c))
            torch.cuda.synchronize()
            ok = bool(torch.allclose(out, ref, rtol=1e-3, atol=1e-3))
            err = float((out.double() - ref.double()).abs().max().item())
            t = time_fn(mod.custom_kernel, (a, b, c), warmup=5, iters=30)
            res[key] = {"ok": ok, "max_err": err, **t}
        except Exception as e:
            res[key] = {"error": str(e)[:200]}
    return res


def bench_matmul(sub_path):
    res = {}
    g = torch.Generator(device="cuda").manual_seed(123456)
    a = torch.randn((4096, 4096), dtype=torch.float16, device="cuda", generator=g)
    b = torch.randn((4096, 5120), dtype=torch.float16, device="cuda", generator=g)
    c = torch.empty((4096, 5120), dtype=torch.float16, device="cuda")
    ref = torch.matmul(a, b)
    res["cublas_4096x5120x4096"] = time_fn(lambda d: torch.matmul(d[0], d[1], out=d[2]), (a, b, c), warmup=5, iters=30)
    for label, env in [
        ("m0_4096x5120x4096", {"OMEGA_MATMUL_MODE": "0"}),
        ("m1_g8_4096x5120x4096", {"OMEGA_MATMUL_MODE": "1", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m2_g4_4096x5120x4096", {"OMEGA_MATMUL_MODE": "2"}),
        ("m1_g2_4096x5120x4096", {"OMEGA_MATMUL_MODE": "1", "OMEGA_MATMUL_GROUP_M": "2"}),
        ("m1_g16_4096x5120x4096", {"OMEGA_MATMUL_MODE": "1", "OMEGA_MATMUL_GROUP_M": "16"}),
    ]:
        try:
            mod = load_sub(sub_path, env)
            out = mod.custom_kernel((a, b, c))
            torch.cuda.synchronize()
            ok = bool(torch.allclose(out, ref, rtol=1e-2, atol=1e-2))
            ok_strict = bool(torch.allclose(out, ref, rtol=1e-5, atol=1e-8))
            err = float((out.double() - ref.double()).abs().max().item())
            t = time_fn(mod.custom_kernel, (a, b, c), warmup=5, iters=30)
            res[label] = {"ok": ok, "ok_strict": ok_strict, "max_err": err, **t}
        except Exception as e:
            res[label] = {"error": str(e)[:200]}
    return res


def bench_prefixsum(sub_path):
    res = {}
    g = torch.Generator(device="cuda").manual_seed(91357)
    x = torch.randn((268435456,), dtype=torch.float32, device="cuda", generator=g)
    y = torch.empty_like(x)
    ref = torch.cumsum(x, dim=0)
    for mode in ["0", "1", "2"]:
        key = f"m{mode}"
        try:
            mod = load_sub(sub_path, {"OMEGA_PSUM_MODE": mode})
            out = mod.custom_kernel((x, y))
            torch.cuda.synchronize()
            ok = bool(torch.allclose(out, ref, rtol=1e-3, atol=1e-3))
            err = float((out.double() - ref.double()).abs().max().item())
            out2 = mod.custom_kernel((x, y))
            torch.cuda.synchronize()
            ok2 = bool(torch.allclose(out2, ref, rtol=1e-3, atol=1e-3))
            t = time_fn(mod.custom_kernel, (x, y), warmup=5, iters=25)
            res[key] = {"ok": ok and ok2, "max_err": err, **t}
        except Exception as e:
            res[key] = {"error": str(e)[:200]}
    return res


def bench_sort(sub_path):
    res = {}
    shapes = [(100000, 54352), (500000, 93246), (1000000, 6256), (10000000, 8841), (100000000, 6252)]
    cases = []
    for sz, sd in shapes:
        g = torch.Generator(device="cuda").manual_seed(sd)
        x = torch.randn((sz,), dtype=torch.float32, device="cuda", generator=g)
        y = torch.empty_like(x)
        ref, _ = torch.sort(x)
        cases.append((sz, x, y, ref))
    for mode in ["0", "1", "2"]:
        key = f"m{mode}"
        try:
            mod = load_sub(sub_path, {"OMEGA_SORT_MODE": mode})
            per_shape = {}
            all_ok = True
            p50s = []
            for sz, x, y, ref in cases:
                out = mod.custom_kernel((x, y))
                torch.cuda.synchronize()
                ok = bool(torch.equal(out, ref))
                all_ok = all_ok and ok
                iters = 30 if sz <= 10000000 else 15
                t = time_fn(mod.custom_kernel, (x, y), warmup=4, iters=iters)
                per_shape[str(sz)] = {"ok": ok, **t}
                p50s.append(t["p50_us"])
            gm = math.exp(sum(math.log(v) for v in p50s) / len(p50s))
            res[key] = {"ok": all_ok, "geomean_p50_us": round(gm, 3), "shapes": per_shape}
        except Exception as e:
            res[key] = {"error": str(e)[:200]}
    return res


def bench_conv2d(sub_path):
    res = {}
    shapes = [
        (4, 64, 128, 8, 54352),
        (4, 64, 128, 16, 93246),
        (2, 128, 256, 16, 6256),
        (2, 128, 256, 16, 8841),
        (1, 128, 256, 32, 6252),
    ]
    cases = []
    for B, C, H, K, sd in shapes:
        g = torch.Generator(device="cuda").manual_seed(sd)
        x = torch.randn((B, C, H, H), dtype=torch.float32, device="cuda", generator=g)
        w = torch.randn((C, C, K, K), dtype=torch.float32, device="cuda", generator=g)
        ref_fp64 = torch.nn.functional.conv2d(x.double(), w.double()).float()
        cases.append((f"B{B}_C{C}_H{H}_K{K}_s{sd}", x, w, ref_fp64))
    for mode in ["0", "1", "2", "3", "4"]:
        key = f"m{mode}"
        try:
            mod = load_sub(sub_path, {"OMEGA_CONV_MODE": mode})
            per_shape = {}
            p50s = []
            all_ok = True
            for label, x, w, ref_fp64 in cases:
                out = mod.custom_kernel((x, w))
                torch.cuda.synchronize()
                ok_ref = bool(torch.allclose(out, ref_fp64, rtol=1e-3, atol=1e-3))
                all_ok = all_ok and ok_ref
                err_ref = float((out.double() - ref_fp64.double()).abs().max().item())
                t = time_fn(mod.custom_kernel, (x, w), warmup=4, iters=20)
                per_shape[label] = {"ok_fp64": ok_ref, "max_err_fp64": round(err_ref, 6), **t}
                p50s.append(t["p50_us"])
            gm = math.exp(sum(math.log(v) for v in p50s) / len(p50s))
            res[key] = {"ok": all_ok, "geomean_p50_us": round(gm, 3), "shapes": per_shape}
        except Exception as e:
            res[key] = {"error": str(e)[:200]}
    return res


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/omega_w4"
    selected = sys.argv[2:] if len(sys.argv) > 2 else list(TARGETS_US.keys())
    runners = {
        "histogram_v3": bench_histogram,
        "vectorsum_v3": bench_vectorsum,
        "grayscale_v3": bench_grayscale,
        "vectoradd_v3": bench_vectoradd,
        "matmul_v3": bench_matmul,
        "prefixsum_v3": bench_prefixsum,
        "sort_v3": bench_sort,
        "conv2d_v3": bench_conv2d,
    }
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "tracks": {},
    }
    for t in selected:
        sub_path = os.path.join(root, "submissions", "gpumode_v3", t, "submission.py")
        print(f"=== BENCH {t} (target #1 = {TARGETS_US[t]} us) ===", flush=True)
        out["tracks"][t] = runners[t](sub_path)
        print(json.dumps({t: out["tracks"][t]}, indent=2), flush=True)
    out_path = os.path.join(root, "wave4_ab_receipt.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
