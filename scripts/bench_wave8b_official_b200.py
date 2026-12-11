#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# bench_wave8b_official_b200.py -- Exact GPU MODE v3 official contract (generate_input + DeterministicContext + check_implementation)
# + Wave-8b live B200 A/B (matmul m5/m6/m8/m9 on U(0,1), sort m9 L2-64x128 + OMEGA_SORT_PROFILE=1) + XID telemetry
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import torch
import torch.nn.functional as F

L2_FLUSH = None

def flush_l2():
    global L2_FLUSH
    if L2_FLUSH is None:
        L2_FLUSH = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    L2_FLUSH.zero_()

def time_fn(fn, warmup=6, iters=25):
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

def count_xid():
    try:
        out = subprocess.check_output(["dmesg"], stderr=subprocess.DEVNULL, text=True)
        return sum(1 for l in out.splitlines() if "NVRM: Xid" in l)
    except Exception:
        return 0

class DeterministicContext:
    def __enter__(self):
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        self.ctf32 = torch.backends.cudnn.allow_tf32
        self.cdet = torch.backends.cudnn.deterministic
        self.det = torch.are_deterministic_algorithms_enabled()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        return self
    def __exit__(self, *a):
        torch.backends.cuda.matmul.allow_tf32 = self.tf32
        torch.backends.cudnn.allow_tf32 = self.ctf32
        torch.backends.cudnn.deterministic = self.cdet
        torch.use_deterministic_algorithms(self.det)

def load_sub(sub_path, env_overrides=None):
    env_overrides = env_overrides or {}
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
        mname = "w8b_" + hashlib.md5((sub_path + str(sorted(env_overrides.items()))).encode()).hexdigest()[:12]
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

def exact_allclose(rec, exp, rtol=1e-5, atol=1e-8):
    diff = (rec - exp).abs()
    tol = atol + rtol * exp.abs()
    bad = int((diff > tol).sum().item())
    max_err = float(diff.max().item()) if diff.numel() > 0 else 0.0
    return bad == 0, bad, round(max_err, 8)

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/omega_w8b"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    xid_before = count_xid()
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "scope": "FULL_WORKLOAD_GPU_PASS",
        "tracks": {},
    }

    # 1. MATMUL_V3: Exact official U(0,1) + DeterministicContext + rtol=1e-5, atol=1e-8
    print("=== 1. MATMUL_V3 OFFICIAL U(0,1) CONTRACT + WAVE-8b A/B ===", flush=True)
    msub = f"{root}/submissions/gpumode_v3/matmul_v3/submission.py"
    mres = {"small_tests": {}, "bench_4096x5120x4096_u01": {}}
    m_def = load_sub(msub, {"OMEGA_MATMUL_MODE": "5", "OMEGA_MATMUL_GROUP_M": "16"})
    for (m, n, k, seed) in [(64,64,64,53124), (128,128,128,3321), (256,256,256,1200), (32,512,32,32523), (64,1024,64,4327), (1024,1536,1024,321), (2048,3072,2048,32412)]:
        g = torch.Generator(device="cuda").manual_seed(seed)
        a = torch.empty(m, k, device="cuda", dtype=torch.float16).uniform_(0, 1, generator=g)
        b = torch.empty(k, n, device="cuda", dtype=torch.float16).uniform_(0, 1, generator=g)
        c = torch.empty(m, n, device="cuda", dtype=torch.float16)
        with DeterministicContext():
            ref = a @ b
        o = m_def.custom_kernel((a, b, c)); torch.cuda.synchronize()
        ok, bad, me = exact_allclose(o, ref, 1e-5, 1e-8)
        sample_bad = []
        if not ok:
            idx = ((o - ref).abs() > (1e-8 + 1e-5 * ref.abs())).nonzero()[:3]
            for r0, c0 in idx:
                sample_bad.append([int(r0), int(c0), float(o[r0,c0]), float(ref[r0,c0])])
        mres["small_tests"][f"{m}x{n}x{k}"] = {"ok": ok, "bad": bad, "max_err": me, "sample": sample_bad}

    g = torch.Generator(device="cuda").manual_seed(123456)
    ma = torch.empty(4096, 4096, device="cuda", dtype=torch.float16).uniform_(0, 1, generator=g)
    mb = torch.empty(4096, 5120, device="cuda", dtype=torch.float16).uniform_(0, 1, generator=g)
    mc = torch.empty(4096, 5120, device="cuda", dtype=torch.float16)
    with DeterministicContext():
        mref = ma @ mb
    mres["bench_4096x5120x4096_u01"]["cublas_det"] = time_fn(lambda: torch.matmul(ma, mb, out=mc))
    for label, env in [
        ("m5_p5_g16", {"OMEGA_MATMUL_MODE": "5", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m6_w0_st3_g8", {"OMEGA_MATMUL_MODE": "6", "OMEGA_MATMUL_GROUP_M": "8", "OMEGA_MATMUL_STAIL": "3"}),
        ("m8_256x192_g8", {"OMEGA_MATMUL_MODE": "8", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m8_256x192_g16", {"OMEGA_MATMUL_MODE": "8", "OMEGA_MATMUL_GROUP_M": "16"}),
        ("m9_128x192_g8", {"OMEGA_MATMUL_MODE": "9", "OMEGA_MATMUL_GROUP_M": "8"}),
        ("m9_128x192_g16", {"OMEGA_MATMUL_MODE": "9", "OMEGA_MATMUL_GROUP_M": "16"}),
    ]:
        try:
            mod = load_sub(msub, env)
            o1 = mod.custom_kernel((ma, mb, mc)); torch.cuda.synchronize()
            ok, bad, me = exact_allclose(o1, mref, 1e-5, 1e-8)
            o2 = mod.custom_kernel((ma, mb, mc)); torch.cuda.synchronize()
            ok2, bad2, _ = exact_allclose(o2, mref, 1e-5, 1e-8)
            t = time_fn(lambda: mod.custom_kernel((ma, mb, mc)))
            mres["bench_4096x5120x4096_u01"][label] = {"ok_strict": ok and ok2, "bad": bad, "max_err": me, **t}
        except Exception as e:
            mres["bench_4096x5120x4096_u01"][label] = {"error": str(e)[:300]}
    out["tracks"]["matmul_v3"] = mres
    print(json.dumps(mres, indent=2), flush=True)
    del ma, mb, mc, mref
    torch.cuda.empty_cache()

    # 2. SORT_V3: Wave-8 mode=9 (L2-64x128) + OMEGA_SORT_PROFILE=1 + ALL 7 official distributions
    print("=== 2. SORT_V3 WAVE-8 L2-64x128 + ALL 7 OFFICIAL DISTS ===", flush=True)
    ssub = f"{root}/submissions/gpumode_v3/sort_v3/submission.py"
    g = torch.Generator(device="cuda").manual_seed(6252)
    sx = torch.randn((100000000,), dtype=torch.float32, device="cuda", generator=g)
    sy = torch.empty_like(sx)
    sref, _ = torch.sort(sx)
    sres = {}
    for label, mstr in [("m0_v9", "0"), ("m9_l2_64x128", "9")]:
        try:
            mp = load_sub(ssub, {"OMEGA_SORT_MODE": mstr, "OMEGA_SORT_PROFILE": "1"})
            mp.custom_kernel((sx, sy)); torch.cuda.synchronize()
            flush_l2()
            print(f"--- PROFILE {label} ---", file=sys.stderr, flush=True)
            mp.custom_kernel((sx, sy)); torch.cuda.synchronize()
            mod = load_sub(ssub, {"OMEGA_SORT_MODE": mstr, "OMEGA_SORT_PROFILE": "0"})
            o1 = mod.custom_kernel((sx, sy)); torch.cuda.synchronize()
            ok1 = bool(torch.equal(o1, sref))
            o2 = mod.custom_kernel((sx, sy)); torch.cuda.synchronize()
            ok2 = bool(torch.equal(o2, sref))
            dists = {}
            if mstr == "9":
                for dname, tx in [
                    ("uniform_10m", torch.rand((10000000,), dtype=torch.float32, device="cuda") * 200.0 - 100.0),
                    ("dups_10m", torch.randint(-50, 50, (10000000,), device="cuda").float()),
                    ("const_5m", torch.full((5000000,), 3.14159, dtype=torch.float32, device="cuda")),
                    ("sorted_5m", torch.randn((5000000,), dtype=torch.float32, device="cuda").sort().values),
                    ("reverse_5m", torch.randn((5000000,), dtype=torch.float32, device="cuda").sort(descending=True).values),
                    ("outliers_5m", torch.cat([torch.randn((4990000,), dtype=torch.float32, device="cuda"), torch.randn((10000,), dtype=torch.float32, device="cuda") * 1e6])),
                    ("small_4097", torch.randn((4097,), dtype=torch.float32, device="cuda")),
                ]:
                    ty = torch.empty_like(tx)
                    tref, _ = torch.sort(tx)
                    to = mod.custom_kernel((tx, ty)); torch.cuda.synchronize()
                    dists[dname] = bool(torch.equal(to, tref))
                    del tx, ty, tref, to
            t = time_fn(lambda: mod.custom_kernel((sx, sy)), warmup=5, iters=20)
            sres[label] = {"ok": ok1 and ok2 and all(dists.values()), "ok1": ok1, "ok2": ok2, "dists": dists, **t}
        except Exception as e:
            sres[label] = {"error": str(e)[:300]}
    out["tracks"]["sort_v3"] = sres
    print(json.dumps(sres, indent=2), flush=True)
    del sx, sy, sref
    torch.cuda.empty_cache()

    # 3. CONV2D_V3: Exact official FP32 DeterministicContext + 3-tuple (x, w, out) + rtol=1e-3, atol=1e-3
    print("=== 3. CONV2D_V3 OFFICIAL FP32 DETERMINISTIC CONTRACT ===", flush=True)
    csub = f"{root}/submissions/gpumode_v3/conv2d_v3/submission.py"
    cmod = load_sub(csub, {})
    g = torch.Generator(device="cuda").manual_seed(6252)
    cx = torch.randn((1, 128, 256, 256), dtype=torch.float32, device="cuda", generator=g)
    cw = torch.randn((128, 128, 32, 32), dtype=torch.float32, device="cuda", generator=g)
    co = torch.empty((1, 128, 225, 225), dtype=torch.float32, device="cuda")
    with DeterministicContext():
        cref = F.conv2d(cx, cw, stride=1, padding=0)
    res_c = cmod.custom_kernel((cx, cw, co)); torch.cuda.synchronize()
    ok_c, bad_c, me_c = exact_allclose(res_c, cref, 1e-3, 1e-3)
    tc = time_fn(lambda: cmod.custom_kernel((cx, cw, co)), warmup=5, iters=20)
    out["tracks"]["conv2d_v3"] = {"ok_fp32_det": ok_c, "bad": bad_c, "max_err": me_c, **tc}
    print(json.dumps(out["tracks"]["conv2d_v3"], indent=2), flush=True)
    del cx, cw, co, cref, res_c
    torch.cuda.empty_cache()

    # 4. VECTORSUM_V3: Exact official offset/scale + FP64 ref + rtol=1e-5, atol=1e-8
    print("=== 4. VECTORSUM_V3 OFFICIAL OFFSET/SCALE + FP64 REF ===", flush=True)
    vssub = f"{root}/submissions/gpumode_v3/vectorsum_v3/submission.py"
    vsmod = load_sub(vssub, {})
    vsres = {}
    for seed in [12345, 54352, 8841]:
        g = torch.Generator(device="cuda").manual_seed(seed)
        vx = torch.randn((52428800,), dtype=torch.float32, device="cuda", generator=g)
        off = float(torch.empty(1, device="cuda").uniform_(-100.0, 100.0, generator=g).item())
        sc = float(torch.empty(1, device="cuda").uniform_(0.1, 10.0, generator=g).item())
        vx = vx * sc + off
        vo = torch.empty((1,), dtype=torch.float32, device="cuda")
        vref = vx.to(torch.float64).sum().to(torch.float32)
        vres = vsmod.custom_kernel((vx, vo)); torch.cuda.synchronize()
        ok_v, bad_v, me_v = exact_allclose(vres.reshape(-1), vref.reshape(-1), 1e-5, 1e-8)
        vsres[f"seed_{seed}"] = {"ok": ok_v, "bad": bad_v, "max_err": me_v, "ref": float(vref.item()), "got": float(vres.reshape(-1)[0].item())}
        del vx, vo
    out["tracks"]["vectorsum_v3"] = vsres
    print(json.dumps(vsres, indent=2), flush=True)
    torch.cuda.empty_cache()

    # 5. PREFIXSUM_V3: Exact official FP64 cumsum + all 5 distributions + dynamic atol
    print("=== 5. PREFIXSUM_V3 OFFICIAL FP64 CUMSUM + 5 DISTS ===", flush=True)
    pssub = f"{root}/submissions/gpumode_v3/prefixsum_v3/submission.py"
    psmod = load_sub(pssub, {})
    psres = {}
    for dname in ["normal", "positive", "negative", "alternating", "sparse"]:
        n = 16777216 if dname != "normal" else 268435456
        g = torch.Generator(device="cuda").manual_seed(91357)
        px = torch.randn((n,), dtype=torch.float32, device="cuda", generator=g)
        if dname == "positive": px = px.abs() + 0.25
        elif dname == "negative": px = -(px.abs() + 0.25)
        elif dname == "alternating": px = px.abs() * (1.0 - 2.0 * (torch.arange(n, device="cuda") % 2).float())
        elif dname == "sparse": px = px * (torch.rand((n,), device="cuda", generator=g) < 0.05).float()
        po = torch.empty_like(px)
        pref = torch.cumsum(px.to(torch.float64), dim=0).to(torch.float32)
        pres = psmod.custom_kernel((px, po)); torch.cuda.synchronize()
        atol = 1e-5 * (1.0 + float(torch.linalg.vector_norm(px.to(torch.float64)).item()))
        ok_p, bad_p, me_p = exact_allclose(pres, pref, 1e-5, atol)
        psres[dname] = {"ok": ok_p, "bad": bad_p, "max_err": me_p, "atol": round(atol, 6)}
        del px, po, pref, pres
        torch.cuda.empty_cache()
    out["tracks"]["prefixsum_v3"] = psres
    print(json.dumps(psres, indent=2), flush=True)

    # 6. VECTORADD_V3: Exact torch.equal
    print("=== 6. VECTORADD_V3 EXACT TORCH.EQUAL ===", flush=True)
    vasub = f"{root}/submissions/gpumode_v3/vectoradd_v3/submission.py"
    vamod = load_sub(vasub, {})
    g = torch.Generator(device="cuda").manual_seed(54352)
    va = torch.randn((16384, 16384), dtype=torch.float16, device="cuda", generator=g)
    vb = torch.randn((16384, 16384), dtype=torch.float16, device="cuda", generator=g)
    vc = torch.empty_like(va)
    varef = va + vb
    vares = vamod.custom_kernel((va, vb, vc)); torch.cuda.synchronize()
    out["tracks"]["vectoradd_v3"] = {"ok_exact": bool(torch.equal(vares, varef))}
    print(json.dumps(out["tracks"]["vectoradd_v3"], indent=2), flush=True)
    del va, vb, vc, varef, vares
    torch.cuda.empty_cache()

    xid_after = count_xid()
    out["XID_DELTA"] = xid_after - xid_before
    receipt_path = f"{root}/rent_b200_wave8b_official_receipt.json"
    with open(receipt_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {receipt_path} XID_DELTA={out['XID_DELTA']}", flush=True)

if __name__ == "__main__":
    main()
