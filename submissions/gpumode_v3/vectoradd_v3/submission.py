"""GPU MODE vectoradd_v3 - Pure Seeded OM-2 Blackwell Kernel Submission.

Generated verbatim by src/tracks/vectoradd_v3/omega_vectoradd.om (Pure OM-2).
Zero C/C++/CUDA-C++, zero torch.empty allocation, direct libcuda.so cuLaunchKernel.
"""

import ctypes
import torch
from task import input_t, output_t

_PTX_SM100A = r"""
.version 8.8
.target sm_100a
.address_size 64

.visible .entry omega_vectoradd_f16_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.minnctapersm 4
{
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>, %wa<8>, %wb<8>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %nctaid.x;

    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_AFTER_MAIN;

    cvt.u64.u32 %rd8, %r1;
    cvt.u64.u32 %rd9, %r2;
    shl.b64 %rd10, %rd7, 14;
    shl.b64 %rd11, %rd8, 5;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    shl.b64 %rd12, %rd9, 14;

$L_MAIN_LOOP:
    ld.global.nc.L1::evict_first.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.nc.L1::evict_first.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    ld.global.nc.L1::evict_first.v8.b32 {%wa0,%wa1,%wa2,%wa3,%wa4,%wa5,%wa6,%wa7}, [%rd5+8192];
    ld.global.nc.L1::evict_first.v8.b32 {%wb0,%wb1,%wb2,%wb3,%wb4,%wb5,%wb6,%wb7}, [%rd6+8192];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;

    st.global.L1::no_allocate.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    add.rn.f16x2 %wa4, %wa4, %wb4;
    add.rn.f16x2 %wa5, %wa5, %wb5;
    add.rn.f16x2 %wa6, %wa6, %wb6;
    add.rn.f16x2 %wa7, %wa7, %wb7;

    st.global.L1::no_allocate.v8.b32 [%rd2+8192], {%wa0,%wa1,%wa2,%wa3,%wa4,%wa5,%wa6,%wa7};

    add.u64 %rd5, %rd5, %rd12;
    add.u64 %rd6, %rd6, %rd12;
    add.u64 %rd2, %rd2, %rd12;
    add.u64 %rd7, %rd7, %rd9;
    setp.lt.u64 %p2, %rd7, %rd4;
    @%p2 bra $L_MAIN_LOOP;

$L_AFTER_MAIN:
    mov.u32 %r4, %ctaid.x;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra $L_DONE;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r5, %tid.x;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd7, %rd5, %rd6;

$L_V8_TAIL_LOOP:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_SCALAR_TAIL;

    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;

    ld.global.nc.L1::evict_first.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.nc.L1::evict_first.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;

    st.global.L1::no_allocate.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

    add.u64 %rd7, %rd7, 256;
    bra $L_V8_TAIL_LOOP;

$L_SCALAR_TAIL:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p5, %rd13, %rd3;
    @%p5 bra $L_DONE;

    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;

$L_DONE:
    ret;
}

.visible .entry omega_vectoradd_f16_scalar_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<2>;
    .reg .b16  %h<3>;
    .reg .u32  %r<4>;
    .reg .u64  %rd<11>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %nctaid.x;

    mul.wide.u32 %rd4, %r0, %r1;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r3, %r1;

$L_SCALAR_LOOP:
    setp.ge.u64 %p0, %rd4, %rd3;
    @%p0 bra $L_SCALAR_DONE;

    shl.b64 %rd7, %rd4, 1;
    add.u64 %rd8, %rd0, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    add.u64 %rd10, %rd2, %rd7;
    ld.global.nc.b16 %h0, [%rd8];
    ld.global.nc.b16 %h1, [%rd9];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd10], %h2;

    add.u64 %rd4, %rd4, %rd6;
    bra $L_SCALAR_LOOP;

$L_SCALAR_DONE:
    ret;
}
"""

_PTX_SM80 = r"""
.version 8.0
.target sm_80
.address_size 64

.visible .entry omega_vectoradd_f16_sm80(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.minnctapersm 4
{
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>, %wa<8>, %wb<8>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %nctaid.x;

    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_AFTER_MAIN;

    cvt.u64.u32 %rd8, %r1;
    cvt.u64.u32 %rd9, %r2;
    shl.b64 %rd10, %rd7, 14;
    shl.b64 %rd11, %rd8, 4;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    shl.b64 %rd12, %rd9, 14;

$L_MAIN_LOOP:
    ld.global.nc.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.nc.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    ld.global.nc.v4.b32 {%va4,%va5,%va6,%va7}, [%rd5+4096];
    ld.global.nc.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd6+4096];
    ld.global.nc.v4.b32 {%wa0,%wa1,%wa2,%wa3}, [%rd5+8192];
    ld.global.nc.v4.b32 {%wb0,%wb1,%wb2,%wb3}, [%rd6+8192];
    ld.global.nc.v4.b32 {%wa4,%wa5,%wa6,%wa7}, [%rd5+12288];
    ld.global.nc.v4.b32 {%wb4,%wb5,%wb6,%wb7}, [%rd6+12288];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};

    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v4.b32 [%rd2+4096], {%va4,%va5,%va6,%va7};

    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    st.global.v4.b32 [%rd2+8192], {%wa0,%wa1,%wa2,%wa3};

    add.rn.f16x2 %wa4, %wa4, %wb4;
    add.rn.f16x2 %wa5, %wa5, %wb5;
    add.rn.f16x2 %wa6, %wa6, %wb6;
    add.rn.f16x2 %wa7, %wa7, %wb7;
    st.global.v4.b32 [%rd2+12288], {%wa4,%wa5,%wa6,%wa7};

    add.u64 %rd5, %rd5, %rd12;
    add.u64 %rd6, %rd6, %rd12;
    add.u64 %rd2, %rd2, %rd12;
    add.u64 %rd7, %rd7, %rd9;
    setp.lt.u64 %p2, %rd7, %rd4;
    @%p2 bra $L_MAIN_LOOP;

$L_AFTER_MAIN:
    mov.u32 %r4, %ctaid.x;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra $L_DONE;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r5, %tid.x;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd7, %rd5, %rd6;

$L_V4_TAIL_LOOP:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_SCALAR_TAIL;

    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;

    ld.global.nc.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.nc.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;

    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};

    add.u64 %rd7, %rd7, 256;
    bra $L_V4_TAIL_LOOP;

$L_SCALAR_TAIL:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p5, %rd13, %rd3;
    @%p5 bra $L_DONE;

    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;

$L_DONE:
    ret;
}

.visible .entry omega_vectoradd_f16_scalar_sm80(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<2>;
    .reg .b16  %h<3>;
    .reg .u32  %r<4>;
    .reg .u64  %rd<11>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %nctaid.x;

    mul.wide.u32 %rd4, %r0, %r1;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r3, %r1;

$L_SCALAR_LOOP:
    setp.ge.u64 %p0, %rd4, %rd3;
    @%p0 bra $L_SCALAR_DONE;

    shl.b64 %rd7, %rd4, 1;
    add.u64 %rd8, %rd0, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    add.u64 %rd10, %rd2, %rd7;
    ld.global.nc.b16 %h0, [%rd8];
    ld.global.nc.b16 %h1, [%rd9];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd10], %h2;

    add.u64 %rd4, %rd4, %rd6;
    bra $L_SCALAR_LOOP;

$L_SCALAR_DONE:
    ret;
}
"""

_LIBCUDA = None
_CU_MOD_LOAD = None
_CU_MOD_GETFN = None
_CU_LAUNCH = None
_CU_OCC = None
_STATE = {}


def _load_libcuda():
    global _LIBCUDA, _CU_MOD_LOAD, _CU_MOD_GETFN, _CU_LAUNCH, _CU_OCC
    if _LIBCUDA is not None:
        return
    for soname in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(soname)
            break
        except OSError:
            lib = None
    if lib is None:
        raise RuntimeError("Could not load libcuda.so.1 or libcuda.so")

    mod_load = lib.cuModuleLoadDataEx
    mod_load.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    mod_load.restype = ctypes.c_int

    mod_getfn = lib.cuModuleGetFunction
    mod_getfn.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    mod_getfn.restype = ctypes.c_int

    launch = lib.cuLaunchKernel
    launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    launch.restype = ctypes.c_int

    occ = lib.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occ.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    occ.restype = ctypes.c_int

    _LIBCUDA = lib
    _CU_MOD_LOAD = mod_load
    _CU_MOD_GETFN = mod_getfn
    _CU_LAUNCH = launch
    _CU_OCC = occ


def _init_device(dev_idx: int):
    _load_libcuda()
    major, _ = torch.cuda.get_device_capability(dev_idx)
    mod = ctypes.c_void_p()
    use_sm100a = False
    if major >= 10:
        rc = _CU_MOD_LOAD(ctypes.byref(mod), _PTX_SM100A.encode("ascii"), 0, None, None)
        if rc == 0:
            use_sm100a = True
    if not use_sm100a:
        rc = _CU_MOD_LOAD(ctypes.byref(mod), _PTX_SM80.encode("ascii"), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx(sm_80) failed: {rc}")

    fn_vec = ctypes.c_void_p()
    fn_sca = ctypes.c_void_p()
    vec_name = b"omega_vectoradd_f16_sm100a" if use_sm100a else b"omega_vectoradd_f16_sm80"
    sca_name = b"omega_vectoradd_f16_scalar_sm100a" if use_sm100a else b"omega_vectoradd_f16_scalar_sm80"
    rc = _CU_MOD_GETFN(ctypes.byref(fn_vec), mod, vec_name)
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction({vec_name!r}) failed: {rc}")
    rc = _CU_MOD_GETFN(ctypes.byref(fn_sca), mod, sca_name)
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction({sca_name!r}) failed: {rc}")

    sm_count = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    bps = ctypes.c_int(4)
    if _CU_OCC(ctypes.byref(bps), fn_vec, 256, 0) != 0 or bps.value < 1:
        bps = ctypes.c_int(4)
    max_grid = int(sm_count) * int(bps.value) * 4
    align_mask = 31 if use_sm100a else 15

    arg_a = ctypes.c_uint64(0)
    arg_b = ctypes.c_uint64(0)
    arg_c = ctypes.c_uint64(0)
    arg_n = ctypes.c_uint64(0)
    args_arr = (ctypes.c_void_p * 4)(
        ctypes.addressof(arg_a),
        ctypes.addressof(arg_b),
        ctypes.addressof(arg_c),
        ctypes.addressof(arg_n),
    )
    st = (mod, fn_vec, fn_sca, max_grid, align_mask, arg_a, arg_b, arg_c, arg_n, args_arr)
    _STATE[dev_idx] = st
    return st


try:
    if torch.cuda.is_available():
        torch.cuda.init()
        _init_device(torch.cuda.current_device())
except Exception:
    pass


def custom_kernel(data: input_t) -> output_t:
    A, B, C = data
    n = A.numel()
    if n == 0:
        return C
    if not (A.is_contiguous() and B.is_contiguous() and C.is_contiguous()):
        torch.add(A, B, out=C)
        return C

    dev_idx = A.device.index
    st = _STATE.get(dev_idx)
    if st is None:
        st = _init_device(dev_idx)
    _, fn_vec, fn_sca, max_grid, align_mask, arg_a, arg_b, arg_c, arg_n, args_arr = st

    pa = A.data_ptr()
    pb = B.data_ptr()
    pc = C.data_ptr()
    arg_a.value = pa
    arg_b.value = pb
    arg_c.value = pc
    arg_n.value = n

    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    if ((pa | pb | pc) & align_mask) == 0:
        full_tiles = n >> 13
        if full_tiles == 0:
            grid_x = 1
        elif full_tiles > max_grid:
            grid_x = max_grid
        else:
            grid_x = full_tiles
        rc = _CU_LAUNCH(fn_vec, grid_x, 1, 1, 256, 1, 1, 0, stream, args_arr, None)
    else:
        blocks = (n + 255) >> 8
        grid_x = max_grid if blocks > max_grid else blocks
        rc = _CU_LAUNCH(fn_sca, grid_x, 1, 1, 256, 1, 1, 0, stream, args_arr, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")
    return C
