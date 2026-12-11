"""GPU MODE vectoradd_v3 - Pure Seeded OM-2 Blackwell Kernel Submission.

Generated verbatim by src/tracks/vectoradd_v3/omega_vectoradd.om (Pure OM-2).
Zero C/C++/CUDA-C++, zero torch.empty allocation, direct libcuda.so cuLaunchKernel.
"""

import ctypes
import os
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
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_AFTER_MAIN;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

$L_AFTER_MAIN:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_DONE;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;

$L_V8_TAIL_LOOP:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_SCALAR_TAIL;

    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;

    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;

    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

    add.u64 %rd7, %rd7, 256;
    bra $L_V8_TAIL_LOOP;

$L_SCALAR_TAIL:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_DONE;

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

.visible .entry omega_vectoradd_m1_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>, %wa<8>, %wb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M1_AFTER;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %nctaid.x;
    cvt.u64.u32 %rd9, %r2;
    sub.u64 %rd10, %rd4, 1;
    sub.u64 %rd10, %rd10, %rd7;
    div.u64 %rd10, %rd10, %rd9;
    cvt.u32.u64 %r4, %rd10;

    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd10, %rd7, 13;
    shl.b64 %rd11, %rd8, 5;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    shl.b64 %rd12, %rd9, 13;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;

    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    add.u64 %rd5, %rd5, %rd12;
    add.u64 %rd6, %rd6, %rd12;
    setp.lt.u32 %p2, %r4, 2;
    @%p2 bra $L_M1_EPI;

$L_M1_LOOP:
    ld.global.cs.L2::256B.v8.b32 {%wa0,%wa1,%wa2,%wa3,%wa4,%wa5,%wa6,%wa7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%wb0,%wb1,%wb2,%wb3,%wb4,%wb5,%wb6,%wb7}, [%rd6];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;
    add.u64 %rd5, %rd5, %rd12;
    add.u64 %rd6, %rd6, %rd12;
    add.u64 %rd2, %rd2, %rd12;

    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    add.rn.f16x2 %wa4, %wa4, %wb4;
    add.rn.f16x2 %wa5, %wa5, %wb5;
    add.rn.f16x2 %wa6, %wa6, %wb6;
    add.rn.f16x2 %wa7, %wa7, %wb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%wa0,%wa1,%wa2,%wa3,%wa4,%wa5,%wa6,%wa7}, %rd15;
    add.u64 %rd5, %rd5, %rd12;
    add.u64 %rd6, %rd6, %rd12;
    add.u64 %rd2, %rd2, %rd12;

    sub.u32 %r4, %r4, 2;
    setp.ge.u32 %p2, %r4, 2;
    @%p2 bra $L_M1_LOOP;

$L_M1_EPI:
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra $L_M1_LAST1;
    ld.global.cs.L2::256B.v8.b32 {%wa0,%wa1,%wa2,%wa3,%wa4,%wa5,%wa6,%wa7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%wb0,%wb1,%wb2,%wb3,%wb4,%wb5,%wb6,%wb7}, [%rd6];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;
    add.u64 %rd2, %rd2, %rd12;
    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    add.rn.f16x2 %wa4, %wa4, %wb4;
    add.rn.f16x2 %wa5, %wa5, %wb5;
    add.rn.f16x2 %wa6, %wa6, %wb6;
    add.rn.f16x2 %wa7, %wa7, %wb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%wa0,%wa1,%wa2,%wa3,%wa4,%wa5,%wa6,%wa7}, %rd15;
    bra $L_M1_AFTER;

$L_M1_LAST1:
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;

$L_M1_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M1_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M1_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M1_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M1_V8;
$L_M1_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M1_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M1_DONE:
    ret;
}

.visible .entry omega_vectoradd_m2_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<32>, %vb<32>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M2_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;

    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    ld.global.cs.L2::256B.v8.b32 {%va8,%va9,%va10,%va11,%va12,%va13,%va14,%va15}, [%rd5+8192];
    ld.global.cs.L2::256B.v8.b32 {%vb8,%vb9,%vb10,%vb11,%vb12,%vb13,%vb14,%vb15}, [%rd6+8192];
    ld.global.cs.L2::256B.v8.b32 {%va16,%va17,%va18,%va19,%va20,%va21,%va22,%va23}, [%rd5+16384];
    ld.global.cs.L2::256B.v8.b32 {%vb16,%vb17,%vb18,%vb19,%vb20,%vb21,%vb22,%vb23}, [%rd6+16384];
    ld.global.cs.L2::256B.v8.b32 {%va24,%va25,%va26,%va27,%va28,%va29,%va30,%va31}, [%rd5+24576];
    ld.global.cs.L2::256B.v8.b32 {%vb24,%vb25,%vb26,%vb27,%vb28,%vb29,%vb30,%vb31}, [%rd6+24576];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;

    add.rn.f16x2 %va8, %va8, %vb8;
    add.rn.f16x2 %va9, %va9, %vb9;
    add.rn.f16x2 %va10, %va10, %vb10;
    add.rn.f16x2 %va11, %va11, %vb11;
    add.rn.f16x2 %va12, %va12, %vb12;
    add.rn.f16x2 %va13, %va13, %vb13;
    add.rn.f16x2 %va14, %va14, %vb14;
    add.rn.f16x2 %va15, %va15, %vb15;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2+8192], {%va8,%va9,%va10,%va11,%va12,%va13,%va14,%va15}, %rd15;

    add.rn.f16x2 %va16, %va16, %vb16;
    add.rn.f16x2 %va17, %va17, %vb17;
    add.rn.f16x2 %va18, %va18, %vb18;
    add.rn.f16x2 %va19, %va19, %vb19;
    add.rn.f16x2 %va20, %va20, %vb20;
    add.rn.f16x2 %va21, %va21, %vb21;
    add.rn.f16x2 %va22, %va22, %vb22;
    add.rn.f16x2 %va23, %va23, %vb23;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2+16384], {%va16,%va17,%va18,%va19,%va20,%va21,%va22,%va23}, %rd15;

    add.rn.f16x2 %va24, %va24, %vb24;
    add.rn.f16x2 %va25, %va25, %vb25;
    add.rn.f16x2 %va26, %va26, %vb26;
    add.rn.f16x2 %va27, %va27, %vb27;
    add.rn.f16x2 %va28, %va28, %vb28;
    add.rn.f16x2 %va29, %va29, %vb29;
    add.rn.f16x2 %va30, %va30, %vb30;
    add.rn.f16x2 %va31, %va31, %vb31;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2+24576], {%va24,%va25,%va26,%va27,%va28,%va29,%va30,%va31}, %rd15;

$L_M2_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M2_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M2_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M2_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M2_V8;
$L_M2_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M2_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M2_DONE:
    ret;
}

.extern .shared .align 128 .b8 smem_m3[];

.visible .entry omega_vectoradd_m3_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 8 .b64 mbar_m3[2];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M3_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 16384;
    add.u64 %rd17, %rd14, 32768;
    add.u64 %rd18, %rd14, 49152;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9,  %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    add.u64 %rd12, %rd17, %rd8;
    add.u64 %rd13, %rd18, %rd8;

    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m3], 1;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m3+8], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;

    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m3], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 16384, [mbar_m3], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 16384, [mbar_m3], %rd15;

$L_M3_W0:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m3], 0;
    @!%p3 bra $L_M3_W0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m3+8], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd17], [%rd5+16384], 16384, [mbar_m3+8], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd18], [%rd6+16384], 16384, [mbar_m3+8], %rd15;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+8192], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+12288], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd14], 16384, %rd15;
    @%p2 cp.async.bulk.commit_group;

$L_M3_W1:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m3+8], 0;
    @!%p3 bra $L_M3_W1;
    @%p2 cp.async.bulk.wait_group.read 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m3], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5+32768], 16384, [mbar_m3], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6+32768], 16384, [mbar_m3], %rd15;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd12];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd13];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd12+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd13+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd12], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd12+4096], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd12+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd13+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd12+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd13+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd12+8192], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd12+12288], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2+16384], [%rd17], 16384, %rd15;
    @%p2 cp.async.bulk.commit_group;

$L_M3_W2:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m3], 1;
    @!%p3 bra $L_M3_W2;
    @%p2 cp.async.bulk.wait_group.read 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m3+8], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd17], [%rd5+49152], 16384, [mbar_m3+8], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd18], [%rd6+49152], 16384, [mbar_m3+8], %rd15;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+8192], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+12288], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2+32768], [%rd14], 16384, %rd15;
    @%p2 cp.async.bulk.commit_group;

$L_M3_W3:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m3+8], 1;
    @!%p3 bra $L_M3_W3;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd12];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd13];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd12+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd13+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd12], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd12+4096], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd12+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd13+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd12+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd13+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd12+8192], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd12+12288], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2+49152], [%rd17], 16384, %rd15;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M3_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M3_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 11;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M3_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M3_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M3_V8;
$L_M3_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M3_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M3_DONE:
    ret;
}

.visible .entry omega_vectoradd_tma16_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b8 smem_a[16384];
    .shared .align 128 .b8 smem_b[16384];
    .shared .align 8   .b64 mbar[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_T16_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem_a], [%rd5], 16384, [mbar];
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem_b], [%rd6], 16384, [mbar];

$L_T16_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar], 0;
    @!%p3 bra $L_T16_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, smem_a;
    mov.u64 %rd11, smem_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+8192], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+12288], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [smem_a], 16384;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_T16_AFTER:
    mov.u32 %r4, %ctaid.x;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra $L_T16_DONE;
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
$L_T16_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_T16_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_T16_V8;
$L_T16_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_T16_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_T16_DONE:
    ret;
}

.visible .entry omega_vectoradd_tma32_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 8 .b64 mbar[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_T32_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd14], [%rd5], 32768, [mbar];
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd16], [%rd6], 32768, [mbar];

$L_T32_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar], 0;
    @!%p3 bra $L_T32_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    mov.u32 %r4, 4;

$L_T32_CMP:
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};
    add.u64 %rd9, %rd9, 8192;
    add.u64 %rd11, %rd11, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra $L_T32_CMP;

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 32768;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_T32_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_T32_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_T32_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_T32_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_T32_V8;
$L_T32_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_T32_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_T32_DONE:
    ret;
}

.visible .entry omega_vectoradd_tma16_ef_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b8 smem_a[16384];
    .shared .align 128 .b8 smem_b[16384];
    .shared .align 8   .b64 mbar[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_T16E_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [smem_a], [%rd5], 16384, [mbar], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [smem_b], [%rd6], 16384, [mbar], %rd15;

$L_T16E_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar], 0;
    @!%p3 bra $L_T16E_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, smem_a;
    mov.u64 %rd11, smem_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+8192], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+12288], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [smem_a], 16384, %rd15;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_T16E_AFTER:
    mov.u32 %r4, %ctaid.x;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra $L_T16E_DONE;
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
$L_T16E_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_T16E_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_T16E_V8;
$L_T16E_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_T16E_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_T16E_DONE:
    ret;
}

.visible .entry omega_vectoradd_ldg256_u2_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<16>, %vb<16>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_U2_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    ld.global.cs.L2::256B.v8.b32 {%va8,%va9,%va10,%va11,%va12,%va13,%va14,%va15}, [%rd5+8192];
    ld.global.cs.L2::256B.v8.b32 {%vb8,%vb9,%vb10,%vb11,%vb12,%vb13,%vb14,%vb15}, [%rd6+8192];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

    add.rn.f16x2 %va8, %va8, %vb8;
    add.rn.f16x2 %va9, %va9, %vb9;
    add.rn.f16x2 %va10, %va10, %vb10;
    add.rn.f16x2 %va11, %va11, %vb11;
    add.rn.f16x2 %va12, %va12, %vb12;
    add.rn.f16x2 %va13, %va13, %vb13;
    add.rn.f16x2 %va14, %va14, %vb14;
    add.rn.f16x2 %va15, %va15, %vb15;
    st.global.cs.v8.b32 [%rd2+8192], {%va8,%va9,%va10,%va11,%va12,%va13,%va14,%va15};

$L_U2_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_U2_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_U2_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_U2_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_U2_V8;
$L_U2_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_U2_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_U2_DONE:
    ret;
}

.visible .entry omega_vectoradd_ldg256_u4_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 128, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<32>, %vb<32>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_U4_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;

    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    ld.global.cs.L2::256B.v8.b32 {%va8,%va9,%va10,%va11,%va12,%va13,%va14,%va15}, [%rd5+4096];
    ld.global.cs.L2::256B.v8.b32 {%vb8,%vb9,%vb10,%vb11,%vb12,%vb13,%vb14,%vb15}, [%rd6+4096];
    ld.global.cs.L2::256B.v8.b32 {%va16,%va17,%va18,%va19,%va20,%va21,%va22,%va23}, [%rd5+8192];
    ld.global.cs.L2::256B.v8.b32 {%vb16,%vb17,%vb18,%vb19,%vb20,%vb21,%vb22,%vb23}, [%rd6+8192];
    ld.global.cs.L2::256B.v8.b32 {%va24,%va25,%va26,%va27,%va28,%va29,%va30,%va31}, [%rd5+12288];
    ld.global.cs.L2::256B.v8.b32 {%vb24,%vb25,%vb26,%vb27,%vb28,%vb29,%vb30,%vb31}, [%rd6+12288];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;

    add.rn.f16x2 %va8, %va8, %vb8;
    add.rn.f16x2 %va9, %va9, %vb9;
    add.rn.f16x2 %va10, %va10, %vb10;
    add.rn.f16x2 %va11, %va11, %vb11;
    add.rn.f16x2 %va12, %va12, %vb12;
    add.rn.f16x2 %va13, %va13, %vb13;
    add.rn.f16x2 %va14, %va14, %vb14;
    add.rn.f16x2 %va15, %va15, %vb15;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2+4096], {%va8,%va9,%va10,%va11,%va12,%va13,%va14,%va15}, %rd15;

    add.rn.f16x2 %va16, %va16, %vb16;
    add.rn.f16x2 %va17, %va17, %vb17;
    add.rn.f16x2 %va18, %va18, %vb18;
    add.rn.f16x2 %va19, %va19, %vb19;
    add.rn.f16x2 %va20, %va20, %vb20;
    add.rn.f16x2 %va21, %va21, %vb21;
    add.rn.f16x2 %va22, %va22, %vb22;
    add.rn.f16x2 %va23, %va23, %vb23;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2+8192], {%va16,%va17,%va18,%va19,%va20,%va21,%va22,%va23}, %rd15;

    add.rn.f16x2 %va24, %va24, %vb24;
    add.rn.f16x2 %va25, %va25, %vb25;
    add.rn.f16x2 %va26, %va26, %vb26;
    add.rn.f16x2 %va27, %va27, %vb27;
    add.rn.f16x2 %va28, %va28, %vb28;
    add.rn.f16x2 %va29, %va29, %vb29;
    add.rn.f16x2 %va30, %va30, %vb30;
    add.rn.f16x2 %va31, %va31, %vb31;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2+12288], {%va24,%va25,%va26,%va27,%va28,%va29,%va30,%va31}, %rd15;

$L_U4_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_U4_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_U4_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_U4_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.cs.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.cs.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.cs.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 128;
    bra $L_U4_V8;
$L_U4_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_U4_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_U4_DONE:
    ret;
}

.visible .entry omega_vectoradd_tma1_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b8 smem_a[8192];
    .shared .align 128 .b8 smem_b[8192];
    .shared .align 8   .b64 mbar[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_T1_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar], 16384;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem_a], [%rd5], 8192, [mbar];
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem_b], [%rd6], 8192, [mbar];

$L_T1_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar], 0;
    @!%p3 bra $L_T1_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, smem_a;
    mov.u64 %rd11, smem_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;

    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [smem_a], 8192;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_T1_AFTER:
    mov.u32 %r4, %ctaid.x;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra $L_T1_DONE;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r5, %tid.x;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd7, %rd5, %rd6;

$L_T1_V8_LOOP:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_T1_SCALAR;

    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;

    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];

    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;

    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

    add.u64 %rd7, %rd7, 256;
    bra $L_T1_V8_LOOP;

$L_T1_SCALAR:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_T1_DONE;

    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;

$L_T1_DONE:
    ret;
}

.visible .entry omega_vectoradd_m10_asym_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M10_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;

$L_M10_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M10_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M10_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M10_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M10_V8;
$L_M10_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M10_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M10_DONE:
    ret;
}

.visible .entry omega_vectoradd_m11_k8_na_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M11_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    mov.u32 %r4, 8;

$L_M11_LOOP:
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd5, %rd5, 8192;
    add.u64 %rd6, %rd6, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M11_LOOP;

$L_M11_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M11_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 11;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M11_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M11_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M11_V8;
$L_M11_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M11_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M11_DONE:
    ret;
}

.visible .entry omega_vectoradd_m12_k8_el_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M12_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    mov.u32 %r4, 8;

$L_M12_LOOP:
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;
    add.u64 %rd5, %rd5, 8192;
    add.u64 %rd6, %rd6, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M12_LOOP;

$L_M12_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M12_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 11;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M12_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M12_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M12_V8;
$L_M12_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M12_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M12_DONE:
    ret;
}

.visible .entry omega_vectoradd_m13_v4_pipe_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 32
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<4>, %vb<4>, %wa<4>, %wb<4>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M13_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6], %rd14;
    add.u64 %rd5, %rd5, 4096;
    add.u64 %rd6, %rd6, 4096;
    mov.u32 %r4, 7;

$L_M13_LOOP:
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%wa0,%wa1,%wa2,%wa3}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%wb0,%wb1,%wb2,%wb3}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2], {%va0,%va1,%va2,%va3}, %rd15;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5+4096], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6+4096], %rd14;
    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2+4096], {%wa0,%wa1,%wa2,%wa3}, %rd15;

    add.u64 %rd5, %rd5, 8192;
    add.u64 %rd6, %rd6, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M13_LOOP;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%wa0,%wa1,%wa2,%wa3}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%wb0,%wb1,%wb2,%wb3}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2], {%va0,%va1,%va2,%va3}, %rd15;
    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2+4096], {%wa0,%wa1,%wa2,%wa3}, %rd15;

$L_M13_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M13_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 12;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M13_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M13_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M13_V4;
$L_M13_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M13_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M13_DONE:
    ret;
}

.visible .entry omega_vectoradd_m14_tma32_asym_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 8 .b64 mbar_m14[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M14_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd17, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m14], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m14], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m14], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m14], %rd15;

$L_M14_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m14], 0;
    @!%p3 bra $L_M14_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    mov.u32 %r4, 4;

$L_M14_CMP:
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};
    add.u64 %rd9, %rd9, 8192;
    add.u64 %rd11, %rd11, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra $L_M14_CMP;

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd14], 32768, %rd17;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M14_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M14_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M14_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M14_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M14_V8;
$L_M14_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M14_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M14_DONE:
    ret;
}

.visible .entry omega_vectoradd_m15_tma16_2stg_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 8 .b64 mbar_m15[2];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<9>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 17;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M15_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 18;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 16384;
    add.u64 %rd18, %rd14, 32768;
    add.u64 %rd19, %rd14, 49152;
    add.u64 %rd20, %rd14, 65536;
    add.u64 %rd21, %rd14, 81920;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd19, %rd8;

    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd17, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m15], 1;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m15+8], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;

    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m15], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 16384, [mbar_m15], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 16384, [mbar_m15], %rd15;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m15+8], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd19], [%rd5+16384], 16384, [mbar_m15+8], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd20], [%rd6+16384], 16384, [mbar_m15+8], %rd15;
    add.u64 %rd5, %rd5, 32768;
    add.u64 %rd6, %rd6, 32768;
    mov.u32 %r4, 7;
    mov.u32 %r7, 0;

$L_M15_LOOP:
$L_M15_W0:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m15], %r7;
    @!%p3 bra $L_M15_W0;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd9+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd9+20480];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+32768], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+36864], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd9+24576];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd9+28672];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+40960], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+45056], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    @%p2 cp.async.bulk.wait_group.read 0;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd18], 16384, %rd17;
    @%p2 cp.async.bulk.commit_group;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m15], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 16384, [mbar_m15], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 16384, [mbar_m15], %rd15;

$L_M15_W1:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m15+8], %r7;
    @!%p3 bra $L_M15_W1;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd11];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd11+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+20480];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd11+32768], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd11+36864], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd11+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+24576];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd11+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+28672];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd11+40960], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd11+45056], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    @%p2 cp.async.bulk.wait_group.read 0;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2+16384], [%rd21], 16384, %rd17;
    @%p2 cp.async.bulk.commit_group;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m15+8], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd19], [%rd5+16384], 16384, [mbar_m15+8], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd20], [%rd6+16384], 16384, [mbar_m15+8], %rd15;

    add.u64 %rd5, %rd5, 32768;
    add.u64 %rd6, %rd6, 32768;
    add.u64 %rd2, %rd2, 32768;
    xor.b32 %r7, %r7, 1;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra $L_M15_LOOP;

$L_M15_EW0:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m15], %r7;
    @!%p3 bra $L_M15_EW0;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd9+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd9+20480];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+32768], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+36864], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd9+24576];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd9+28672];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+40960], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+45056], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    @%p2 cp.async.bulk.wait_group.read 0;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd18], 16384, %rd17;
    @%p2 cp.async.bulk.commit_group;

$L_M15_EW1:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m15+8], %r7;
    @!%p3 bra $L_M15_EW1;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd11];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd11+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+20480];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd11+32768], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd11+36864], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd11+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+24576];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd11+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+28672];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd11+40960], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd11+45056], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2+16384], [%rd21], 16384, %rd17;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M15_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M15_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 17;
    shl.b64 %rd5, %rd5, 13;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M15_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M15_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M15_V8;
$L_M15_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M15_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M15_DONE:
    ret;
}

.visible .entry omega_vectoradd_m16_tma_stg_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 8 .b64 mbar_m16[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M16_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd17, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m16], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m16], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m16], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m16], %rd15;

$L_M16_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m16], 0;
    @!%p3 bra $L_M16_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    add.u64 %rd2, %rd2, %rd8;
    mov.u32 %r4, 4;

$L_M16_CMP:
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2], {%va0,%va1,%va2,%va3}, %rd17;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2+4096], {%va4,%va5,%va6,%va7}, %rd17;
    add.u64 %rd9, %rd9, 8192;
    add.u64 %rd11, %rd11, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra $L_M16_CMP;

$L_M16_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M16_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M16_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M16_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M16_V8;
$L_M16_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M16_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M16_DONE:
    ret;
}

.visible .entry omega_vectoradd_m17_stagger_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 32
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<4>, %vb<4>, %wa<4>, %wb<4>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M17_AFTER;

    mov.u32 %r1, %tid.x;
    shl.b64 %rd10, %rd7, 16;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd0, %rd10;
    add.u64 %rd6, %rd1, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    mov.u32 %r4, 8;

$L_M17_LOOP:
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%wb0,%wb1,%wb2,%wb3}, [%rd6+32768], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%wa0,%wa1,%wa2,%wa3}, [%rd5+32768], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2], {%va0,%va1,%va2,%va3}, %rd15;
    add.rn.f16x2 %wa0, %wa0, %wb0;
    add.rn.f16x2 %wa1, %wa1, %wb1;
    add.rn.f16x2 %wa2, %wa2, %wb2;
    add.rn.f16x2 %wa3, %wa3, %wb3;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd2+32768], {%wa0,%wa1,%wa2,%wa3}, %rd15;
    add.u64 %rd5, %rd5, 4096;
    add.u64 %rd6, %rd6, 4096;
    add.u64 %rd2, %rd2, 4096;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M17_LOOP;

$L_M17_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M17_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 12;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M17_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M17_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M17_V4;
$L_M17_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M17_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M17_DONE:
    ret;
}

.visible .entry omega_vectoradd_m18_tail_el_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M18_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p5, %rd13, 1920;
    selp.u64 %rd15, %rd15, %rd14, %p5;
    mov.u32 %r4, 8;

$L_M18_LOOP:
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;
    add.u64 %rd5, %rd5, 8192;
    add.u64 %rd6, %rd6, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M18_LOOP;

$L_M18_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M18_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 11;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M18_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M18_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M18_V8;
$L_M18_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M18_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M18_DONE:
    ret;
}

.visible .entry omega_vectoradd_m19_k8_l1_el_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M19_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    mov.u32 %r4, 8;

$L_M19_LOOP:
    ld.global.L1::evict_first.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd14;
    ld.global.L1::evict_first.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;
    add.u64 %rd5, %rd5, 8192;
    add.u64 %rd6, %rd6, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M19_LOOP;

$L_M19_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M19_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 11;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M19_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M19_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M19_V8;
$L_M19_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M19_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M19_DONE:
    ret;
}

.visible .entry omega_vectoradd_m20_pers_contig_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 32
{
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M20_AFTER;

    mov.u32 %r2, %nctaid.x;
    cvt.u64.u32 %rd9, %r2;
    div.u64 %rd10, %rd4, %rd9;
    rem.u64 %rd11, %rd4, %rd9;
    setp.lt.u64 %p2, %rd7, %rd11;
    selp.u64 %rd12, 1, 0, %p2;
    add.u64 %rd13, %rd10, %rd12;
    setp.eq.u64 %p5, %rd13, 0;
    @%p5 bra $L_M20_AFTER;
    cvt.u32.u64 %r4, %rd13;
    min.u64 %rd12, %rd7, %rd11;
    mad.lo.u64 %rd7, %rd7, %rd10, %rd12;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd14, 1.0;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;

$L_M20_LOOP:
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd14;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd14;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;
    add.u64 %rd5, %rd5, 8192;
    add.u64 %rd6, %rd6, 8192;
    add.u64 %rd2, %rd2, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra $L_M20_LOOP;

$L_M20_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M20_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M20_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M20_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M20_V8;
$L_M20_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M20_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M20_DONE:
    ret;
}

.visible .entry omega_vectoradd_m21_v4_u1_256t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<4>, %vb<4>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 11;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M21_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 12;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.cs.L2::256B.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};

$L_M21_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M21_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 11;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M21_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M21_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M21_V4;
$L_M21_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M21_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M21_DONE:
    ret;
}

.visible .entry omega_vectoradd_m22_v4_u2_256t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 32
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M22_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.cs.L2::256B.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    ld.global.cs.L2::256B.v4.b32 {%va4,%va5,%va6,%va7}, [%rd5+4096];
    ld.global.cs.L2::256B.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd6+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.v4.b32 [%rd2+4096], {%va4,%va5,%va6,%va7};

$L_M22_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M22_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M22_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M22_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M22_V4;
$L_M22_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M22_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M22_DONE:
    ret;
}

.visible .entry omega_vectoradd_m23_v4_u2_ef_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 32
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M23_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%va4,%va5,%va6,%va7}, [%rd5+4096], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd6+4096], %rd15;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.v4.b32 [%rd2+4096], {%va4,%va5,%va6,%va7};

$L_M23_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M23_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M23_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M23_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M23_V4;
$L_M23_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M23_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M23_DONE:
    ret;
}

.visible .entry omega_vectoradd_m24_v4_u4_256t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 40
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<16>, %vb<16>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M24_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.cs.L2::256B.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    ld.global.cs.L2::256B.v4.b32 {%va4,%va5,%va6,%va7}, [%rd5+4096];
    ld.global.cs.L2::256B.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd6+4096];
    ld.global.cs.L2::256B.v4.b32 {%va8,%va9,%va10,%va11}, [%rd5+8192];
    ld.global.cs.L2::256B.v4.b32 {%vb8,%vb9,%vb10,%vb11}, [%rd6+8192];
    ld.global.cs.L2::256B.v4.b32 {%va12,%va13,%va14,%va15}, [%rd5+12288];
    ld.global.cs.L2::256B.v4.b32 {%vb12,%vb13,%vb14,%vb15}, [%rd6+12288];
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
    add.rn.f16x2 %va8, %va8, %vb8;
    add.rn.f16x2 %va9, %va9, %vb9;
    add.rn.f16x2 %va10, %va10, %vb10;
    add.rn.f16x2 %va11, %va11, %vb11;
    st.global.v4.b32 [%rd2+8192], {%va8,%va9,%va10,%va11};
    add.rn.f16x2 %va12, %va12, %vb12;
    add.rn.f16x2 %va13, %va13, %vb13;
    add.rn.f16x2 %va14, %va14, %vb14;
    add.rn.f16x2 %va15, %va15, %vb15;
    st.global.v4.b32 [%rd2+12288], {%va12,%va13,%va14,%va15};

$L_M24_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M24_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M24_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M24_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M24_V4;
$L_M24_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M24_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M24_DONE:
    ret;
}

.visible .entry omega_vectoradd_m25_v4_u2_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
.maxnreg 32
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M25_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.cs.L2::256B.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    ld.global.cs.L2::256B.v4.b32 {%va4,%va5,%va6,%va7}, [%rd5+8192];
    ld.global.cs.L2::256B.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd6+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.v4.b32 [%rd2+8192], {%va4,%va5,%va6,%va7};

$L_M25_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M25_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M25_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M25_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 512;
    bra $L_M25_V4;
$L_M25_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M25_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M25_DONE:
    ret;
}

.visible .entry omega_vectoradd_m26_v8_512t_ef_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M26_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd15;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

$L_M26_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M26_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M26_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M26_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M26_V8;
$L_M26_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M26_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M26_DONE:
    ret;
}

.visible .entry omega_vectoradd_m27_tma32_ef_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m27[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M27_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m27], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m27], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m27], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m27], %rd15;

$L_M27_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m27], 0;
    @!%p3 bra $L_M27_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+16384];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+24576];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+24576];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+16384], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+24576], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 32768;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M27_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M27_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M27_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M27_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M27_V8;
$L_M27_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M27_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M27_DONE:
    ret;
}

.visible .entry omega_vectoradd_m28_tma64_1024t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 1024, 1, 1
{
    .shared .align 8 .b64 mbar_m28[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 15;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M28_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 16;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 65536;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m28], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m28], 131072;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 65536, [mbar_m28], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 65536, [mbar_m28], %rd15;

$L_M28_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m28], 0;
    @!%p3 bra $L_M28_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+16384];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+16384];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+16384], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+32768];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+32768];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+49152];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+49152];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+32768], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+49152], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 65536;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M28_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M28_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 15;
    shl.b64 %rd5, %rd5, 11;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M28_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M28_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 1024;
    bra $L_M28_V8;
$L_M28_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M28_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M28_DONE:
    ret;
}

.visible .entry omega_vectoradd_m29_v4_u2_nc_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
.maxnreg 32
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M29_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.nc.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.nc.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    ld.global.nc.v4.b32 {%va4,%va5,%va6,%va7}, [%rd5+4096];
    ld.global.nc.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd6+4096];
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

$L_M29_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M29_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M29_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M29_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 256;
    bra $L_M29_V4;
$L_M29_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M29_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M29_DONE:
    ret;
}

.visible .entry omega_vectoradd_m30_v4_u1_128t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 128, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<4>, %vb<4>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<15>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 10;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M30_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 11;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    ld.global.cs.L2::256B.v4.b32 {%va0,%va1,%va2,%va3}, [%rd5];
    ld.global.cs.L2::256B.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd6];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.L1::no_allocate.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};

$L_M30_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M30_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 3;
    shr.u64 %rd5, %rd3, 10;
    shl.b64 %rd5, %rd5, 7;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M30_V4:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M30_SC;
    shl.b64 %rd8, %rd7, 4;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.global.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.global.v4.b32 [%rd11], {%va0,%va1,%va2,%va3};
    add.u64 %rd7, %rd7, 128;
    bra $L_M30_V4;
$L_M30_SC:
    shl.b64 %rd12, %rd4, 3;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M30_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M30_DONE:
    ret;
}

.visible .entry omega_vectoradd_m31_tma32_ef_ef_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m31[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M31_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m31], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m31], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m31], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m31], %rd15;

$L_M31_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m31], 0;
    @!%p3 bra $L_M31_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+16384];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+24576];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+24576];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+16384], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+24576], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd14], 32768, %rd15;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M31_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M31_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M31_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M31_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M31_V8;
$L_M31_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M31_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M31_DONE:
    ret;
}

.visible .entry omega_vectoradd_m32_tma32_ef_wt_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m32[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M32_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m32], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m32], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m32], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m32], %rd15;

$L_M32_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m32], 0;
    @!%p3 bra $L_M32_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    add.u64 %rd2, %rd2, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.wt.v4.b32 [%rd2], {%va0,%va1,%va2,%va3};
    st.global.wt.v4.b32 [%rd2+8192], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+16384];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+24576];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+24576];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.wt.v4.b32 [%rd2+16384], {%va0,%va1,%va2,%va3};
    st.global.wt.v4.b32 [%rd2+24576], {%va4,%va5,%va6,%va7};

$L_M32_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M32_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M32_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M32_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M32_V8;
$L_M32_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M32_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M32_DONE:
    ret;
}

.visible .entry omega_vectoradd_m33_ldg256_ef_wt_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .reg .pred %p<5>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M33_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;

    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd15;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.wt.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

$L_M33_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M33_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M33_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M33_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M33_V8;
$L_M33_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M33_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M33_DONE:
    ret;
}

.visible .entry omega_vectoradd_m34_tma32_ef_eu_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m34[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M34_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    createpolicy.fractional.L2::evict_unchanged.b64 %rd17, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m34], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m34], 65536;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m34], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m34], %rd15;

$L_M34_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m34], 0;
    @!%p3 bra $L_M34_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+16384];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+24576];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+24576];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+16384], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+24576], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd14], 32768, %rd17;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M34_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M34_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M34_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M34_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M34_V8;
$L_M34_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M34_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M34_DONE:
    ret;
}

.visible .entry omega_vectoradd_m35_tma16_ef_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm35_a[16384];
    .shared .align 128 .b8 sm35_b[16384];
    .shared .align 8   .b64 mbar_m35[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M35_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    setp.eq.u32 %p2, %r1, 0;
    @%p2 mbarrier.init.shared::cta.b64 [mbar_m35], 1;
    @%p2 fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m35], 32768;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm35_a], [%rd5], 16384, [mbar_m35], %rd15;
    @%p2 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm35_b], [%rd6], 16384, [mbar_m35], %rd15;

$L_M35_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m35], 0;
    @!%p3 bra $L_M35_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm35_a;
    mov.u64 %rd11, sm35_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p2 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm35_a], 16384;
    @%p2 cp.async.bulk.commit_group;
    @%p2 cp.async.bulk.wait_group.read 0;

$L_M35_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M35_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M35_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M35_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M35_V8;
$L_M35_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M35_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M35_DONE:
    ret;
}

.visible .entry omega_vectoradd_m36_tma32_512t_def_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m36[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M36_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M36_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m36], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M36_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M36_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m36], 65536;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd14], [%rd5], 32768, [mbar_m36];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd16], [%rd6], 32768, [mbar_m36];

$L_M36_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m36], 0;
    @!%p3 bra $L_M36_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+16384];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+24576];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+24576];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+16384], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+24576], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M36_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 32768;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M36_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M36_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M36_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M36_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M36_V8;
$L_M36_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M36_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M36_DONE:
    ret;
}

.visible .entry omega_vectoradd_m37_tma32_tail_ef_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 8 .b64 mbar_m37[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M37_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M37_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m37], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M37_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M37_WAIT;
    @!%p5 bra $L_M37_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m37], 65536;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 4096;
    @%p6 bra $L_M37_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd14], [%rd5], 32768, [mbar_m37];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd16], [%rd6], 32768, [mbar_m37];
    bra $L_M37_WAIT;
$L_M37_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m37], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m37], %rd15;

$L_M37_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m37], 0;
    @!%p3 bra $L_M37_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    mov.u32 %r4, 4;

$L_M37_CMP:
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};
    add.u64 %rd9, %rd9, 8192;
    add.u64 %rd11, %rd11, 8192;
    sub.u32 %r4, %r4, 1;
    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra $L_M37_CMP;

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M37_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 32768;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M37_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M37_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M37_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M37_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M37_V8;
$L_M37_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M37_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M37_DONE:
    ret;
}

.visible .entry omega_vectoradd_m38_tma16_512t_def_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm38_a[16384];
    .shared .align 128 .b8 sm38_b[16384];
    .shared .align 8   .b64 mbar_m38[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M38_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M38_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m38], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M38_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M38_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m38], 32768;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm38_a], [%rd5], 16384, [mbar_m38];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm38_b], [%rd6], 16384, [mbar_m38];

$L_M38_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m38], 0;
    @!%p3 bra $L_M38_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm38_a;
    mov.u64 %rd11, sm38_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M38_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm38_a], 16384;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M38_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M38_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M38_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M38_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M38_V8;
$L_M38_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M38_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M38_DONE:
    ret;
}

.visible .entry omega_vectoradd_m39_v8_512t_tail_ef_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M39_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p5, %rd13, 8192;
    @%p5 bra $L_M39_TAIL_EF;
    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    bra $L_M39_ADD;
$L_M39_TAIL_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd15;
$L_M39_ADD:
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};

$L_M39_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M39_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M39_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M39_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M39_V8;
$L_M39_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M39_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M39_DONE:
    ret;
}

.visible .entry omega_vectoradd_m40_tma16_512t_sleep_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm40_a[16384];
    .shared .align 128 .b8 sm40_b[16384];
    .shared .align 8   .b64 mbar_m40[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M40_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M40_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m40], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M40_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M40_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m40], 32768;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm40_a], [%rd5], 16384, [mbar_m40];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm40_b], [%rd6], 16384, [mbar_m40];

$L_M40_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m40], 0, 10000000;
    @!%p3 bra $L_M40_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm40_a;
    mov.u64 %rd11, sm40_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M40_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm40_a], 16384;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M40_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M40_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M40_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M40_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M40_V8;
$L_M40_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M40_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M40_DONE:
    ret;
}

.visible .entry omega_vectoradd_m41_tma16_512t_tail_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm41_a[16384];
    .shared .align 128 .b8 sm41_b[16384];
    .shared .align 8   .b64 mbar_m41[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M41_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M41_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m41], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M41_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M41_WAIT;
    @!%p5 bra $L_M41_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m41], 32768;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 8192;
    @%p6 bra $L_M41_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm41_a], [%rd5], 16384, [mbar_m41];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm41_b], [%rd6], 16384, [mbar_m41];
    bra $L_M41_WAIT;
$L_M41_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm41_a], [%rd5], 16384, [mbar_m41], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm41_b], [%rd6], 16384, [mbar_m41], %rd15;

$L_M41_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m41], 0, 10000000;
    @!%p3 bra $L_M41_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm41_a;
    mov.u64 %rd11, sm41_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M41_AFTER;
    @!%p5 bra $L_M41_AFTER;
    @%p6 bra $L_M41_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm41_a], 16384;
    bra $L_M41_ST_END;
$L_M41_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm41_a], 16384, %rd15;
$L_M41_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M41_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M41_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M41_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M41_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M41_V8;
$L_M41_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M41_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M41_DONE:
    ret;
}

.visible .entry omega_vectoradd_m42_tma16_stg_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm42_a[16384];
    .shared .align 128 .b8 sm42_b[16384];
    .shared .align 8   .b64 mbar_m42[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M42_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M42_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m42], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M42_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M42_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m42], 32768;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm42_a], [%rd5], 16384, [mbar_m42];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm42_b], [%rd6], 16384, [mbar_m42];

$L_M42_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m42], 0, 10000000;
    @!%p3 bra $L_M42_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm42_a;
    mov.u64 %rd11, sm42_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;
    add.u64 %rd12, %rd2, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v4.b32 [%rd12], {%va0,%va1,%va2,%va3};
    st.global.v4.b32 [%rd12+8192], {%va4,%va5,%va6,%va7};

$L_M42_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M42_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M42_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M42_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M42_V8;
$L_M42_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M42_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M42_DONE:
    ret;
}

.visible .entry omega_vectoradd_m43_tma8_256t_sleep_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b8 sm43_a[8192];
    .shared .align 128 .b8 sm43_b[8192];
    .shared .align 8   .b64 mbar_m43[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M43_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M43_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m43], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M43_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M43_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m43], 16384;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm43_a], [%rd5], 8192, [mbar_m43];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm43_b], [%rd6], 8192, [mbar_m43];

$L_M43_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m43], 0, 10000000;
    @!%p3 bra $L_M43_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm43_a;
    mov.u64 %rd11, sm43_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+4096], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M43_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm43_a], 8192;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M43_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M43_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M43_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M43_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M43_V8;
$L_M43_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M43_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M43_DONE:
    ret;
}

.visible .entry omega_vectoradd_m44_tma8_512t_sleep_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm44_a[8192];
    .shared .align 128 .b8 sm44_b[8192];
    .shared .align 8   .b64 mbar_m44[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 12;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M44_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 13;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M44_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m44], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M44_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M44_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m44], 16384;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm44_a], [%rd5], 8192, [mbar_m44];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm44_b], [%rd6], 8192, [mbar_m44];

$L_M44_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m44], 0, 10000000;
    @!%p3 bra $L_M44_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm44_a;
    mov.u64 %rd11, sm44_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M44_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm44_a], 8192;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M44_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M44_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 12;
    shl.b64 %rd5, %rd5, 8;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M44_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M44_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M44_V8;
$L_M44_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M44_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M44_DONE:
    ret;
}

.visible .entry omega_vectoradd_m45_tma4_128t_sleep_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 128, 1, 1
{
    .shared .align 128 .b8 sm45_a[4096];
    .shared .align 128 .b8 sm45_b[4096];
    .shared .align 8   .b64 mbar_m45[1];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 11;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M45_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 12;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M45_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m45], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M45_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M45_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m45], 8192;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm45_a], [%rd5], 4096, [mbar_m45];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm45_b], [%rd6], 4096, [mbar_m45];

$L_M45_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m45], 0, 10000000;
    @!%p3 bra $L_M45_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm45_a;
    mov.u64 %rd11, sm45_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+2048];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+2048];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+2048], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M45_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm45_a], 4096;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M45_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M45_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 11;
    shl.b64 %rd5, %rd5, 7;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M45_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M45_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 128;
    bra $L_M45_V8;
$L_M45_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M45_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M45_DONE:
    ret;
}

.visible .entry omega_vectoradd_m46_tma16_512t_tail_el_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm46_a[16384];
    .shared .align 128 .b8 sm46_b[16384];
    .shared .align 8   .b64 mbar_m46[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M46_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M46_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m46], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M46_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M46_WAIT;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m46], 32768;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm46_a], [%rd5], 16384, [mbar_m46];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm46_b], [%rd6], 16384, [mbar_m46];

$L_M46_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m46], 0, 10000000;
    @!%p3 bra $L_M46_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm46_a;
    mov.u64 %rd11, sm46_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M46_AFTER;
    @!%p5 bra $L_M46_AFTER;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 8192;
    @%p6 bra $L_M46_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm46_a], 16384;
    bra $L_M46_ST_END;
$L_M46_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm46_a], 16384, %rd15;
$L_M46_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M46_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M46_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M46_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M46_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M46_V8;
$L_M46_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M46_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M46_DONE:
    ret;
}

.visible .entry omega_vectoradd_m47_tma16_512t_tail_ef_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm47_a[16384];
    .shared .align 128 .b8 sm47_b[16384];
    .shared .align 8   .b64 mbar_m47[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M47_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M47_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m47], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M47_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M47_WAIT;
    @!%p5 bra $L_M47_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m47], 32768;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 8192;
    @%p6 bra $L_M47_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm47_a], [%rd5], 16384, [mbar_m47];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm47_b], [%rd6], 16384, [mbar_m47];
    bra $L_M47_WAIT;
$L_M47_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm47_a], [%rd5], 16384, [mbar_m47], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm47_b], [%rd6], 16384, [mbar_m47], %rd15;

$L_M47_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m47], 0, 10000000;
    @!%p3 bra $L_M47_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm47_a;
    mov.u64 %rd11, sm47_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M47_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm47_a], 16384;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M47_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M47_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M47_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M47_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M47_V8;
$L_M47_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M47_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M47_DONE:
    ret;
}

.visible .entry omega_vectoradd_m48_tma16x2_pipe_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m48[2];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M48_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 16384;
    add.u64 %rd17, %rd14, 32768;
    add.u64 %rd18, %rd14, 49152;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M48_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m48], 1;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m48+8], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M48_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M48_W0;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m48], 32768;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd14], [%rd5], 16384, [mbar_m48];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd16], [%rd6], 16384, [mbar_m48];

$L_M48_W0:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m48], 0, 10000000;
    @!%p3 bra $L_M48_W0;

    @!%p2 bra $L_M48_C0;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m48+8], 32768;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd17], [%rd5+16384], 16384, [mbar_m48+8];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd18], [%rd6+16384], 16384, [mbar_m48+8];

$L_M48_C0:
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M48_W1;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 16384;
    @%p5 cp.async.bulk.commit_group;

$L_M48_W1:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m48+8], 0, 10000000;
    @!%p3 bra $L_M48_W1;

    add.u64 %rd9, %rd17, %rd8;
    add.u64 %rd11, %rd18, %rd8;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M48_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2+16384], [%rd17], 16384;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M48_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M48_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M48_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M48_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M48_V8;
$L_M48_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M48_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M48_DONE:
    ret;
}

.visible .entry omega_vectoradd_m49_tma8x2_pipe_512t_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm49_a0[8192];
    .shared .align 128 .b8 sm49_b0[8192];
    .shared .align 128 .b8 sm49_a1[8192];
    .shared .align 128 .b8 sm49_b1[8192];
    .shared .align 8   .b64 mbar_m49[2];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M49_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M49_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m49], 1;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m49+8], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M49_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M49_W0;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m49], 16384;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm49_a0], [%rd5], 8192, [mbar_m49];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm49_b0], [%rd6], 8192, [mbar_m49];

$L_M49_W0:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m49], 0, 10000000;
    @!%p3 bra $L_M49_W0;

    @!%p2 bra $L_M49_C0;
    @%p5 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m49+8], 16384;
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm49_a1], [%rd5+8192], 8192, [mbar_m49+8];
    @%p5 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm49_b1], [%rd6+8192], 8192, [mbar_m49+8];

$L_M49_C0:
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm49_a0;
    mov.u64 %rd11, sm49_b0;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M49_W1;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm49_a0], 8192;
    @%p5 cp.async.bulk.commit_group;

$L_M49_W1:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m49+8], 0, 10000000;
    @!%p3 bra $L_M49_W1;

    mov.u64 %rd9, sm49_a1;
    mov.u64 %rd11, sm49_b1;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M49_AFTER;
    @%p5 cp.async.bulk.global.shared::cta.bulk_group [%rd2+8192], [sm49_a1], 8192;
    @%p5 cp.async.bulk.commit_group;
    @%p5 cp.async.bulk.wait_group.read 0;

$L_M49_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M49_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M49_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M49_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M49_V8;
$L_M49_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M49_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M49_DONE:
    ret;
}

.visible .entry omega_vectoradd_m50_tma16_512t_tail96_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm50_a[16384];
    .shared .align 128 .b8 sm50_b[16384];
    .shared .align 8   .b64 mbar_m50[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M50_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M50_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m50], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M50_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M50_WAIT;
    @!%p5 bra $L_M50_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m50], 32768;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 6144;
    @%p6 bra $L_M50_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm50_a], [%rd5], 16384, [mbar_m50];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm50_b], [%rd6], 16384, [mbar_m50];
    bra $L_M50_WAIT;
$L_M50_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm50_a], [%rd5], 16384, [mbar_m50], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm50_b], [%rd6], 16384, [mbar_m50], %rd15;

$L_M50_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m50], 0, 10000000;
    @!%p3 bra $L_M50_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm50_a;
    mov.u64 %rd11, sm50_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M50_AFTER;
    @!%p5 bra $L_M50_AFTER;
    @%p6 bra $L_M50_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm50_a], 16384;
    bra $L_M50_ST_END;
$L_M50_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm50_a], 16384, %rd15;
$L_M50_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M50_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M50_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M50_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M50_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M50_V8;
$L_M50_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M50_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M50_DONE:
    ret;
}

.visible .entry omega_vectoradd_m51_tma16_512t_tail160_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm51_a[16384];
    .shared .align 128 .b8 sm51_b[16384];
    .shared .align 8   .b64 mbar_m51[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M51_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M51_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m51], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M51_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M51_WAIT;
    @!%p5 bra $L_M51_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m51], 32768;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 10240;
    @%p6 bra $L_M51_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm51_a], [%rd5], 16384, [mbar_m51];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm51_b], [%rd6], 16384, [mbar_m51];
    bra $L_M51_WAIT;
$L_M51_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm51_a], [%rd5], 16384, [mbar_m51], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm51_b], [%rd6], 16384, [mbar_m51], %rd15;

$L_M51_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m51], 0, 10000000;
    @!%p3 bra $L_M51_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm51_a;
    mov.u64 %rd11, sm51_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M51_AFTER;
    @!%p5 bra $L_M51_AFTER;
    @%p6 bra $L_M51_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm51_a], 16384;
    bra $L_M51_ST_END;
$L_M51_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm51_a], 16384, %rd15;
$L_M51_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M51_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M51_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M51_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M51_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M51_V8;
$L_M51_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M51_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M51_DONE:
    ret;
}

.visible .entry omega_vectoradd_m52_tma16_512t_allef_t112el_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm52_a[16384];
    .shared .align 128 .b8 sm52_b[16384];
    .shared .align 8   .b64 mbar_m52[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M52_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M52_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m52], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M52_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M52_WAIT;
    @!%p5 bra $L_M52_WAIT;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m52], 32768;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm52_a], [%rd5], 16384, [mbar_m52], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm52_b], [%rd6], 16384, [mbar_m52], %rd15;

$L_M52_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m52], 0, 10000000;
    @!%p3 bra $L_M52_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm52_a;
    mov.u64 %rd11, sm52_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M52_AFTER;
    @!%p5 bra $L_M52_AFTER;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 7168;
    @%p6 bra $L_M52_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group [%rd2], [sm52_a], 16384;
    bra $L_M52_ST_END;
$L_M52_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm52_a], 16384, %rd15;
$L_M52_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M52_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M52_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M52_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M52_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M52_V8;
$L_M52_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M52_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M52_DONE:
    ret;
}

.visible .entry omega_vectoradd_m53_tma16_stg_t120_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm53_a[16384];
    .shared .align 128 .b8 sm53_b[16384];
    .shared .align 8   .b64 mbar_m53[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M53_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 7680;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M53_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m53], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M53_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M53_WAIT;
    @!%p5 bra $L_M53_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m53], 32768;
    @%p6 bra $L_M53_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm53_a], [%rd5], 16384, [mbar_m53];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm53_b], [%rd6], 16384, [mbar_m53];
    bra $L_M53_WAIT;
$L_M53_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm53_a], [%rd5], 16384, [mbar_m53], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm53_b], [%rd6], 16384, [mbar_m53], %rd15;

$L_M53_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m53], 0, 10000000;
    @!%p3 bra $L_M53_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm53_a;
    mov.u64 %rd11, sm53_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;
    add.u64 %rd12, %rd2, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    @%p6 bra $L_M53_ST_EL;
    st.global.L1::no_allocate.v4.b32 [%rd12], {%va0,%va1,%va2,%va3};
    st.global.L1::no_allocate.v4.b32 [%rd12+8192], {%va4,%va5,%va6,%va7};
    bra $L_M53_AFTER;
$L_M53_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd12], {%va0,%va1,%va2,%va3}, %rd15;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd12+8192], {%va4,%va5,%va6,%va7}, %rd15;

$L_M53_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M53_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M53_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M53_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M53_V8;
$L_M53_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M53_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M53_DONE:
    ret;
}

.visible .entry omega_vectoradd_m54_tma16_512t_allef_predrain_t120el_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm54_a[16384];
    .shared .align 128 .b8 sm54_b[16384];
    .shared .align 8   .b64 mbar_m54[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M54_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M54_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m54], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M54_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M54_WAIT;
    @!%p5 bra $L_M54_WAIT;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m54], 32768;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm54_a], [%rd5], 16384, [mbar_m54], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm54_b], [%rd6], 16384, [mbar_m54], %rd15;

$L_M54_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m54], 0, 10000000;
    @!%p3 bra $L_M54_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm54_a;
    mov.u64 %rd11, sm54_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M54_AFTER;
    @!%p5 bra $L_M54_AFTER;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 7680;
    @%p6 bra $L_M54_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm54_a], 16384, %rd15;
    bra $L_M54_ST_END;
$L_M54_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm54_a], 16384, %rd15;
$L_M54_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M54_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M54_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M54_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M54_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M54_V8;
$L_M54_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M54_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M54_DONE:
    ret;
}

.visible .entry omega_vectoradd_m55_tma16_512t_headcef_t120efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 128 .b8 sm55_a[16384];
    .shared .align 128 .b8 sm55_b[16384];
    .shared .align 8   .b64 mbar_m55[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M55_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M55_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m55], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M55_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M55_WAIT;
    @!%p5 bra $L_M55_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m55], 32768;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 7680;
    @%p6 bra $L_M55_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm55_a], [%rd5], 16384, [mbar_m55];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm55_b], [%rd6], 16384, [mbar_m55];
    bra $L_M55_WAIT;
$L_M55_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm55_a], [%rd5], 16384, [mbar_m55], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm55_b], [%rd6], 16384, [mbar_m55], %rd15;

$L_M55_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m55], 0, 10000000;
    @!%p3 bra $L_M55_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm55_a;
    mov.u64 %rd11, sm55_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M55_AFTER;
    @!%p5 bra $L_M55_AFTER;
    @%p6 bra $L_M55_ST_EL;
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm55_a], 16384, %rd15;
    bra $L_M55_ST_END;
$L_M55_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [sm55_a], 16384, %rd15;
$L_M55_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M55_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M55_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M55_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M55_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M55_V8;
$L_M55_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M55_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M55_DONE:
    ret;
}

.visible .entry omega_vectoradd_m56_tma32_512t_t120_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .shared .align 8 .b64 mbar_m56[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 14;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M56_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 15;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    mov.u64 %rd14, smem_m3;
    add.u64 %rd16, %rd14, 32768;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M56_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m56], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M56_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M56_WAIT;
    @!%p5 bra $L_M56_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m56], 65536;
    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 3840;
    @%p6 bra $L_M56_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd14], [%rd5], 32768, [mbar_m56];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd16], [%rd6], 32768, [mbar_m56];
    bra $L_M56_WAIT;
$L_M56_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd14], [%rd5], 32768, [mbar_m56], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%rd16], [%rd6], 32768, [mbar_m56], %rd15;

$L_M56_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m56], 0, 10000000;
    @!%p3 bra $L_M56_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd14, %rd8;
    add.u64 %rd11, %rd16, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+8192];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+8192];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+8192], {%va4,%va5,%va6,%va7};

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+16384];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+16384];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+24576];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+24576];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.shared.v4.b32 [%rd9+16384], {%va0,%va1,%va2,%va3};
    st.shared.v4.b32 [%rd9+24576], {%va4,%va5,%va6,%va7};

    fence.proxy.async.shared::cta;
    bar.sync 0;
    @!%p2 bra $L_M56_AFTER;
    @!%p5 bra $L_M56_AFTER;
    @%p6 bra $L_M56_ST_EL;
    cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%rd14], 32768;
    bra $L_M56_ST_END;
$L_M56_ST_EL:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd2], [%rd14], 32768, %rd15;
$L_M56_ST_END:
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;

$L_M56_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M56_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 14;
    shl.b64 %rd5, %rd5, 10;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M56_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M56_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M56_V8;
$L_M56_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M56_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M56_DONE:
    ret;
}

.visible .entry omega_vectoradd_m57_tma16_stg_256t_t120_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b8 sm57_a[16384];
    .shared .align 128 .b8 sm57_b[16384];
    .shared .align 8   .b64 mbar_m57[1];
    .reg .pred %p<7>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M57_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p6, %rd13, 7680;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra $L_M57_SYNC0;
    elect.sync _|%p5, 0xffffffff;
    @%p5 mbarrier.init.shared::cta.b64 [mbar_m57], 1;
    @%p5 fence.proxy.async.shared::cta;
$L_M57_SYNC0:
    bar.sync 0;
    @!%p2 bra $L_M57_WAIT;
    @!%p5 bra $L_M57_WAIT;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [mbar_m57], 32768;
    @%p6 bra $L_M57_LD_EF;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm57_a], [%rd5], 16384, [mbar_m57];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sm57_b], [%rd6], 16384, [mbar_m57];
    bra $L_M57_WAIT;
$L_M57_LD_EF:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm57_a], [%rd5], 16384, [mbar_m57], %rd15;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm57_b], [%rd6], 16384, [mbar_m57], %rd15;

$L_M57_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [mbar_m57], 0, 10000000;
    @!%p3 bra $L_M57_WAIT;

    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 4;
    mov.u64 %rd9, sm57_a;
    mov.u64 %rd11, sm57_b;
    add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd11, %rd11, %rd8;
    add.u64 %rd12, %rd2, %rd8;

    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+4096];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+4096];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    @%p6 bra $L_M57_ST_EL0;
    st.global.L1::no_allocate.v4.b32 [%rd12], {%va0,%va1,%va2,%va3};
    st.global.L1::no_allocate.v4.b32 [%rd12+4096], {%va4,%va5,%va6,%va7};
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.v4.b32 [%rd12+8192], {%va0,%va1,%va2,%va3};
    st.global.L1::no_allocate.v4.b32 [%rd12+12288], {%va4,%va5,%va6,%va7};
    bra $L_M57_AFTER;
$L_M57_ST_EL0:
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd12], {%va0,%va1,%va2,%va3}, %rd15;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd12+4096], {%va4,%va5,%va6,%va7}, %rd15;
    ld.shared.v4.b32 {%va0,%va1,%va2,%va3}, [%rd9+8192];
    ld.shared.v4.b32 {%vb0,%vb1,%vb2,%vb3}, [%rd11+8192];
    ld.shared.v4.b32 {%va4,%va5,%va6,%va7}, [%rd9+12288];
    ld.shared.v4.b32 {%vb4,%vb5,%vb6,%vb7}, [%rd11+12288];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd12+8192], {%va0,%va1,%va2,%va3}, %rd15;
    st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%rd12+12288], {%va4,%va5,%va6,%va7}, %rd15;

$L_M57_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M57_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M57_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M57_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 256;
    bra $L_M57_V8;
$L_M57_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M57_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M57_DONE:
    ret;
}

.visible .entry omega_vectoradd_m58_v8_512t_t120_efel_sm100a(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u64 param_n
)
.maxntid 512, 1, 1
{
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .b32  %va<8>, %vb<8>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<16>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];

    shr.u64 %rd4, %rd3, 13;
    mov.u32 %r0, %ctaid.x;
    cvt.u64.u32 %rd7, %r0;
    setp.ge.u64 %p1, %rd7, %rd4;
    @%p1 bra $L_M58_AFTER;

    mov.u32 %r1, %tid.x;
    and.b32 %r3, %r0, 1;
    setp.ne.u32 %p0, %r3, 0;
    selp.u64 %rd5, %rd1, %rd0, %p0;
    selp.u64 %rd6, %rd0, %rd1, %p0;

    shl.b64 %rd10, %rd7, 14;
    cvt.u64.u32 %rd8, %r1;
    shl.b64 %rd8, %rd8, 5;
    add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd5, %rd5, %rd10;
    add.u64 %rd6, %rd6, %rd10;
    add.u64 %rd2, %rd2, %rd10;

    sub.u64 %rd13, %rd4, %rd7;
    setp.le.u64 %p5, %rd13, 7680;
    @%p5 bra $L_M58_TAIL;
    ld.global.cs.L2::256B.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5];
    ld.global.cs.L2::256B.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.L1::no_allocate.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    bra $L_M58_AFTER;
$L_M58_TAIL:
    createpolicy.fractional.L2::evict_first.b64 %rd15, 1.0;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd5], %rd15;
    ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd6], %rd15;
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    createpolicy.fractional.L2::evict_last.b64 %rd15, 1.0;
    st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%rd2], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, %rd15;

$L_M58_AFTER:
    mov.u32 %r5, %ctaid.x;
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra $L_M58_DONE;
    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u64 %rd3, [param_n];
    shr.u64 %rd4, %rd3, 4;
    shr.u64 %rd5, %rd3, 13;
    shl.b64 %rd5, %rd5, 9;
    mov.u32 %r6, %tid.x;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd5, %rd6;
$L_M58_V8:
    setp.ge.u64 %p4, %rd7, %rd4;
    @%p4 bra $L_M58_SC;
    shl.b64 %rd8, %rd7, 5;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    add.u64 %rd11, %rd2, %rd8;
    ld.global.v8.b32 {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7}, [%rd9];
    ld.global.v8.b32 {%vb0,%vb1,%vb2,%vb3,%vb4,%vb5,%vb6,%vb7}, [%rd10];
    add.rn.f16x2 %va0, %va0, %vb0;
    add.rn.f16x2 %va1, %va1, %vb1;
    add.rn.f16x2 %va2, %va2, %vb2;
    add.rn.f16x2 %va3, %va3, %vb3;
    add.rn.f16x2 %va4, %va4, %vb4;
    add.rn.f16x2 %va5, %va5, %vb5;
    add.rn.f16x2 %va6, %va6, %vb6;
    add.rn.f16x2 %va7, %va7, %vb7;
    st.global.v8.b32 [%rd11], {%va0,%va1,%va2,%va3,%va4,%va5,%va6,%va7};
    add.u64 %rd7, %rd7, 512;
    bra $L_M58_V8;
$L_M58_SC:
    shl.b64 %rd12, %rd4, 4;
    add.u64 %rd13, %rd12, %rd6;
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra $L_M58_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd9, %rd0, %rd14;
    add.u64 %rd10, %rd1, %rd14;
    add.u64 %rd11, %rd2, %rd14;
    ld.global.nc.b16 %h0, [%rd9];
    ld.global.nc.b16 %h1, [%rd10];
    add.rn.f16 %h2, %h0, %h1;
    st.global.b16 [%rd11], %h2;
$L_M58_DONE:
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
_CU_SET_ATTR = None
_CU_DEV_ATTR = None
_CU_CTX_SET_LIM = None
_STATE = {}


def _load_libcuda():
    global _LIBCUDA, _CU_MOD_LOAD, _CU_MOD_GETFN, _CU_LAUNCH, _CU_OCC, _CU_SET_ATTR, _CU_DEV_ATTR, _CU_CTX_SET_LIM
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

    set_attr = lib.cuFuncSetAttribute
    set_attr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    set_attr.restype = ctypes.c_int

    dev_attr = lib.cuDeviceGetAttribute
    dev_attr.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    dev_attr.restype = ctypes.c_int

    ctx_lim = lib.cuCtxSetLimit
    ctx_lim.argtypes = [
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    ctx_lim.restype = ctypes.c_int

    _LIBCUDA = lib
    _CU_MOD_LOAD = mod_load
    _CU_MOD_GETFN = mod_getfn
    _CU_LAUNCH = launch
    _CU_OCC = occ
    _CU_SET_ATTR = set_attr
    _CU_DEV_ATTR = dev_attr
    _CU_CTX_SET_LIM = ctx_lim


_INIT_MODE = int(os.environ.get("OMEGA_VADD_MODE", "53"))
_INIT_PERSIST_L2 = os.environ.get("OMEGA_VADD_PERSIST_L2", "0") == "1"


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

    mode = _INIT_MODE
    sm_count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    smem_bytes = 0
    block_x = 256
    if use_sm100a:
        align_mask = 31
        if mode == 1:
            vec_name = b"omega_vectoradd_m1_sm100a"
            tile_shift = 12
            grid_cap = sm_count * 6
        elif mode == 2:
            vec_name = b"omega_vectoradd_m2_sm100a"
            tile_shift = 14
            grid_cap = 0
        elif mode == 3:
            vec_name = b"omega_vectoradd_m3_sm100a"
            tile_shift = 15
            grid_cap = 0
            smem_bytes = 65536
        elif mode == 4:
            vec_name = b"omega_vectoradd_tma1_sm100a"
            tile_shift = 12
            grid_cap = 0
        elif mode == 5:
            vec_name = b"omega_vectoradd_tma16_sm100a"
            tile_shift = 13
            grid_cap = 0
        elif mode == 6:
            vec_name = b"omega_vectoradd_tma32_sm100a"
            tile_shift = 14
            grid_cap = 0
            smem_bytes = 65536
        elif mode == 7:
            vec_name = b"omega_vectoradd_tma16_ef_sm100a"
            tile_shift = 13
            grid_cap = 0
        elif mode == 8:
            vec_name = b"omega_vectoradd_ldg256_u2_sm100a"
            tile_shift = 13
            grid_cap = 0
        elif mode == 9:
            vec_name = b"omega_vectoradd_ldg256_u4_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 128
        elif mode == 10:
            vec_name = b"omega_vectoradd_m10_asym_sm100a"
            tile_shift = 12
            grid_cap = 0
        elif mode == 11:
            vec_name = b"omega_vectoradd_m11_k8_na_sm100a"
            tile_shift = 15
            grid_cap = 0
        elif mode == 12:
            vec_name = b"omega_vectoradd_m12_k8_el_sm100a"
            tile_shift = 15
            grid_cap = 0
        elif mode == 13:
            vec_name = b"omega_vectoradd_m13_v4_pipe_sm100a"
            tile_shift = 15
            grid_cap = 0
            align_mask = 15
        elif mode == 14:
            vec_name = b"omega_vectoradd_m14_tma32_asym_sm100a"
            tile_shift = 14
            grid_cap = 0
            smem_bytes = 65536
        elif mode == 15:
            vec_name = b"omega_vectoradd_m15_tma16_2stg_sm100a"
            tile_shift = 17
            grid_cap = 0
            smem_bytes = 98304
        elif mode == 16:
            vec_name = b"omega_vectoradd_m16_tma_stg_sm100a"
            tile_shift = 14
            grid_cap = 0
            smem_bytes = 65536
        elif mode == 17:
            vec_name = b"omega_vectoradd_m17_stagger_sm100a"
            tile_shift = 15
            grid_cap = 0
            align_mask = 15
        elif mode == 18:
            vec_name = b"omega_vectoradd_m18_tail_el_sm100a"
            tile_shift = 15
            grid_cap = 0
        elif mode == 19:
            vec_name = b"omega_vectoradd_m19_k8_l1_el_sm100a"
            tile_shift = 15
            grid_cap = 0
        elif mode == 20:
            vec_name = b"omega_vectoradd_m20_pers_contig_sm100a"
            tile_shift = 12
            grid_cap = sm_count * 8
        elif mode == 21:
            vec_name = b"omega_vectoradd_m21_v4_u1_256t_sm100a"
            tile_shift = 11
            grid_cap = 0
            align_mask = 15
        elif mode == 22:
            vec_name = b"omega_vectoradd_m22_v4_u2_256t_sm100a"
            tile_shift = 12
            grid_cap = 0
            align_mask = 15
        elif mode == 23:
            vec_name = b"omega_vectoradd_m23_v4_u2_ef_sm100a"
            tile_shift = 12
            grid_cap = 0
            align_mask = 15
        elif mode == 24:
            vec_name = b"omega_vectoradd_m24_v4_u4_256t_sm100a"
            tile_shift = 13
            grid_cap = 0
            align_mask = 15
        elif mode == 25:
            vec_name = b"omega_vectoradd_m25_v4_u2_512t_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
            align_mask = 15
        elif mode == 26:
            vec_name = b"omega_vectoradd_m26_v8_512t_ef_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 27:
            vec_name = b"omega_vectoradd_m27_tma32_ef_512t_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 28:
            vec_name = b"omega_vectoradd_m28_tma64_1024t_sm100a"
            tile_shift = 15
            grid_cap = 0
            block_x = 1024
            smem_bytes = 131072
        elif mode == 29:
            vec_name = b"omega_vectoradd_m29_v4_u2_nc_sm100a"
            tile_shift = 12
            grid_cap = 0
            align_mask = 15
        elif mode == 30:
            vec_name = b"omega_vectoradd_m30_v4_u1_128t_sm100a"
            tile_shift = 10
            grid_cap = 0
            block_x = 128
            align_mask = 15
        elif mode == 31:
            vec_name = b"omega_vectoradd_m31_tma32_ef_ef_512t_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 32:
            vec_name = b"omega_vectoradd_m32_tma32_ef_wt_512t_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 33:
            vec_name = b"omega_vectoradd_m33_ldg256_ef_wt_sm100a"
            tile_shift = 12
            grid_cap = 0
        elif mode == 34:
            vec_name = b"omega_vectoradd_m34_tma32_ef_eu_512t_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 35:
            vec_name = b"omega_vectoradd_m35_tma16_ef_512t_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 36:
            vec_name = b"omega_vectoradd_m36_tma32_512t_def_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 37:
            vec_name = b"omega_vectoradd_m37_tma32_tail_ef_sm100a"
            tile_shift = 14
            grid_cap = 0
            smem_bytes = 65536
        elif mode == 38:
            vec_name = b"omega_vectoradd_m38_tma16_512t_def_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 39:
            vec_name = b"omega_vectoradd_m39_v8_512t_tail_ef_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 40:
            vec_name = b"omega_vectoradd_m40_tma16_512t_sleep_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 41:
            vec_name = b"omega_vectoradd_m41_tma16_512t_tail_efel_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 42:
            vec_name = b"omega_vectoradd_m42_tma16_stg_512t_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 43:
            vec_name = b"omega_vectoradd_m43_tma8_256t_sleep_sm100a"
            tile_shift = 12
            grid_cap = 0
        elif mode == 44:
            vec_name = b"omega_vectoradd_m44_tma8_512t_sleep_sm100a"
            tile_shift = 12
            grid_cap = 0
            block_x = 512
        elif mode == 45:
            vec_name = b"omega_vectoradd_m45_tma4_128t_sleep_sm100a"
            tile_shift = 11
            grid_cap = 0
            block_x = 128
        elif mode == 46:
            vec_name = b"omega_vectoradd_m46_tma16_512t_tail_el_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 47:
            vec_name = b"omega_vectoradd_m47_tma16_512t_tail_ef_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 48:
            vec_name = b"omega_vectoradd_m48_tma16x2_pipe_512t_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 49:
            vec_name = b"omega_vectoradd_m49_tma8x2_pipe_512t_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 50:
            vec_name = b"omega_vectoradd_m50_tma16_512t_tail96_efel_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 51:
            vec_name = b"omega_vectoradd_m51_tma16_512t_tail160_efel_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 52:
            vec_name = b"omega_vectoradd_m52_tma16_512t_allef_t112el_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 53:
            vec_name = b"omega_vectoradd_m53_tma16_stg_t120_efel_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 54:
            vec_name = b"omega_vectoradd_m54_tma16_512t_allef_predrain_t120el_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 55:
            vec_name = b"omega_vectoradd_m55_tma16_512t_headcef_t120efel_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        elif mode == 56:
            vec_name = b"omega_vectoradd_m56_tma32_512t_t120_efel_sm100a"
            tile_shift = 14
            grid_cap = 0
            block_x = 512
            smem_bytes = 65536
        elif mode == 57:
            vec_name = b"omega_vectoradd_m57_tma16_stg_256t_t120_efel_sm100a"
            tile_shift = 13
            grid_cap = 0
        elif mode == 58:
            vec_name = b"omega_vectoradd_m58_v8_512t_t120_efel_sm100a"
            tile_shift = 13
            grid_cap = 0
            block_x = 512
        else:
            vec_name = b"omega_vectoradd_f16_sm100a"
            tile_shift = 12
            grid_cap = 0
        sca_name = b"omega_vectoradd_f16_scalar_sm100a"
    else:
        vec_name = b"omega_vectoradd_f16_sm80"
        sca_name = b"omega_vectoradd_f16_scalar_sm80"
        tile_shift = 13
        grid_cap = sm_count * 16
        align_mask = 15

    fn_vec = ctypes.c_void_p()
    fn_sca = ctypes.c_void_p()
    rc = _CU_MOD_GETFN(ctypes.byref(fn_vec), mod, vec_name)
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction({vec_name!r}) failed: {rc}")
    rc = _CU_MOD_GETFN(ctypes.byref(fn_sca), mod, sca_name)
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction({sca_name!r}) failed: {rc}")
    if smem_bytes > 49152:
        rc = _CU_SET_ATTR(fn_vec, 8, smem_bytes)
        if rc != 0:
            raise RuntimeError(f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED) failed: {rc}")
    if _INIT_PERSIST_L2:
        max_p = ctypes.c_int(0)
        if _CU_DEV_ATTR(ctypes.byref(max_p), 108, dev_idx) == 0 and max_p.value > 0:
            _CU_CTX_SET_LIM(6, max_p.value)

    if not use_sm100a:
        bps = ctypes.c_int(4)
        if _CU_OCC(ctypes.byref(bps), fn_vec, 256, 0) != 0 or bps.value < 1:
            bps = ctypes.c_int(4)
        grid_cap = sm_count * int(bps.value) * 4
    sca_cap = sm_count * 16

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
    st = (mod, fn_vec, fn_sca, tile_shift, grid_cap, sca_cap, align_mask, smem_bytes, block_x, arg_a, arg_b, arg_c, arg_n, args_arr)
    _STATE[dev_idx] = st
    return st


_FAST_CALL = None


def _make_fast(st):
    _, fn_vec, fn_sca, tsh, gcap, scap, amask, smem, bx, aa, ab, ac, an, arr = st
    launch = _CU_LAUNCH
    c1 = ctypes.c_uint(1)
    c_bx = ctypes.c_uint(bx)
    c_256 = ctypes.c_uint(256)
    c_smem = ctypes.c_uint(smem)
    c0 = ctypes.c_uint(0)
    if gcap == 0:
        def _fast0(A, B, C, n):
            pa = A.data_ptr()
            pb = B.data_ptr()
            pc = C.data_ptr()
            aa.value = pa
            ab.value = pb
            ac.value = pc
            an.value = n
            if ((pa | pb | pc) & amask) == 0:
                gx = (n >> tsh) or 1
                rc = launch(fn_vec, gx, c1, c1, c_bx, c1, c1, c_smem, None, arr, None)
            else:
                blocks = (n + 255) >> 8
                gx = scap if blocks > scap else blocks
                rc = launch(fn_sca, gx, c1, c1, c_256, c1, c1, c0, None, arr, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel failed: {rc}")
            return C
        return _fast0
    def _fast_cap(A, B, C, n):
        pa = A.data_ptr()
        pb = B.data_ptr()
        pc = C.data_ptr()
        aa.value = pa
        ab.value = pb
        ac.value = pc
        an.value = n
        if ((pa | pb | pc) & amask) == 0:
            ft = n >> tsh
            gx = 1 if ft == 0 else (gcap if ft > gcap else ft)
            rc = launch(fn_vec, gx, c1, c1, c_bx, c1, c1, c_smem, None, arr, None)
        else:
            blocks = (n + 255) >> 8
            gx = scap if blocks > scap else blocks
            rc = launch(fn_sca, gx, c1, c1, c_256, c1, c1, c0, None, arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {rc}")
        return C
    return _fast_cap


def custom_kernel(data: input_t) -> output_t:
    global _FAST_CALL
    A, B, C = data
    n = A.numel()
    if not n:
        return C
    if not (A.is_contiguous() and B.is_contiguous() and C.is_contiguous()):
        torch.add(A, B, out=C)
        return C
    fn = _FAST_CALL
    if fn is not None and A.get_device() == 0:
        return fn(A, B, C, n)
    dev_idx = A.get_device()
    st = _STATE.get(dev_idx)
    if st is None:
        st = _init_device(dev_idx)
        if dev_idx == 0:
            _FAST_CALL = _make_fast(st)
            return _FAST_CALL(A, B, C, n)
    _, fn_vec, fn_sca, tile_shift, grid_cap, sca_cap, align_mask, smem_bytes, block_x, arg_a, arg_b, arg_c, arg_n, args_arr = st
    pa = A.data_ptr()
    pb = B.data_ptr()
    pc = C.data_ptr()
    arg_a.value = pa
    arg_b.value = pb
    arg_c.value = pc
    arg_n.value = n
    if ((pa | pb | pc) & align_mask) == 0:
        ft = n >> tile_shift
        gx = 1 if ft == 0 else (grid_cap if (grid_cap and ft > grid_cap) else ft)
        rc = _CU_LAUNCH(fn_vec, gx, 1, 1, block_x, 1, 1, smem_bytes, None, args_arr, None)
    else:
        blocks = (n + 255) >> 8
        gx = sca_cap if blocks > sca_cap else blocks
        rc = _CU_LAUNCH(fn_sca, gx, 1, 1, 256, 1, 1, 0, None, args_arr, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")
    return C
