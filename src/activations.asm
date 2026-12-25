; Gemma 3 CPU primitives. SSE2, unaligned buffers, caller's default MXCSR.
; The fused AVX2 gate also uses a bounded Windows thread pool.
OPTION CASEMAP:NONE
PUBLIC rms_norm, gelu_tanh, softmax_f32
PUBLIC gate_avx2
EXTERN CreateThreadpoolWork:PROC, SubmitThreadpoolWork:PROC
EXTERN WaitForThreadpoolWorkCallbacks:PROC, CloseThreadpoolWork:PROC

MAX_SEQ EQU 32768
FF_DIM  EQU 6912

.const
ALIGN 16
ones         REAL4 8 DUP (1.0)
half         REAL4 8 DUP (0.5)
sign_bits    DWORD 8 DUP (80000000h)
absolute     DWORD 8 DUP (7FFFFFFFh)
minus_inf    DWORD 8 DUP (0FF800000h)
gelu_cap     REAL4 8 DUP (11.0)
cubic        REAL4 8 DUP (0.044715)
neg_scale    REAL4 8 DUP (-1.595769121605731)  ; -2 * sqrt(2/pi)
exp_floor    REAL4 8 DUP (-104.0)
log2_e       REAL4 8 DUP (1.4426950408889634)
ln2_hi       REAL4 8 DUP (0.693359375)
ln2_correction REAL4 8 DUP (0.00021219444005471377)
exp_bias     DWORD 8 DUP (159)                 ; 127 + 32
down_32      DWORD 8 DUP (2F800000h)           ; 2^-32
factor3      REAL4 8 DUP (0.16666666666666667)
factor4      REAL4 8 DUP (0.04166666666666667)
factor5      REAL4 8 DUP (0.008333333333333333)
factor6      REAL4 8 DUP (0.001388888888888889)
factor7      REAL4 8 DUP (0.0001984126984126984)
unit_f64     REAL8 1.0
epsilon_f64  REAL8 0.000001

; XMM0 = four nonpositive arguments -> exp(x). Clobbers XMM1, XMM2.
; x = k*ln(2) + r with |r| <= ln(2)/2. The split constant avoids
; cancellation. Split 2^k so even k=-150 has a normal intermediate.
exp_negative MACRO
    maxps xmm0, xmmword ptr exp_floor
    movaps xmm1, xmm0
    mulps xmm1, xmmword ptr log2_e
    cvtps2dq xmm1, xmm1
    cvtdq2ps xmm2, xmm1
    mulps xmm2, xmmword ptr ln2_hi
    subps xmm0, xmm2
    cvtdq2ps xmm2, xmm1
    mulps xmm2, xmmword ptr ln2_correction
    addps xmm0, xmm2
    paddd xmm1, xmmword ptr exp_bias
    pslld xmm1, 23

    ; 1 + r + r^2 * (1/2! + r/3! + ... + r^5/7!)
    movaps xmm2, xmmword ptr factor7
    mulps xmm2, xmm0
    addps xmm2, xmmword ptr factor6
    mulps xmm2, xmm0
    addps xmm2, xmmword ptr factor5
    mulps xmm2, xmm0
    addps xmm2, xmmword ptr factor4
    mulps xmm2, xmm0
    addps xmm2, xmmword ptr factor3
    mulps xmm2, xmm0
    addps xmm2, xmmword ptr half
    mulps xmm2, xmm0
    mulps xmm2, xmm0
    addps xmm0, xmm2
    addps xmm0, xmmword ptr ones
    mulps xmm0, xmm1
    mulps xmm0, xmmword ptr down_32
ENDM

.code

; RCX = BF16 weights, RDX = FP32 input, R8 = FP32 output (may equal input).
; R9D = width (256 or 1152), [RSP+40] = row count. The Q projection
; has four independently normalized rows of width 256 per token.
rms_norm PROC
    mov eax, 87
    test rcx, rcx
    jz rms_return
    test rdx, rdx
    jz rms_return
    test r8, r8
    jz rms_return
    mov r11d, [rsp+28h]
    test r11d, r11d
    jz rms_return
    cmp r9d, 256
    jne rms_hidden
    cmp r11d, 4*MAX_SEQ
    ja rms_return
    jmp width_valid
rms_hidden:
    cmp r9d, 1152
    jne rms_return
    cmp r11d, MAX_SEQ
    ja rms_return
width_valid:
    cvtsi2sd xmm5, r9d
    shl r9d, 1                      ; row width in BF16 bytes
rms_row:
    ; Squaring and accumulating in FP64 keeps even FLT_MAX inputs finite.
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    xor r10d, r10d
square_loop:
    cvtps2pd xmm2, qword ptr [rdx+r10*2]
    cvtps2pd xmm3, qword ptr [rdx+r10*2+8]
    mulpd xmm2, xmm2
    mulpd xmm3, xmm3
    addpd xmm0, xmm2
    addpd xmm1, xmm3
    add r10, 8
    cmp r10, r9
    jb square_loop
    addpd xmm0, xmm1
    movhlps xmm1, xmm0
    addsd xmm0, xmm1
    divsd xmm0, xmm5
    addsd xmm0, epsilon_f64
    sqrtsd xmm0, xmm0
    movsd xmm4, unit_f64
    divsd xmm4, xmm0
    cvtsd2ss xmm4, xmm4
    shufps xmm4, xmm4, 0

    xor r10d, r10d
scale_loop:
    ; Interleave zero low halves with the high halves stored in BF16.
    movdqu xmm2, xmmword ptr [rcx+r10]
    pxor xmm0, xmm0
    pxor xmm1, xmm1
    punpcklwd xmm0, xmm2
    punpckhwd xmm1, xmm2
    addps xmm0, xmmword ptr ones
    addps xmm1, xmmword ptr ones
    movups xmm2, xmmword ptr [rdx+r10*2]
    movups xmm3, xmmword ptr [rdx+r10*2+16]
    mulps xmm2, xmm4
    mulps xmm3, xmm4
    mulps xmm2, xmm0
    mulps xmm3, xmm1
    movups xmmword ptr [r8+r10*2], xmm2
    movups xmmword ptr [r8+r10*2+16], xmm3
    add r10, 16
    cmp r10, r9
    jb scale_loop
    lea rdx, [rdx+r9*2]
    lea r8, [r8+r9*2]
    dec r11d
    jnz rms_row
    xor eax, eax
rms_return:
    ret
rms_norm ENDP

; RCX = in-place FP32 values, RDX = element count. For a = |u|,
; tanh(a) = 1 - 2*exp(-2a)/(1+exp(-2a)). Clamp only the cubic's input
; once tanh rounds to one. Keep the original x as the final multiplier.
gelu_tanh PROC
    mov eax, 87
    test rcx, rcx
    jz gelu_return
    test rdx, rdx
    jz gelu_return
    cmp rdx, MAX_SEQ*FF_DIM
    ja gelu_return
gelu_loop:
    cmp edx, 4
    jb gelu_tail
    movups xmm4, xmmword ptr [rcx]
    jmp gelu_calc
gelu_tail:
    movss xmm4, dword ptr [rcx]
gelu_calc:
    movaps xmm0, xmm4
    andps xmm0, xmmword ptr absolute
    minps xmm0, xmmword ptr gelu_cap
    movaps xmm1, xmm0
    mulps xmm1, xmm0
    mulps xmm1, xmm0
    mulps xmm1, xmmword ptr cubic
    addps xmm0, xmm1
    mulps xmm0, xmmword ptr neg_scale
    exp_negative
    movaps xmm1, xmm0
    addps xmm1, xmmword ptr ones
    addps xmm0, xmm0
    divps xmm0, xmm1
    movaps xmm1, xmmword ptr ones
    subps xmm1, xmm0
    movaps xmm2, xmm4
    andps xmm2, xmmword ptr sign_bits
    xorps xmm1, xmm2
    addps xmm1, xmmword ptr ones
    mulps xmm1, xmmword ptr half
    mulps xmm1, xmm4
    cmp edx, 4
    jb gelu_store_one
    movups xmmword ptr [rcx], xmm1
    add rcx, 16
    sub edx, 4
    jnz gelu_loop
    jmp gelu_success
gelu_store_one:
    movss dword ptr [rcx], xmm1
    add rcx, 4
    dec edx
    jnz gelu_tail
gelu_success:
    xor eax, eax
gelu_return:
    ret
gelu_tanh ENDP

; AVX2: retain the exact SSE2 operation order, including separate rounding
; in the polynomial. Multiply by up before storing the gate. A feedforward
; row is always divisible by eight, including the last chunk.
GATE_CHUNK EQU 8192
gate_worker PROC PRIVATE
    mov rcx, [rdx]
    mov r8, [rdx+8]
    mov r9d, [rdx+16]
gate_claim:
    mov eax, GATE_CHUNK
    lock xadd [rdx+80], eax
    cmp eax, r9d
    jae gate_done
    lea r10d, [rax+GATE_CHUNK]
    cmp r10d, r9d
    cmova r10d, r9d
    ALIGN 16
gate_loop:
    vmovups ymm4, [rcx+rax*4]
    vandps ymm0, ymm4, ymmword ptr absolute
    vminps ymm0, ymm0, ymmword ptr gelu_cap
    vmulps ymm1, ymm0, ymm0
    vmulps ymm1, ymm1, ymm0
    vmulps ymm1, ymm1, ymmword ptr cubic
    vaddps ymm0, ymm0, ymm1
    vmulps ymm0, ymm0, ymmword ptr neg_scale
    vmaxps ymm0, ymm0, ymmword ptr exp_floor
    vmulps ymm1, ymm0, ymmword ptr log2_e
    vcvtps2dq ymm1, ymm1
    vcvtdq2ps ymm2, ymm1
    vmulps ymm3, ymm2, ymmword ptr ln2_hi
    vsubps ymm0, ymm0, ymm3
    vmulps ymm2, ymm2, ymmword ptr ln2_correction
    vaddps ymm0, ymm0, ymm2
    vpaddd ymm1, ymm1, ymmword ptr exp_bias
    vpslld ymm1, ymm1, 23
    vmovups ymm2, ymmword ptr factor7
    FOR factor, <factor6,factor5,factor4,factor3,half>
        vmulps ymm2, ymm2, ymm0
        vaddps ymm2, ymm2, ymmword ptr factor
    ENDM
    vmulps ymm2, ymm2, ymm0
    vmulps ymm2, ymm2, ymm0
    vaddps ymm0, ymm0, ymm2
    vmovups ymm5, ymmword ptr ones
    vaddps ymm0, ymm0, ymm5
    vmulps ymm0, ymm0, ymm1
    vmulps ymm0, ymm0, ymmword ptr down_32
    vaddps ymm1, ymm0, ymm5
    vaddps ymm0, ymm0, ymm0
    vdivps ymm0, ymm0, ymm1
    vsubps ymm1, ymm5, ymm0
    vandps ymm2, ymm4, ymmword ptr sign_bits
    vxorps ymm1, ymm1, ymm2
    vaddps ymm1, ymm1, ymm5
    vmulps ymm1, ymm1, ymmword ptr half
    vmulps ymm1, ymm1, ymm4
    vmulps ymm1, ymm1, ymmword ptr [r8+rax*4]
    vmovups [rcx+rax*4], ymm1
    add eax, 8
    cmp eax, r10d
    jb gate_loop
    jmp gate_claim
gate_done:
    vzeroupper
    ret
gate_worker ENDP

; Internal. RCX=gate, EDX=elements, R8=up, R9D=AVX2 mode (2..64).
gate_avx2 PROC FRAME
    sub rsp, 88h
    .allocstack 88h
    .endprolog
    mov eax, 87
    test rcx, rcx
    jz gate_return
    test r8, r8
    jz gate_return
    test edx, 7
    jnz gate_return
    lea r10d, [rdx-1]
    cmp r10d, 128*FF_DIM
    jae gate_return
    cmp r9d, 64
    ja gate_return
    mov [rsp+20h], rcx
    mov [rsp+28h], r8
    mov [rsp+30h], edx
    mov dword ptr [rsp+70h], 0
    cmp r9d, 2
    jbe gate_local
    ; Reserve at least four chunks per worker on short inputs.
    shr edx, 15
    cmp edx, r9d
    cmova edx, r9d
    cmp edx, 2
    jb gate_local
    dec edx
    mov [rsp+38h], edx
    lea rcx, gate_worker
    lea rdx, [rsp+20h]
    xor r8d, r8d
    call CreateThreadpoolWork
    test rax, rax
    jz gate_local
    mov [rsp+40h], rax
gate_submit:
    mov rcx, [rsp+40h]
    call SubmitThreadpoolWork
    dec dword ptr [rsp+38h]
    jnz gate_submit
    lea rdx, [rsp+20h]
    call gate_worker
    mov rcx, [rsp+40h]
    xor edx, edx
    call WaitForThreadpoolWorkCallbacks
    mov rcx, [rsp+40h]
    call CloseThreadpoolWork
    jmp gate_success
gate_local:
    lea rdx, [rsp+20h]
    call gate_worker
gate_success:
    xor eax, eax
gate_return:
    add rsp, 88h
    ret
gate_avx2 ENDP

; RCX = one in-place FP32 score vector, EDX = count. Compute max first,
; accumulate the exponentials in FP64, then broadcast the reciprocal sum.
softmax_f32 PROC
    mov eax, 87
    test rcx, rcx
    jz softmax_return
    test edx, edx
    jz softmax_return
    cmp edx, MAX_SEQ
    ja softmax_return
    mov r8d, edx
    and r8d, -4
    xor eax, eax
    movss xmm4, dword ptr [rcx]
    shufps xmm4, xmm4, 0
    test r8d, r8d
    jz max_tail
max_loop:
    movups xmm0, xmmword ptr [rcx+rax*4]
    maxps xmm4, xmm0
    add eax, 4
    cmp eax, r8d
    jb max_loop
    movhlps xmm0, xmm4
    maxps xmm4, xmm0
    movaps xmm0, xmm4
    shufps xmm0, xmm0, 55h
    maxss xmm4, xmm0
max_tail:
    cmp eax, edx
    jae max_ready
    maxss xmm4, dword ptr [rcx+rax*4]
    inc eax
    jmp max_tail
max_ready:
    shufps xmm4, xmm4, 0
    ; When max >= 0, values below -104 already contribute zero. Clip
    ; before subtraction so that -FLT_MAX - FLT_MAX does not overflow.
    movaps xmm3, xmm4
    psrad xmm3, 31
    andps xmm3, xmmword ptr minus_inf
    minps xmm3, xmmword ptr exp_floor
    xorpd xmm5, xmm5
    xor eax, eax
exp_loop:
    cmp eax, r8d
    jae exp_tail
    movups xmm0, xmmword ptr [rcx+rax*4]
    jmp exp_calc
exp_tail:
    movss xmm0, dword ptr [rcx+rax*4]
    shufps xmm0, xmm0, 0
exp_calc:
    maxps xmm0, xmm3
    subps xmm0, xmm4
    exp_negative
    cmp eax, r8d
    jae exp_store_one
    movups xmmword ptr [rcx+rax*4], xmm0
    cvtps2pd xmm1, xmm0
    movhlps xmm0, xmm0
    cvtps2pd xmm0, xmm0
    addpd xmm0, xmm1
    addpd xmm5, xmm0
    add eax, 4
    cmp eax, edx
    jb exp_loop
    jmp sum_ready
exp_store_one:
    movss dword ptr [rcx+rax*4], xmm0
    cvtss2sd xmm0, xmm0
    addsd xmm5, xmm0
    inc eax
    cmp eax, edx
    jb exp_tail
sum_ready:
    movhlps xmm1, xmm5
    addsd xmm5, xmm1
    movsd xmm4, unit_f64
    divsd xmm4, xmm5
    cvtsd2ss xmm4, xmm4
    shufps xmm4, xmm4, 0
    xor eax, eax
    test r8d, r8d
    jz norm_tail
norm_loop:
    movups xmm0, xmmword ptr [rcx+rax*4]
    mulps xmm0, xmm4
    movups xmmword ptr [rcx+rax*4], xmm0
    add eax, 4
    cmp eax, r8d
    jb norm_loop
norm_tail:
    cmp eax, edx
    jae softmax_success
    movss xmm0, dword ptr [rcx+rax*4]
    mulss xmm0, xmm4
    movss dword ptr [rcx+rax*4], xmm0
    inc eax
    jmp norm_tail
softmax_success:
    xor eax, eax
softmax_return:
    ret
softmax_f32 ENDP
END
