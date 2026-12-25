; Gemma 3 1B output projection with the shared BF16 embedding matrix.
; Both leaf routines use the same Win64 ABI and only volatile registers.
; RCX = first row, RDX = normalized FP32 vector of 1152 elements,
; R8 = FP32 logits (one per row), R9D = unsigned row count. EAX returns 0.
; Buffers may be unaligned. Caller validates their sizes and keeps output
; disjoint from both inputs. Zero rows accesses no memory.
OPTION CASEMAP:NONE

PUBLIC gemma_project_rows, gemma_project_scalar

ROW_BYTES EQU 1152 * 2

.code

; Requires AVX2 + FMA with OS support for YMM state. Each BF16 word is
; the upper half of its exact FP32 representation. R10 counts BF16 bytes,
; so twice R10 is the corresponding byte offset in the FP32 vector.
gemma_project_rows PROC
    test r9d, r9d
    jz vector_done
    ALIGN 16
vector_row:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    xor r10d, r10d

    ; 36 iterations of 32 columns. Four independent accumulation chains.
vector_columns:
    vpmovzxwd ymm4, xmmword ptr [rcx+r10]
    vpmovzxwd ymm5, xmmword ptr [rcx+r10+16]
    vpslld ymm4, ymm4, 16
    vpslld ymm5, ymm5, 16
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx+r10*2]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rdx+r10*2+32]
    vpmovzxwd ymm4, xmmword ptr [rcx+r10+32]
    vpmovzxwd ymm5, xmmword ptr [rcx+r10+48]
    vpslld ymm4, ymm4, 16
    vpslld ymm5, ymm5, 16
    vfmadd231ps ymm2, ymm4, ymmword ptr [rdx+r10*2+64]
    vfmadd231ps ymm3, ymm5, ymmword ptr [rdx+r10*2+96]
    add r10, 64
    cmp r10, ROW_BYTES
    jb vector_columns

    ; Reduce four vectors, then fold the eight remaining lanes to one.
    vaddps ymm0, ymm0, ymm2
    vaddps ymm1, ymm1, ymm3
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 55h
    vaddss xmm0, xmm0, xmm1
    vmovss dword ptr [r8], xmm0
    add rcx, ROW_BYTES
    add r8, 4
    dec r9d
    jnz vector_row
vector_done:
    vzeroupper
    xor eax, eax
    ret
gemma_project_rows ENDP

; SSE2 reference: accumulate from left to right with separate mul and add.
; Different reduction order and rounding can change low bits vs. FMA.
gemma_project_scalar PROC
    test r9d, r9d
    jz scalar_done
scalar_row:
    xorps xmm0, xmm0
    xor r10d, r10d
scalar_column:
    movzx eax, word ptr [rcx+r10]
    shl eax, 16
    movd xmm1, eax
    mulss xmm1, dword ptr [rdx+r10*2]
    addss xmm0, xmm1
    add r10, 2
    cmp r10, ROW_BYTES
    jb scalar_column
    movss dword ptr [r8], xmm0
    add rcx, ROW_BYTES
    add r8, 4
    dec r9d
    jnz scalar_row
scalar_done:
    xor eax, eax
    ret
gemma_project_scalar ENDP

END
