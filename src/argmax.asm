; Greedy selection for a contiguous FP32 vocabulary row. Integer SSE2
; comparisons also preserve subnormal ordering under MXCSR DAZ/FTZ and
; reject signaling NaNs without raising a floating-point exception.
OPTION CASEMAP:NONE
PUBLIC greedy_pick

.const
ALIGN 16
max_finite DWORD 4 DUP (07F7FFFFFh)

.code
; RCX = logits, EDX = count, R8 = writable DWORD index, separate from input.
; EAX = 0 on success, 87 on invalid arguments, 13 on any nonfinite value.
; Caller supplies stable, mapped buffers. No output until selection succeeds.
greedy_pick PROC
    dec edx
    cmp edx, 262144-1
    ja bad_args
    inc edx
    cmp rcx, 10000h
    jb bad_args
    cmp r8, 10000h
    jb bad_args
    lea r9, [rcx+rdx*4]
    cmp r9, rcx
    jb bad_args
    lea r10, [r8+4]
    cmp r10, r8
    jb bad_args
    mov rax, r9
    or rax, r10
    shr rax, 47
    jnz bad_args
    cmp r8, r9
    jae ranges_ok
    cmp rcx, r10
    jb bad_args

ranges_ok:
    mov r11d, 80000000h         ; INT_MIN is below every finite sort key.
    xor r10d, r10d
    mov r9d, edx
    and r9d, -4
    jz max_tail
    movd xmm0, r11d
    pshufd xmm0, xmm0, 0
    pxor xmm1, xmm1
    pcmpeqd xmm5, xmm5
    psrld xmm5, 1

    ; A finite float's signed key is +/- the bits of its magnitude.
    ; Both zeros map to 0. XMM0 keeps four maxima, XMM1 accumulates errors.
max_group:
    movdqu xmm2, xmmword ptr [rcx+r10*4]
    movdqa xmm3, xmm2
    psrad xmm3, 31
    pand xmm2, xmm5
    movdqa xmm4, xmm2
    pcmpgtd xmm4, xmmword ptr [max_finite]
    por xmm1, xmm4
    pxor xmm2, xmm3
    psubd xmm2, xmm3
    movdqa xmm4, xmm2
    pcmpgtd xmm4, xmm0
    pand xmm2, xmm4
    pandn xmm4, xmm0
    por xmm2, xmm4
    movdqa xmm0, xmm2
    add r10d, 4
    cmp r10d, r9d
    jb max_group
    movmskps eax, xmm1
    test eax, eax
    jnz bad_data
    movd r11d, xmm0
    REPEAT 3
        psrldq xmm0, 4
        movd eax, xmm0
        cmp eax, r11d
        cmovg r11d, eax
    ENDM
    cmp r10d, edx
    je key_ready
max_tail:
    mov eax, [rcx+r10*4]
    mov r9d, eax
    and eax, 7FFFFFFFh
    cmp eax, 7F800000h
    jae bad_data
    test r9d, r9d
    jns key_positive
    neg eax
key_positive:
    cmp eax, r11d
    cmovg r11d, eax
    inc r10d
    cmp r10d, edx
    jb max_tail

    ; Recover the winning bit pattern. Ignore the sign only for zero.
    ; A second, ordered scan makes ties independent of the SIMD lane.
key_ready:
    mov r10d, -1
    test r11d, r11d
    jg find_first
    jz match_zero
    neg r11d
    or r11d, 80000000h
    jmp find_first
match_zero:
    shr r10d, 1
find_first:
    xor eax, eax
    cmp edx, 4
    jb find_tail
    movd xmm0, r11d
    pshufd xmm0, xmm0, 0
    movd xmm1, r10d
    pshufd xmm1, xmm1, 0
find_group:
    movdqu xmm2, xmmword ptr [rcx+rax*4]
    pand xmm2, xmm1
    pcmpeqd xmm2, xmm0
    movmskps r9d, xmm2
    test r9d, r9d
    jnz found_group
    add eax, 4
    lea r9d, [rax+4]
    cmp r9d, edx
    jbe find_group
find_tail:
    cmp eax, edx
    jae bad_data
    mov r9d, [rcx+rax*4]
    and r9d, r10d
    cmp r9d, r11d
    je commit_index
    inc eax
    jmp find_tail
found_group:
    bsf r9d, r9d
    add eax, r9d
commit_index:
    mov [r8], eax
    xor eax, eax
    ret
bad_data:
    mov eax, 13
    ret
bad_args:
    mov eax, 87
    ret
greedy_pick ENDP

END
