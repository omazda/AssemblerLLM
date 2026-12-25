; Gemma 3 1B dense projection, Y = X * transpose(W).
; W is row-major BF16, X and Y are row-major FP32. No alignment required.
OPTION CASEMAP:NONE
INCLUDE blocks.inc

EXTERN cpu_features:PROC, query_topology:PROC, GetLastError:PROC
EXTERN CreateThreadpoolWork:PROC, SubmitThreadpoolWork:PROC
EXTERN WaitForThreadpoolWorkCallbacks:PROC, CloseThreadpoolWork:PROC
PUBLIC linear_f32

; Per-call work state starts with the descriptor. Separate the atomic
; cursor from the read-only arguments by at least one cache line.
L_CHUNK   EQU 36
L_CURSOR  EQU 104

; Test DLL only. Change one scheduling decision at a time without
; repacking the model or altering the accumulation order within a row.
IFDEF TUNE_LINEAR
.data
PUBLIC linear_schedule
linear_schedule DWORD 48, 24, 12, 1310720
ENDIF

.code

; SSE2 reference. Interleave four independent FP32 sums. A BF16 word
; shifted left by 16 is its exact FP32 representation.
scalar_term MACRO accum:req, delta:req
    movzx eax, word ptr [rcx+r10+delta*2]
    shl eax, 16
    movd xmm4, eax
    mulss xmm4, dword ptr [rdx+r10*2+delta*4]
    addss accum, xmm4
ENDM

linear_scalar PROC PRIVATE FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    .endprolog
    mov rbx, rcx
    mov rdx, [rbx+L_X]
    mov r8, [rbx+L_Y]
    mov edi, [rbx+L_N]
    mov r9d, [rbx+L_COLS]
    add r9d, r9d
scalar_vector:
    mov rcx, [rbx+L_MATRIX]
    mov esi, [rbx+L_ROWS]
scalar_row:
    xorps xmm0, xmm0
    xorps xmm1, xmm1
    xorps xmm2, xmm2
    xorps xmm3, xmm3
    xor r10d, r10d
scalar_columns:
    scalar_term xmm0, 0
    scalar_term xmm1, 1
    scalar_term xmm2, 2
    scalar_term xmm3, 3
    add r10, 8
    cmp r10, r9
    jb scalar_columns
    addss xmm0, xmm2
    addss xmm1, xmm3
    addss xmm0, xmm1
    movss dword ptr [r8], xmm0
    add r8, 4
    add rcx, r9
    dec esi
    jnz scalar_row
    lea rdx, [rdx+r9*2]
    dec edi
    jnz scalar_vector
    xor eax, eax
    pop rdi
    pop rsi
    pop rbx
    ret
linear_scalar ENDP

; AVX2 worker stack. Only the low 128 bits of YMM6..15 are nonvolatile.
; The long down-projection uses twelve scratch vectors for partial sums.
PARTIAL    EQU 0A0h
ROWS_LEFT  EQU 220h
REPEAT_X   EQU 224h
TAIL_W     EQU 228h
TAIL_Y     EQU 230h
WORK_FRAME EQU 238h

save_xmm MACRO reg:req, location:req
    vmovaps xmmword ptr [rsp+location], reg
    .savexmm128 reg, location
ENDM

; Expand each weight once for four different vectors. The input vector
; fragment also feeds three independent matrix rows.
apply_three MACRO v0:req, v1:req, v2:req, address:req
    vmovups ymm15, ymmword ptr address
    vfmadd231ps v0, ymm12, ymm15
    vfmadd231ps v1, ymm13, ymm15
    vfmadd231ps v2, ymm14, ymm15
ENDM

; Horizontally sum three vectors and write exactly three adjacent logits.
store_three MACRO a:req, b:req, c:req, lo:req, mid:req, hi:req
    vextractf128 xmm12, a, 1
    vextractf128 xmm13, b, 1
    vextractf128 xmm14, c, 1
    vaddps lo, lo, xmm12
    vaddps mid, mid, xmm13
    vaddps hi, hi, xmm14
    vhaddps lo, lo, mid
    vhaddps hi, hi, hi
    vhaddps lo, lo, hi
    vmovlps qword ptr [rbp], lo
    vextractps dword ptr [rbp+8], lo, 2
    add rbp, r9
ENDM

; PTP_WORK_CALLBACK. RDX points into linear_f32's stack until all work
; completes. R10/R11/R9 contain the W/X/Y row strides in bytes.
linear_worker PROC PRIVATE FRAME
    push rbx
    .pushreg rbx
    push rbp
    .pushreg rbp
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    push r12
    .pushreg r12
    push r13
    .pushreg r13
    push r14
    .pushreg r14
    push r15
    .pushreg r15
    sub rsp, WORK_FRAME
    .allocstack WORK_FRAME
    save_xmm xmm6,  00h
    save_xmm xmm7,  10h
    save_xmm xmm8,  20h
    save_xmm xmm9,  30h
    save_xmm xmm10, 40h
    save_xmm xmm11, 50h
    save_xmm xmm12, 60h
    save_xmm xmm13, 70h
    save_xmm xmm14, 80h
    save_xmm xmm15, 90h
    .endprolog

    mov rbx, rdx
    mov r10d, [rbx+L_COLS]
    add r10d, r10d
    lea r11, [r10+r10]
    mov r9d, [rbx+L_ROWS]
    shl r9d, 2
    lea r8, [r11+r11*2]
claim_rows:
    mov eax, [rbx+L_CHUNK]
    lock xadd [rbx+L_CURSOR], eax
    mov r13d, [rbx+L_ROWS]
    sub r13d, eax
    jbe worker_done
    cmp r13d, [rbx+L_CHUNK]
    cmova r13d, [rbx+L_CHUNK]
    mov r12, [rbx+L_Y]
    lea r12, [r12+rax*4]
    imul rax, r10
    mov rdi, [rbx+L_MATRIX]
    add rdi, rax
    mov rsi, [rbx+L_X]
    mov r14d, [rbx+L_N]
next_batch:
    mov r15, rdi
    mov rbp, r12
    mov [rsp+ROWS_LEFT], r13d
    cmp r14d, 4
    jb single_batch
    cmp r13d, 3
    jb single_batch

triple_rows:
    mov rcx, r15
    mov rdx, rsi
    lea rax, [r15+r10]
    cmp r10d, FF_WIDTH*2
    jne begin_partial
    lea rax, [r15+1152]            ; 6912 columns = 12 groups of 576.
begin_partial:
    FOR reg, <ymm0,ymm1,ymm2,ymm3,ymm4,ymm5,ymm6,ymm7,ymm8,ymm9,ymm10,ymm11>
        vxorps reg, reg, reg
    ENDM
triple_columns:
    vpmovzxwd ymm12, xmmword ptr [rcx]
    vpmovzxwd ymm13, xmmword ptr [rcx+r10]
    vpmovzxwd ymm14, xmmword ptr [rcx+r10*2]
    vpslld ymm12, ymm12, 16
    vpslld ymm13, ymm13, 16
    vpslld ymm14, ymm14, 16
    apply_three ymm0, ymm1, ymm2, [rdx]
    apply_three ymm3, ymm4, ymm5, [rdx+r11]
    apply_three ymm6, ymm7, ymm8, [rdx+r11*2]
    apply_three ymm9, ymm10, ymm11, [rdx+r8]
    add rcx, 16
    add rdx, 32
    cmp rcx, rax
    jb triple_columns

    cmp r10d, FF_WIDTH*2
    jne store_tile
    lea rax, [r15+1152]
    cmp rcx, rax
    je save_partial
    partial_pos = PARTIAL
    FOR reg, <ymm0,ymm1,ymm2,ymm3,ymm4,ymm5,ymm6,ymm7,ymm8,ymm9,ymm10,ymm11>
        vaddps reg, reg, ymmword ptr [rsp+partial_pos]
        partial_pos = partial_pos + 32
    ENDM
    lea rax, [r15+r10]
    cmp rcx, rax
    je store_tile
save_partial:
    partial_pos = PARTIAL
    FOR reg, <ymm0,ymm1,ymm2,ymm3,ymm4,ymm5,ymm6,ymm7,ymm8,ymm9,ymm10,ymm11>
        vmovups ymmword ptr [rsp+partial_pos], reg
        partial_pos = partial_pos + 32
    ENDM
    lea rax, [rcx+1152]
    jmp begin_partial
store_tile:
    store_three ymm0, ymm1, ymm2, xmm0, xmm1, xmm2
    store_three ymm3, ymm4, ymm5, xmm3, xmm4, xmm5
    store_three ymm6, ymm7, ymm8, xmm6, xmm7, xmm8
    store_three ymm9, ymm10, ymm11, xmm9, xmm10, xmm11
    lea rax, [r9*4]
    sub rbp, rax
    add rbp, 12
    lea r15, [rcx+r10*2]
    sub dword ptr [rsp+ROWS_LEFT], 3
    cmp dword ptr [rsp+ROWS_LEFT], 3
    jae triple_rows
    cmp dword ptr [rsp+ROWS_LEFT], 0
    jne leftover_rows
    lea rsi, [rsi+r11*4]
    lea r12, [r12+r9*4]
    sub r14d, 4
    jnz next_batch
    jmp claim_rows

leftover_rows:
    ; One or two rows at the right edge of a four-vector tile.
    mov dword ptr [rsp+REPEAT_X], 4
    jmp begin_singles
single_batch:
    mov dword ptr [rsp+REPEAT_X], 1
begin_singles:
    mov [rsp+TAIL_W], r15
    mov [rsp+TAIL_Y], rbp
single_vector:
    mov r15, [rsp+TAIL_W]
    mov rbp, [rsp+TAIL_Y]
    mov ecx, [rsp+ROWS_LEFT]
single_row:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    xor eax, eax
single_columns:
    vpmovzxwd ymm4, xmmword ptr [r15+rax]
    vpmovzxwd ymm5, xmmword ptr [r15+rax+16]
    vpslld ymm4, ymm4, 16
    vpslld ymm5, ymm5, 16
    vfmadd231ps ymm0, ymm4, ymmword ptr [rsi+rax*2]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rsi+rax*2+32]
    vpmovzxwd ymm4, xmmword ptr [r15+rax+32]
    vpmovzxwd ymm5, xmmword ptr [r15+rax+48]
    vpslld ymm4, ymm4, 16
    vpslld ymm5, ymm5, 16
    vfmadd231ps ymm2, ymm4, ymmword ptr [rsi+rax*2+64]
    vfmadd231ps ymm3, ymm5, ymmword ptr [rsi+rax*2+96]
    add rax, 64
    cmp rax, r10
    jb single_columns
    vaddps ymm0, ymm0, ymm2
    vaddps ymm1, ymm1, ymm3
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 55h
    vaddss xmm0, xmm0, xmm1
    vmovss dword ptr [rbp], xmm0
    add r15, r10
    add rbp, 4
    dec ecx
    jnz single_row
    add rsi, r11
    add r12, r9
    add [rsp+TAIL_Y], r9
    dec r14d
    dec dword ptr [rsp+REPEAT_X]
    jnz single_vector
    test r14d, r14d
    jnz next_batch
    jmp claim_rows

worker_done:
    vmovaps xmm6,  xmmword ptr [rsp+00h]
    vmovaps xmm7,  xmmword ptr [rsp+10h]
    vmovaps xmm8,  xmmword ptr [rsp+20h]
    vmovaps xmm9,  xmmword ptr [rsp+30h]
    vmovaps xmm10, xmmword ptr [rsp+40h]
    vmovaps xmm11, xmmword ptr [rsp+50h]
    vmovaps xmm12, xmmword ptr [rsp+60h]
    vmovaps xmm13, xmmword ptr [rsp+70h]
    vmovaps xmm14, xmmword ptr [rsp+80h]
    vmovaps xmm15, xmmword ptr [rsp+90h]
    vzeroupper
    add rsp, WORK_FRAME
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    ret
linear_worker ENDP

; Validate arithmetic before dispatch. The caller owns mapped buffers and
; must not modify input data until the last worker returns.
linear_range MACRO base_reg:req, size_reg:req, end_reg:req
    cmp base_reg, 10000h
    jb invalid_linear
    mov end_reg, base_reg
    add end_reg, size_reg
    jc invalid_linear
    mov rax, end_reg
    shr rax, 47
    jnz invalid_linear
ENDM

WORK_CTX  EQU 20h
MODE      EQU 90h
WORK_ITEM EQU 98h
TOPOLOGY  EQU 0A0h

; RCX = descriptor (blocks.inc), EDX = 0 auto, 1 scalar SSE2, 2 single
; AVX2, or 3..64 maximum total workers including the caller. EAX = status.
linear_f32 PROC FRAME
    sub rsp, 0D8h
    .allocstack 0D8h
    .endprolog
    cmp edx, 64
    ja invalid_linear
    mov [rsp+MODE], edx
    linear_range rcx, 36, r11
    mov eax, [rcx+L_N]
    dec eax
    cmp eax, SEQ_LIMIT-1
    ja invalid_linear
    mov eax, [rcx+L_ROWS]
    dec eax
    cmp eax, 262144-1
    ja invalid_linear
    mov edx, [rcx+L_COLS]
    cmp edx, Q_WIDTH
    je shape_ready
    cmp edx, H_WIDTH
    je shape_ready
    cmp edx, FF_WIDTH
    jne invalid_linear
shape_ready:
    movdqu xmm0, xmmword ptr [rcx]
    movdqu xmm1, xmmword ptr [rcx+16]
    movdqa xmmword ptr [rsp+WORK_CTX], xmm0
    movdqa xmmword ptr [rsp+WORK_CTX+16], xmm1
    mov [rsp+WORK_CTX+L_COLS], edx
    mov r8, [rcx+L_Y]
    mov r10d, [rcx+L_N]
    mov eax, [rcx+L_ROWS]
    imul r10, rax
    shl r10, 2
    linear_range r8, r10, r9
    mov r10d, [rcx+L_ROWS]
    imul r10, rdx
    add r10, r10
    mov r11, [rcx+L_MATRIX]
    linear_range r11, r10, rdx
    cmp r9, r11
    jbe matrix_clear
    cmp r8, rdx
    jb invalid_linear
matrix_clear:
    mov edx, [rcx+L_COLS]
    mov r10d, [rcx+L_N]
    imul r10, rdx
    shl r10, 2
    mov r11, [rcx+L_X]
    linear_range r11, r10, rdx
    cmp r9, r11
    jbe vector_clear
    cmp r8, rdx
    jb invalid_linear
vector_clear:
    cmp dword ptr [rsp+MODE], 1
    je run_scalar
    call cpu_features
    and eax, 7
    cmp eax, 7
    je choose_workers
    cmp dword ptr [rsp+MODE], 2
    jne run_scalar
    mov eax, 50
    jmp linear_done
run_scalar:
    lea rcx, [rsp+WORK_CTX]
    call linear_scalar
    jmp linear_done

choose_workers:
    mov dword ptr [rsp+WORK_CTX+L_CURSOR], 0
    ; Cover narrow K/V matrices with enough jobs for a 12-core CPU.
    ; Wide down-projection rows need smaller blocks to fit in L2.
IFDEF TUNE_LINEAR
    mov eax, [linear_schedule]
ELSE
    mov eax, 48
ENDIF
    cmp dword ptr [rsp+WORK_CTX+L_ROWS], 512
    ja check_width
IFDEF TUNE_LINEAR
    mov eax, [linear_schedule+4]
ELSE
    mov eax, 24
ENDIF
check_width:
    cmp dword ptr [rsp+WORK_CTX+L_COLS], FF_WIDTH
    jne chunk_ready
IFDEF TUNE_LINEAR
    mov eax, [linear_schedule+8]
ELSE
    mov eax, 12
ENDIF
chunk_ready:
    mov [rsp+WORK_CTX+L_CHUNK], eax
    mov ecx, [rsp+MODE]
    cmp ecx, 2
    je run_local
    mov edx, [rsp+WORK_CTX+L_ROWS]
    cmp edx, eax
    jbe run_local
    mov eax, [rsp+WORK_CTX+L_N]
    imul rax, rdx
    mov edx, [rsp+WORK_CTX+L_COLS]
    imul rax, rdx
IFDEF TUNE_LINEAR
    mov edx, [linear_schedule+12]
    cmp rax, rdx
ELSE
IFDEF OLD_LINEAR
    cmp rax, 1310720
ELSE
    ; Include the 256-by-1152 single-token K/V projections. Below this
    ; threshold the caller handles the entire matrix without submitting work.
    cmp rax, 262144
ENDIF
ENDIF
    jb run_local
    test ecx, ecx
    jnz cap_workers
    lea rcx, [rsp+TOPOLOGY]
    call query_topology
    test eax, eax
    jnz run_local
    mov ecx, 8
    cmp dword ptr [rsp+WORK_CTX+L_N], 4
    jb cap_cores
    mov ecx, 12
cap_cores:
    cmp ecx, [rsp+TOPOLOGY+8]
    cmova ecx, [rsp+TOPOLOGY+8]
cap_workers:
    mov eax, [rsp+WORK_CTX+L_ROWS]
    dec eax
    xor edx, edx
    div dword ptr [rsp+WORK_CTX+L_CHUNK]
    dec ecx
    cmp eax, ecx
    cmova eax, ecx
    test eax, eax
    jz run_local
    mov [rsp+MODE], eax
    lea rcx, linear_worker
    lea rdx, [rsp+WORK_CTX]
    xor r8d, r8d
    call CreateThreadpoolWork
    test rax, rax
    jz pool_error
    mov [rsp+WORK_ITEM], rax
submit_worker:
    mov rcx, [rsp+WORK_ITEM]
    call SubmitThreadpoolWork
    dec dword ptr [rsp+MODE]
    jnz submit_worker
    lea rdx, [rsp+WORK_CTX]
    call linear_worker
    mov rcx, [rsp+WORK_ITEM]
    xor edx, edx
    call WaitForThreadpoolWorkCallbacks
    mov rcx, [rsp+WORK_ITEM]
    call CloseThreadpoolWork
    xor eax, eax
    jmp linear_done
run_local:
    lea rdx, [rsp+WORK_CTX]
    call linear_worker
    xor eax, eax
    jmp linear_done
pool_error:
    call GetLastError
    test eax, eax
    jnz linear_done
    mov eax, 8
    jmp linear_done
invalid_linear:
    mov eax, 87
linear_done:
    add rsp, 0D8h
    ret
linear_f32 ENDP

END
