; Causal grouped-query attention. One 256-element K,V per position,
; shared by four 256-element queries. Only the visible scores are stored.
OPTION CASEMAP:NONE
IFDEF SERIAL_ATTN
    IFNDEF STAGE7_BASELINE
        STAGE7_BASELINE EQU 1
    ENDIF
ENDIF
INCLUDE blocks.inc
EXTERN cpu_features:PROC, softmax_f32:PROC
PUBLIC attention_f32, attention_suffix

IFNDEF STAGE7_BASELINE
EXTERN alloc_pages:PROC, free_pages:PROC
EXTERN CreateThreadpoolWork:PROC, SubmitThreadpoolWork:PROC
EXTERN WaitForThreadpoolWorkCallbacks:PROC, CloseThreadpoolWork:PROC
MIN_PAIRS EQU 16384
ENDIF

.const
scale real4 0.0625                    ; 1/sqrt(query_pre_attn_scalar)

.code
; RCX = one head of Q, RDX = first visible K, R8 = scratch, R9D = count.
dot_sse PROC PRIVATE
dot_row:
    xorps xmm0, xmm0
    xorps xmm1, xmm1
    xor r10d, r10d
dot_col:
    movups xmm2, [rcx+r10]
    movups xmm3, [rdx+r10]
    movups xmm4, [rcx+r10+16]
    movups xmm5, [rdx+r10+16]
    mulps xmm2, xmm3
    mulps xmm4, xmm5
    addps xmm0, xmm2
    addps xmm1, xmm4
    add r10d, 32
    cmp r10d, HEAD_SIZE*4
    jb dot_col
    addps xmm0, xmm1
    movhlps xmm1, xmm0
    addps xmm0, xmm1
    movaps xmm1, xmm0
    shufps xmm1, xmm1, 55h
    addss xmm0, xmm1
    mulss xmm0, scale
    movss dword ptr [r8], xmm0
    add r8, 4
    add rdx, HEAD_SIZE*4
    dec r9d
    jnz dot_row
    ret
dot_sse ENDP

dot_avx PROC PRIVATE
avx_row:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    xor r10d, r10d
avx_col:
    vmovups ymm4, [rcx+r10]
    vmovups ymm5, [rcx+r10+32]
    vfmadd231ps ymm0, ymm4, [rdx+r10]
    vfmadd231ps ymm1, ymm5, [rdx+r10+32]
    vmovups ymm4, [rcx+r10+64]
    vmovups ymm5, [rcx+r10+96]
    vfmadd231ps ymm2, ymm4, [rdx+r10+64]
    vfmadd231ps ymm3, ymm5, [rdx+r10+96]
    add r10d, 128
    cmp r10d, HEAD_SIZE*4
    jb avx_col
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 55h
    vaddss xmm0, xmm0, xmm1
    vmulss xmm0, xmm0, scale
    vmovss dword ptr [r8], xmm0
    add r8, 4
    add rdx, HEAD_SIZE*4
    dec r9d
    jnz avx_row
    vzeroupper
    ret
dot_avx ENDP

; RCX = destination (old Q), RDX = first visible V, R8 = probabilities,
; R9D = count. Accumulate the 1 KiB output in place, consuming V linearly.
sum_sse PROC PRIVATE
    xorps xmm0, xmm0
    xor r10d, r10d
clear_sse:
    movups [rcx+r10], xmm0
    add r10d, 16
    cmp r10d, HEAD_SIZE*4
    jb clear_sse
sum_row:
    movss xmm0, dword ptr [r8]
    shufps xmm0, xmm0, 0
    xor r10d, r10d
sum_col:
    movups xmm1, [rdx+r10]
    movups xmm2, [rcx+r10]
    mulps xmm1, xmm0
    addps xmm2, xmm1
    movups [rcx+r10], xmm2
    add r10d, 16
    cmp r10d, HEAD_SIZE*4
    jb sum_col
    add r8, 4
    add rdx, HEAD_SIZE*4
    dec r9d
    jnz sum_row
    ret
sum_sse ENDP

sum_avx PROC PRIVATE
    vxorps ymm0, ymm0, ymm0
    xor r10d, r10d
clear_avx:
    vmovups [rcx+r10], ymm0
    add r10d, 32
    cmp r10d, HEAD_SIZE*4
    jb clear_avx
sum_avx_row:
    vbroadcastss ymm0, dword ptr [r8]
    xor r10d, r10d
sum_avx_col:
    vmovups ymm1, [rcx+r10]
    vmovups ymm2, [rcx+r10+32]
    vmovups ymm3, [rcx+r10+64]
    vmovups ymm4, [rcx+r10+96]
    vfmadd231ps ymm1, ymm0, [rdx+r10]
    vfmadd231ps ymm2, ymm0, [rdx+r10+32]
    vfmadd231ps ymm3, ymm0, [rdx+r10+64]
    vfmadd231ps ymm4, ymm0, [rdx+r10+96]
    vmovups [rcx+r10], ymm1
    vmovups [rcx+r10+32], ymm2
    vmovups [rcx+r10+64], ymm3
    vmovups [rcx+r10+96], ymm4
    add r10d, 128
    cmp r10d, HEAD_SIZE*4
    jb sum_avx_col
    add r8, 4
    add rdx, HEAD_SIZE*4
    dec r9d
    jnz sum_avx_row
    vzeroupper
    ret
sum_avx ENDP

; RCX = A_* descriptor. All four buffers must be disjoint.
; A_WINDOW = 0 for full attention, 512 for sliding attention.
attention_f32 PROC
    xor edx, edx
    jmp attention_suffix
attention_f32 ENDP

; EDX = absolute position of Q row 0. A_N counts all keys including past.
; Q contains exactly A_N - EDX new rows. K and V start at position zero.
attention_suffix PROC FRAME
    push rbx
    .pushreg rbx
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
    sub rsp, 30h
    .allocstack 30h
    .endprolog
    mov eax, 87
    test rcx, rcx
    jz att_return
    mov rbx, rcx
    cmp edx, [rbx+A_N]
    jae att_return
    lea edi, [rdx+1]
    mov rsi, [rbx+A_QUERY]
    test rsi, rsi
    jz att_return
    cmp qword ptr [rbx+A_KEY], 0
    je att_return
    cmp qword ptr [rbx+A_VALUE], 0
    je att_return
    cmp qword ptr [rbx+A_SCORES], 0
    je att_return
    mov edx, [rbx+A_N]
    dec edx
    cmp edx, SEQ_LIMIT
    jae att_return
    mov edx, [rbx+A_WINDOW]
    test edx, edx
    jz att_mode
    cmp edx, LOCAL_WINDOW
    jne att_return
att_mode:
    cmp dword ptr [rbx+A_MODE], 64
    ja att_return
    lea r14, dot_sse
    lea r15, sum_sse
    cmp dword ptr [rbx+A_MODE], 1
    je att_start
    call cpu_features
    and eax, 7
    cmp eax, 7
    je att_fast
    mov eax, 50
    cmp dword ptr [rbx+A_MODE], 2
    je att_return
    jmp att_start
att_fast:
    lea r14, dot_avx
    lea r15, sum_avx
IFNDEF STAGE7_BASELINE
    ; Small batches and explicit serial modes never enter the pool.
    cmp dword ptr [rbx+A_MODE], 3
    jb att_start
    mov edx, [rbx+A_N]
    mov ecx, edx
    sub ecx, edi
    inc ecx                         ; number of new Q rows
    cmp ecx, 4
    jb att_start
    mov eax, [rbx+A_WINDOW]
    test eax, eax
    jz att_max_ready
    cmp edx, eax
    cmova edx, eax
att_max_ready:
    ; Sum min(i, M) for i = first..N and M = maximum visible rows.
    ; The early rows omit a triangle of side max(M - first, 0).
    mov eax, ecx
    imul eax, edx
    mov r8d, edx
    sub r8d, edi
    jbe att_pairs
    lea r9d, [r8+1]
    imul r8d, r9d
    shr r8d, 1
    sub eax, r8d
att_pairs:
    cmp eax, MIN_PAIRS
    jb att_start
    lea r8d, [rcx*4]                ; four independent heads per row
    mov r9d, edi
    mov rcx, rbx
    call attention_pool
    jmp att_return
ENDIF
att_start:
att_token:
    mov r12d, edi
    cmp dword ptr [rbx+A_WINDOW], 0
    je att_visible
    mov eax, LOCAL_WINDOW
    cmp r12d, eax
    cmova r12d, eax
att_visible:
    mov r13d, edi
    sub r13d, r12d
    shl r13d, 10                     ; first retained position * 256 * 4
    mov dword ptr [rsp+20h], 4
att_head:
    mov rcx, rsi
    mov rdx, [rbx+A_KEY]
    add rdx, r13
    mov r8, [rbx+A_SCORES]
    mov r9d, r12d
    call r14
    mov rcx, [rbx+A_SCORES]
    mov edx, r12d
    call softmax_f32
    test eax, eax
    jnz att_return
    mov rcx, rsi
    mov rdx, [rbx+A_VALUE]
    add rdx, r13
    mov r8, [rbx+A_SCORES]
    mov r9d, r12d
    call r15
    add rsi, HEAD_SIZE*4
    dec dword ptr [rsp+20h]
    jnz att_head
    inc edi
    cmp edi, [rbx+A_N]
    jbe att_token
    xor eax, eax
att_return:
    add rsp, 30h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
attention_suffix ENDP

IFNDEF STAGE7_BASELINE
; Per-call context. The cursor is isolated from read-only scheduling data.
P_DESC      EQU 0
P_FIRST     EQU 8
P_LAST      EQU 12
P_VISIBLE   EQU 16
P_MXCSR     EQU 20
P_SCRATCH   EQU 24
P_STRIDE    EQU 32
P_SLOT      EQU 36
P_ERROR     EQU 40
P_NEXT      EQU 112
HEAD_FRAME  EQU 30h + LOCAL_WINDOW*4

; PTP_WORK_CALLBACK, RDX = context. A null callback instance denotes
; the caller. Workers write disjoint heads and never split a reduction.
attention_worker PROC FRAME
    push rbx
    .pushreg rbx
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
    sub rsp, HEAD_FRAME
    .allocstack HEAD_FRAME
    .endprolog
    mov r15, rdx
    mov rbx, [r15+P_DESC]
    stmxcsr dword ptr [rsp+20h]
    ldmxcsr dword ptr [r15+P_MXCSR]
    mov r14, [rbx+A_SCORES]
    test rcx, rcx
    jz claim_head
    lea r14, [rsp+30h]
    cmp qword ptr [r15+P_SCRATCH], 0
    je claim_head
    mov eax, 1
    lock xadd dword ptr [r15+P_SLOT], eax
    imul eax, [r15+P_STRIDE]
    mov r14, [r15+P_SCRATCH]
    add r14, rax
claim_head:
    mov eax, 1
    lock xadd dword ptr [r15+P_NEXT], eax
    cmp eax, [r15+P_LAST]
    jb run_head
    ; Leave the last head to the caller, so even its final scratch
    ; probabilities are identical to those of the serial implementation.
    cmp r14, [rbx+A_SCORES]
    jne heads_done
    mov eax, [r15+P_LAST]
run_head:
    mov edi, eax
    shl eax, 10                     ; Q is relative to the new suffix
    mov rsi, [rbx+A_QUERY]
    add rsi, rax
    mov r13d, edi
    shr r13d, 2
    add r13d, [r15+P_FIRST]         ; K and V use absolute positions
    mov r12d, [r15+P_VISIBLE]
    cmp r12d, r13d
    cmova r12d, r13d
    sub r13d, r12d
    shl r13d, 10
    mov rcx, rsi
    mov rdx, [rbx+A_KEY]
    add rdx, r13
    mov r8, r14
    mov r9d, r12d
    call dot_avx
    mov rcx, r14
    mov edx, r12d
    call softmax_f32
    test eax, eax
    jnz head_error
    mov rcx, rsi
    mov rdx, [rbx+A_VALUE]
    add rdx, r13
    mov r8, r14
    mov r9d, r12d
    call sum_avx
    cmp edi, [r15+P_LAST]
    jb claim_head
    jmp heads_done
head_error:
    xchg dword ptr [r15+P_ERROR], eax
heads_done:
    ldmxcsr dword ptr [rsp+20h]
    add rsp, HEAD_FRAME
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
attention_worker ENDP

; RCX = descriptor, EDX = max visible count, R8D = total new heads,
; R9D = first absolute position + 1. Worker limit includes this thread.
attention_pool PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 0A0h
    .allocstack 0A0h
    .endprolog
    lea rbx, [rsp+20h]
    mov [rbx+P_DESC], rcx
    mov [rbx+P_FIRST], r9d
    mov [rbx+P_VISIBLE], edx
    stmxcsr dword ptr [rbx+P_MXCSR]
    xor esi, esi
    mov [rbx+P_SCRATCH], rsi
    mov [rbx+P_SLOT], esi
    mov [rbx+P_ERROR], esi
    mov [rbx+P_NEXT], esi
    mov edi, [rcx+A_MODE]
    cmp edi, r8d
    cmova edi, r8d
    dec edi                         ; number of additional callbacks
    dec r8d
    mov [rbx+P_LAST], r8d
    ; Local attention and short global prefixes use callback stack space.
    ; Larger global prefixes share one allocation, one aligned slice each.
    cmp edx, LOCAL_WINDOW
    jbe pool_create
    lea ecx, [rdx*4+63]
    and ecx, -64
    mov [rbx+P_STRIDE], ecx
    imul ecx, edi
    lea rdx, [rbx+P_SCRATCH]
    call alloc_pages
    test eax, eax
    jnz pool_caller                 ; no callbacks, caller owns A_SCORES
pool_create:
    lea rcx, attention_worker
    mov rdx, rbx
    xor r8d, r8d
    call CreateThreadpoolWork
    mov rsi, rax
    test rsi, rsi
    jz pool_caller
pool_submit:
    mov rcx, rsi
    call SubmitThreadpoolWork
    dec edi
    jnz pool_submit
pool_caller:
    xor ecx, ecx
    mov rdx, rbx
    call attention_worker
    test rsi, rsi
    jz pool_cleanup
    mov rcx, rsi
    xor edx, edx
    call WaitForThreadpoolWorkCallbacks
    mov rcx, rsi
    call CloseThreadpoolWork
pool_cleanup:
    cmp qword ptr [rbx+P_SCRATCH], 0
    je pool_result
    lea rcx, [rbx+P_SCRATCH]
    call free_pages
    test eax, eax
    jnz pool_done
pool_result:
    mov eax, [rbx+P_ERROR]
pool_done:
    add rsp, 0A0h
    pop rdi
    pop rsi
    pop rbx
    ret
attention_pool ENDP
ENDIF
END
