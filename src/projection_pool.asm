; Gemma 3 1B: 262144 rows * 1152 BF16 values. Scheduling is CPU-only.
; The caller runs one worker. The default Windows pool may run up to N-1
; additional callbacks. No global thread settings or affinity changes.
OPTION CASEMAP:NONE
EXTERN cpu_features:PROC, query_topology:PROC
EXTERN gemma_project_rows:PROC, gemma_project_scalar:PROC
EXTERN CreateThreadpoolWork:PROC, SubmitThreadpoolWork:PROC
EXTERN WaitForThreadpoolWorkCallbacks:PROC, CloseThreadpoolWork:PROC
EXTERN GetLastError:PROC
PUBLIC project_logits

ROWS        EQU 262144
CHUNK       EQU 256                  ; Exact divisor of ROWS
ROW_BYTES   EQU 2304
CTX_WEIGHTS EQU 0
CTX_VECTOR  EQU 8
CTX_LOGITS  EQU 16
CTX_CURSOR  EQU 64                   ; Keep atomic writes off the pointer lines
AUTO_LIMIT  EQU 8                    ; Measured on 5900X, projection only

.code
; Win32 PTP_WORK_CALLBACK: RDX -> context owned by project_logits.
projection_worker PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov rbx, rdx
claim:
    mov eax, CHUNK
    lock xadd dword ptr [rbx+CTX_CURSOR], eax
    cmp eax, ROWS
    jae worker_done
    mov r8, [rbx+CTX_LOGITS]
    lea r8, [r8+rax*4]
    imul ecx, eax, ROW_BYTES
    add rcx, [rbx+CTX_WEIGHTS]
    mov rdx, [rbx+CTX_VECTOR]
    mov r9d, CHUNK
    call gemma_project_rows
    jmp claim
worker_done:
    add rsp, 20h
    pop rbx
    ret
projection_worker ENDP

; RCX=matrix BF16, RDX=final normalized FP32 state, R8=caller-owned
; FP32 output, R9D=0 for automatic or 1..64 to benchmark a worker limit.
; All buffers must be disjoint.
; Returns zero on success or a Win32 error. No borrowed data outlives this call.
project_logits PROC FRAME
    sub rsp, 88h
    .allocstack 88h
    .endprolog
    mov eax, 87
    test rcx, rcx
    jz done
    test rdx, rdx
    jz done
    test r8, r8
    jz done
    cmp r9d, 64
    ja done
    mov [rsp+20h+CTX_WEIGHTS], rcx
    mov [rsp+20h+CTX_VECTOR], rdx
    mov [rsp+20h+CTX_LOGITS], r8
    test r9d, r9d
    jnz explicit_limit
    ; Cap automatic parallelism at the physical cores available to this
    ; process. Fall back to one worker if topology discovery is unavailable.
    lea rcx, [rsp+48h]
    call query_topology
    mov r9d, 1
    test eax, eax
    jnz explicit_limit
    mov r9d, AUTO_LIMIT
    cmp r9d, [rsp+50h]
    cmova r9d, [rsp+50h]
explicit_limit:
    dec r9d
    mov [rsp+38h], r9d
    call cpu_features
    and eax, 7
    mov rcx, [rsp+20h+CTX_WEIGHTS]
    mov rdx, [rsp+20h+CTX_VECTOR]
    mov r8, [rsp+20h+CTX_LOGITS]
    mov r9d, ROWS
    cmp eax, 7
    jne scalar_path
    cmp dword ptr [rsp+38h], 0
    je one_worker

    mov dword ptr [rsp+20h+CTX_CURSOR], 0
    lea rcx, projection_worker
    lea rdx, [rsp+20h]
    xor r8d, r8d
    call CreateThreadpoolWork
    test rax, rax
    jz pool_error
    mov [rsp+40h], rax
submit:
    mov rcx, [rsp+40h]
    call SubmitThreadpoolWork
    dec dword ptr [rsp+38h]
    jnz submit
    lea rdx, [rsp+20h]
    call projection_worker
    mov rcx, [rsp+40h]
    xor edx, edx
    call WaitForThreadpoolWorkCallbacks
    mov rcx, [rsp+40h]
    call CloseThreadpoolWork
    xor eax, eax
    jmp done
one_worker:
    call gemma_project_rows
    jmp done
scalar_path:
    call gemma_project_scalar
    jmp done
pool_error:
    call GetLastError
    test eax, eax
    jnz done
    mov eax, 8
done:
    add rsp, 88h
    ret
project_logits ENDP
END
