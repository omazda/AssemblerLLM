; Standalone control-flow tests. Link only this EXE against the two stubs
; below. gemma_generate and the argmax implementation are the real ones.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
EXTERN ExitProcess:PROC, gemma_generate:PROC
PUBLIC entry_point, gemma_forward, project_logits

VOCAB           EQU 262144
FAIL_FORWARD    EQU 1
FAIL_PROJECT    EQU 2
FAIL_NAN        EQU 3
FAIL_INF        EQU 4

C_PREFIX        EQU 0
C_LIMIT         EQU 4
C_CAPACITY      EQU 8
C_IDS           EQU 12
C_FAULT         EQU 20
C_STATUS        EQU 24
C_WRITTEN       EQU 28
C_REASON        EQU 32
CASE_SIZE       EQU 36

.const
; Prefix, limit, capacity, two scripted IDs, failure, status, written, reason.
; The exit code is the 1-based index of the first failed test, or 0.
cases LABEL DWORD
    DWORD     2, 1, 1,      1,   0,            0,   0, 1, 1  ; 1 EOS beats limit
    DWORD     2, 2, 2,  49873, 106,            0,   0, 2, 2  ; 2 EOT beats limit
    DWORD     2, 2, 2, 262143,  77,            0,   0, 2, 3  ; 3 two ordinary IDs
    DWORD 32767, 2, 1,     42,  43,            0,   0, 1, 4  ; 4 context caps output
    DWORD 32767, 1, 1,    106,   0,            0,   0, 1, 2  ; 5 EOT beats both
    DWORD 32768, 1, 1,     42,   0,            0, 223, 0, 0  ; 6 no room to start
    DWORD     2, 0, 1,     42,   0,            0,  87, 0, 0  ; 7 invalid limit
    DWORD     2, 2, 1,     42,  43,            0, 122, 0, 0  ; 8 short output
    DWORD     2, 2, 2,     42,  43, FAIL_FORWARD,  31, 0, 0  ; 9 second forward
    DWORD     2, 2, 2,     42,  43, FAIL_PROJECT,   5, 0, 0  ; 10 second projection
    DWORD     2, 2, 2,     42,  43,     FAIL_NAN,  13, 0, 0  ; 11 NaN after maximum
    DWORD     2, 2, 2,     42,  43,     FAIL_INF,  13, 0, 0  ; 12 positive infinity
    DWORD     2, 2, 2,      1,  43,            0,   0, 1, 1  ; 13 EOS before limit
    DWORD     2, 1, 0,     42,   0,            0, 122, 0, 0  ; 14 no capacity
CASE_COUNT EQU ($ - cases) / CASE_SIZE

.data?
ALIGN 8
fake_model     BYTE MODEL_BYTES DUP (?)
active_case    QWORD ?
last_row       QWORD ?
forward_calls  DWORD ?
project_calls  DWORD ?
; The test owns this 40-byte Generation descriptor.
generation     LABEL BYTE
out_ids        QWORD ?
out_capacity   QWORD ?
token_limit    DWORD ?
written        DWORD ?
reason         DWORD ?
unused         DWORD ?
first_logits   QWORD ?
result_ids     DWORD 3 DUP (?)       ; Third entry is always a canary
prompt_ids     DWORD SEQ_LIMIT DUP (?)
fake_embedding WORD ?

.code
; Verify the caller's entire two-token prompt, the appended ID at step 2,
; and the final-state address. Touch just one float for the 32767-token case.
gemma_forward PROC
    mov eax, 87
    lea r10, fake_model
    cmp rcx, r10
    jne forward_done
    cmp rdx, 10000h
    jb forward_done
    cmp r9, 10000h
    jb forward_done
    cmp DWORD PTR [r9+F_MODE], 0
    jne forward_done
    cmp DWORD PTR [r9+F_TRACE], 0
    jne forward_done
    mov r10, active_case
    mov r11d, forward_calls
    cmp r11d, project_calls
    jne forward_done
    cmp r11d, 2
    jae forward_done
    add r11d, [r10+C_PREFIX]
    cmp r8d, r11d
    jne forward_done
    cmp DWORD PTR [rdx], 2
    jne forward_done
    cmp DWORD PTR [rdx+4], 123
    jne forward_done
    cmp forward_calls, 0
    je prefix_ok
    mov ecx, [r10+C_IDS]
    cmp [rdx+r11*4-4], ecx
    jne forward_done
prefix_ok:
    imul r11d, r8d, H_WIDTH
    cmp [r9+F_CAPACITY], r11
    jb forward_done
    mov rcx, [r9+F_OUTPUT]
    cmp rcx, 10000h
    jb forward_done
    lea rcx, [rcx+r11*4-H_WIDTH*4]
    mov last_row, rcx
    inc forward_calls
    cmp forward_calls, 2
    jne forward_ok
    cmp DWORD PTR [r10+C_FAULT], FAIL_FORWARD
    jne forward_ok
    mov eax, 31
    ret
forward_ok:
    mov DWORD PTR [rcx], 3F800000h
    xor eax, eax
forward_done:
    ret
gemma_forward ENDP

; Return a dense array with one finite winner. Optional faults on step 2
; check that a partial reply is never reported as a successful generation.
project_logits PROC
    mov eax, 87
    lea r10, fake_embedding
    cmp rcx, r10
    jne project_done
    cmp rdx, last_row
    jne project_done
    cmp rdx, 10000h
    jb project_done
    cmp DWORD PTR [rdx], 3F800000h
    jne project_done
    cmp r8, 10000h
    jb project_done
    test r9d, r9d
    jnz project_done
    mov r10, active_case
    mov r11d, project_calls
    cmp r11d, forward_calls
    jae project_done
    inc project_calls
    xor edx, edx
    test r11d, r11d
    jz fill_scores
    mov edx, [r10+C_FAULT]
    cmp edx, FAIL_PROJECT
    jne fill_scores
    mov eax, 5
    ret
fill_scores:
    xor ecx, ecx
    xorps xmm0, xmm0
clear_scores:
    movups [r8+rcx], xmm0
    add ecx, 16
    cmp ecx, VOCAB*4
    jb clear_scores
    mov ecx, [r10+r11*4+C_IDS]
    mov DWORD PTR [r8+rcx*4], 3F800000h
    xor eax, eax
    cmp edx, FAIL_NAN
    jne check_inf
    mov DWORD PTR [r8+VOCAB*4-4], 7FC00000h
    ret
check_inf:
    cmp edx, FAIL_INF
    jne project_done
    mov DWORD PTR [r8+VOCAB*4-4], 7F800000h
project_done:
    ret
project_logits ENDP

entry_point PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    lea rcx, fake_model
    lea rax, fake_embedding
    mov [rcx+M_VIEW], rax
    mov [rcx+M_TENSORS+SLOT_EMBED*T_STRIDE+T_DATA], rax
    mov DWORD PTR [rcx+M_HIDDEN], H_WIDTH
    mov DWORD PTR [rcx+M_VOCAB], VOCAB
    mov DWORD PTR [rcx+M_CONTEXT], SEQ_LIMIT
    mov DWORD PTR [rcx+M_BOS], 2
    mov DWORD PTR [rcx+M_EOS0], 1
    mov DWORD PTR [rcx+M_EOS1], 106
    mov prompt_ids, 2
    mov [prompt_ids+4], 123
    mov ebx, 1
    lea rsi, cases
run_case:
    mov active_case, rsi
    mov forward_calls, 0
    mov project_calls, 0
    mov last_row, 0
    lea rax, result_ids
    mov out_ids, rax
    mov eax, [rsi+C_CAPACITY]
    mov out_capacity, rax
    mov eax, [rsi+C_LIMIT]
    mov token_limit, eax
    mov written, -1
    mov reason, -1
    mov unused, 0
    mov first_logits, 0
    mov result_ids, -1
    mov [result_ids+4], -1
    mov [result_ids+8], -1
    lea rcx, fake_model
    lea rdx, prompt_ids
    mov r8d, [rsi+C_PREFIX]
    lea r9, generation
    call gemma_generate
    cmp eax, [rsi+C_STATUS]
    jne finish
    mov ecx, written
    cmp ecx, [rsi+C_WRITTEN]
    jne finish
    mov edx, reason
    cmp edx, [rsi+C_REASON]
    jne finish
    cmp [result_ids+8], -1
    jne finish
    cmp [prompt_ids+8], 0
    jne finish
    test ecx, ecx
    jz check_calls
    mov eax, result_ids
    cmp eax, [rsi+C_IDS]
    jne finish
    mov eax, [result_ids+4]
    cmp ecx, 2
    je two_ids
    cmp eax, -1
    jne finish
    jmp check_calls
two_ids:
    cmp eax, [rsi+C_IDS+4]
    jne finish
check_calls:
    ; Preflight errors must not invoke either stub. Injected errors occur
    ; at the second step, after a successful first token.
    mov eax, [rsi+C_FAULT]
    test eax, eax
    jz check_forward
    mov ecx, 2
check_forward:
    cmp ecx, forward_calls
    jne finish
    cmp eax, FAIL_FORWARD
    jne check_project
    dec ecx
check_project:
    cmp ecx, project_calls
    jne finish
    add rsi, CASE_SIZE
    inc ebx
    cmp ebx, CASE_COUNT
    jbe run_case
    xor ebx, ebx
finish:
    mov ecx, ebx
    call ExitProcess
    int 3
entry_point ENDP
END
