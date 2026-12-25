; Standalone control-flow tests. Only kv_sync and kv_append are scripted.
; Exit code 0 means success, otherwise the 1-based index of the failing row.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
INCLUDE cached_generation.inc

EXTERN ExitProcess:PROC, gemma_generate_cached:PROC
PUBLIC entry_point, kv_sync, kv_append

FAIL_SYNC       EQU 1
FAIL_APPEND     EQU 2
FAIL_NOTIFY     EQU 3
BAD_NAN         EQU 7FC00000h
BAD_INF         EQU 7F800000h

Script STRUCT
    prefix_len  DWORD ?
    requested   DWORD ?
    capacity    DWORD ?
    first_id    DWORD ?
    second_id   DWORD ?
    fault       DWORD ?
    status      DWORD ?
    calls       DWORD ?  ; sync + append, including failed operations
    events      DWORD ?  ; callbacks, including a cancelled callback
    reason      DWORD ?
Script ENDS

.const
; Prompt, requested, capacity, two winners, injected fault, status, calls,
; callbacks, and final reason (zero on errors).
scripts LABEL BYTE
    Script <32767, 2, 1,     42,  43,           0,    0, 1, 1, STOP_CONTEXT>
    Script <32768, 1, 1,     42,  43,           0,  223, 0, 0, 0>
    Script <32766, 3, 2, 262143,  77,           0,    0, 2, 2, STOP_CONTEXT>
    Script <32767, 1, 1,     42,  43,           0,    0, 1, 1, STOP_LIMIT>
    Script <32767, 1, 1,      1,  43,           0,    0, 1, 1, STOP_EOS>
    Script <32766, 2, 2,     42, 106,           0,    0, 2, 2, STOP_TURN>
    Script <    2, 2, 2,  49873,   1,           0,    0, 2, 2, STOP_EOS>
    Script <    2, 2, 2,    106,  43,           0,    0, 1, 1, STOP_TURN>
    Script <    2, 2, 2,     42,  43,           0,    0, 2, 2, STOP_LIMIT>
    Script <32766, 3, 1,     42,  43,           0,  122, 0, 0, 0>
    Script <    2, 0, 1,     42,  43,           0,   87, 0, 0, 0>
    Script <    2, 2, 2,     42,  43,   FAIL_SYNC,   31, 1, 0, 0>
    Script <    2, 2, 2,     42,  43, FAIL_APPEND,    5, 2, 1, 0>
    Script <    2, 2, 2,     42,  43, FAIL_NOTIFY, 1223, 1, 1, 0>
    Script <    2, 2, 2,     42,  43,     BAD_NAN,   13, 2, 1, 0>
    Script <    2, 2, 2,     42,  43,     BAD_INF,   13, 2, 1, 0>
NUM_TESTS EQU ($ - scripts) / SIZEOF Script

.data?
ALIGN 8
model_header BYTE M_TENSORS DUP (?)
cache        QWORD ?
active       QWORD ?
options      BYTE G_CACHED_BYTES DUP (?)
steps        DWORD ?
callbacks    DWORD ?
prompt       DWORD SEQ_LIMIT DUP (?)
output_ids   DWORD 3 DUP (?)     ; space for two tokens and one guard

.code
; Produce one dense row. R8 = logits, EDX = winner, R9D = tail bits.
make_row PROC PRIVATE FRAME
    push rdi
    .pushreg rdi
    .endprolog
    mov rdi, r8
    xor eax, eax
    mov ecx, GEN_VOCAB
    rep stosd
    mov DWORD PTR [r8+rdx*4], 3F800000h
    test r9d, r9d
    jz row_done
    mov [rdi-4], r9d
row_done:
    pop rdi
    ret
make_row ENDP

kv_sync PROC
    inc steps
    mov eax, 87
    cmp steps, 1
    jne sync_done
    lea r10, cache
    cmp rcx, r10
    jne sync_done
    lea r10, prompt
    cmp rdx, r10
    jne sync_done
    mov r10, active
    cmp r8d, [r10+Script.prefix_len]
    jne sync_done
    mov eax, 31
    cmp DWORD PTR [r10+Script.fault], FAIL_SYNC
    je sync_done
    mov r8, r9
    mov edx, [r10+Script.first_id]
    xor r9d, r9d
    jmp make_row
sync_done:
    ret
kv_sync ENDP

; Only the first selected ID may be evaluated, after its callback.
kv_append PROC
    inc steps
    mov eax, 87
    cmp steps, 2
    jne append_done
    cmp callbacks, 1
    jne append_done
    lea r10, cache
    cmp rcx, r10
    jne append_done
    mov r10, active
    cmp edx, [r10+Script.first_id]
    jne append_done
    mov r9d, [r10+Script.fault]
    mov eax, 5
    cmp r9d, FAIL_APPEND
    je append_done
    mov edx, [r10+Script.second_id]
    jmp make_row
append_done:
    ret
kv_append ENDP

; Check all generated IDs and the reason, including the final callback.
on_token PROC
    inc callbacks
    mov eax, 87
    cmp rcx, active
    jne notify_done
    cmp r8d, callbacks
    jne notify_done
    cmp r8d, steps
    jne notify_done
    mov r10d, [rcx+Script.first_id]
    cmp [rdx], r10d
    jne notify_done
    cmp r8d, 2
    jne check_reason
    mov r10d, [rcx+Script.second_id]
    cmp [rdx+4], r10d
    jne notify_done
check_reason:
    xor r10d, r10d
    cmp r8d, [rcx+Script.events]
    cmove r10d, [rcx+Script.reason]
    cmp r9d, r10d
    jne notify_done
    mov eax, 1223
    cmp DWORD PTR [rcx+Script.fault], FAIL_NOTIFY
    je notify_done
    xor eax, eax
notify_done:
    ret
on_token ENDP

entry_point PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    lea rax, model_header
    mov cache, rax
    mov [rax+M_VIEW], rax
    mov DWORD PTR [rax+M_CONTEXT], SEQ_LIMIT
    mov DWORD PTR [rax+M_VOCAB], GEN_VOCAB
    mov DWORD PTR [rax+M_EOS0], 1
    mov DWORD PTR [rax+M_EOS1], 106
    mov prompt, 2
    lea rdi, options
    lea rax, output_ids
    mov [rdi+G_IDS], rax
    lea rax, on_token
    mov [rdi+G_CALLBACK], rax
    mov ebx, 1
    lea rsi, scripts
run_case:
    mov active, rsi
    mov [rdi+G_USER], rsi
    mov steps, 0
    mov callbacks, 0
    mov eax, [rsi+Script.capacity]
    mov [rdi+G_CAPACITY], rax
    mov eax, [rsi+Script.requested]
    mov [rdi+G_LIMIT], eax
    mov QWORD PTR [rdi+G_WRITTEN], -1
    lea rax, output_ids
    mov QWORD PTR [rax], -1
    mov DWORD PTR [rax+8], -1
    lea rcx, cache
    lea rdx, prompt
    mov r8d, [rsi+Script.prefix_len]
    mov r9, rdi
    call gemma_generate_cached
    cmp eax, [rsi+Script.status]
    jne finish
    mov ecx, steps
    cmp ecx, [rsi+Script.calls]
    jne finish
    mov ecx, callbacks
    cmp ecx, [rsi+Script.events]
    jne finish
    mov edx, [rdi+G_REASON]
    cmp edx, [rsi+Script.reason]
    jne finish
    ; Even after a streamed token, no IDs are published on an error.
    xor edx, edx
    test eax, eax
    cmovnz ecx, edx
    cmp ecx, [rdi+G_WRITTEN]
    jne finish
    lea rdx, output_ids
    cmp DWORD PTR [rdx+rcx*4], -1
    jne finish
    cmp DWORD PTR [rdx+8], -1
    jne finish
    lea r8, [rsi+Script.first_id]
    xor eax, eax
check_output:
    cmp eax, ecx
    jae next_case
    mov r9d, [rdx+rax*4]
    cmp r9d, [r8+rax*4]
    jne finish
    inc eax
    jmp check_output
next_case:
    inc ebx
    add rsi, SIZEOF Script
    cmp ebx, NUM_TESTS
    jbe run_case
    xor ebx, ebx
finish:
    mov ecx, ebx
    call ExitProcess
    int 3
entry_point ENDP
END
