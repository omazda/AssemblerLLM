; Greedy Gemma 3 generation with a persistent KV cache. The cache contains
; exactly the tokens evaluated so far. The final ID is returned but is not
; evaluated until it appears in the full prompt of a later kv_sync call.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
INCLUDE cached_generation.inc

EXTERN kv_sync:PROC, kv_append:PROC, greedy_pick:PROC
EXTERN alloc_pages:PROC, free_pages:PROC
PUBLIC gemma_generate_cached

; One allocation: FP32 logits followed by the generated DWORD IDs.
IDS_OFFSET EQU GEN_VOCAB * 4

; Win64 shadow space precedes the locals. Snapshot all callback parameters
; and output bounds before the first callback can execute.
WORK       EQU 20h
PICKED     EQU 28h
FINISHED   EQU 2Ch
LIMIT      EQU 30h
EOS0       EQU 34h
EOS1       EQU 38h
CALLBACK   EQU 40h
USER_DATA  EQU 48h
OUTPUT_IDS EQU 50h
FIRST_ROW  EQU 58h

; Reject null, low, wrapping and non-user address ranges. The caller owns
; live and disjoint buffers, a valid cache and any callback code.
check_range MACRO address:req, bytes:req
    cmp address, 10000h
    jb cached_return
    mov r11, address
    add r11, bytes
    jc cached_return
    shr r11, 47
    jnz cached_return
ENDM

.code
; RCX = cache (first QWORD is the live model), RDX = full prompt DWORDs,
; R8D = prompt length, R9 = extended generation options. Return EAX status.
gemma_generate_cached PROC FRAME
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
    sub rsp, 60h
    .allocstack 60h
    .endprolog

    mov eax, 87
    check_range r9, G_CACHED_BYTES
    mov r14, r9
    mov QWORD PTR [r14+G_WRITTEN], 0  ; written and reason
    check_range rcx, 8
    cmp rdx, 10000h
    jb cached_return
    mov rbx, rcx
    mov rsi, rdx
    mov r12d, r8d
    test r12d, r12d
    jz cached_return
    cmp r12d, SEQ_LIMIT
    jae no_room
    mov r10, [rbx]
    check_range r10, M_CONFIG+64
    cmp QWORD PTR [r10+M_VIEW], 0
    je cached_return
    cmp DWORD PTR [r10+M_CONTEXT], SEQ_LIMIT
    jne cached_return
    cmp DWORD PTR [r10+M_VOCAB], GEN_VOCAB
    jne cached_return
    mov ecx, [r10+M_EOS0]
    mov [rsp+EOS0], ecx
    mov ecx, [r10+M_EOS1]
    mov [rsp+EOS1], ecx

    cmp DWORD PTR [r14+G_RESERVED], 0
    jne cached_return
    mov edx, [r14+G_LIMIT]
    dec edx
    cmp edx, SEQ_LIMIT
    jae cached_return
    inc edx
    mov [rsp+LIMIT], edx
    mov ecx, SEQ_LIMIT
    sub ecx, r12d
    cmp edx, ecx
    cmova edx, ecx                    ; min(requested, remaining context)
    cmp rdx, [r14+G_CAPACITY]
    ja small_buffer
    mov r10, [r14+G_IDS]
    lea ecx, [rdx*4]
    check_range r10, rcx
    mov [rsp+OUTPUT_IDS], r10
    lea ecx, [r12*4]
    check_range rsi, rcx
    mov r10, [r14+G_FIRST_LOGITS]
    mov [rsp+FIRST_ROW], r10
    test r10, r10
    jz check_callback
    check_range r10, GEN_VOCAB*4
check_callback:
    mov rcx, [r14+G_USER]
    mov [rsp+USER_DATA], rcx
    mov r10, [r14+G_CALLBACK]
    mov [rsp+CALLBACK], r10
    test r10, r10
    jz check_prompt
    check_range r10, 1
check_prompt:
    xor ecx, ecx
check_id:
    cmp DWORD PTR [rsi+rcx*4], GEN_VOCAB
    jae cached_return
    inc ecx
    cmp ecx, r12d
    jb check_id

    lea ecx, [rdx*4+IDS_OFFSET]
    mov QWORD PTR [rsp+WORK], 0
    lea rdx, [rsp+WORK]
    call alloc_pages
    test eax, eax
    jnz cached_return
    mov r15, [rsp+WORK]
    xor r13d, r13d                    ; Number of generated IDs
    mov rcx, rbx
    mov rdx, rsi
    mov r8d, r12d
    mov r9, r15
    call kv_sync
pick_token:
    test eax, eax                     ; kv_sync or kv_append status
    jnz cached_error
    mov rcx, r15
    mov edx, GEN_VOCAB
    lea r8, [rsp+PICKED]
    call greedy_pick
    test eax, eax
    jnz cached_error
    test r13d, r13d
    jnz save_id
    mov rdi, [rsp+FIRST_ROW]
    test rdi, rdi
    jz save_id
    mov rsi, r15
    mov ecx, GEN_VOCAB
    rep movsd
save_id:
    mov eax, [rsp+PICKED]
    mov [r15+r13*4+IDS_OFFSET], eax
    inc r13d
    inc r12d
    ; Use exactly the same stop precedence as the full-prefix generator.
    mov r9d, STOP_EOS
    cmp eax, [rsp+EOS0]
    je notify_token
    mov r9d, STOP_TURN
    cmp eax, [rsp+EOS1]
    je notify_token
    mov r9d, STOP_LIMIT
    cmp r13d, [rsp+LIMIT]
    jae notify_token
    mov r9d, STOP_CONTEXT
    cmp r12d, SEQ_LIMIT
    jae notify_token
    xor r9d, r9d
notify_token:
    mov [rsp+FINISHED], r9d
    mov rax, [rsp+CALLBACK]
    test rax, rax
    jz after_callback
    mov rcx, [rsp+USER_DATA]
    lea rdx, [r15+IDS_OFFSET]
    mov r8d, r13d
    call rax
    test eax, eax
    jnz cached_error
after_callback:
    cmp DWORD PTR [rsp+FINISHED], 0
    jne cached_finish
    mov rcx, rbx
    mov edx, [rsp+PICKED]
    mov r8, r15
    call kv_append
    jmp pick_token

cached_finish:
    lea rsi, [r15+IDS_OFFSET]
    mov rdi, [rsp+OUTPUT_IDS]
    mov ecx, r13d
    rep movsd
    lea rcx, [rsp+WORK]
    call free_pages
    test eax, eax
    jnz cached_return
    mov edx, [rsp+FINISHED]
    mov [r14+G_WRITTEN], r13d
    mov [r14+G_REASON], edx
    jmp cached_return
cached_error:
    mov ebx, eax
    lea rcx, [rsp+WORK]
    call free_pages
    mov eax, ebx
    jmp cached_return
no_room:
    mov eax, 223
    jmp cached_return
small_buffer:
    mov eax, 122
cached_return:
    add rsp, 60h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
gemma_generate_cached ENDP
END
