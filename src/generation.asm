; Gemma 3 1B IT: greedy generation with a fully recomputed causal prefix.
; This implementation is the reference for an incremental KV path.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
INCLUDE generation.inc

EXTERN gemma_forward:PROC, project_logits:PROC, greedy_pick:PROC
EXTERN alloc_pages:PROC, free_pages:PROC
PUBLIC gemma_generate

; One page allocation per request for prefix IDs, scores and output states.
; gemma_forward owns its internal block scratch for the duration of one step.
LOGIT_OFFSET EQU SEQ_LIMIT*4
STATE_OFFSET EQU LOGIT_OFFSET+GEN_VOCAB*4
WORK         EQU 20h
OPTIONS      EQU 28h
PICKED       EQU 40h
FINISHED     EQU 44h

.code
; RCX = live model, RDX = DWORD prompt, R8D = prompt length, R9 = G_*.
; The caller supplies disjoint, live buffers and a verified model. No
; output is published in G_WRITTEN/G_REASON until all cleanup succeeds.
gemma_generate PROC FRAME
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
    sub rsp, 50h
    .allocstack 50h
    .endprolog
    mov eax, 87
    cmp r9, 10000h
    jb gen_return
    mov r14, r9
    mov qword ptr [r14+G_WRITTEN], 0
    cmp rcx, 10000h
    jb gen_return
    cmp rdx, 10000h
    jb gen_return
    mov rbx, rcx
    mov rsi, rdx
    mov r12d, r8d
    test r12d, r12d
    jz gen_return
    cmp r12d, SEQ_LIMIT
    jae no_room
    cmp qword ptr [rbx+M_VIEW], 0
    je gen_return
    cmp dword ptr [rbx+M_CONTEXT], SEQ_LIMIT
    jne gen_return
    cmp dword ptr [rbx+M_VOCAB], GEN_VOCAB
    jne gen_return
    cmp dword ptr [r14+G_RESERVED], 0
    jne gen_return
    mov edx, [r14+G_LIMIT]
    dec edx
    cmp edx, SEQ_LIMIT
    jae gen_return
    inc edx
    ; The context can fill before the requested token budget runs out.
    mov ecx, SEQ_LIMIT
    sub ecx, r12d
    cmp edx, ecx
    cmova edx, ecx
    cmp rdx, [r14+G_CAPACITY]
    ja small_buffer
    mov rcx, [r14+G_IDS]
    cmp rcx, 10000h
    jb gen_return
    lea r10, [rcx+rdx*4]
    lea r11, [rsi+r12*4]
    or r10, r11
    or r10, rcx
    or r10, rsi
    shr r10, 47
    jnz gen_return
    mov r10, [r14+G_FIRST_LOGITS]
    test r10, r10
    jz check_prompt
    cmp r10, 10000h
    jb gen_return
    add r10, GEN_VOCAB*4
    jc gen_return
    shr r10, 47
    jnz gen_return
check_prompt:
    xor ecx, ecx
check_one:
    cmp dword ptr [rsi+rcx*4], GEN_VOCAB
    jae gen_return
    inc ecx
    cmp ecx, r12d
    jb check_one
    ; Maximum forward length excludes the last token we will return.
    lea ecx, [r12+rdx-1]
    imul ecx, ecx, H_WIDTH
    mov [rsp+OPTIONS+F_CAPACITY], rcx
    mov qword ptr [rsp+OPTIONS+F_MODE], 0  ; auto, final states only
    lea ecx, [rcx*4+STATE_OFFSET]
    mov qword ptr [rsp+WORK], 0
    lea rdx, [rsp+WORK]
    call alloc_pages
    test eax, eax
    jnz gen_return
    mov r15, [rsp+WORK]
    lea rax, [r15+STATE_OFFSET]
    mov [rsp+OPTIONS+F_OUTPUT], rax
    mov rdi, r15
    mov ecx, r12d
    rep movsd
    ; R12D counts the growing prefix. R13D counts only newly selected ids.
    xor r13d, r13d
next_step:
    mov rcx, rbx
    mov rdx, r15
    mov r8d, r12d
    lea r9, [rsp+OPTIONS]
    call gemma_forward
    test eax, eax
    jnz gen_error
    ; Gemma ties the vocabulary projection to the input embeddings.
    ; Only the last position is scored. No softmax is needed for argmax.
    mov rcx, [rbx+M_TENSORS+SLOT_EMBED*T_STRIDE+T_DATA]
    imul eax, r12d, H_WIDTH*4
    lea rdx, [r15+rax+STATE_OFFSET-H_WIDTH*4]
    lea r8, [r15+LOGIT_OFFSET]
    xor r9d, r9d
    call project_logits
    test eax, eax
    jnz gen_error
    lea rcx, [r15+LOGIT_OFFSET]
    mov edx, GEN_VOCAB
    lea r8, [rsp+PICKED]
    call greedy_pick
    test eax, eax
    jnz gen_error
    test r13d, r13d
    jnz append_id
    mov rdi, [r14+G_FIRST_LOGITS]
    test rdi, rdi
    jz append_id
    lea rsi, [r15+LOGIT_OFFSET]
    mov ecx, GEN_VOCAB
    rep movsd
append_id:
    mov eax, [rsp+PICKED]
    mov [r15+r12*4], eax
    inc r12d
    inc r13d
    ; Model stops take precedence over a simultaneous length bound.
    mov edx, STOP_EOS
    cmp eax, [rbx+M_EOS0]
    je gen_finish
    mov edx, STOP_TURN
    cmp eax, [rbx+M_EOS1]
    je gen_finish
    mov edx, STOP_LIMIT
    cmp r13d, [r14+G_LIMIT]
    jae gen_finish
    mov edx, STOP_CONTEXT
    cmp r12d, SEQ_LIMIT
    jb next_step
gen_finish:
    mov [rsp+FINISHED], edx
    sub r12d, r13d
    lea rsi, [r15+r12*4]
    mov rdi, [r14+G_IDS]
    mov ecx, r13d
    rep movsd
    lea rcx, [rsp+WORK]
    call free_pages
    test eax, eax
    jnz gen_return
    mov edx, [rsp+FINISHED]
    mov [r14+G_WRITTEN], r13d
    mov [r14+G_REASON], edx
    jmp gen_return
gen_error:
    mov ebx, eax
    lea rcx, [rsp+WORK]
    call free_pages
    mov eax, ebx
    jmp gen_return
no_room:
    mov eax, 223
    jmp gen_return
small_buffer:
    mov eax, 122
gen_return:
    add rsp, 50h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
gemma_generate ENDP
END
