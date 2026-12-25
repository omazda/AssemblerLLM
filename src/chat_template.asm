; String messages for Gemma 3 1B IT, with add_generation_prompt=True.
; Encode the whole rendering so that BPE merges at joins match the template.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc

EXTERN tok_encode:PROC, tok_utf8:PROC, alloc_pages:PROC, free_pages:PROC
PUBLIC tok_chat, chat_span

MAX_MESSAGES EQU 32768
MSG_LEN      EQU 8
MSG_ROLE     EQU 16
MSG_BYTES    EQU 24

.const
bos_text     BYTE "<bos>"
user_turn    BYTE "<start_of_turn>user", 10
model_turn   BYTE "<start_of_turn>model", 10
turn_end     BYTE "<end_of_turn>", 10
system_break BYTE 10, 10

; The nine special tokens in tokenizer_config.json match exact byte strings.
; Check message content before encoding, independently of output capacity.
reserved BYTE "<pad>",0,"<eos>",0,"<bos>",0,"<unk>",0
         BYTE "<start_of_turn>",0,"<end_of_turn>",0
         BYTE "<start_of_image>",0,"<end_of_image>",0,"<image_soft_token>",0,0

.code
; RCX = message descriptor. Return a validated span in RDX, R8 on success.
; System text is copied verbatim. Other roles use Python str.strip semantics.
chat_span PROC FRAME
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
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    mov r13, rcx
    mov rbx, [rcx]
    mov rsi, [rcx+MSG_LEN]
    add rsi, rbx                    ; Exclusive end, checked by tok_chat
    mov rdi, rsi                    ; First non-space, or end
    mov r12, rsi                    ; End of last non-space
span_loop:
    cmp rbx, rsi
    je span_done
    movzx eax, BYTE PTR [rbx]
    cmp eax, 80h
    jae multibyte
    lea rdx, [rbx+1]
    cmp eax, '<'
    je check_special
    sub eax, 9
    cmp eax, 4                      ; U+0009..000D
    jbe advance_span
    sub eax, 1Ch - 9
    cmp eax, 4                      ; U+001C..0020
    jbe advance_span
    jmp keep_scalar

check_special:
    lea r8, reserved
next_marker:
    mov rcx, rbx
marker_byte:
    mov al, [r8]
    inc r8
    test al, al
    jz special_found
    cmp rcx, rsi
    je skip_marker
    cmp al, [rcx]
    jne skip_marker
    inc rcx
    jmp marker_byte
skip_marker:
    cmp BYTE PTR [r8], 0
    lea r8, [r8+1]
    jne skip_marker
    cmp BYTE PTR [r8], 0
    jne next_marker
    jmp keep_scalar

multibyte:
    mov rcx, rbx
    mov rdx, rsi
    sub rdx, rbx
    call tok_utf8
    test eax, eax
    jz malformed
    mov edx, eax
    add rdx, rbx
    cmp eax, 4
    je keep_scalar
    movzx ecx, WORD PTR [rbx]
    cmp eax, 3
    je three_bytes
    cmp ecx, 85C2h                  ; U+0085
    je advance_span
    cmp ecx, 0A0C2h                 ; U+00A0
    je advance_span
    jmp keep_scalar
three_bytes:
    movzx eax, BYTE PTR [rbx+2]
    cmp ecx, 80E2h
    jne other_spaces
    cmp eax, 8Ah                    ; U+2000..200A (validated continuation)
    jbe advance_span
    cmp eax, 0A8h                   ; U+2028
    je advance_span
    cmp eax, 0A9h                   ; U+2029
    je advance_span
    cmp eax, 0AFh                   ; U+202F
    je advance_span
    jmp keep_scalar
other_spaces:
    shl eax, 16
    or eax, ecx
    cmp eax, 809AE1h                ; U+1680
    je advance_span
    cmp eax, 9F81E2h                ; U+205F
    je advance_span
    cmp eax, 8080E3h                ; U+3000
    je advance_span
keep_scalar:
    cmp rdi, rsi
    cmove rdi, rbx
    mov r12, rdx
advance_span:
    mov rbx, rdx
    jmp span_loop

span_done:
    mov rdx, rdi
    mov r8, r12
    sub r8, rdi
    cmp QWORD PTR [r13+MSG_ROLE], 0
    jne span_ok
    mov rdx, [r13]
    mov r8, [r13+MSG_LEN]
span_ok:
    xor eax, eax
    jmp span_return
special_found:
    mov eax, 13
    jmp span_return
malformed:
    mov eax, 1113
span_return:
    add rsp, 20h
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
chat_span ENDP

; RDI is the write cursor, R15 the exclusive allocation limit.
copy_span MACRO
    mov rax, r15
    sub rax, rdi
    cmp rcx, rax
    ja render_too_large
    rep movsb
ENDM

emit_text MACRO symbol:req
    lea rsi, symbol
    mov ecx, SIZEOF symbol
    copy_span
ENDM

emit_message MACRO
    mov rcx, rbx
    call chat_span
    test eax, eax
    jnz release_text
    mov rsi, rdx
    mov rcx, r8
    copy_span
    add rbx, MSG_BYTES
ENDM

; EAX holds ERROR_INVALID_PARAMETER throughout the initial validation.
; The caller is responsible for providing live, mapped buffers.
chat_range MACRO base:req, bytes:req
    cmp base, 10000h
    jb chat_return
    mov r11, base
    add r11, bytes
    jc chat_return
    shr r11, 47
    jnz chat_return
ENDM

; RCX = tokenizer, RDX = messages {UTF-8 ptr, bytes, role}, R8 = count,
; R9 = output {DWORD* ids, QWORD capacity, QWORD written}. Roles are
; 0 system, 1 user, 2 assistant. Output is valid only on EAX = 0.
tok_chat PROC FRAME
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
    chat_range r9, 24
    mov QWORD PTR [r9+TO_WRITTEN], 0
    chat_range rcx, TK_BYTES
    lea r10, [r8-1]
    cmp r10, MAX_MESSAGES-1
    ja chat_return
    imul r12, r8, MSG_BYTES
    chat_range rdx, r12
    add r12, rdx
    mov rbx, rdx
    mov r13, rcx
    mov r14, r9

    ; Validate all roles and lengths before reading any message content.
    xor edi, edi
    xor r10d, r10d
    cmp QWORD PTR [rdx+MSG_ROLE], 0
    setne r10b                      ; Optional system, otherwise expect user
validate_message:
    cmp [rdx+MSG_ROLE], r10
    jne bad_role
    cmp r10d, 1
    sete r10b
    inc r10d                        ; user -> assistant, otherwise -> user
    mov rcx, [rdx+MSG_LEN]
    cmp rcx, TK_LIMIT
    ja input_too_large
    test rcx, rcx
    jz next_message
    mov rsi, [rdx]
    chat_range rsi, rcx
    add rdi, rcx
    cmp rdi, TK_LIMIT
    ja input_too_large
next_message:
    add rdx, MSG_BYTES
    cmp rdx, r12
    jb validate_message
    cmp r10d, 2                     ; Last role must have been user
    jne bad_role

    ; Bound the untrimmed rendering by the longest possible turn prefix.
    ; Trimmed results can still fit even if this upper bound exceeds 1 MiB.
    imul ecx, r8d, SIZEOF model_turn + SIZEOF turn_end
    lea ecx, [rcx+rdi+SIZEOF bos_text+SIZEOF model_turn]
    mov r15d, TK_LIMIT
    cmp ecx, r15d
    cmovb r15d, ecx
    mov ecx, r15d
    mov QWORD PTR [rsp+20h], 0
    lea rdx, [rsp+20h]
    call alloc_pages
    test eax, eax
    jnz chat_return
    mov rdi, [rsp+20h]
    add r15, rdi

    emit_text bos_text
    cmp QWORD PTR [rbx+MSG_ROLE], 0
    jne render_turn
    emit_text user_turn
    emit_message
    emit_text system_break
    jmp render_body
render_turn:
    cmp QWORD PTR [rbx+MSG_ROLE], 1
    jne render_assistant
    emit_text user_turn
    jmp render_body
render_assistant:
    emit_text model_turn
render_body:
    emit_message
    emit_text turn_end
    cmp rbx, r12
    jb render_turn
    emit_text model_turn

    mov rcx, r13
    mov rdx, [rsp+20h]
    mov r8, rdi
    sub r8, rdx
    mov r9, r14
    call tok_encode
    jmp release_text
render_too_large:
    mov eax, 223
release_text:
    mov ebx, eax
    lea rcx, [rsp+20h]
    call free_pages
    test ebx, ebx
    cmovnz eax, ebx
    test eax, eax
    jz chat_return
    mov QWORD PTR [r14+TO_WRITTEN], 0
    jmp chat_return
bad_role:
    mov eax, 13
    jmp chat_return
input_too_large:
    mov eax, 223
chat_return:
    add rsp, 30h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
tok_chat ENDP

END
