; A live console session owns one tokenizer, model, KV cache and UTF-8 log.
; The next prompt is always rendered through tok_chat so BPE merges, strip
; and turn markers match a fresh render of exactly the displayed history.
OPTION CASEMAP:NONE
INCLUDE chat.inc
EXTERN token_path:PROC, tok_open:PROC, tok_close:PROC
EXTERN chat_prepare:PROC, log_release:PROC, log_append:PROC
EXTERN model_open:PROC, model_close:PROC, kv_open:PROC, kv_close:PROC, kv_clear:PROC
EXTERN gemma_generate_cached:PROC, stream_decode:PROC, write_utf8:PROC
EXTERN alloc_pages:PROC, free_pages:PROC, timer_frequency:PROC, timer_now:PROC
EXTERN print_number:PROC, report_stop_reason:PROC
PUBLIC chat_open, chat_close, chat_clear, chat_turn

.const
k_prompt    db 'prompt_tokens=',0
k_reused    db 'reused_tokens=',0
k_generated db 'generated_tokens=',0
k_first     db 'first_output_us=',0
k_time      db 'turn_us=',0
line_break  db 13,10

.code
; RCX = address of session owner. Release in reverse order.
chat_close PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov eax, 87
    cmp rcx, 10000h
    jb closed
    mov rsi, rcx
    mov rbx, [rcx]
    xor eax, eax
    test rbx, rbx
    jz closed
    mov rcx, rbx
    call log_release
    mov edi, eax
    lea rcx, [rbx+C_KV]
    call kv_close
    test edi, edi
    cmovz edi, eax
    lea rcx, [rbx+C_MODEL]
    call model_close
    test edi, edi
    cmovz edi, eax
    lea rcx, [rbx+C_TOK]
    call tok_close
    test edi, edi
    cmovz edi, eax
    mov rcx, rsi
    call free_pages
    test edi, edi
    cmovnz eax, edi
closed:
    add rsp, 20h
    pop rdi
    pop rsi
    pop rbx
    ret
chat_close ENDP

; RCX = directory, RDX = address of zero QWORD, R8D = limit, R9D = stats.
chat_open PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 30h
    .allocstack 30h
    .endprolog
    mov eax, 87
    cmp rcx, 10000h
    jb open_done
    cmp rdx, 10000h
    jb open_done
    cmp qword ptr [rdx], 0
    jne open_done
    lea r10d, [r8-1]
    cmp r10d, SEQ_LIMIT
    jae open_done
    mov rsi, rcx
    mov rdi, rdx
    mov [rsp+20h], r8d
    mov [rsp+24h], r9d
    mov ecx, C_BYTES
    call alloc_pages
    test eax, eax
    jnz open_done
    mov rbx, [rdi]
    mov dword ptr [rbx+C_CTX], SEQ_LIMIT
    mov eax, [rsp+20h]
    mov [rbx+C_GEN+G_LIMIT], eax
    lea rax, [rbx+C_REPLY]
    mov [rbx+C_GEN+G_IDS], rax
    mov qword ptr [rbx+C_GEN+G_CAPACITY], SEQ_LIMIT
    lea rax, emit_piece
    mov [rbx+C_GEN+G_CALLBACK], rax
    mov [rbx+C_GEN+G_USER], rbx
    lea rax, [rbx+C_PROMPT]
    mov [rbx+C_REQUEST+TO_DATA], rax
    mov qword ptr [rbx+C_REQUEST+TO_CAPACITY], SEQ_LIMIT
    mov eax, [rsp+24h]
    mov [rbx+C_STATS], eax
    test eax, eax
    jz load_chat
    lea rcx, [rbx+C_HZ]
    call timer_frequency
    test eax, eax
    jnz open_error
load_chat:
    mov rcx, rsi
    lea rdx, [rbx+C_PROMPT]           ; temporary path, not yet a prompt
    call token_path
    test eax, eax
    jnz open_error
    lea rcx, [rbx+C_PROMPT]
    lea rdx, [rbx+C_TOK]
    call tok_open
    test eax, eax
    jnz open_error
    mov rcx, rsi
    lea rdx, [rbx+C_MODEL]
    call model_open
    test eax, eax
    jnz open_error
    mov rcx, [rbx+C_MODEL]
    lea rdx, [rbx+C_KV]
    call kv_open
    test eax, eax
    jz open_done
open_error:
    mov esi, eax
    mov rcx, rdi
    call chat_close
    mov eax, esi
open_done:
    add rsp, 30h
    pop rdi
    pop rsi
    pop rbx
    ret
chat_open ENDP

; An empty log must also have zero valid KV rows, even for a repeated prompt.
chat_clear PROC FRAME
    push rbx
    .pushreg rbx
    push rdi
    .pushreg rdi
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    mov rbx, rcx
    mov rcx, [rcx+C_KV]
    call kv_clear
    test eax, eax
    jnz clear_done
    mov rcx, rbx
    call log_release
    test eax, eax
    jnz clear_done
    mov [rbx+C_NMSG], eax
    lea rdi, [rbx+C_SLEN]
    mov ecx, (C_BYTES-C_SLEN)/8
    rep stosq                        ; forget message descriptors, IDs and text
clear_done:
    add rsp, 28h
    pop rdi
    pop rbx
    ret
chat_clear ENDP

; Per-token callback. Pass pending bytes from the borrowed ID span to
; stream_decode. Write precisely the bytes that were appended to the log.
emit_piece PROC PRIVATE FRAME
    push rbx
    .pushreg rbx
    sub rsp, 40h
    .allocstack 40h
    .endprolog
    mov rbx, rcx
    xor eax, eax
    test r9d, r9d
    setnz al
    mov [rsp+20h+28], eax
    mov eax, [rbx+C_CONSUMED]
    lea rdx, [rdx+rax*4]
    sub r8d, eax
    mov eax, [rbx+C_NEXT]
    lea rcx, [rbx+rax+C_TEXT]
    mov [rsp+20h+TO_DATA], rcx
    mov ecx, C_MAX_TEXT
    sub ecx, eax
    mov [rsp+20h+TO_CAPACITY], rcx
    mov rcx, [rbx+C_TOK]
    lea r9, [rsp+20h]
    call stream_decode
    test eax, eax
    jnz emit_done
    mov edx, [rsp+20h+24]
    add [rbx+C_CONSUMED], edx
    mov edx, [rsp+20h+TO_WRITTEN]
    test edx, edx
    jz emit_done
    add [rbx+C_NEXT], edx
    mov rcx, [rsp+20h+TO_DATA]
    mov r8d, -11
    call write_utf8
    test eax, eax
    jnz emit_done
    cmp dword ptr [rbx+C_STATS], 0
    je emit_done
    cmp qword ptr [rbx+C_FIRST], 0
    jne emit_done
    lea rcx, [rbx+C_FIRST]
    call timer_now
emit_done:
    add rsp, 40h
    pop rbx
    ret
emit_piece ENDP

stat MACRO key:req
    lea rcx, key
    mov r8d, -12
    call print_number
    test eax, eax
    jnz turn_done
ENDM

; RDX = microseconds since the beginning of this turn. Use the full
; 128-bit product so long requests do not overflow the tick conversion.
elapsed MACRO field:req
    mov rax, [rbx+field]
    sub rax, [rbx+C_START]
    mov ecx, 1000000
    mul rcx
    div qword ptr [rbx+C_HZ]
    mov rdx, rax
ENDM

; RCX = session, RDX = UTF8 text, R8 = byte count. Only completed turns
; are visible to tok_chat. A rejected question never enters the log.
chat_turn PROC FRAME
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
    mov rbx, rcx
    mov rsi, rdx
    mov r13, r8
    mov eax, 223
    cmp r8, TK_LIMIT
    ja turn_done
    mov [rbx+C_NEXT], r8d
    mov eax, [rbx+C_NMSG]
    cmp eax, SEQ_LIMIT-2
    ja too_long
    imul eax, eax, MSG_SIZE
    lea r12, [rbx+rax+C_MSG]
    cmp dword ptr [rbx+C_STATS], 0
    je make_prompt
    mov qword ptr [rbx+C_FIRST], 0
    lea rcx, [rbx+C_START]
    call timer_now
    test eax, eax
    jnz turn_done
make_prompt:
    lea rdi, [rbx+C_TEXT]
    mov [r12], rdi
    mov [r12+8], r13
    mov qword ptr [r12+16], 1
    mov rcx, r13
    rep movsb
    mov [r12+MSG_SIZE], rdi
    mov qword ptr [r12+MSG_SIZE+16], 2
    mov rcx, rbx
    call chat_prepare
    test eax, eax
    jnz turn_done
    mov r8, [rbx+C_REQUEST+TO_WRITTEN]
    cmp r8, SEQ_LIMIT
    jae too_long
    mov dword ptr [rbx+C_CONSUMED], 0
    mov rcx, [rbx+C_KV]
    lea rdx, [rbx+C_PROMPT]
    lea r9, [rbx+C_GEN]
    call gemma_generate_cached
    test eax, eax
    jnz turn_done
    mov rcx, rbx
    call log_append
    test eax, eax
    jnz turn_done
    mov ecx, [rbx+C_NEXT]
    cmp ecx, r13d
    je end_line
    cmp byte ptr [rbx+rcx+C_TEXT-1], 10
    je report
end_line:
    ; This delimiter belongs only to the terminal, never to the history.
    lea rcx, line_break
    mov edx, 2
    mov r8d, -11
    call write_utf8
    test eax, eax
    jnz turn_done
report:
    cmp dword ptr [rbx+C_STATS], 0
    je turn_done
    lea rcx, [rbx+C_END]
    call timer_now
    test eax, eax
    jnz turn_done
    mov rdx, [rbx+C_REQUEST+TO_WRITTEN]
    stat k_prompt
    mov rax, [rbx+C_KV]
    mov edx, [rax+K_REUSED]
    stat k_reused
    mov edx, [rbx+C_GEN+G_WRITTEN]
    stat k_generated
    xor edx, edx
    cmp qword ptr [rbx+C_FIRST], 0
    je no_text
    elapsed C_FIRST
no_text:
    stat k_first
    elapsed C_END
    stat k_time
    mov ecx, [rbx+C_GEN+G_REASON]
    call report_stop_reason
    jmp turn_done
too_long:
    mov eax, 223
turn_done:
    add rsp, 20h
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
chat_turn ENDP
END
