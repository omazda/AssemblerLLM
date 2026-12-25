; Native one-shot answer. Keep diagnostics on stderr and generated UTF-8
; on stdout. The tokenizer remains open until the complete run is decoded.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc
INCLUDE cached_generation.inc
INCLUDE blocks.inc
EXTERN gemma_generate_cached:PROC, model_open:PROC, model_close:PROC
EXTERN kv_open:PROC, kv_close:PROC
EXTERN tok_decode_clean:PROC, print_number:PROC, write_utf8:PROC
EXTERN timer_now:PROC, timer_frequency:PROC, GetStdHandle:PROC, GetConsoleMode:PROC
PUBLIC ask_once, report_stop_reason

; Reuse the token CLI's 8 MiB input area. Reserve N DWORD IDs and at most
; 93 bytes per decoded piece. Two more bytes are available for console CRLF.
ID_BYTES EQU SEQ_LIMIT * 4
OUT_BYTES EQU SEQ_LIMIT * TK_MAX_PIECE
.errnz (ID_BYTES + OUT_BYTES + 2) GT (8 * TK_LIMIT)
OWNER EQU 20h
GEN   EQU 28h
CACHE      EQU GEN+G_CACHED_BYTES
START_TICK EQU CACHE+8
END_TICK   EQU CACHE+16
FREQUENCY  EQU CACHE+24
CON_MODE   EQU CACHE+32

.const
prompt_key db 'prompt_tokens=',0
output_key db 'generated_tokens=',0
time_key   db 'generation_us=',0
end_eos    db 'stop_reason=eos',13,10
eos_bytes EQU $-end_eos
end_turn   db 'stop_reason=end_of_turn',13,10
turn_bytes EQU $-end_turn
end_limit  db 'stop_reason=limit',13,10
limit_bytes EQU $-end_limit
end_window db 'stop_reason=context',13,10
window_bytes EQU $-end_window

stat_number MACRO key:req
    lea rcx, key
    mov r8d, -12
    call print_number
    test eax, eax
    jnz ask_done
ENDM

.code
; ECX = STOP_*. Both --chat and --ask use the same diagnostic names.
report_stop_reason PROC
    mov eax, ecx
    lea rcx, end_eos
    mov edx, eos_bytes
    cmp eax, STOP_EOS
    je report_stop
    lea rcx, end_turn
    mov edx, turn_bytes
    cmp eax, STOP_TURN
    je report_stop
    lea rcx, end_limit
    mov edx, limit_bytes
    cmp eax, STOP_LIMIT
    je report_stop
    lea rcx, end_window
    mov edx, window_bytes
report_stop:
    mov r8d, -12
    jmp write_utf8
report_stop_reason ENDP

; RCX = directory UTF16Z, RDX = tokenizer, R8 = prompt description,
; R9 = {limit DWORD, stats DWORD, input workspace QWORD}.
ask_once PROC FRAME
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
    sub rsp, 90h
    .allocstack 90h
    .endprolog
    mov rsi, rdx
    mov rdi, r8
    mov r12, [rdi+TO_WRITTEN]
    mov eax, 223
    cmp r12, SEQ_LIMIT
    jae ask_done
    mov r13d, [r9+4]
    mov eax, [r9]
    mov [rsp+GEN+G_LIMIT], eax
    mov rax, [r9+8]
    mov [rsp+GEN+G_IDS], rax
    mov qword ptr [rsp+GEN+G_CAPACITY], SEQ_LIMIT
    mov dword ptr [rsp+GEN+G_RESERVED], 0
    mov qword ptr [rsp+GEN+G_FIRST_LOGITS], 0
    mov qword ptr [rsp+GEN+G_CALLBACK], 0
    mov qword ptr [rsp+GEN+G_USER], 0
    mov qword ptr [rsp+CACHE], 0
    mov qword ptr [rsp+OWNER], 0
    lea rdx, [rsp+OWNER]
    call model_open
    test eax, eax
    jnz ask_done
    mov rcx, [rsp+OWNER]
    lea rdx, [rsp+CACHE]
    call kv_open
    test eax, eax
    jnz ask_close
    test r13d, r13d
    jz ask_run
    lea rcx, [rsp+FREQUENCY]
    call timer_frequency
    test eax, eax
    jnz ask_close
    lea rcx, [rsp+START_TICK]
    call timer_now
    test eax, eax
    jnz ask_close
ask_run:
    mov rcx, [rsp+CACHE]
    mov rdx, [rdi+TO_DATA]
    mov r8d, r12d
    lea r9, [rsp+GEN]
    call gemma_generate_cached
    test eax, eax
    jnz ask_close
    test r13d, r13d
    jz ask_close
    lea rcx, [rsp+END_TICK]
    call timer_now
ask_close:
    mov ebx, eax
    lea rcx, [rsp+CACHE]
    call kv_close
    test ebx, ebx
    cmovz ebx, eax
    lea rcx, [rsp+OWNER]
    call model_close
    test ebx, ebx
    cmovnz eax, ebx
    test eax, eax
    jnz ask_done

    ; Decode as one run, including byte fallback across token boundaries.
    mov rdx, [rsp+GEN+G_IDS]
    lea rax, [rdx+ID_BYTES]
    mov [rdi+TO_DATA], rax
    mov qword ptr [rdi+TO_CAPACITY], OUT_BYTES
    mov r8d, [rsp+GEN+G_WRITTEN]
    mov r9, rdi
    mov rcx, rsi
    call tok_decode_clean
    test eax, eax
    jnz ask_done
    ; Preserve exact bytes in pipes/files. Keep a native terminal prompt
    ; on its own line even when the decoded answer lacks a final newline.
    mov ecx, -11
    call GetStdHandle
    mov rcx, rax
    lea rdx, [rsp+CON_MODE]
    call GetConsoleMode
    test eax, eax
    jz stats
    mov rdx, [rdi+TO_WRITTEN]
    mov rcx, [rdi+TO_DATA]
    test rdx, rdx
    jz newline
    cmp byte ptr [rcx+rdx-1], 10
    je stats
newline:
    mov word ptr [rcx+rdx], 0A0Dh
    add qword ptr [rdi+TO_WRITTEN], 2
stats:
    xor eax, eax
    test r13d, r13d
    jz ask_done
    ; Convert ticks in two parts to avoid overflowing on long requests.
    mov rcx, [rsp+FREQUENCY]
    test rcx, rcx
    jle timer_invalid
    mov rax, [rsp+END_TICK]
    sub rax, [rsp+START_TICK]
    js timer_invalid
    xor edx, edx
    div rcx
    imul rbx, rax, 1000000
    jo timer_invalid
    imul rax, rdx, 1000000
    jo timer_invalid
    xor edx, edx
    div rcx
    add rbx, rax
    mov edx, r12d
    stat_number prompt_key
    mov edx, [rsp+GEN+G_WRITTEN]
    stat_number output_key
    mov rdx, rbx
    stat_number time_key
    mov ecx, [rsp+GEN+G_REASON]
    call report_stop_reason
    jmp ask_done
timer_invalid:
    mov eax, 13
ask_done:
    add rsp, 90h
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
ask_once ENDP
END
