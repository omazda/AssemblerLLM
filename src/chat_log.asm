; Immutable nodes own both strings of one completed turn. Active messages
; borrow spans into them, so compaction moves only the descriptors.
OPTION CASEMAP:NONE
INCLUDE chat.inc
EXTERN alloc_pages:PROC, free_pages:PROC, write_utf8:PROC
PUBLIC log_append, log_release, chat_history

L_NEXT   EQU 0
L_USER   EQU 8
L_ANSWER EQU 12
L_TEXT   EQU 16

.const
who_user db 'Вы> '
who_model db 'Gemma> '
newline db 13,10
empty_log db 'История пуста.',13,10

.code
log_append PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov rbx, rcx
    lea rdx, [rbx+C_HEAD]
    mov rax, [rbx+C_TAIL]
    test rax, rax
    cmovnz rdx, rax                 ; L_NEXT is the first field, initially zero
    mov ecx, [rbx+C_NEXT]
    add ecx, L_TEXT
    mov rsi, rdx
    call alloc_pages
    test eax, eax
    jnz append_done
    mov rdx, [rsi]
    mov [rbx+C_TAIL], rdx
    imul r8d, [rbx+C_NMSG], MSG_SIZE
    lea r8, [rbx+r8+C_MSG]
    mov ecx, [rbx+C_NEXT]
    mov r9d, [r8+8]
    mov [rdx+L_USER], r9d
    lea rdi, [rdx+L_TEXT]
    mov [r8], rdi
    lea r10, [rdi+r9]
    mov [r8+MSG_SIZE], r10
    mov qword ptr [r8+MSG_SIZE+16], 2
    mov r10d, ecx
    sub r10d, r9d
    mov [rdx+L_ANSWER], r10d
    mov [r8+MSG_SIZE+8], r10
    lea rsi, [rbx+C_TEXT]
    rep movsb
    add dword ptr [rbx+C_NMSG], 2
append_done:
    add rsp, 20h
    pop rdi
    pop rsi
    pop rbx
    ret
log_append ENDP

log_release PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    mov rbx, rcx
free_next:
    mov rsi, [rbx+C_HEAD]
    xor eax, eax
    test rsi, rsi
    jz log_empty
    mov rsi, [rsi+L_NEXT]
    lea rcx, [rbx+C_HEAD]
    call free_pages
    test eax, eax
    jnz free_done
    mov [rbx+C_HEAD], rsi
    jmp free_next
log_empty:
    mov [rbx+C_TAIL], rax
free_done:
    add rsp, 28h
    pop rsi
    pop rbx
    ret
log_release ENDP

show MACRO literal
    IFNB <literal>
        lea rcx, literal
        mov edx, SIZEOF literal
    ENDIF
    mov r8d, -12
    call write_utf8
    test eax, eax
    jnz history_done
ENDM

chat_history PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov rbx, [rcx+C_HEAD]
    test rbx, rbx
    jnz next_turn
    show empty_log
    jmp history_done
next_turn:
    show who_user
    lea rcx, [rbx+L_TEXT]
    mov edx, [rbx+L_USER]
    show
    show newline
    show who_model
    mov ecx, [rbx+L_USER]
    lea rcx, [rbx+rcx+L_TEXT]
    mov edx, [rbx+L_ANSWER]
    test edx, edx
    jz answer_break
    show
    mov ecx, [rbx+L_USER]
    add ecx, [rbx+L_ANSWER]
    cmp byte ptr [rbx+rcx+L_TEXT-1], 10
    je advance
answer_break:
    show newline
advance:
    mov rbx, [rbx+L_NEXT]
    test rbx, rbx
    jnz next_turn
history_done:
    add rsp, 20h
    pop rbx
    ret
chat_history ENDP
END
