; One message per line. Only the session writes model output and its newline.
; Native console input is UTF-16. Redirected input stays UTF-8 throughout.
OPTION CASEMAP:NONE

EXTERN GetStdHandle:PROC, GetConsoleMode:PROC, GetLastError:PROC
EXTERN ReadConsoleW:PROC, ReadFile:PROC, WideCharToMultiByte:PROC
EXTERN write_utf8:PROC, alloc_pages:PROC, free_pages:PROC
EXTERN chat_open:PROC, chat_close:PROC, chat_turn:PROC, chat_clear:PROC
EXTERN chat_set_context:PROC, chat_show_summary:PROC, chat_history:PROC, chat_compact:PROC
PUBLIC chat_cli

STDOUT_ID      EQU -11
STDERR_ID      EQU -12
END_CHAT       EQU -1
MAX_LINE       EQU 100000h
; Allow a trailing CR plus one extra code unit to mark overflow.
MAX_UNITS      EQU MAX_LINE + 2
UTF8_OFFSET    EQU 2 * MAX_UNITS
CHUNK_BYTES    EQU 2048

; UI state, owned by chat_cli.
S_OWNER        EQU 0
S_BUFFER       EQU 8
S_STDIN        EQU 16
S_WIDE         EQU 24
S_TTY          EQU 28

.const
greeting db 'Чат с Gemma. Отправьте сообщение клавишей Enter. Для справки введите /help.',13,10
user_prompt db 'Вы> '
model_prompt db 'Gemma> '
cleared db 'История очищена.',13,10
help_text db '/help     Показать команды',13,10
          db '/history  Показать историю разговора',13,10
          db '/summary  Показать последнюю сводку',13,10
          db '/compact  Создать сводку сейчас. Ctrl+C отменяет создание сводки и пересчёт контекста.',13,10
          db '/clear    Очистить историю и начать новый разговор',13,10
          db '/exit     Завершить чат',13,10
help_len EQU $ - help_text
cmd_help db '/help'
cmd_history db '/history'
cmd_summary db '/summary'
cmd_compact db '/compact'
cmd_clear db '/clear'
cmd_exit db '/exit'
bad_text db 'Не удалось обработать сообщение. Проверьте текст и повторите ввод.',13,10
bad_utf8 db 'Сообщение пропущено. Проверьте кодировку UTF-8.',13,10
oversize db 'Сообщение пропущено. Сократите строку до 1 МиБ в кодировке UTF-8.',13,10
too_long db 'Недостаточно места в контексте. История сохранена. Сократите сообщение или введите /clear.',13,10
cancelled db 'Создание сводки отменено. История сохранена. Сократите сообщение или введите /clear.',13,10
no_summary db 'Для сводки пока недостаточно сообщений. Продолжите разговор.',13,10
rejected db 'Сводка не принята. История сохранена. Сократите сообщение или введите /clear.',13,10
line_end db 13,10

.code
write_text MACRO msg:req, stream:req
    lea rcx, msg
    mov edx, SIZEOF msg
    mov r8d, stream
    call write_utf8
ENDM

; Match the full command, never a prefix of a message.
try_command MACRO marker:req, target:req
    LOCAL miss
    cmp r8d, SIZEOF marker
    jne miss
    mov rsi, rdx
    lea rdi, marker
    mov ecx, r8d
    repe cmpsb
    je target
miss:
ENDM

; RCX = UI state, EDX = complete line length in bytes or WCHARs, excluding LF.
; Return END_CHAT on /exit, zero to continue, or a fatal Win32 error.
chat_line PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 50h
    .allocstack 50h
    .endprolog
    mov rbx, rcx
    test edx, edx
    jz line_ok
    cmp edx, MAX_UNITS
    jae line_oversize
    mov r8d, edx
    mov rdx, [rbx+S_BUFFER]
    cmp dword ptr [rbx+S_WIDE], 0
    je line_utf8

    ; Convert only after the entire line arrives, even across surrogate splits.
    mov r9d, r8d
    mov r8, rdx
    mov ecx, 65001
    mov edx, 80h                    ; WC_ERR_INVALID_CHARS
    lea rax, [r8+UTF8_OFFSET]
    mov [rsp+20h], rax
    mov dword ptr [rsp+28h], MAX_LINE + 1
    mov qword ptr [rsp+30h], 0
    mov qword ptr [rsp+38h], 0
    call WideCharToMultiByte
    test eax, eax
    jnz converted
    call GetLastError
    cmp eax, 122
    je line_oversize
    jmp line_error
converted:
    mov r8d, eax
    mov rdx, [rbx+S_BUFFER]
    add rdx, UTF8_OFFSET
line_utf8:
    cmp byte ptr [rdx+r8-1], 13
    jne line_size
    dec r8d
    jz line_ok
line_size:
    cmp r8d, MAX_LINE
    ja line_oversize
line_left:
    cmp byte ptr [rdx], ' '
    je trim_left
    cmp byte ptr [rdx], 9
    jne line_right
trim_left:
    inc rdx
    dec r8d
    jnz line_left
    jmp line_ok
line_right:
    cmp byte ptr [rdx+r8-1], ' '
    je trim_right
    cmp byte ptr [rdx+r8-1], 9
    jne line_command
trim_right:
    dec r8d
    jnz line_right
    jmp line_ok
line_command:
    try_command cmd_exit, line_exit
    try_command cmd_clear, line_clear
    try_command cmd_help, line_help
    try_command cmd_history, line_history
    try_command cmd_summary, line_summary
    try_command cmd_compact, line_compact
    cmp dword ptr [rbx+S_WIDE], 0
    je line_turn
    cmp r8d, 1
    jne line_prompt
    cmp byte ptr [rdx], 26          ; Ctrl+Z on its own line
    je line_exit
line_prompt:
    cmp dword ptr [rbx+S_TTY], 0
    je line_turn
    mov rsi, rdx
    mov edi, r8d
    write_text model_prompt, STDOUT_ID
    test eax, eax
    jnz line_done
    mov rdx, rsi
    mov r8d, edi
line_turn:
    mov rcx, [rbx+S_OWNER]
    call chat_turn
    test eax, eax
    jz line_done
    cmp dword ptr [rbx+S_TTY], 0
    je line_error
    mov esi, eax
    write_text line_end, STDOUT_ID
    test eax, eax
    jnz line_done
    mov eax, esi
    jmp line_error
line_history:
    mov rcx, [rbx+S_OWNER]
    call chat_history
    jmp line_error
line_summary:
    mov rcx, [rbx+S_OWNER]
    call chat_show_summary
    jmp line_error
line_compact:
    mov rcx, [rbx+S_OWNER]
    call chat_compact
line_error:
    cmp eax, 1223
    je line_cancelled
    cmp eax, 1168
    je line_nothing
    cmp eax, 5023
    je line_rejected
    cmp eax, 111
    je line_long
    cmp eax, 223
    je line_long
    cmp eax, 122
    je line_long
    cmp eax, 1113
    je line_encoding
    cmp eax, 13
    jne line_done
    write_text bad_text, STDERR_ID
    jmp line_done
line_cancelled:
    write_text cancelled, STDERR_ID
    jmp line_done
line_nothing:
    write_text no_summary, STDERR_ID
    jmp line_done
line_rejected:
    write_text rejected, STDERR_ID
    jmp line_done
line_oversize:
    write_text oversize, STDERR_ID
    jmp line_done
line_long:
    write_text too_long, STDERR_ID
    jmp line_done
line_encoding:
    write_text bad_utf8, STDERR_ID
    jmp line_done
line_help:
    lea rcx, help_text
    mov edx, help_len
    mov r8d, STDERR_ID
    cmp dword ptr [rbx+S_TTY], 0
    je show_help
    mov r8d, STDOUT_ID
show_help:
    call write_utf8
    jmp line_done
line_clear:
    mov rcx, [rbx+S_OWNER]
    call chat_clear
    test eax, eax
    jnz line_done
    cmp dword ptr [rbx+S_TTY], 0
    je line_done
    write_text cleared, STDOUT_ID
    jmp line_done
line_exit:
    mov eax, END_CHAT
    jmp line_done
line_ok:
    xor eax, eax
line_done:
    add rsp, 50h
    pop rdi
    pop rsi
    pop rbx
    ret
chat_line ENDP

; RCX = directory UTF16Z, EDX = context size, R8D = generation limit, R9D = stats.
; [rsp+28h] holds the read count, [rsp+30h] UI state, [rsp+50h] raw input.
UI_FRAME EQU 50h + CHUNK_BYTES
chat_cli PROC FRAME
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
    sub rsp, UI_FRAME
    .allocstack UI_FRAME
    .endprolog
    mov edi, edx
    lea rbx, [rsp+30h]
    xor eax, eax
    mov [rbx+S_OWNER], rax
    mov [rbx+S_BUFFER], rax
    mov [rbx+S_WIDE], rax           ; also clears S_TTY
    lea rdx, [rbx+S_OWNER]
    call chat_open
    test eax, eax
    jnz ui_done
    mov rcx, [rbx+S_OWNER]
    mov edx, edi
    call chat_set_context
    test eax, eax
    jnz ui_close

    mov ecx, -10
    call GetStdHandle
    mov [rbx+S_STDIN], rax
    mov rcx, rax
    lea rdx, [rsp+28h]
    call GetConsoleMode
    mov ecx, MAX_UNITS
    test eax, eax
    jz ui_alloc
    mov dword ptr [rbx+S_WIDE], 1
    mov ecx, STDOUT_ID
    call GetStdHandle
    mov rcx, rax
    lea rdx, [rsp+28h]
    call GetConsoleMode
    mov [rbx+S_TTY], eax
    mov ecx, UTF8_OFFSET + MAX_UNITS
ui_alloc:
    lea rdx, [rbx+S_BUFFER]
    call alloc_pages
    test eax, eax
    jnz ui_close
    mov r13, [rbx+S_BUFFER]
    xor r12d, r12d                  ; accumulated units, saturated at MAX_UNITS
    lea rsi, [rsp+50h]
    mov rdi, rsi
    cmp dword ptr [rbx+S_TTY], 0
    je ui_read
    write_text greeting, STDOUT_ID
    test eax, eax
    jnz ui_release
ui_prompt:
    cmp dword ptr [rbx+S_TTY], 0
    je ui_next
    write_text user_prompt, STDOUT_ID
    test eax, eax
    jnz ui_release
ui_next:
    cmp rsi, rdi
    jb ui_consume
ui_read:
    mov rcx, [rbx+S_STDIN]
    lea rsi, [rsp+50h]
    mov rdx, rsi
    lea r9, [rsp+28h]
    mov qword ptr [rsp+20h], 0
    cmp dword ptr [rbx+S_WIDE], 0
    je ui_read_bytes
    mov r8d, CHUNK_BYTES / 2
    call ReadConsoleW
    test eax, eax
    jz ui_read_error
    mov eax, [rsp+28h]
    lea rdi, [rsi+rax*2]
    jmp ui_read_count
ui_read_bytes:
    mov r8d, CHUNK_BYTES
    call ReadFile
    test eax, eax
    jz ui_read_error
    mov eax, [rsp+28h]
    lea rdi, [rsi+rax]
ui_read_count:
    test eax, eax
    jz ui_eof
ui_consume:
    cmp dword ptr [rbx+S_WIDE], 0
    je ui_byte
    movzx eax, word ptr [rsi]
    add rsi, 2
    cmp eax, 10
    je ui_submit
    cmp r12d, MAX_UNITS
    jae ui_next
    mov [r13+r12*2], ax
    inc r12d
    jmp ui_next
ui_byte:
    movzx eax, byte ptr [rsi]
    inc rsi
    cmp eax, 10
    je ui_submit
    cmp r12d, MAX_UNITS
    jae ui_next                     ; drain oversized input up to the next LF
    mov [r13+r12], al
    inc r12d
    jmp ui_next
ui_submit:
    mov rcx, rbx
    mov edx, r12d
    call chat_line
    test eax, eax
    jnz ui_stop
    xor r12d, r12d
    jmp ui_prompt
ui_read_error:
    call GetLastError
    cmp eax, 109                    ; ERROR_BROKEN_PIPE is EOF on input
    jne ui_release
ui_eof:
    xor eax, eax
    test r12d, r12d
    jz ui_release
    mov rcx, rbx
    mov edx, r12d
    call chat_line                  ; final unterminated line
ui_stop:
    cmp eax, END_CHAT
    jne ui_release
    xor eax, eax
ui_release:
    mov esi, eax
    lea rcx, [rbx+S_BUFFER]
    call free_pages
    test esi, esi
    cmovnz eax, esi
ui_close:
    mov esi, eax
    lea rcx, [rbx+S_OWNER]
    call chat_close
    test esi, esi
    cmovnz eax, esi
ui_done:
    add rsp, UI_FRAME
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
chat_cli ENDP
END
