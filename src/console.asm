; UTF-8 at the application boundary. Use UTF-16 only for native consoles.
; File and pipe output is byte-for-byte, independent of the console code page.
option casemap:none

EXTERN GetStdHandle:PROC, GetConsoleMode:PROC, GetLastError:PROC
EXTERN ReadConsoleW:PROC, WriteConsoleW:PROC, ReadFile:PROC, WriteFile:PROC
EXTERN MultiByteToWideChar:PROC, WideCharToMultiByte:PROC
PUBLIC write_utf8, read_stdin_utf8

CP_UTF8                    EQU 65001
MB_ERR_INVALID_CHARS       EQU 8
WC_ERR_INVALID_CHARS       EQU 80h
ERROR_INVALID_HANDLE       EQU 6
ERROR_WRITE_FAULT          EQU 29
ERROR_BROKEN_PIPE          EQU 109
ERROR_INVALID_PARAMETER    EQU 87
ERROR_NO_UNICODE_TRANSLATION EQU 1113

.code

; RCX = bytes, EDX = positive length. Leave a truncated final code point
; for the next read. MultiByteToWideChar handles actual validation.
utf8_prefix PROC
    mov eax, edx
scan_tail:
    dec eax
    movzx r8d, byte ptr [rcx+rax]
    cmp r8d, 80h
    jb complete
    cmp r8d, 0C0h
    jae lead_byte
    test eax, eax
    jnz scan_tail
    jmp complete
lead_byte:
    mov r9d, 4
    cmp r8d, 0F0h
    sbb r9d, 0
    cmp r8d, 0E0h
    sbb r9d, 0
    add r9d, eax
    cmp r9d, edx
    ja truncated
complete:
    mov eax, edx
truncated:
    ret
utf8_prefix ENDP

; RCX = complete UTF-8 string, EDX = byte count, R8D = -11 or -12.
; Return zero or a Win32 error. The stack buffer holds at most 1024 WCHARs.
OUT_CHUNK EQU 1024
OUT_FRAME EQU 64 + 2 * OUT_CHUNK
write_utf8 PROC FRAME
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
    sub rsp, OUT_FRAME
    .allocstack OUT_FRAME
    .endprolog

    test edx, edx
    jz out_ok
    mov rsi, rcx
    mov edi, edx
    mov ecx, r8d
    call GetStdHandle
    test rax, rax
    jz out_invalid
    cmp rax, -1
    je out_error
    mov rbx, rax
    mov rcx, rax
    lea rdx, [rsp+48]
    call GetConsoleMode
    test eax, eax
    jz out_bytes

out_chunk_start:
    mov eax, edi
    cmp edi, OUT_CHUNK
    jbe out_convert
    mov rcx, rsi
    mov edx, OUT_CHUNK
    call utf8_prefix
out_convert:
    mov ecx, CP_UTF8
    mov edx, MB_ERR_INVALID_CHARS
    mov r8, rsi
    mov r9d, eax
    add rsi, rax
    sub edi, eax
    lea r12, [rsp+64]
    mov [rsp+32], r12
    mov dword ptr [rsp+40], OUT_CHUNK
    call MultiByteToWideChar
    test eax, eax
    jz out_error
    mov r13d, eax
out_wide:
    mov rcx, rbx
    mov rdx, r12
    mov r8d, r13d
    lea r9, [rsp+48]
    mov qword ptr [rsp+32], 0
    call WriteConsoleW
    test eax, eax
    jz out_error
    mov eax, [rsp+48]
    test eax, eax
    jz out_stalled
    lea r12, [r12+rax*2]
    sub r13d, eax
    jnz out_wide
    test edi, edi
    jnz out_chunk_start
    jmp out_ok

out_bytes:
    mov rcx, rbx
    mov rdx, rsi
    mov r8d, 65536
    cmp edi, r8d
    cmovb r8d, edi
    lea r9, [rsp+48]
    mov qword ptr [rsp+32], 0
    call WriteFile
    test eax, eax
    jz out_error
    mov eax, [rsp+48]
    test eax, eax
    jz out_stalled
    add rsi, rax
    sub edi, eax
    jnz out_bytes
out_ok:
    xor eax, eax
    jmp out_return
out_stalled:
    mov eax, ERROR_WRITE_FAULT
    jmp out_return
out_invalid:
    mov eax, ERROR_INVALID_HANDLE
    jmp out_return
out_error:
    call GetLastError
out_return:
    add rsp, OUT_FRAME
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
write_utf8 ENDP

; RCX = consumer function, RDX = user context. Call it with (RCX = bytes,
; EDX = byte count, R8 = context) for each nonempty chunk. Bytes are valid
; until it returns. A nonzero EAX stops the stream and propagates the error.
; Native console input stops on an empty line, pipe/file input stops at EOF.
; R13 points to adjacent input and conversion buffers. Redirected input
; reuses both as a single byte buffer. EDI counts pending bytes or WCHARs.
IN_WORDS EQU 512
IN_BYTES EQU 5 * IN_WORDS
CONSUMER EQU 72
CONTEXT_PTR EQU 80
IN_FRAME EQU 96 + IN_BYTES
read_stdin_utf8 PROC FRAME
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
    sub rsp, IN_FRAME
    .allocstack IN_FRAME
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz in_return
    mov [rsp+CONSUMER], rcx
    mov [rsp+CONTEXT_PTR], rdx
    lea r13, [rsp+96]
    xor edi, edi
    xor r12d, r12d
    mov ecx, -10
    call GetStdHandle
    test rax, rax
    jz in_invalid
    cmp rax, -1
    je in_error
    mov rbx, rax
    mov rcx, rax
    lea rdx, [rsp+64]
    call GetConsoleMode
    test eax, eax
    jz in_bytes

in_wide:
    mov rcx, rbx
    lea rdx, [r13+rdi*2]
    mov r8d, IN_WORDS
    sub r8d, edi
    lea r9, [rsp+64]
    mov qword ptr [rsp+32], 0
    call ReadConsoleW
    test eax, eax
    jz in_error
    mov esi, [rsp+64]
    test esi, esi
    jz in_console_end
    add esi, edi
    test r12d, r12d             ; continuing a long line?
    jnz in_last_word
    cmp esi, 2
    jne in_last_word
    cmp dword ptr [r13], 000A000Dh
    je in_ok
in_last_word:
    movzx eax, word ptr [r13+rsi*2-2]
    cmp eax, 10
    setne r12b
    xor edi, edi
    and eax, 0FC00h
    cmp eax, 0D800h
    jne in_convert
    inc edi                     ; carry the high surrogate into the next read
    dec esi
    jz in_wide
in_convert:
    mov ecx, CP_UTF8
    mov edx, WC_ERR_INVALID_CHARS
    mov r8, r13
    mov r9d, esi
    lea rax, [r13+2*IN_WORDS]
    mov [rsp+32], rax
    mov dword ptr [rsp+40], 3*IN_WORDS
    mov qword ptr [rsp+48], 0
    mov qword ptr [rsp+56], 0
    call WideCharToMultiByte
    test eax, eax
    jz in_error
    lea rcx, [r13+2*IN_WORDS]
    mov edx, eax
    mov r8, [rsp+CONTEXT_PTR]
    call qword ptr [rsp+CONSUMER]
    test eax, eax
    jnz in_return
    test edi, edi
    jz in_wide
    mov ax, [r13+rsi*2]
    mov [r13], ax
    jmp in_wide

in_bytes:
    mov rcx, rbx
    lea rdx, [r13+rdi]
    mov r8d, IN_BYTES
    sub r8d, edi
    lea r9, [rsp+64]
    mov qword ptr [rsp+32], 0
    call ReadFile
    test eax, eax
    jnz in_read
    call GetLastError
    cmp eax, ERROR_BROKEN_PIPE
    jne in_return
    jmp in_eof
in_read:
    mov esi, [rsp+64]
    test esi, esi
    jz in_eof
    add esi, edi
    mov rcx, r13
    mov edx, esi
    call utf8_prefix
    mov edi, esi
    sub edi, eax
    mov esi, eax
    test eax, eax
    jz in_bytes                     ; only an incomplete code point so far
    mov rcx, r13
    mov edx, eax
    mov r8, [rsp+CONTEXT_PTR]
    call qword ptr [rsp+CONSUMER]
    test eax, eax
    jnz in_return
    test edi, edi
    jz in_bytes
    lea rsi, [r13+rsi]
    mov ecx, edi
    mov rdi, r13
    mov edx, ecx
    rep movsb
    mov edi, edx
    jmp in_bytes
in_eof:
    ; Flush a final incomplete sequence to files/pipes. Consoles reject it.
    test edi, edi
    jz in_ok
    mov rcx, r13
    mov edx, edi
    mov r8, [rsp+CONTEXT_PTR]
    call qword ptr [rsp+CONSUMER]
    jmp in_return
in_console_end:
    test edi, edi
    jz in_ok
    mov eax, ERROR_NO_UNICODE_TRANSLATION
    jmp in_return
in_invalid:
    mov eax, ERROR_INVALID_HANDLE
    jmp in_return
in_error:
    call GetLastError
    jmp in_return
in_ok:
    xor eax, eax
in_return:
    add rsp, IN_FRAME
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
read_stdin_utf8 ENDP
END
