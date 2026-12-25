; The console invokes handlers on a separate thread. Only one CLI session
; owns this handler. Its DWORD stays borrowed until chat_cancel_end returns.
OPTION CASEMAP:NONE

EXTERN SetConsoleCtrlHandler:PROC, GetLastError:PROC
EXTERN AcquireSRWLockExclusive:PROC, ReleaseSRWLockExclusive:PROC
PUBLIC chat_cancel_begin, chat_cancel_end

.data
ALIGN 8
cancel_guard dq 0                   ; SRWLOCK_INIT
cancel_target dq 0

.code
; HandlerRoutine(DWORD event). Leave Ctrl+Break and close events to Windows.
cancel_handler PROC FRAME
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    xor eax, eax
    test ecx, ecx                   ; CTRL_C_EVENT
    jnz handler_done
    lea rcx, cancel_guard
    call AcquireSRWLockExclusive
    mov rdx, cancel_target
    xor eax, eax
    test rdx, rdx
    jz handler_unlock
    mov eax, 1
    mov dword ptr [rdx], eax
handler_unlock:
    mov [rsp+20h], eax
    lea rcx, cancel_guard
    call ReleaseSRWLockExclusive
    mov eax, [rsp+20h]
handler_done:
    add rsp, 28h
    ret
cancel_handler ENDP

; Wait for any in-flight flag store, then prevent all further access.
; Never hold the guard across SetConsoleCtrlHandler.
detach_target PROC FRAME
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    lea rcx, cancel_guard
    call AcquireSRWLockExclusive
    mov qword ptr [cancel_target], 0
    lea rcx, cancel_guard
    call ReleaseSRWLockExclusive
    add rsp, 28h
    ret
detach_target ENDP

; RCX = address of an aligned zero DWORD, polled by the inference code.
; Return zero if installed, or an error without retaining the pointer.
chat_cancel_begin PROC FRAME
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    mov eax, 87
    cmp rcx, 10000h
    jb begin_done
    test cl, 3
    jnz begin_done
    cmp dword ptr [rcx], 0
    jne begin_done
    mov [rsp+20h], rcx
    lea rcx, cancel_guard
    call AcquireSRWLockExclusive
    cmp qword ptr [cancel_target], 0
    jne begin_busy
    mov rdx, [rsp+20h]
    mov cancel_target, rdx
    lea rcx, cancel_guard
    call ReleaseSRWLockExclusive
    lea rcx, cancel_handler
    mov edx, 1
    call SetConsoleCtrlHandler
    test eax, eax
    jnz begin_ok
    call GetLastError
    mov [rsp+20h], eax
    call detach_target
    mov eax, [rsp+20h]
    jmp begin_done
begin_busy:
    lea rcx, cancel_guard
    call ReleaseSRWLockExclusive
    mov eax, 170
    jmp begin_done
begin_ok:
    xor eax, eax
begin_done:
    add rsp, 28h
    ret
chat_cancel_begin ENDP

; Called once per successful begin. A signalled DWORD is left unchanged.
; Detach even if Windows reports an error removing the handler.
chat_cancel_end PROC FRAME
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    lea rcx, cancel_handler
    xor edx, edx
    call SetConsoleCtrlHandler
    test eax, eax
    jz end_error
    xor eax, eax
    jmp end_detach
end_error:
    call GetLastError
end_detach:
    mov [rsp+20h], eax
    call detach_target
    mov eax, [rsp+20h]
    add rsp, 28h
    ret
chat_cancel_end ENDP
END
