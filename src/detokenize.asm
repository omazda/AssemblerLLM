; Gemma 3 decoder: Replace(U+2581, space), ByteFallback, Fuse.
; Input, vocabulary and output are separate, caller-owned buffers.
OPTION CASEMAP:NONE
EXTERN tok_utf8:PROC
PUBLIC tok_decode, tok_decode_clean

VOCAB_COUNT  EQU 262145
MAX_IDS      EQU 1048576
BYTE_BASE    EQU 238
SPECIAL      EQU 2
SKIP_MASK    EQU 20h
RUN_CURSOR   EQU 28h

; Reject null, reserved low addresses, wrapped or non-user ranges.
; The caller must still supply mapped memory and a live tokenizer.
check_range MACRO base:req, bytes:req
    cmp base, 10000h
    jb decode_bad_args
    mov r11, base
    add r11, bytes
    jc decode_bad_args
    shr r11, 47
    jnz decode_bad_args
ENDM

.code
; RCX = tokenizer, RDX = DWORD IDs, R8 = count,
; R9 = {QWORD destination, capacity in bytes, bytes written}.
; No NUL terminator. NULL destination is valid only for zero capacity.
; Only consume destination on success.
tok_decode PROC
    xor r10d, r10d
    jmp decode_ids
tok_decode ENDP

tok_decode_clean PROC
    mov r10d, SPECIAL
    jmp decode_ids
tok_decode_clean ENDP

decode_ids PROC FRAME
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

    check_range r9, 24
    mov rsi, r9
    mov qword ptr [rsi+16], 0
    cmp r8, MAX_IDS
    ja decode_too_many
    check_range rcx, VOCAB_COUNT*16
    mov r12, rcx
    mov [rsp+SKIP_MASK], r10d
    mov rdi, [rsi]                    ; next free output byte
    mov r15, [rsi+8]
    mov r11, rdi
    or r11, r15
    jz destination_ready
    check_range rdi, r15
    add r15, rdi                      ; end of output
destination_ready:
    test r8, r8
    jz decode_success
    shl r8, 2
    check_range rdx, r8
    mov r13, rdx
    lea r14, [rdx+r8]                 ; end of IDs
    xor ebx, ebx                      ; start of pending fallback bytes, or 0

decode_next:
    cmp r13, r14
    je decode_end
    mov eax, [r13]
    cmp eax, VOCAB_COUNT
    jae decode_bad_args
    mov edx, eax
    shl edx, 4
    add rdx, r12
    ; Remove special tokens before deciding where a byte run ends.
    mov ecx, [rsp+SKIP_MASK]
    test [rdx+12], ecx
    jnz advance_id
    sub eax, BYTE_BASE
    cmp eax, 255
    jbe fallback_byte
    test rbx, rbx
    jnz flush_run                     ; re-read this ordinary token afterwards

    mov r8, [rdx]
    mov ecx, [rdx+8]
    check_range r8, rcx
    test ecx, ecx
    jz advance_id
copy_text:
    cmp rdi, r15
    jae decode_capacity
    mov al, [r8]
    inc r8
    dec ecx
    cmp al, 0E2h
    jne emit
    cmp ecx, 2
    jb emit
    cmp word ptr [r8], 8196h          ; U+2581 = E2 96 81
    jne emit
    add r8, 2
    sub ecx, 2
    mov al, ' '
emit:
    mov [rdi], al
    inc rdi
    test ecx, ecx
    jnz copy_text
advance_id:
    add r13, 4
    jmp decode_next

fallback_byte:
    ; Stage bytes directly in the destination. A valid run is already final.
    cmp rdi, r15
    jae decode_capacity
    test rbx, rbx
    cmovz rbx, rdi
    mov [rdi], al
    inc rdi
    jmp advance_id

decode_end:
    test rbx, rbx
    jz decode_success
flush_run:
    mov rax, rbx
validate_scalar:
    mov [rsp+RUN_CURSOR], rax
    mov rcx, rax
    mov rdx, rdi
    sub rdx, rax
    call tok_utf8
    test eax, eax
    jz replace_run
    mov eax, eax
    add rax, [rsp+RUN_CURSOR]
    cmp rax, rdi
    jb validate_scalar
    jmp run_complete

replace_run:
    ; One invalid scalar replaces the entire run with one U+FFFD per byte.
    mov rax, rdi
    sub rax, rbx
    lea rax, [rax+rax*2]
    mov rdx, r15
    sub rdx, rbx
    cmp rax, rdx
    ja decode_capacity
    lea rdi, [rbx+rax]
write_replacement:
    mov word ptr [rbx], 0BFEFh
    mov byte ptr [rbx+2], 0BDh
    add rbx, 3
    cmp rbx, rdi
    jb write_replacement
run_complete:
    xor ebx, ebx
    jmp decode_next

decode_success:
    sub rdi, [rsi]
    mov [rsi+16], rdi
    xor eax, eax
    jmp decode_return
decode_bad_args:
    mov eax, 87
    jmp decode_return
decode_too_many:
    mov eax, 223
    jmp decode_return
decode_capacity:
    mov eax, 122
decode_return:
    add rsp, 30h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
decode_ids ENDP
END
