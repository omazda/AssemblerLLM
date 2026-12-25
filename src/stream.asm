; Stateless wrapper over the clean decoder. The caller retains unconsumed
; IDs, appends new IDs to them, and sets final=1 on the last call.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc
INCLUDE blocks.inc

EXTERN tok_decode_clean:PROC
PUBLIC stream_decode

BYTE_BASE    EQU 238
ST_CONSUMED  EQU 24
ST_FINAL     EQU 28

; As in tok_decode_clean, buffers must be mapped, live, and disjoint.
check_range MACRO base:req, bytes:req
    cmp base, 10000h
    jb stream_bad_args
    mov r11, base
    add r11, bytes
    jc stream_bad_args
    shr r11, 47
    jnz stream_bad_args
ENDM

.code
; RCX = tokenizer, RDX = pending DWORD IDs, R8D = count (0..SEQ_LIMIT).
; R9 = {QWORD dest, byte capacity, bytes written, DWORD IDs consumed, final}.
; On failure both counts are zero. Discard any partial destination data.
stream_decode PROC FRAME
    sub rsp, 38h
    .allocstack 38h
    .endprolog

    check_range r9, 32
    mov qword ptr [r9+TO_WRITTEN], 0
    mov dword ptr [r9+ST_CONSUMED], 0
    mov r8d, r8d
    cmp r8d, SEQ_LIMIT
    ja stream_too_many
    cmp dword ptr [r9+ST_FINAL], 1
    ja stream_bad_args
    je stream_prefix
    test r8d, r8d
    jz stream_prefix
    check_range rcx, TK_WORDS
    lea r10, [r8*4]
    check_range rdx, r10

    ; A future invalid byte would replace *all* bytes of the open run,
    ; even valid UTF-8 scalars. Only a non-special ordinary token closes it.
    ; Special IDs preceding the first byte can still be consumed immediately.
    mov r10d, r8d
stream_suffix:
    dec r10d
    mov eax, [rdx+r10*4]
    cmp eax, TK_EXTRA
    ja stream_bad_args
    mov r11d, eax
    shl r11d, 4
    test dword ptr [rcx+r11+TK_FLAGS], TK_SPECIAL
    jnz stream_earlier
    sub eax, BYTE_BASE
    cmp eax, 255
    ja stream_prefix
    mov r8d, r10d
stream_earlier:
    test r10d, r10d
    jnz stream_suffix

stream_prefix:
    ; Delegate even a zero-length prefix for consistent output validation.
    mov [rsp+20h], r9
    mov [rsp+28h], r8d
    call tok_decode_clean
    test eax, eax
    jnz stream_done
    mov r9, [rsp+20h]
    mov r8d, [rsp+28h]
    mov [r9+ST_CONSUMED], r8d
    jmp stream_done
stream_bad_args:
    mov eax, 87
    jmp stream_done
stream_too_many:
    mov eax, 223
stream_done:
    add rsp, 38h
    ret
stream_decode ENDP
END
