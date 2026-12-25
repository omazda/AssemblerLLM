; Token diagnostics. Read and validate the whole request before any output.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc

EXTERN read_stdin_utf8:PROC, write_utf8:PROC
EXTERN alloc_pages:PROC, free_pages:PROC
EXTERN tok_open:PROC, tok_close:PROC, tok_encode:PROC, tok_decode:PROC, tok_chat:PROC
EXTERN report_layers:PROC, ask_once:PROC
PUBLIC token_command, token_path

CMD_DECODE EQU 1
CMD_PROMPT EQU 2
CMD_LAYERS EQU 3
CMD_ASK    EQU 4
TEXT_BYTES EQU 8*TK_LIMIT
WORK_BYTES EQU TEXT_BYTES+4*TK_LIMIT

.const
token_name db 'tokenizer.json',0
NAME_SIZE EQU $-token_name

.code
; Build the sibling path in the CLI input workspace before filling it.
; RCX = directory, RDX = writable UTF-16 path of at least 32768 words.
token_path PROC
    xor r8d, r8d
copy_directory:
    cmp r8d, 32768-NAME_SIZE-1
    ja name_too_long
    movzx eax, word ptr [rcx+r8*2]
    test ax, ax
    jz name_suffix
    mov [rdx+r8*2], ax
    inc r8d
    jmp copy_directory
name_suffix:
    mov eax, 87
    test r8d, r8d
    jz name_done
    cmp word ptr [rdx+r8*2-2], 5Ch
    je append_name
    cmp word ptr [rdx+r8*2-2], '/'
    je append_name
    mov word ptr [rdx+r8*2], 5Ch
    inc r8d
append_name:
    lea rcx, token_name
name_byte:
    movzx eax, byte ptr [rcx]
    inc rcx
    mov [rdx+r8*2], ax
    inc r8d
    test eax, eax
    jnz name_byte
name_done:
    ret
name_too_long:
    mov eax, 206
    ret
token_path ENDP

; read_stdin_utf8 callback. R8 points to a bounded byte descriptor.
collect_input PROC FRAME
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 8
    .allocstack 8
    .endprolog
    mov rsi, rcx
    mov ecx, edx
    mov rdx, [r8+TO_WRITTEN]
    lea rax, [rdx+rcx]
    cmp rax, [r8+TO_CAPACITY]
    ja input_full
    mov [r8+TO_WRITTEN], rax
    mov rdi, [r8+TO_DATA]
    add rdi, rdx
    rep movsb
    xor eax, eax
    jmp input_done
input_full:
    mov eax, 223
input_done:
    add rsp, 8
    pop rdi
    pop rsi
    ret
collect_input ENDP

; RCX = input, RDX = length, R8 = DWORD[TK_LIMIT]. Return count in EDX.
parse_ids PROC
    add rdx, rcx
    xor r9d, r9d
skip_separator:
    cmp rcx, rdx
    je parsed
    movzx eax, byte ptr [rcx]
    inc rcx
    cmp eax, 9
    je skip_separator
    cmp eax, 10
    je skip_separator
    cmp eax, 13
    je skip_separator
    cmp eax, ' '
    je skip_separator
    sub eax, '0'
    cmp eax, 9
    ja bad_id
next_digit:
    cmp rcx, rdx
    je store_id
    movzx r10d, byte ptr [rcx]
    sub r10d, '0'
    cmp r10d, 9
    ja store_id                       ; separator validated on next iteration
    inc rcx
    imul eax, eax, 10                 ; previous value <= TK_EXTRA
    add eax, r10d
    cmp eax, TK_EXTRA
    ja bad_id
    jmp next_digit
store_id:
    cmp r9d, TK_LIMIT
    jae too_many
    mov [r8+r9*4], eax
    inc r9d
    jmp skip_separator
parsed:
    mov edx, r9d
    xor eax, eax
    ret
bad_id:
    mov eax, 13
    ret
too_many:
    mov eax, 223
    ret
parse_ids ENDP

; Stack locals follow Win64 shadow space. The single workspace packs
; [reusable UTF-8/decimal text | DWORD IDs]. Only long decodes need more.
OWNER   EQU 20h
EXTRA   EQU 28h
SOURCE  EQU 30h
RESULT  EQU 48h
MESSAGE EQU 60h
CLI_PATH EQU 78h
ASK_OPTIONS EQU 80h

; RCX = tokenizer.json path (modes 0..2) or model directory (modes 3..4).
; Mode 4 also takes R8D = max new tokens, R9D = stats enabled.
token_command PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 90h
    .allocstack 90h
    .endprolog

    mov eax, 87
    test rcx, rcx
    jz command_done
    cmp edx, CMD_ASK
    ja command_done
    mov ebx, edx
    mov [rsp+CLI_PATH], rcx
    mov [rsp+ASK_OPTIONS], r8d
    mov [rsp+ASK_OPTIONS+4], r9d
    xor eax, eax
    mov [rsp+OWNER], rax
    mov [rsp+EXTRA], rax
    mov [rsp+SOURCE+TO_DATA], rax
    mov [rsp+SOURCE+TO_WRITTEN], rax
    mov [rsp+RESULT+TO_WRITTEN], rax
    mov ecx, WORK_BYTES
    lea rdx, [rsp+SOURCE+TO_DATA]
    call alloc_pages
    test eax, eax
    jnz command_done
    mov rcx, [rsp+CLI_PATH]
    cmp ebx, CMD_LAYERS
    jb open_dictionary
    mov rdx, [rsp+SOURCE+TO_DATA]
    call token_path
    test eax, eax
    jnz close_owner
    mov rcx, [rsp+SOURCE+TO_DATA]
open_dictionary:
    lea rdx, [rsp+OWNER]
    call tok_open
    test eax, eax
    jnz close_owner
    mov eax, TK_LIMIT
    mov ecx, TEXT_BYTES
    cmp ebx, CMD_DECODE
    cmove eax, ecx
    mov [rsp+SOURCE+TO_CAPACITY], rax
    lea rcx, collect_input
    lea rdx, [rsp+SOURCE]
    call read_stdin_utf8
    test eax, eax
    jnz close_owner

    mov rdx, [rsp+SOURCE+TO_DATA]
    mov r8, [rsp+SOURCE+TO_WRITTEN]
    lea rsi, [rdx+TEXT_BYTES]
    cmp ebx, CMD_DECODE
    je decode_text
    mov rcx, [rsp+OWNER]
    lea r9, [rsp+RESULT]
    mov [r9+TO_DATA], rsi
    mov qword ptr [r9+TO_CAPACITY], TK_LIMIT
    cmp ebx, CMD_PROMPT
    jae encode_prompt
    call tok_encode
    jmp encode_done
encode_prompt:
    mov [rsp+MESSAGE], rdx
    mov [rsp+MESSAGE+8], r8
    mov qword ptr [rsp+MESSAGE+16], 1
    lea rdx, [rsp+MESSAGE]
    mov r8d, 1
    call tok_chat
encode_done:
    test eax, eax
    jnz close_owner
    cmp ebx, CMD_LAYERS
    jb format_tokens
    ja generate_answer
    lea rcx, [rsp+OWNER]
    call tok_close
    test eax, eax
    jnz release_buffers
    mov rcx, [rsp+CLI_PATH]
    mov rdx, rsi
    mov r8, [rsp+RESULT+TO_WRITTEN]
    call report_layers
    jmp release_buffers
generate_answer:
    ; Prompt IDs live after the reusable 8 MiB input area. ask_once
    ; replaces the RESULT descriptor with the decoded UTF-8 response.
    mov rax, [rsp+SOURCE+TO_DATA]
    mov [rsp+ASK_OPTIONS+8], rax
    mov rcx, [rsp+CLI_PATH]
    mov rdx, [rsp+OWNER]
    lea r8, [rsp+RESULT]
    lea r9, [rsp+ASK_OPTIONS]
    call ask_once
    jmp close_owner
format_tokens:
    ; Fill the text area backwards, at most 7*TK_LIMIT+1 bytes incl. CRLF.
    mov r8, [rsp+RESULT+TO_WRITTEN]
    cmp r8, TK_LIMIT
    ja output_overflow
    lea rdi, [rsi-2]
    mov word ptr [rdi], 0A0Dh
    test r8, r8
    jz line_ready
    mov r9d, 10
format_id:
    dec r8
    mov eax, [rsi+r8*4]
    cmp eax, TK_EXTRA
    ja bad_output_id
format_digit:
    xor edx, edx
    div r9d
    add dl, '0'
    dec rdi
    mov [rdi], dl
    test eax, eax
    jnz format_digit
    test r8, r8
    jz line_ready
    dec rdi
    mov byte ptr [rdi], ' '
    jmp format_id
line_ready:
    mov [rsp+RESULT+TO_DATA], rdi
    sub rsi, rdi
    mov [rsp+RESULT+TO_WRITTEN], rsi
    xor eax, eax
    jmp close_owner
bad_output_id:
    mov eax, 13
    jmp close_owner
output_overflow:
    mov eax, 122
    jmp close_owner

decode_text:
    mov rcx, rdx
    mov rdx, r8
    mov r8, rsi
    call parse_ids
    test eax, eax
    jnz close_owner
    mov edi, edx
    imul rcx, rdi, TK_MAX_PIECE
    mov [rsp+RESULT+TO_CAPACITY], rcx
    mov rax, [rsp+SOURCE+TO_DATA]
    cmp rcx, TEXT_BYTES
    jbe decode_ready
    lea rdx, [rsp+EXTRA]
    call alloc_pages
    test eax, eax
    jnz close_owner
    mov rax, [rsp+EXTRA]
decode_ready:
    mov [rsp+RESULT+TO_DATA], rax
    mov rcx, [rsp+OWNER]
    mov rdx, rsi
    mov r8, rdi
    lea r9, [rsp+RESULT]
    call tok_decode

close_owner:
    mov ebx, eax
    lea rcx, [rsp+OWNER]
    call tok_close
    test ebx, ebx
    cmovnz eax, ebx
    test eax, eax
    jnz release_buffers
    mov rcx, [rsp+RESULT+TO_DATA]
    mov edx, [rsp+RESULT+TO_WRITTEN]
    mov r8d, -11
    call write_utf8
release_buffers:
    mov ebx, eax
    lea rcx, [rsp+EXTRA]
    call free_pages
    test ebx, ebx
    cmovz ebx, eax
    lea rcx, [rsp+SOURCE+TO_DATA]
    call free_pages
    test ebx, ebx
    cmovnz eax, ebx
command_done:
    add rsp, 90h
    pop rdi
    pop rsi
    pop rbx
    ret
token_command ENDP
END
