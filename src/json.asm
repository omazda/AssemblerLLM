; Bounded tokens for the two pinned ASCII JSON schemas. No sentinel bytes.
; Consumers enforce the grammar, including the exact spelling of literals.
OPTION CASEMAP:NONE
PUBLIC json_next, text_equal, parse_uint

.code
; RCX = {current, end_exclusive}. Return punctuation as ASCII, 0 for EOF,
; -1 for invalid input, or 256/257 for a string/literal slice in RDX,R8.
json_next PROC
    mov r9, [rcx]
    mov r10, [rcx+8]
skip_ws:
    cmp r9, r10
    ja invalid_token
    je at_end
    movzx eax, byte ptr [r9]
    inc r9
    cmp al, ' '
    je skip_ws
    cmp al, 9
    je skip_ws
    cmp al, 10
    je skip_ws
    cmp al, 13
    je skip_ws
    cmp al, '{'
    je commit
    cmp al, '}'
    je commit
    cmp al, '['
    je commit
    cmp al, ']'
    je commit
    cmp al, ':'
    je commit
    cmp al, ','
    je commit
    cmp al, '"'
    je read_string
    dec r9
    mov rdx, r9
scan_literal:
    ; Only lowercase words, integer digits and the number punctuation used
    ; by config.json can occur in an unquoted token for this checkpoint.
    movzx eax, byte ptr [r9]
    lea r8d, [rax-'0']
    cmp r8d, 9
    jbe advance
    lea r8d, [rax-'a']
    cmp r8d, 'z'-'a'
    jbe advance
    cmp al, '-'
    je advance
    cmp al, '.'
    jne literal_end
advance:
    inc r9
    cmp r9, r10
    jb scan_literal
literal_end:
    mov r8, r9
    sub r8, rdx
    jz invalid_token
    mov eax, 257
    jmp commit
read_string:
    mov rdx, r9
scan_string:
    cmp r9, r10
    jae invalid_token
    movzx eax, byte ptr [r9]
    inc r9
    cmp al, '"'
    je string_end
    cmp al, 20h
    jb invalid_token
    cmp al, 7Eh
    ja invalid_token
    cmp al, 5Ch                     ; no escapes in this profile
    jne scan_string
invalid_token:
    mov eax, -1
    ret
string_end:
    lea r8, [r9-1]
    sub r8, rdx
    mov eax, 256
    jmp commit
at_end:
    xor eax, eax
commit:
    mov [rcx], r9
    ret
json_next ENDP

; RCX,RDX = slice. R8 = trusted ASCIIZ constant. Never read past either.
text_equal PROC
    xor eax, eax
    test rdx, rdx
    jz check_nul
equal_loop:
    mov r9b, [r8]
    test r9b, r9b
    jz equal_done
    cmp [rcx], r9b
    jne equal_done
    inc r8
    inc rcx
    dec rdx
    jnz equal_loop
check_nul:
    cmp byte ptr [r8], 0
    sete al
equal_done:
    ret
text_equal ENDP

; RCX,RDX = slice. RAX = 0..INT64_MAX or -1. Decimal JSON integers only.
parse_uint PROC
    lea rax, [rdx-1]
    cmp rax, 18
    ja invalid_uint
    test rax, rax
    jz first_digit
    cmp byte ptr [rcx], '0'
    je invalid_uint
first_digit:
    xor eax, eax
digit_loop:
    movzx r8d, byte ptr [rcx]
    sub r8d, '0'
    cmp r8d, 9
    ja invalid_uint
    imul rax, rax, 10
    jo invalid_uint
    add rax, r8
    jo invalid_uint
    inc rcx
    dec rdx
    jnz digit_loop
    ret
invalid_uint:
    mov rax, -1
    ret
parse_uint ENDP
END
