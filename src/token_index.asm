; Indices for Gemma 3 1B IT's pinned tokenizer.json.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc
PUBLIC tok_find, tok_merge, tok_added, tok_utf8

.code
; RCX = bytes, RDX = bytes left. Strict Unicode scalar length or zero.
tok_utf8 PROC
    xor eax, eax
    test rdx, rdx
    jz utf_done
    movzx r8d, byte ptr [rcx]
    cmp r8d, 80h
    jb utf_one
    cmp r8d, 0C2h
    jb utf_done
    cmp r8d, 0F4h
    ja utf_done
    cmp rdx, 2
    jb utf_done
    movzx r9d, byte ptr [rcx+1]
    sub r9d, 80h
    cmp r9d, 3Fh
    ja utf_done
    cmp r8d, 0E0h
    jb utf_two
    cmp rdx, 3
    jb utf_done
    movzx r10d, byte ptr [rcx+2]
    sub r10d, 80h
    cmp r10d, 3Fh
    ja utf_done
    cmp r8d, 0F0h
    jae utf_long
    cmp r8d, 0E0h
    jne utf_surrogate
    cmp r9d, 20h
    jb utf_done
utf_surrogate:
    cmp r8d, 0EDh
    jne utf_three
    cmp r9d, 20h
    jae utf_done
    jmp utf_three
utf_long:
    cmp rdx, 4
    jb utf_done
    movzx r10d, byte ptr [rcx+3]
    sub r10d, 80h
    cmp r10d, 3Fh
    ja utf_done
    cmp r8d, 0F0h
    jne utf_max
    cmp r9d, 10h
    jb utf_done
utf_max:
    cmp r8d, 0F4h
    jne utf_four
    cmp r9d, 10h
    jae utf_done
utf_four:
    inc eax
utf_three:
    inc eax
utf_two:
    inc eax
utf_one:
    inc eax
utf_done:
    ret
tok_utf8 ENDP

; RCX = context, RDX = UTF-8 bytes, R8 = length. EAX = id or -1.
; On a miss R10 is the first unused bucket, also used by the loader.
; Logical occupancy stays below 51%, so an empty bucket always exists.
tok_find PROC
    mov eax, 811C9DC5h
    xor r9d, r9d
    test r8, r8
    jz hash_ready
hash_loop:
    movzx r10d, byte ptr [rdx+r9]
    xor eax, r10d
    imul eax, eax, 01000193h
    inc r9
    cmp r9, r8
    jb hash_loop
hash_ready:
    mov r9d, eax
    shr eax, 16
    xor r9d, eax
find_bucket:
    and r9d, 7FFFFh
    lea r10, [rcx+r9*4+TK_WORDS]
    mov eax, [r10]
    dec eax
    js find_done
    mov r11d, eax
    shl r11d, 4
    cmp [rcx+r11+TK_LEN], r8d
    jne next_bucket
    mov r11, [rcx+r11]
    ; All dictionary pieces are nonempty. Compare the bytes exactly,
    ; including controls. Never require readable bytes after the slice.
    mov r10, r8
check_byte:
    dec r10
    mov al, [rdx+r10]
    cmp al, [r11+r10]
    jne next_bucket
    test r10, r10
    jnz check_byte
    mov eax, [rcx+r9*4+TK_WORDS]
    dec eax
find_done:
    ret
next_bucket:
    inc r9d
    jmp find_bucket
tok_find ENDP

; RCX = context, EDX = left, R8D = right. EAX = rank or -1, EDX = result.
; The key in R9 and the vacant row in R10 survive misses during insertion.
tok_merge PROC
    mov r9d, edx
    shl r9, 32
    mov eax, r8d
    or r9, rax
    mov r11, 09E3779B97F4A7C15h
    imul r11, r9
    shr r11, 44
pair_probe:
    shl r11d, 4
    lea r10, [rcx+r11+TK_PAIRS]
    mov eax, [r10+8]
    dec eax
    js pair_done
    cmp [r10], r9
    je pair_found
    shr r11d, 4
    inc r11d
    and r11d, 0FFFFFh
    jmp pair_probe
pair_found:
    mov edx, [r10+12]
pair_done:
    ret
tok_merge ENDP

; RCX = context, RDX = original input, R8 = remaining bytes.
; Leftmost longest unnormalized added token, EAX = id or -1, EDX = bytes.
; This profile has only three run families and two bracketed forms.
tok_added PROC FRAME
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    test r8, r8
    jz no_added
    movzx eax, byte ptr [rdx]
    cmp al, 10
    je run_ascii
    cmp al, 9
    je run_ascii
    cmp al, 0E2h
    je run_marker
    mov r9b, '>'
    cmp al, '<'
    je bracket
    cmp al, '['
    jne no_added
    mov r9b, ']'
bracket:
    mov r10d, 1
closing:
    cmp r10, r8
    jae no_added
    cmp r10d, 18
    jae no_added
    cmp r9b, [rdx+r10]
    je closing_found
    inc r10d
    jmp closing
closing_found:
    lea r8d, [r10+1]
    ; tok_find preserves RCX and R8. Ordinary BPE pieces like <0x41>
    ; may also be present in the vocabulary, but are not added tokens.
    call tok_find
    test eax, eax
    js no_added
    mov edx, eax
    shl edx, 4
    test dword ptr [rcx+rdx+TK_FLAGS], TK_ADDED
    jz no_added
    mov edx, r8d
    jmp added_done
run_ascii:
    mov r9d, 1
more_ascii:
    cmp r9, r8
    jae end_ascii
    cmp r9d, 31
    jae end_ascii
    cmp [rdx+r9], al
    jne end_ascii
    inc r9d
    jmp more_ascii
end_ascii:
    mov edx, r9d
    cmp al, 9
    je tab_id
    lea eax, [r9+106]
    jmp added_done
tab_id:
    lea eax, [r9+255967]
    jmp added_done
run_marker:
    xor r9d, r9d
    xor r10d, r10d
more_markers:
    sub r8, 3
    jc end_markers
    cmp word ptr [rdx+r10], 96E2h
    jne end_markers
    cmp byte ptr [rdx+r10+2], 81h
    jne end_markers
    add r10d, 3
    inc r9d
    cmp r9d, 31
    jb more_markers
end_markers:
    cmp r9d, 2
    jb no_added
    mov edx, r10d
    lea eax, [r9+136]
    jmp added_done
no_added:
    mov eax, -1
    xor edx, edx
added_done:
    add rsp, 28h
    ret
tok_added ENDP
END
