; Gemma 3 1B IT fast tokenizer. Read the original tokenizer.json directly.
; No generated table, Python runtime, CRT or persistent cache is required.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc
EXTERN alloc_pages:PROC, free_pages:PROC, map_readonly:PROC, unmap_file:PROC
EXTERN json_next:PROC, parse_uint:PROC, text_equal:PROC
EXTERN tok_find:PROC, tok_merge:PROC
PUBLIC tok_open, tok_close

; The preamble specifies the normalization, added tokens and byte fallback
; implemented by this profile. Only use the offset after checking the file.
JSON_BYTES       EQU 33384568
VOCAB_OBJECT     EQU 1220539
PROFILE_FNV64    EQU 0C0AA07E235114A63h

.const
merge_key db 'merges',0
image_token db '<image_soft_token>'
IMAGE_LEN EQU $-image_token

.code
; RCX = {current, end}, RDX = scratch space for at least 93 bytes.
; Unescape one nonempty JSON string. This revision uses raw UTF-8 for all
; non-ASCII scalars and \u00xx only for ASCII controls. EAX = size or 0.
read_piece PROC
    mov r8, [rcx]
    mov r9, [rcx+8]
    xor r10d, r10d
piece_ws:
    cmp r8, r9
    jae piece_error
    movzx eax, byte ptr [r8]
    inc r8
    cmp al, ' '
    je piece_ws
    cmp al, 10
    je piece_ws
    cmp al, '"'
    jne piece_error
piece_byte:
    cmp r8, r9
    jae piece_error
    movzx eax, byte ptr [r8]
    inc r8
    cmp al, '"'
    je piece_done
    cmp al, 20h
    jb piece_error
    cmp al, 5Ch
    jne emit_byte
    cmp r8, r9
    jae piece_error
    movzx eax, byte ptr [r8]
    inc r8
    cmp al, '"'
    je emit_byte
    cmp al, 5Ch
    je emit_byte
    cmp al, 'n'
    je escaped_lf
    cmp al, 't'
    je escaped_tab
    cmp al, 'b'
    je escaped_bs
    cmp al, 'u'
    jne piece_error
    lea rax, [r8+4]
    cmp rax, r9
    ja piece_error
    cmp word ptr [r8], 3030h
    jne piece_error
    movzx r11d, byte ptr [r8+2]
    sub r11d, '0'
    cmp r11d, 1
    ja piece_error
    shl r11d, 4
    movzx eax, byte ptr [r8+3]
    add r8, 4
    sub eax, '0'
    cmp eax, 9
    jbe low_digit
    sub eax, 'a'-'0'
    cmp eax, 5
    ja piece_error
    add eax, 10
low_digit:
    or eax, r11d
    jmp emit_byte
escaped_lf:
    mov eax, 10
    jmp emit_byte
escaped_tab:
    mov eax, 9
    jmp emit_byte
escaped_bs:
    mov eax, 8
emit_byte:
    cmp r10d, TK_MAX_PIECE
    jae piece_error
    mov [rdx+r10], al
    inc r10d
    jmp piece_byte
piece_done:
    mov [rcx], r8
    mov eax, r10d
    ret
piece_error:
    xor eax, eax
    ret
read_piece ENDP

; All added tokens in this revision are unnormalized, with no stripping
; or word boundary constraints. The image soft token is tokenizer-only.
; ECX = id, EAX = flags.
piece_flags PROC
    mov eax, TK_ADDED OR TK_SPECIAL
    cmp ecx, 3
    jbe flags_done
    cmp ecx, 105
    je flags_done
    cmp ecx, 106
    je flags_done
    cmp ecx, 255999
    je flags_done
    cmp ecx, 256000
    je flags_done
    cmp ecx, TK_EXTRA
    je flags_done
    mov eax, TK_ADDED
    cmp ecx, 237
    jbe flags_done
    cmp ecx, 255968
    jae flags_done
    xor eax, eax
flags_done:
    ret
piece_flags ENDP

TOK_CURSOR EQU 20h
TOK_BUF    EQU 30h                 ; two pieces of up to 93 bytes each
TOK_FRAME  EQU 0F0h
expect_json MACRO expected:req
    lea rcx, [rsp+TOK_CURSOR]
    call json_next
    cmp eax, expected
    jne invalid_table
ENDM

; RCX = zeroed context, RDX = verified file view.
; RBX = context, ESI = dictionary id or merge rank.
build_index PROC FRAME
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
    sub rsp, TOK_FRAME
    .allocstack TOK_FRAME
    .endprolog
    mov rbx, rcx
    lea rax, [rdx+VOCAB_OBJECT]
    mov [rsp+TOK_CURSOR], rax
    lea rax, [rdx+JSON_BYTES]
    mov [rsp+TOK_CURSOR+8], rax
    lea rdi, [rbx+TK_STRINGS]
    lea r15, [rbx+TK_BYTES-TK_MAX_PIECE]
    xor esi, esi
    expect_json '{'
vocab_word:
    cmp rdi, r15
    ja invalid_table
    lea rcx, [rsp+TOK_CURSOR]
    mov rdx, rdi
    call read_piece
    test eax, eax
    jz invalid_table
    mov r12d, eax
    expect_json ':'
    expect_json 257
    mov rcx, rdx
    mov rdx, r8
    call parse_uint
    cmp rax, rsi
    jne invalid_table
insert_word:
    mov rcx, rbx
    mov rdx, rdi
    mov r8d, r12d
    call tok_find
    cmp eax, -1
    jne invalid_table
    lea eax, [rsi+1]
    mov [r10], eax
    mov ecx, esi
    call piece_flags
    mov edx, esi
    shl edx, 4
    mov [rbx+rdx], rdi
    mov [rbx+rdx+TK_LEN], r12d
    mov [rbx+rdx+TK_FLAGS], eax
    add rdi, r12
    inc esi
    cmp esi, TK_VOCAB
    ja vocab_complete
    je extra_word
    expect_json ','
    jmp vocab_word
extra_word:
    expect_json '}'
    lea rdi, image_token
    mov r12d, IMAGE_LEN
    jmp insert_word
vocab_complete:
    expect_json ','
    expect_json 256
    mov rcx, rdx
    mov rdx, r8
    lea r8, merge_key
    call text_equal
    test eax, eax
    jz invalid_table
    expect_json ':'
    expect_json '['
    xor esi, esi
    lea rdi, [rsp+TOK_BUF]
merge_row:
    expect_json '['
    lea rcx, [rsp+TOK_CURSOR]
    mov rdx, rdi
    call read_piece
    test eax, eax
    jz invalid_table
    mov r12d, eax
    mov rcx, rbx
    mov rdx, rdi
    mov r8d, eax
    call tok_find
    cmp eax, TK_VOCAB
    jae invalid_table
    mov r13d, eax
    expect_json ','
    lea rcx, [rsp+TOK_CURSOR]
    lea rdx, [rdi+r12]
    call read_piece
    test eax, eax
    jz invalid_table
    mov rcx, rbx
    lea rdx, [rdi+r12]
    mov r8d, eax
    add r12d, eax
    cmp r12d, TK_MAX_PIECE
    ja invalid_table
    call tok_find
    cmp eax, TK_VOCAB
    jae invalid_table
    mov r14d, eax
    expect_json ']'
    ; Each merge's result is the exact concatenation of its two pieces.
    mov rcx, rbx
    mov rdx, rdi
    mov r8d, r12d
    call tok_find
    cmp eax, TK_VOCAB
    jae invalid_table
    mov r15d, eax
    mov rcx, rbx
    mov edx, r13d
    mov r8d, r14d
    call tok_merge
    cmp eax, -1
    jne invalid_table
    inc esi
    mov [r10], r9
    mov [r10+8], esi
    mov [r10+12], r15d
    cmp esi, TK_MERGES
    je table_complete
    expect_json ','
    jmp merge_row
table_complete:
    expect_json ']'
    expect_json '}'
    expect_json '}'
    expect_json 0
    xor eax, eax
    jmp builder_done
invalid_table:
    mov eax, 13
builder_done:
    add rsp, TOK_FRAME
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
build_index ENDP

; RCX = UTF16Z tokenizer.json path. RDX = address of a zero QWORD.
; A non-cryptographic profile check guards the fixed schema for this
; revision. The release check verifies SHA-256 using docs/model.sha256.
tok_open PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    sub rsp, 38h
    .allocstack 38h
    .endprolog
    mov eax, 87
    test rdx, rdx
    jz open_done
    cmp qword ptr [rdx], 0
    jne open_done
    mov rbx, rdx
    xor eax, eax
    mov [rsp+20h], rax
    mov [rsp+28h], rax
    mov [rsp+30h], rax
    lea rdx, [rsp+20h]
    call map_readonly
    test eax, eax
    jnz open_done
    mov esi, 13
    cmp qword ptr [rsp+28h], JSON_BYTES
    jne release_json
    mov rcx, [rsp+20h]
    lea rdx, [rcx+JSON_BYTES]
    mov rax, 0CBF29CE484222325h
    mov r8, 100000001B3h
file_hash:
    xor al, [rcx]
    imul rax, r8
    inc rcx
    cmp rcx, rdx
    jb file_hash
    mov r9, PROFILE_FNV64
    cmp rax, r9
    jne release_json
    mov ecx, TK_BYTES
    lea rdx, [rsp+30h]
    call alloc_pages
    mov esi, eax
    test eax, eax
    jnz release_json
    mov rcx, [rsp+30h]
    mov rdx, [rsp+20h]
    call build_index
    mov esi, eax
release_json:
    lea rcx, [rsp+20h]
    call unmap_file
    test esi, esi
    cmovz esi, eax
    test esi, esi
    jnz discard_index
    mov rdx, [rsp+30h]
    mov [rbx], rdx
    xor eax, eax
    jmp open_done
discard_index:
    lea rcx, [rsp+30h]
    call free_pages
    mov eax, esi
open_done:
    add rsp, 38h
    pop rsi
    pop rbx
    ret
tok_open ENDP

tok_close PROC
    jmp free_pages
tok_close ENDP
END
