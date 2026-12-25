; Read the index without touching tensor data. Only the pinned dense BF16
; profile is supported. The result is private until model_open succeeds.
OPTION CASEMAP:NONE
INCLUDE model.inc
EXTERN json_next:PROC, parse_uint:PROC, text_equal:PROC, tensor_slot:PROC
PUBLIC parse_safetensors

J_STRING EQU 256
J_ATOM   EQU 257
HEADER_LIMIT EQU 100000h

.const
k_meta    db '__metadata__',0
k_format  db 'format',0
v_pt      db 'pt',0
k_dtype   db 'dtype',0
v_bf16    db 'BF16',0
k_shape   db 'shape',0
k_offsets db 'data_offsets',0

; Both routines keep the pair {current,end} in RBX.
take MACRO kind:req, failure:req
    mov rcx, rbx
    call json_next
    cmp eax, kind
    jne failure
ENDM

take_text MACRO spelling:req, failure:req
    take J_STRING, failure
    mov rcx, rdx
    mov rdx, r8
    lea r8, spelling
    call text_equal
    test eax, eax
    jz failure
ENDM

take_number MACRO
    take J_ATOM, bad_entry
    mov rcx, rdx
    mov rdx, r8
    call parse_uint
    test rax, rax
    js bad_entry
ENDM

match_field MACRO spelling:req, hit:req
    mov rcx, r13
    mov rdx, r14
    lea r8, spelling
    call text_equal
    test eax, eax
    jnz hit
ENDM

.code
; RCX = cursor, RDX = slot with expected shape, R8 = data buffer start.
read_entry PROC FRAME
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
    sub rsp, 28h
    .allocstack 28h
    .endprolog
    mov rbx, rcx
    mov rsi, rdx
    mov rdi, r8
    xor r12d, r12d
    take '{', bad_entry
entry_field:
    take J_STRING, bad_entry
    mov r13, rdx
    mov r14, r8
    take ':', bad_entry
    match_field k_dtype, entry_dtype
    match_field k_shape, entry_shape
    match_field k_offsets, entry_offsets
    jmp bad_entry
entry_dtype:
    bts r12d, 0
    jc bad_entry
    take_text v_bf16, bad_entry
    jmp field_end
entry_shape:
    bts r12d, 1
    jc bad_entry
    take '[', bad_entry
    take_number
    mov edx, [rsi+T_DIM0]
    cmp rax, rdx
    jne bad_entry
    cmp dword ptr [rsi+T_RANK], 1
    je shape_end
    take ',', bad_entry
    take_number
    mov edx, [rsi+T_DIM1]
    cmp rax, rdx
    jne bad_entry
shape_end:
    take ']', bad_entry
    jmp field_end
entry_offsets:
    bts r12d, 2
    jc bad_entry
    take '[', bad_entry
    take_number
    cmp rax, WEIGHT_BYTES
    jae bad_entry
    test al, 1
    jnz bad_entry
    mov r13, rax
    take ',', bad_entry
    take_number
    cmp rax, WEIGHT_BYTES
    ja bad_entry
    sub rax, r13
    jbe bad_entry
    ; Products use the trusted dimensions from tensor_slot, never input sizes.
    mov ecx, [rsi+T_DIM0]
    mov edx, [rsi+T_DIM1]
    test edx, edx
    jz single_dim
    imul rcx, rdx
single_dim:
    add rcx, rcx
    cmp rax, rcx
    jne bad_entry
    mov [rsi+T_BYTES], rax
    add r13, rdi
    mov [rsi+T_DATA], r13
    take ']', bad_entry
field_end:
    mov rcx, rbx
    call json_next
    cmp eax, ','
    je entry_field
    cmp eax, '}'
    jne bad_entry
    cmp r12d, 7
    jne bad_entry
    xor eax, eax
    jmp entry_return
bad_entry:
    mov eax, 13
entry_return:
    add rsp, 28h
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
read_entry ENDP

; RCX = view, RDX = file size, R8 = zeroed tensor table.
parse_safetensors PROC FRAME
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
    cmp rdx, 8
    jbe bad_index
    mov eax, 87
    test rcx, rcx
    jz index_return
    test r8, r8
    jz index_return
    mov r9, rcx
    add r9, rdx
    jc bad_index
    mov rax, [rcx]
    test rax, rax
    jz bad_index
    cmp rax, HEADER_LIMIT
    ja bad_index
    test al, 1                    ; require a word-aligned BF16 buffer
    jnz bad_index
    lea r9, [rax+WEIGHT_BYTES+8]
    cmp rdx, r9
    jne bad_index
    add rcx, 8
    cmp byte ptr [rcx], '{'
    jne bad_index
    lea rdi, [rcx+rax]
    lea rbx, [rsp+20h]
    mov [rbx], rcx
    mov [rbx+8], rdi
    mov rsi, r8
    xor r12d, r12d
    xor r13d, r13d
    take '{', bad_index
index_key:
    take J_STRING, bad_index
    mov r14, rdx
    mov r15, r8
    take ':', bad_index
    mov rcx, r14
    mov rdx, r15
    lea r8, k_meta
    call text_equal
    test eax, eax
    jz tensor_key
    test r13d, r13d
    jnz bad_index
    inc r13d
    take '{', bad_index
    take_text k_format, bad_index
    take ':', bad_index
    take_text v_pt, bad_index
    take '}', bad_index
    jmp index_next
tensor_key:
    mov rcx, r14
    mov rdx, r15
    call tensor_slot
    cmp eax, TENSOR_COUNT
    jae bad_index
    imul eax, eax, T_STRIDE
    add rax, rsi
    cmp qword ptr [rax+T_DATA], 0
    jne bad_index
    mov [rax+T_NAME], r14
    mov [rax+T_NAME_LEN], r15d
    mov [rax+T_DIM0], edx
    mov [rax+T_DIM1], r8d
    xor ecx, ecx
    test r8d, r8d
    setnz cl
    inc ecx
    mov [rax+T_RANK], ecx
    mov rcx, rbx
    mov rdx, rax
    mov r8, rdi
    call read_entry
    test eax, eax
    jnz bad_index
    inc r12d
index_next:
    mov rcx, rbx
    call json_next
    cmp eax, ','
    je index_key
    cmp eax, '}'
    jne bad_index
    cmp r12d, TENSOR_COUNT
    jne bad_index
    ; The format reserves space (0x20) for padding after the JSON object.
    mov rcx, [rbx]
check_padding:
    cmp rcx, rdi
    je padding_ok
    cmp byte ptr [rcx], 20h
    jne bad_index
    inc rcx
    jmp check_padding
padding_ok:

    ; The full set of unique slots is present. Prove a dense partition
    ; without assuming an order for either the JSON keys or data regions.
    ; 340 entries need just 57,630 pair checks, once per open.
    xor r10d, r10d
    mov rcx, rsi
    lea r11, [rsi+TENSOR_COUNT*T_STRIDE]
check_region:
    mov r8, [rcx+T_DATA]
    mov r9, [rcx+T_BYTES]
    add r10, r9
    add r9, r8
    mov rdx, rsi
check_prior:
    cmp rdx, rcx
    je region_ok
    mov rax, [rdx+T_DATA]
    cmp rax, r9
    jae disjoint
    add rax, [rdx+T_BYTES]
    cmp rax, r8
    ja bad_index
disjoint:
    add rdx, T_STRIDE
    jmp check_prior
region_ok:
    add rcx, T_STRIDE
    cmp rcx, r11
    jb check_region
    cmp r10, WEIGHT_BYTES
    jne bad_index
    xor eax, eax
    jmp index_return
bad_index:
    mov eax, 13
index_return:
    add rsp, 30h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
parse_safetensors ENDP
END
