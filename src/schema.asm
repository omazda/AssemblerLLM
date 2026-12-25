; Gemma 3 1B IT BF16 tensor names and dimensions, independent of file order.
OPTION CASEMAP:NONE

EXTERN text_equal:PROC
PUBLIC tensor_slot

; Each record contains an ASCIIZ key followed by two DWORDs. The second
; dimension is zero only for rank-one tensors. No pointers need relocation.
DIM0_OFFSET EQU 36
DIM1_OFFSET EQU DIM0_OFFSET + 4
ROW_BYTES   EQU DIM1_OFFSET + 4

tensor_row MACRO key_text:req, rows:req, cols:=<0>
    LOCAL row_start
row_start LABEL BYTE
    BYTE key_text, 0
    BYTE (DIM0_OFFSET - ($ - row_start)) DUP (0)
    DWORD rows, cols
ENDM

.const
layer_prefix BYTE "model.layers.", 0
PREFIX_BYTES EQU $ - layer_prefix - 1
LAYER_COUNT  EQU 26

ALIGN 4
global_tensors LABEL BYTE
    tensor_row "model.embed_tokens.weight",        262144, 1152
    tensor_row "model.norm.weight",                  1152
GLOBAL_COUNT EQU ($ - global_tensors) / ROW_BYTES

; Slot = GLOBAL_COUNT + layer * ROLE_COUNT + index in this table.
layer_roles LABEL BYTE
    tensor_row "input_layernorm.weight",             1152
    tensor_row "mlp.down_proj.weight",               1152, 6912
    tensor_row "mlp.gate_proj.weight",               6912, 1152
    tensor_row "mlp.up_proj.weight",                 6912, 1152
    tensor_row "post_attention_layernorm.weight",    1152
    tensor_row "post_feedforward_layernorm.weight",  1152
    tensor_row "pre_feedforward_layernorm.weight",   1152
    tensor_row "self_attn.k_norm.weight",             256
    tensor_row "self_attn.k_proj.weight",             256, 1152
    tensor_row "self_attn.o_proj.weight",            1152, 1024
    tensor_row "self_attn.q_norm.weight",             256
    tensor_row "self_attn.q_proj.weight",            1024, 1152
    tensor_row "self_attn.v_proj.weight",             256, 1152
ROLE_COUNT EQU ($ - layer_roles) / ROW_BYTES

.code
; RCX = raw ASCII name, RDX = byte length, no trailing NUL required.
; EAX = slot 0..339, EDX = dim0, R8D = dim1. Invalid names return -1,0,0.
tensor_slot PROC FRAME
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
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    test rcx, rcx
    jz invalid_name
    ; Even the shortest global key has room for prefix, two digits,
    ; separator and a suffix byte. Check this before accessing the digits.
    cmp rdx, PREFIX_BYTES + 4
    jb invalid_name
    cmp rdx, PREFIX_BYTES + 3 + DIM0_OFFSET - 1
    ja invalid_name
    mov rax, rcx
    add rax, rdx
    jc invalid_name
    mov rbx, rcx
    mov rsi, rdx
    mov edx, PREFIX_BYTES
    lea r8, layer_prefix
    call text_equal
    test eax, eax
    jz global_name

    add rbx, PREFIX_BYTES
    sub rsi, PREFIX_BYTES
    movzx eax, byte ptr [rbx]
    sub eax, '0'
    cmp eax, 9
    ja invalid_name
    cmp byte ptr [rbx+1], '.'
    je layer_separator
    test eax, eax                 ; Two digits cannot start with zero.
    jz invalid_name
    movzx edx, byte ptr [rbx+1]
    sub edx, '0'
    cmp edx, 9
    ja invalid_name
    imul eax, eax, 10
    add eax, edx
    inc rbx
    dec rsi
layer_separator:
    cmp eax, LAYER_COUNT
    jae invalid_name
    cmp byte ptr [rbx+1], '.'
    jne invalid_name
    add rbx, 2
    sub rsi, 2
    mov r13d, ROLE_COUNT
    imul eax, r13d
    lea r12d, [rax+GLOBAL_COUNT]
    lea rdi, layer_roles
    jmp match_name

global_name:
    xor r12d, r12d
    lea rdi, global_tensors
    mov r13d, GLOBAL_COUNT
match_name:
    mov rcx, rbx
    mov rdx, rsi
    mov r8, rdi
    call text_equal
    test eax, eax
    jnz found_name
    add rdi, ROW_BYTES
    inc r12d
    dec r13d
    jnz match_name
invalid_name:
    mov eax, -1
    xor edx, edx
    xor r8d, r8d
    jmp slot_done
found_name:
    mov eax, r12d
    mov edx, [rdi+DIM0_OFFSET]
    mov r8d, [rdi+DIM1_OFFSET]
slot_done:
    add rsp, 20h
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
tensor_slot ENDP

END
