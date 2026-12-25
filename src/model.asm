; Own one read-only file mapping and one directly indexed table.
OPTION CASEMAP:NONE
INCLUDE model.inc

EXTERN alloc_pages:PROC, free_pages:PROC, map_readonly:PROC, unmap_file:PROC
EXTERN parse_config:PROC, parse_safetensors:PROC
PUBLIC model_open, model_close, model_read_f32

.const
config_file db 'config.json',0
weights_file db 'model.safetensors',0
SUFFIX_SPACE EQU ($ - weights_file) + 1   ; include NUL and directory separator

.code
; RCX = suffix position, RDX = ASCII name including terminator.
append_file PROC
copy_suffix:
    movzx eax, byte ptr [rdx]
    mov [rcx], ax
    inc rdx
    add rcx, 2
    test eax, eax
    jnz copy_suffix
    ret
append_file ENDP

; RCX = address of the owning QWORD. Repeated release is safe.
model_close PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov eax, 87
    test rcx, rcx
    jz close_done
    mov rbx, rcx
    mov rcx, [rbx]
    xor eax, eax
    test rcx, rcx
    jz close_done
    call unmap_file
    test eax, eax
    jnz close_done
    mov rcx, rbx
    call free_pages
close_done:
    add rsp, 20h
    pop rbx
    ret
model_close ENDP

; RCX = UTF-16Z directory, RDX = address of a zero QWORD. On any failure
; the caller's owner stays untouched. Temporary path follows the live table.
model_open PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    push r12
    .pushreg r12
    sub rsp, 38h
    .allocstack 38h
    .endprolog
    mov eax, 87
    test rcx, rcx
    jz open_done
    test rdx, rdx
    jz open_done
    cmp qword ptr [rdx], 0
    jne open_done
    cmp word ptr [rcx], 0
    je open_done
    mov r12, rdx
    mov rsi, rcx
    xor ebx, ebx
count_path:
    cmp ebx, 32768 - SUFFIX_SPACE
    ja path_too_long
    cmp word ptr [rsi+rbx*2], 0
    je path_ready
    inc ebx
    jmp count_path
path_ready:
    ; VirtualAlloc zero-initializes both the mapping descriptor and slots.
    mov qword ptr [rsp+20h], 0
    lea ecx, [rbx*2+MODEL_BYTES+SUFFIX_SPACE*2]
    lea rdx, [rsp+20h]
    call alloc_pages
    test eax, eax
    jnz open_done
    mov ecx, ebx
    mov rbx, [rsp+20h]
    lea rdi, [rbx+MODEL_BYTES]
    rep movsw
    movzx eax, word ptr [rdi-2]
    cmp ax, 5Ch
    je load_config
    cmp ax, '/'
    je load_config
    mov word ptr [rdi], 5Ch
    add rdi, 2
load_config:
    mov rcx, rdi
    lea rdx, config_file
    call append_file
    lea rcx, [rbx+MODEL_BYTES]
    mov rdx, rbx
    call map_readonly
    test eax, eax
    jnz rollback
    mov rcx, [rbx+M_VIEW]
    mov rdx, [rbx+M_SIZE]
    test rdx, rdx
    jz empty_config
    lea r8, [rbx+M_CONFIG]
    call parse_config
    test eax, eax
    jnz rollback
    mov rcx, rbx
    call unmap_file
    test eax, eax
    jnz rollback

    mov rcx, rdi
    lea rdx, weights_file
    call append_file
    lea rcx, [rbx+MODEL_BYTES]
    mov rdx, rbx
    call map_readonly
    test eax, eax
    jnz rollback
    mov rcx, [rbx+M_VIEW]
    mov rdx, [rbx+M_SIZE]
    lea r8, [rbx+M_TENSORS]
    call parse_safetensors
    test eax, eax
    jnz rollback
    mov [r12], rbx
    jmp open_done
path_too_long:
    mov eax, 206
    jmp open_done
empty_config:
    mov eax, 13
rollback:
    mov esi, eax
    lea rcx, [rsp+20h]
    call model_close
    mov eax, esi
open_done:
    add rsp, 38h
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
model_open ENDP

; RCX = live model, RDX = tensor slot, R8 = flat element index, R9 = FP32*.
; The BF16 bit pattern becomes the upper 16 bits of the FP32 word.
model_read_f32 PROC
    mov eax, 87
    test rcx, rcx
    jz read_done
    cmp qword ptr [rcx+M_VIEW], 0
    je read_done
    test r9, r9
    jz read_done
    cmp rdx, TENSOR_COUNT
    jae read_done
    imul rdx, rdx, T_STRIDE
    lea rcx, [rcx+rdx+M_TENSORS]
    mov rdx, [rcx+T_BYTES]
    shr rdx, 1
    cmp r8, rdx
    jae read_done
    mov rcx, [rcx+T_DATA]
    movzx edx, word ptr [rcx+r8*2]
    shl edx, 16
    mov [r9], edx
    xor eax, eax
read_done:
    ret
model_read_f32 ENDP
END
