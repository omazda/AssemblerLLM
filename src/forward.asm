; Prefix evaluation through the final RMSNorm, without a language model head.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
EXTERN run_block:PROC, block_scratch:PROC, free_pages:PROC, rms_norm:PROC
PUBLIC gemma_forward, embed_rows

.code
; RCX = embedding matrix BF16, RDX = ids, R8 = destination, R9D = N.
embed_rows PROC
    mov eax, H_WIDTH
    cvtsi2ss xmm0, eax
    sqrtss xmm0, xmm0
    shufps xmm0, xmm0, 0
    pxor xmm2, xmm2
embed_token:
    imul eax, dword ptr [rdx], H_WIDTH*2
    lea r10, [rcx+rax]
    xor r11d, r11d
embed_col:
    movq xmm1, qword ptr [r10+r11]
    punpcklwd xmm1, xmm2
    pslld xmm1, 16
    mulps xmm1, xmm0
    movups [r8+r11*2], xmm1
    add r11d, 8
    cmp r11d, H_WIDTH*2
    jb embed_col
    add rdx, 4
    add r8, H_WIDTH*4
    dec r9d
    jnz embed_token
    ret
embed_rows ENDP

; RCX = live model, RDX = DWORD IDs, R8D = prefix length.
; R9 = {FP32* output, QWORD capacity_elements, DWORD mode, DWORD trace}.
; With trace: [28,N,1152] = embeddings, 26 block exits, final RMSNorm.
; Without: [N,1152] only. Consume the caller's buffer only after success.
gemma_forward PROC FRAME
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
    sub rsp, 60h
    .allocstack 60h
    .endprolog
    mov eax, 87
    cmp rcx, 10000h
    jb forward_done
    cmp qword ptr [rcx+M_VIEW], 0
    je forward_done
    cmp rdx, 10000h
    jb forward_done
    cmp r9, 10000h
    jb forward_done
    lea r12d, [r8-1]
    cmp r12d, SEQ_LIMIT
    jae forward_done
    inc r12d
    mov rbx, rcx
    mov rsi, rdx
    mov r13, [r9+F_OUTPUT]
    cmp r13, 10000h
    jb forward_done
    mov edx, [r9+F_MODE]
    cmp edx, 64
    ja forward_done
    mov [rsp+38h], edx
    mov dword ptr [rsp+3Ch], 0
    mov r14d, [r9+F_TRACE]
    cmp r14d, 1
    ja forward_done
    imul r15d, r12d, H_WIDTH
    mov edx, r15d
    test r14d, r14d
    jz check_capacity
    imul edx, edx, NUM_BLOCKS+2
check_capacity:
    cmp rdx, [r9+F_CAPACITY]
    ja short_output
    lea rcx, [r13+rdx*4]
    lea r10, [rsi+r12*4]
    mov r11, rcx
    or r11, r10
    or r11, rsi
    or r11, r13
    shr r11, 47
    jnz forward_done
    cmp rsi, rcx
    jae ids_ok
    cmp r13, r10
    jb forward_done
ids_ok:
    xor ecx, ecx
check_ids:
    mov edx, [rsi+rcx*4]
    cmp edx, [rbx+M_VOCAB]         ; Includes the tokenizer-only image ID.
    jae forward_done
    inc ecx
    cmp ecx, r12d
    jb check_ids
    mov qword ptr [rsp+30h], 0
    mov ecx, r12d
    lea rdx, [rsp+30h]
    mov r8, rbx
    call block_scratch
    test eax, eax
    jnz forward_done
    mov rcx, [rbx+M_TENSORS+SLOT_EMBED*T_STRIDE+T_DATA]
    mov rdx, rsi
    mov r8, r13
    mov r9d, r12d
    call embed_rows
next_layer:
    test r14d, r14d
    jz current_slice
    mov rsi, r13
    lea r13, [r13+r15*4]
    mov rdi, r13
    mov ecx, r15d
    rep movsd
current_slice:
    mov rcx, rbx
    mov rdx, r13
    mov r8d, r12d
    lea r9, [rsp+30h]
    call run_block
    test eax, eax
    jnz forward_free
    inc dword ptr [rsp+3Ch]
    cmp dword ptr [rsp+3Ch], NUM_BLOCKS
    jb next_layer
    mov rcx, [rbx+M_TENSORS+SLOT_NORM*T_STRIDE+T_DATA]
    mov rdx, r13
    mov r8, r13
    test r14d, r14d
    jz last_slice
    lea r8, [r13+r15*4]
last_slice:
    mov r9d, H_WIDTH
    mov [rsp+20h], r12d
    call rms_norm
forward_free:
    mov ebx, eax
    lea rcx, [rsp+30h]
    call free_pages
    test ebx, ebx
    cmovnz eax, ebx
    jmp forward_done
short_output:
    mov eax, 122
forward_done:
    add rsp, 60h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
gemma_forward ENDP
END
