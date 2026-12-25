; One Gemma 3 1B IT decoder layer over a full prefix or its new rows.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
INCLUDE profile.inc
EXTERN linear_f32:PROC, rms_norm:PROC, gelu_tanh:PROC
EXTERN gate_avx2:PROC
EXTERN rope_prepare:PROC, rope_apply:PROC, attention_suffix:PROC
EXTERN alloc_pages:PROC, free_pages:PROC
EXTERN query_topology:PROC, cpu_features:PROC
PUBLIC gemma_block, block_scratch, run_block, block_mode

; First N * 1152 floats hold normalized activations / projection results.
; Next: Q, K, V, scores or the gate/up projections for a tile.
; Two sets of RoPE angles remain live throughout the whole prefix.
ATT_FLOATS EQU Q_WIDTH+2*HEAD_SIZE+1

.code
; Return the automatic worker ceiling. The caller caps small batches at 8.
block_mode PROC FRAME
    sub rsp, 58h
    .allocstack 58h
    .endprolog
    call cpu_features
    and eax, 7
    cmp eax, 7
    mov eax, 1
    jne mode_done
    lea rcx, [rsp+20h]
    call query_topology
    test eax, eax
    mov eax, 2
    jnz mode_done
    mov edx, 12
    cmp edx, [rsp+28h]
    cmova edx, [rsp+28h]
    cmp edx, 3
    cmovae eax, edx
mode_done:
    add rsp, 58h
    ret
block_mode ENDP

; ECX = validated N, RDX = W_* descriptor, R8 = live model.
block_scratch PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 50h
    .allocstack 50h
    .endprolog
    mov rbx, rdx
    mov esi, ecx
    mov rdi, r8
    mov qword ptr [rbx+W_KV], 0
    ; Reuse a single topology snapshot for all seven projections per block.
    cmp dword ptr [rbx+W_MODE], 0
    jne size_workspace
    call block_mode
    cmp esi, 4
    jae set_mode
    mov edx, 8
    cmp eax, edx
    cmova eax, edx
set_mode:
    mov [rbx+W_MODE], eax
size_workspace:
    mov ecx, esi
    imul eax, ecx, ATT_FLOATS*4
    mov r8d, FF_TILE
    cmp ecx, r8d
    cmovb r8d, ecx
    imul r8d, r8d, FF_WIDTH*8
    cmp eax, r8d
    cmovb eax, r8d
    imul ecx, ecx, H_WIDTH*4
    add ecx, eax
    mov [rbx+W_LOCAL], rcx
    imul eax, esi, HEAD_SIZE*4
    lea ecx, [rcx+rax*2]
    mov rdx, rbx
    call alloc_pages
    test eax, eax
    jnz workspace_done
    mov rcx, [rbx+W_BASE]
    add rcx, [rbx+W_LOCAL]
    mov [rbx+W_LOCAL], rcx
    imul edx, esi, HEAD_SIZE*4
    add rdx, rcx
    mov [rbx+W_GLOBAL], rdx
    xor edx, edx
    mov r8d, esi
    mov r9d, [rdi+M_LOCAL_BASE]
    call rope_prepare
    test eax, eax
    jnz workspace_fail
    mov rcx, [rbx+W_GLOBAL]
    xor edx, edx
    mov r8d, esi
    mov r9d, [rdi+M_ROPE_THETA]
    call rope_prepare
    test eax, eax
    jz workspace_done
workspace_fail:
    mov edi, eax
    mov rcx, rbx
    call free_pages
    mov eax, edi
workspace_done:
    add rsp, 50h
    pop rdi
    pop rsi
    pop rbx
    ret
block_scratch ENDP

; RCX = mutable state, RDX = post-normalized branch, R8D = token count.
residual_add PROC PRIVATE
    imul r8d, r8d, H_WIDTH*4
    xor eax, eax
res_loop:
    movups xmm0, [rcx+rax]
    movups xmm1, [rdx+rax]
    addps xmm0, xmm1
    movups [rcx+rax], xmm0
    add eax, 16
    cmp eax, r8d
    jb res_loop
    ret
residual_add ENDP

; Stack layout within run_block. Reserve a fifth ABI argument for RMSNorm.
MODE_OFF EQU 28h
LIN      EQU 30h
ATT      EQU 58h
PAST_OFF EQU 84h

check_call MACRO fn:req, index:req
    stamp index, sub
    call fn
    stamp index, add
    test eax, eax
    jnz block_exit
ENDM

norm_rows MACRO role:req, source:req, target:req, cols:req, heads:=<1>
    mov rcx, [rbx+role*T_STRIDE+T_DATA]
    mov rdx, source
    mov r8, target
    mov r9d, cols
    imul eax, r12d, heads
    mov [rsp+20h], eax
    check_call rms_norm, P_NORM
ENDM

; Matrix shapes are taken from the verified loader descriptors.
project MACRO role:req, source:req, target:req
    lea rcx, [rsp+LIN]
    mov rax, [rbx+role*T_STRIDE+T_DATA]
    mov [rcx+L_MATRIX], rax
    mov rax, source
    mov [rcx+L_X], rax
    mov rax, target
    mov [rcx+L_Y], rax
    mov [rcx+L_N], r12d
    mov eax, [rbx+role*T_STRIDE+T_DIM0]
    mov [rcx+L_ROWS], eax
    mov eax, [rbx+role*T_STRIDE+T_DIM1]
    mov [rcx+L_COLS], eax
    mov edx, [rsp+MODE_OFF]
    check_call linear_f32, role
ENDM

; Internal API. RCX = model, RDX = mutable FP32 state [N,1152], R8D = N.
; R9 = initialized W_* descriptor, including the zero-based layer.
run_block PROC FRAME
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
    sub rsp, 90h
    .allocstack 90h
    .endprolog
    mov rsi, rdx
    mov r12d, r8d
    mov rdi, [r9+W_BASE]
    mov eax, [r9+W_MODE]
    mov [rsp+MODE_OFF], eax
    mov [rsp+ATT+A_MODE], eax
    mov [rsp+ATT+A_N], r12d
    mov eax, [r9+W_LAYER]
    imul ebx, eax, LAYER_STRIDE*T_STRIDE
    lea rbx, [rcx+rbx+M_TENSORS+FIRST_LAYER*T_STRIDE]
    inc eax
    xor edx, edx
    div dword ptr [rcx+M_PATTERN]
    mov eax, [rcx+M_WINDOW]
    mov r14, [r9+W_LOCAL]
    test edx, edx
    jnz local_att
    xor eax, eax
    mov r14, [r9+W_GLOBAL]
local_att:
    mov [rsp+ATT+A_WINDOW], eax
    imul eax, r12d, H_WIDTH*4
    lea r13, [rdi+rax]
    mov [rsp+ATT+A_QUERY], r13
    mov dword ptr [rsp+PAST_OFF], 0
    cmp qword ptr [r9+W_KV], 0
    jne cached_rows
    imul eax, r12d, HEAD_SIZE*4
    lea r15, [r13+rax*4]
    mov [rsp+ATT+A_KEY], r15
    lea rdx, [r15+rax]
    mov [rsp+ATT+A_VALUE], rdx
    add rdx, rax
    mov [rsp+ATT+A_SCORES], rdx
    jmp make_qkv
cached_rows:
    ; Write projections directly into new rows of this layer's KV planes.
    ; Only new K rows receive normalization and RoPE.
    mov edx, [r9+W_PAST]
    mov [rsp+PAST_OFF], edx
    add [rsp+ATT+A_N], edx
    shl edx, 10
    imul eax, dword ptr [r9+W_LAYER], 2*KV_PLANE
    add rax, [r9+W_KV]
    lea r15, [rax+rdx]
    mov [rsp+ATT+A_KEY], rax
    lea rdx, [r15+KV_PLANE]
    mov [rsp+ATT+A_VALUE], rdx
    mov rax, [r9+W_SCORES]
    mov [rsp+ATT+A_SCORES], rax

make_qkv:
    norm_rows B_INPUT_NORM, rsi, rdi, H_WIDTH
    project B_Q, rdi, r13
    project B_K, rdi, r15
    project B_V, rdi, <[rsp+ATT+A_VALUE]>
    norm_rows B_Q_NORM, r13, r13, HEAD_SIZE, 4
    norm_rows B_K_NORM, r15, r15, HEAD_SIZE
    mov rcx, r13
    mov rdx, r14
    mov r8d, r12d
    mov r9d, 4
    check_call rope_apply, P_ROPE
    mov rcx, r15
    mov rdx, r14
    mov r8d, r12d
    mov r9d, 1
    check_call rope_apply, P_ROPE
    lea rcx, [rsp+ATT]
    mov edx, [rsp+PAST_OFF]
    test edx, edx
    jz attend
    mov rax, [rcx+A_KEY]
    add rax, KV_PLANE
    mov [rcx+A_VALUE], rax
attend:
    check_call attention_suffix, P_ATT
    project B_O, r13, rdi
    norm_rows B_ATT_POST, rdi, rdi, H_WIDTH
    mov rcx, rsi
    mov rdx, rdi
    mov r8d, r12d
    call residual_add

    ; Feedforward is position-wise. Recycle the attention workspace and
    ; consume up to 128 rows at a time to bound the intermediate memory.
    mov r14d, r12d
ff_chunk:
    mov r12d, FF_TILE
    cmp r14d, r12d
    cmovb r12d, r14d
    imul eax, r12d, FF_WIDTH*4
    lea r15, [r13+rax]
    norm_rows B_FF_PRE, rsi, rdi, H_WIDTH
    project B_GATE, rdi, r13
    project B_UP, rdi, r15
IFNDEF STAGE7_BASELINE
    cmp dword ptr [rsp+MODE_OFF], 1
    je gate_scalar
    call cpu_features
    and eax, 7
    cmp eax, 7
    jne gate_scalar
    mov rcx, r13
    imul edx, r12d, FF_WIDTH
    mov r8, r15
    mov r9d, [rsp+MODE_OFF]
    check_call gate_avx2, P_GELU
    jmp gate_ready
gate_scalar:
ENDIF
    mov rcx, r13
    imul edx, r12d, FF_WIDTH
    check_call gelu_tanh, P_GELU
    imul edx, r12d, FF_WIDTH*4
    xor eax, eax
gate_product:
    movups xmm0, [r13+rax]
    movups xmm1, [r15+rax]
    mulps xmm0, xmm1
    movups [r13+rax], xmm0
    add eax, 16
    cmp eax, edx
    jb gate_product
gate_ready:
    project B_DOWN, r13, rdi
    norm_rows B_FF_POST, rdi, rdi, H_WIDTH
    mov rcx, rsi
    mov rdx, rdi
    mov r8d, r12d
    call residual_add
    imul eax, r12d, H_WIDTH*4
    add rsi, rax
    add rdi, rax
    sub r14d, r12d
    jnz ff_chunk
    xor eax, eax
block_exit:
    add rsp, 90h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
run_block ENDP

; Isolated layer for verification from identical starting vectors.
; RCX = live model, RDX = mutable states, R8D = N, R9D = layer, fifth = mode.
gemma_block PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 50h
    .allocstack 50h
    .endprolog
    mov eax, 87
    test rcx, rcx
    jz single_done
    cmp qword ptr [rcx+M_VIEW], 0
    je single_done
    test rdx, rdx
    jz single_done
    lea edi, [r8-1]
    cmp edi, SEQ_LIMIT
    jae single_done
    inc edi
    cmp r9d, NUM_BLOCKS
    jae single_done
    mov ebx, [rsp+90h]
    cmp ebx, 64
    ja single_done
    mov [rsp+28h], ebx
    mov [rsp+2Ch], r9d
    mov rbx, rcx
    mov rsi, rdx
    mov qword ptr [rsp+20h], 0
    lea rdx, [rsp+20h]
    mov ecx, edi
    mov r8, rbx
    call block_scratch
    test eax, eax
    jnz single_done
    mov rcx, rbx
    mov rdx, rsi
    mov r8d, edi
    lea r9, [rsp+20h]
    call run_block
    mov ebx, eax
    lea rcx, [rsp+20h]
    call free_pages
    test ebx, ebx
    cmovnz eax, ebx
single_done:
    add rsp, 50h
    pop rdi
    pop rsi
    pop rbx
    ret
gemma_block ENDP
END
