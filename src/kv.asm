; Append-only KV planes with rollback to the common token prefix.
; All buffers are session-local. A caller serializes access to one handle.
OPTION CASEMAP:NONE
INCLUDE model.inc
INCLUDE blocks.inc
INCLUDE kv.inc
PROFILE_OWNER EQU 1
INCLUDE profile.inc
EXTERN VirtualAlloc:PROC, VirtualFree:PROC, GetLastError:PROC, free_pages:PROC
EXTERN block_mode:PROC, embed_rows:PROC, rope_prepare:PROC, run_block:PROC
EXTERN rms_norm:PROC, project_logits:PROC
PUBLIC kv_open, kv_clear, kv_close, kv_sync, kv_append

.code
IFDEF BENCHMARK
; Test-bridge only. Explicit limits for blocks and head, plus chunk size.
; Zero keeps the default. One worker selects single-thread AVX2, mode 2.
PUBLIC kv_tune
kv_tune PROC
    mov eax, 87
    test rcx, rcx
    jz tune_done
    cmp edx, 64
    ja tune_done
    cmp r8d, 64
    ja tune_done
    cmp r9d, K_BATCH
    ja tune_done
    test edx, edx
    jz tune_head
    cmp edx, 1
    jne tune_mode
    inc edx
tune_mode:
    mov [rcx+K_MODE], edx
    mov [rcx+K_DECODE], edx
tune_head:
    test r8d, r8d
    jz tune_tile
    mov [rcx+K_HEAD], r8d
tune_tile:
    test r9d, r9d
    jz tune_ok
    mov [rcx+K_TILE], r9d
tune_ok:
    xor eax, eax
tune_done:
    ret
kv_tune ENDP
ENDIF

; RCX = live model (borrowed until close), RDX = address of zero QWORD.
kv_open PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov eax, 87
    cmp rcx, 10000h
    jb open_done
    cmp rdx, 10000h
    jb open_done
    cmp qword ptr [rdx], 0
    jne open_done
    cmp qword ptr [rcx+M_VIEW], 0
    je open_done
    cmp dword ptr [rcx+M_CONTEXT], SEQ_LIMIT
    jne open_done
    cmp dword ptr [rcx+M_VOCAB], 262144
    jne open_done
    mov rbx, rcx
    mov rsi, rdx
    xor ecx, ecx
    mov edx, K_PLANES+K_BYTES
    mov r8d, 2000h                   ; MEM_RESERVE
    mov r9d, 4                       ; PAGE_READWRITE
    call VirtualAlloc
    test rax, rax
    jz open_failed
    mov rdi, rax
    mov rcx, rax
    mov edx, K_PLANES
    mov r8d, 1000h                   ; MEM_COMMIT header + scratch only
    mov r9d, 4
    call VirtualAlloc
    test rax, rax
    jz header_failed
    mov [rdi+K_MODEL], rbx
    call block_mode
    mov [rdi+K_MODE], eax
    mov ecx, 8
    cmp eax, ecx
    cmova eax, ecx
    mov [rdi+K_DECODE], eax
    mov dword ptr [rdi+K_TILE], K_BATCH
    lea rax, [rdi+K_SCRATCH]
    mov [rdi+K_WORK+W_BASE], rax
    lea rax, [rdi+K_LOCAL]
    mov [rdi+K_WORK+W_LOCAL], rax
    lea rax, [rdi+K_GLOBAL]
    mov [rdi+K_WORK+W_GLOBAL], rax
    lea rax, [rdi+K_PLANES]
    mov [rdi+K_WORK+W_KV], rax
    lea rax, [rdi+K_SCORES]
    mov [rdi+K_WORK+W_SCORES], rax
    mov [rsi], rdi
    xor eax, eax
    jmp open_done
header_failed:
    call GetLastError
    mov ebx, eax
    mov rcx, rdi
    xor edx, edx
    mov r8d, 8000h
    call VirtualFree
    mov eax, ebx
    jmp open_done
open_failed:
    call GetLastError
open_done:
    add rsp, 20h
    pop rdi
    pop rsi
    pop rbx
    ret
kv_open ENDP

; RCX = address of owner. A single MEM_RELEASE also frees partial commits.
kv_close PROC
    jmp free_pages
kv_close ENDP

; RCX = handle. Drop all committed KV pages, retain the reservation.
kv_clear PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog
    mov eax, 87
    cmp rcx, 10000h
    jb clear_done
    mov rbx, rcx
    lea rcx, [rbx+K_PLANES]
    mov edx, K_BYTES
    mov r8d, 4000h                   ; MEM_DECOMMIT
    call VirtualFree
    test eax, eax
    jnz clear_ok
    call GetLastError
    jmp clear_done
clear_ok:
    xor eax, eax
    mov [rbx+K_USED], rax            ; also resets K_REUSED
    mov [rbx+K_CAP], eax
clear_done:
    add rsp, 20h
    pop rbx
    ret
kv_clear ENDP

; Ensure room for EDX total positions in every layer. A partial failure
; leaves the old capacity valid. Committing those pages again is safe.
kv_grow PROC PRIVATE FRAME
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
    mov rbx, rcx
    lea r12d, [rdx+K_BATCH-1]
    and r12d, -K_BATCH
    mov eax, [rcx+K_CAP]
    mov esi, r12d
    sub esi, eax
    shl esi, 10
    shl eax, 10
    lea rdi, [rcx+rax+K_PLANES]
    mov r13d, NUM_BLOCKS*2
commit_plane:
    mov rcx, rdi
    mov edx, esi
    mov r8d, 1000h
    mov r9d, 4
    call VirtualAlloc
    test rax, rax
    jz grow_failed
    add rdi, KV_PLANE
    dec r13d
    jnz commit_plane
    mov [rbx+K_CAP], r12d
    xor eax, eax
    jmp grow_done
grow_failed:
    call GetLastError
grow_done:
    add rsp, 20h
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
kv_grow ENDP

; RCX = cache, RDX = full prompt, R8D = N, R9 = FP32[262144] output.
; Validate the whole prompt before shortening the valid prefix. Always
; recompute at least the final position because only K,V are retained.
kv_sync PROC
    mov eax, 87
    cmp rcx, 10000h
    jb sync_error
    cmp rdx, 10000h
    jb sync_error
    cmp r9, 10000h
    jb sync_error
    test r8d, r8d
    jz sync_error
    cmp r8d, SEQ_LIMIT
    ja sync_full
    mov r8d, r8d
    lea r10, [rdx+r8*4]
    lea r11, [r9+262144*4]
    or r10, r11
    or r10, rdx
    or r10, r9
    shr r10, 47
    jnz sync_error
    xor r10d, r10d
check_prompt:
    cmp dword ptr [rdx+r10*4], 262144
    jae sync_error
    inc r10d
    cmp r10d, r8d
    jb check_prompt
    lea r11d, [r8-1]
    cmp r11d, [rcx+K_USED]
    cmova r11d, [rcx+K_USED]
    xor r10d, r10d
common:
    cmp r10d, r11d
    jae matched
    mov eax, [rdx+r10*4]
    cmp eax, [rcx+K_IDS+r10*4]
    jne matched
    inc r10d
    jmp common
matched:
    mov [rcx+K_REUSED], r10d
    mov [rcx+K_USED], r10d
    lea rdx, [rdx+r10*4]
    sub r8d, r10d
    jmp evaluate_new
sync_full:
    mov eax, 223
sync_error:
    ret
kv_sync ENDP

; RCX = cache, EDX = one new ID, R8 = FP32[262144] output. The ID lives
; in a home slot until evaluate_new returns. No prompt rescan on decode.
kv_append PROC
    mov eax, 87
    cmp rcx, 10000h
    jb append_error
    cmp edx, 262144
    jae append_error
    cmp r8, 10000h
    jb append_error
    lea r10, [r8+262144*4]
    or r10, r8
    shr r10, 47
    jnz append_error
    mov eax, 223
    cmp dword ptr [rcx+K_USED], SEQ_LIMIT
    jae append_error
    mov [rsp+8], edx
    lea rdx, [rsp+8]
    mov r9, r8
    mov r8d, 1
    jmp evaluate_new
append_error:
    ret
kv_append ENDP

; RCX = handle, RDX = new IDs, R8D = count, R9 = logits.
; The sole publication point per chunk follows all 26 successful blocks.
evaluate_new PROC PRIVATE FRAME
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
    mov rbx, rcx
    mov rsi, rdx
    mov r12d, r8d
    mov r13, r9
    mov r14, [rbx+K_MODEL]
    stamp P_TOTAL, sub
    mov edx, [rbx+K_USED]
    add edx, r12d
    cmp edx, [rbx+K_CAP]
    jbe next_chunk
    call kv_grow
    test eax, eax
    jnz eval_done
next_chunk:
    mov r15d, [rbx+K_TILE]
    cmp r12d, r15d
    cmovb r15d, r12d
    mov eax, [rbx+K_MODE]
    cmp r15d, 4
    jae workers_ready
    mov eax, [rbx+K_DECODE]
workers_ready:
    mov [rbx+K_WORK+W_MODE], eax
    mov dword ptr [rbx+K_WORK+W_LAYER], 0
    mov edx, [rbx+K_USED]
    mov [rbx+K_WORK+W_PAST], edx
    lea rcx, [rbx+K_LOCAL]
    mov r8d, r15d
    mov r9d, [r14+M_LOCAL_BASE]
    call rope_prepare
    test eax, eax
    jnz eval_done
    lea rcx, [rbx+K_GLOBAL]
    mov edx, [rbx+K_USED]
    mov r8d, r15d
    mov r9d, [r14+M_ROPE_THETA]
    call rope_prepare
    test eax, eax
    jnz eval_done
    mov rcx, [r14+M_TENSORS+SLOT_EMBED*T_STRIDE+T_DATA]
    mov rdx, rsi
    lea r8, [rbx+K_STATES]
    mov r9d, r15d
    call embed_rows
next_block:
    mov rax, [rbx+K_CANCEL]
    test rax, rax
    jz run_layer
    cmp dword ptr [rax], 0
    mov eax, 1223                    ; ERROR_CANCELLED, chunk not published
    jne eval_done
run_layer:
    mov rcx, r14
    lea rdx, [rbx+K_STATES]
    mov r8d, r15d
    lea r9, [rbx+K_WORK]
    call run_block
    test eax, eax
    jnz eval_done
    inc dword ptr [rbx+K_WORK+W_LAYER]
    cmp dword ptr [rbx+K_WORK+W_LAYER], NUM_BLOCKS
    jb next_block
    mov edi, [rbx+K_USED]
    lea rdi, [rbx+rdi*4+K_IDS]
    mov ecx, r15d
    rep movsd
    add [rbx+K_USED], r15d
    sub r12d, r15d
    jnz next_chunk
    ; No previous row participates in the final normalization or head.
    mov rcx, [r14+M_TENSORS+SLOT_NORM*T_STRIDE+T_DATA]
    imul eax, r15d, H_WIDTH*4
    lea rdi, [rbx+rax+K_STATES-H_WIDTH*4]
    mov rdx, rdi
    mov r8, rdi
    mov r9d, H_WIDTH
    mov dword ptr [rsp+20h], 1
    call rms_norm
    test eax, eax
    jnz eval_done
    mov rcx, [r14+M_TENSORS+SLOT_EMBED*T_STRIDE+T_DATA]
    mov rdx, rdi
    mov r8, r13
    mov r9d, [rbx+K_HEAD]
IFNDEF OLD_LINEAR
    ; Reuse the bounded worker count already selected for this tile. If
    ; topology discovery failed, leave selection to the head's safe fallback.
    test r9d, r9d
    jnz have_head_limit
    mov eax, [rbx+K_WORK+W_MODE]
    cmp eax, 3
    cmovae r9d, eax
have_head_limit:
ENDIF
    stamp P_HEAD, sub
    call project_logits
    stamp P_HEAD, add
eval_done:
    stamp P_TOTAL, add
    add rsp, 30h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
evaluate_new ENDP
END
