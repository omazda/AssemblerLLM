; Diagnostic terminal for a complete prompt pass without the vocabulary head.
OPTION CASEMAP:NONE
INCLUDE blocks.inc
EXTERN model_open:PROC, model_close:PROC, gemma_forward:PROC
EXTERN alloc_pages:PROC, free_pages:PROC, print_number:PROC
EXTERN timer_now:PROC, timer_frequency:PROC
PUBLIC report_layers

.const
prompt_count db 'prompt_tokens=',0
layers_done  db 'layers_completed=',0
output_width db 'hidden_size=',0
peak_channel db 'last_peak_index=',0
peak_value   db 'last_peak_abs_x1000=',0
runtime_us   db 'forward_us=',0
thousand real4 1000.0

emit_num MACRO key:req
    lea rcx, key
    mov r8d, -11
    call print_number
    test eax, eax
    jnz cleanup
ENDM

CLI_MODEL EQU 20h
CLI_OPT   EQU 28h
CLI_FREQ  EQU 40h
CLI_START EQU 48h
CLI_END   EQU 50h
CLI_PEAK  EQU 58h
CLI_INDEX EQU 60h

.code
; RCX = UTF-16Z directory, RDX = prompt tokens, R8 = count.
report_layers PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 70h
    .allocstack 70h
    .endprolog
    mov eax, 223
    lea rdi, [r8-1]
    cmp rdi, SEQ_LIMIT
    jae cli_done
    inc edi
    mov rsi, rdx
    mov qword ptr [rsp+CLI_MODEL], 0
    mov qword ptr [rsp+CLI_OPT+F_OUTPUT], 0
    lea rdx, [rsp+CLI_MODEL]
    call model_open
    test eax, eax
    jnz cli_done
    imul ecx, edi, H_WIDTH
    mov [rsp+CLI_OPT+F_CAPACITY], rcx
    mov qword ptr [rsp+CLI_OPT+F_MODE], 0  ; auto, final states only
    shl ecx, 2
    lea rdx, [rsp+CLI_OPT+F_OUTPUT]
    call alloc_pages
    test eax, eax
    jnz cleanup
    lea rcx, [rsp+CLI_FREQ]
    call timer_frequency
    test eax, eax
    jnz cleanup
    lea rcx, [rsp+CLI_START]
    call timer_now
    test eax, eax
    jnz cleanup
    mov rcx, [rsp+CLI_MODEL]
    mov rdx, rsi
    mov r8d, edi
    lea r9, [rsp+CLI_OPT]
    call gemma_forward
    test eax, eax
    jnz cleanup
    lea rcx, [rsp+CLI_END]
    call timer_now
    test eax, eax
    jnz cleanup

    ; Inspect every output for non-finite values and retain the absolute
    ; maximum and channel number only for the last token.
    mov rsi, [rsp+CLI_OPT+F_OUTPUT]
    mov r8d, edi
row_start:
    xor ecx, ecx
    xor edx, edx
    xor ebx, ebx
find_peak:
    mov eax, [rsi+rcx*4]
    and eax, 7FFFFFFFh
    cmp eax, 7F800000h
    jae invalid_state
    cmp eax, edx
    cmova edx, eax
    cmova ebx, ecx
    inc ecx
    cmp ecx, H_WIDTH
    jb find_peak
    add rsi, H_WIDTH*4
    dec r8d
    jnz row_start
    mov [rsp+CLI_INDEX], rbx
    movd xmm0, edx
    mulss xmm0, thousand
    cvtss2si rax, xmm0
    test rax, rax
    js invalid_state
    mov [rsp+CLI_PEAK], rax
    mov rax, [rsp+CLI_END]
    sub rax, [rsp+CLI_START]
    js invalid_state
    imul rax, rax, 1000000
    jo invalid_state
    cmp qword ptr [rsp+CLI_FREQ], 0
    jle invalid_state
    xor edx, edx
    div qword ptr [rsp+CLI_FREQ]
    mov rsi, rax
    mov edx, edi
    emit_num prompt_count
    mov edx, NUM_BLOCKS
    emit_num layers_done
    mov edx, H_WIDTH
    emit_num output_width
    mov rdx, [rsp+CLI_INDEX]
    emit_num peak_channel
    mov rdx, [rsp+CLI_PEAK]
    emit_num peak_value
    mov rdx, rsi
    emit_num runtime_us
    jmp cleanup
invalid_state:
    mov eax, 13
cleanup:
    mov ebx, eax
    lea rcx, [rsp+CLI_OPT+F_OUTPUT]
    call free_pages
    test ebx, ebx
    cmovz ebx, eax
    lea rcx, [rsp+CLI_MODEL]
    call model_close
    test ebx, ebx
    cmovnz eax, ebx
cli_done:
    add rsp, 70h
    pop rdi
    pop rsi
    pop rbx
    ret
report_layers ENDP
END
