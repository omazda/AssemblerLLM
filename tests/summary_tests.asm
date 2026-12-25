; Real summary and transcript code, scripted tokenizer and inference.
; Exit 0 on success, otherwise the 1-based index of the failing scenario.
OPTION CASEMAP:NONE
INCLUDE chat.inc
EXTERN ExitProcess:PROC, chat_prepare:PROC, chat_compact:PROC
EXTERN log_append:PROC, log_release:PROC, chat_history:PROC
PUBLIC entry_point, tok_chat, tok_decode_clean, chat_span
PUBLIC kv_open, kv_close, kv_clear, kv_sync, gemma_generate_cached
PUBLIC chat_cancel_begin, chat_cancel_end, timer_now, print_number, write_utf8

FULL_REPLY     EQU 1
LONG_QUESTION  EQU 2
HIT_LIMIT      EQU 3
EMPTY_TEXT     EQU 4
INVALID_SPAN   EQU 5
SYNC_ERROR     EQU 6
CANCEL_SYNC    EQU 7
CLOSE_ERROR    EQU 8
LARGE_TAIL     EQU 9
GEN_ERROR      EQU 10
VIEW_ERROR     EQU 11
MANUAL         EQU 12
BISECT         EQU 13
NMSG           EQU 6
SNAP_BYTES     EQU (NMSG+1)*MSG_SIZE

Script STRUCT
    kind       DWORD ?
    initial    DWORD ?
    prompt_len DWORD ?
    final_len  DWORD ?
    status     DWORD ?
    attempts   DWORD ?
    rebuilds   DWORD ?
    folded     DWORD ?
Script ENDS

.const
; Context 256, reserve 32 answer tokens. A retained tail may use 160
; before adding the 64-token estimate. The summary input has its own cap.
; kind, initial tokens, summary input, new view, status, generations, syncs, cut
scripts LABEL BYTE
    Script <0,             224,   100, 120,    0, 0, 0, 0> ; exact fit
    Script <FULL_REPLY,    225,   100, 120,  223, 0, 0, 0>
    Script <LONG_QUESTION, 225,   100, 120,  223, 0, 0, 0>
    Script <HIT_LIMIT,     225,   100, 120, 5023, 1, 0, 2>
    Script <EMPTY_TEXT,    225,   100, 120, 5023, 1, 0, 2>
    Script <INVALID_SPAN,  225,   100, 120, 5023, 1, 0, 2>
    Script <0,             260,   100, 225, 5023, 1, 0, 2> ; one too many
    Script <VIEW_ERROR,    260,   100, 120, 5023, 1, 0, 2>
    Script <GEN_ERROR,     225,   100, 120,   13, 1, 0, 2>
    Script <SYNC_ERROR,    225,   100, 120,   31, 1, 1, 2>
    Script <CANCEL_SYNC,   225,   100, 120, 1223, 1, 1, 2>
    Script <CLOSE_ERROR,   225,   100, 120,    5, 1, 1, 2>
    Script <0,             225, 32257, 120, 5023, 0, 0, 0> ; no pair fits
    Script <0,             225, 32256, 224,    0, 1, 1, 2> ; both caps exact
    Script <LARGE_TAIL,    225,   100, 180,    0, 1, 1, 4>
    Script <MANUAL,        180,   100, 180, 5023, 1, 0, 6> ; no reduction
    Script <MANUAL,        180,   100, 120,    0, 1, 1, 6>
    Script <BISECT,        260, 32256, 120,    0, 1, 1, 4> ; 6 too long, 4 fit
NUM_TESTS EQU ($ - scripts) / SIZEOF Script

; A/B, C/D and E/F are logged pairs. G is pending, H the prior summary.
prior db 'Сводка предыдущей беседы (для справки):',10,'H'
transcript db 'Вы> A',13,10,'Gemma> B',13,10
           db 'Вы> C',13,10,'Gemma> D',13,10
           db 'Вы> E',13,10,'Gemma> F',13,10
HISTORY_BYTES EQU $ - transcript

.data?
ALIGN 8
session     BYTE C_BYTES DUP (?)
original    BYTE K_IDS DUP (?)
candidate   BYTE K_IDS DUP (?)
snapshot    BYTE SNAP_BYTES DUP (?)
first_node  QWORD ?
last_node   QWORD ?
active      QWORD ?
reset_start LABEL BYTE
flag_ptr    QWORD ?
armed       DWORD ?
detached    DWORD ?
opened      DWORD ?
released    DWORD ?
generated   DWORD ?
rebuilt     DWORD ?
published   DWORD ?
broken      DWORD ?
capturing   DWORD ?
used_bytes  DWORD ?
RESET_SIZE EQU $ - reset_start
captured    BYTE HISTORY_BYTES DUP (?)

.code
; Remember a stub contract violation even if summary.asm remaps the error.
bad_stub PROC
    mov broken, 1
    mov eax, 87
    ret
bad_stub ENDP

; Token counts depend on the actual view, not the order of calls.
tok_chat PROC
    lea r10, session
    mov r11, active
    lea rax, [r10+C_REQUEST]
    cmp r9, rax
    jne bad_stub
    lea rax, [r10+C_INPUT]
    cmp [rdx], rax
    je summary_request
    lea rax, [r10+C_NEW]
    cmp [rdx], rax
    je candidate_view
    lea rax, [r10+C_SUM]
    cmp [rdx], rax
    jne tail_only
    mov eax, [r11+Script.initial]
    cmp published, 0
    je token_count
    jmp final_view
candidate_view:
    cmp QWORD PTR [rdx+16], 0
    jne bad_stub
    mov eax, NMSG+2                 ; labelled summary + tail + pending
    sub eax, [r11+Script.folded]
    cmp r8d, eax
    jne bad_stub
    mov eax, 122
    cmp DWORD PTR [r11+Script.kind], VIEW_ERROR
    je token_error
final_view:
    mov eax, [r11+Script.final_len]
    jmp token_count
tail_only:
    mov eax, 160
    cmp r8d, 3
    je token_count
    cmp r8d, 5
    jne question_only
    cmp DWORD PTR [r11+Script.kind], LARGE_TAIL
    jne token_count
    inc eax
    jmp token_count
question_only:
    cmp r8d, 1
    jne bad_stub
    mov eax, 20
    cmp DWORD PTR [r11+Script.kind], LONG_QUESTION
    jne token_count
    mov eax, 225
    jmp token_count
summary_request:
    cmp r8d, 1
    jne bad_stub
    ; The instruction is Russian. Its only A..H markers must be H plus
    ; precisely the complete pairs selected for compression, never G.
    mov rcx, [rdx+8]
    test rcx, rcx
    jz bad_stub
    cmp rcx, TK_LIMIT
    ja bad_stub
    mov rdx, [rdx]
    xor r8d, r8d
scan_markers:
    movzx eax, BYTE PTR [rdx]
    sub eax, 'A'
    cmp eax, 7
    ja skip_marker
    bts r8d, eax
skip_marker:
    inc rdx
    dec rcx
    jnz scan_markers
    mov ecx, [r10+C_CUT]
    mov eax, 1
    shl eax, cl
    dec eax
    or eax, 80h
    cmp eax, r8d
    jne bad_stub
    mov eax, [r11+Script.prompt_len]
    cmp DWORD PTR [r11+Script.kind], BISECT
    jne token_count
    cmp ecx, 4
    jbe token_count
    inc eax
token_count:
    mov [r9+TO_WRITTEN], rax
    xor eax, eax
token_error:
    ret
tok_chat ENDP

tok_decode_clean PROC
    mov r10, active
    mov rax, [r9+TO_DATA]
    mov BYTE PTR [rax], 'Z'
    xor eax, eax
    cmp DWORD PTR [r10+Script.kind], EMPTY_TEXT
    setne al
    mov [r9+TO_WRITTEN], rax
    xor eax, eax
    ret
tok_decode_clean ENDP

chat_span PROC
    mov r10, active
    mov rdx, [rcx]
    mov r8, [rcx+8]
    mov eax, 13
    cmp DWORD PTR [r10+Script.kind], INVALID_SPAN
    je span_done
    xor eax, eax
span_done:
    ret
chat_span ENDP

chat_cancel_begin PROC
    inc armed
    cmp DWORD PTR [rcx], 0
    jne bad_stub
    mov flag_ptr, rcx
    xor eax, eax
    ret
chat_cancel_begin ENDP

chat_cancel_end PROC
    inc detached
    mov flag_ptr, 0
    xor eax, eax
    ret
chat_cancel_end ENDP

kv_open PROC
    inc opened
    cmp QWORD PTR [rdx], 0
    jne bad_stub
    lea rax, candidate
    mov QWORD PTR [rax+K_CANCEL], 0
    mov DWORD PTR [rax+K_USED], 0
    mov [rdx], rax
    xor eax, eax
    ret
kv_open ENDP

check_private MACRO
    lea r10, candidate
    cmp rcx, r10
    jne bad_stub
    lea r10, session
    lea rax, original
    cmp [r10+C_KV], rax
    jne bad_stub
    lea rax, [r10+C_CANCEL]
    cmp flag_ptr, rax
    jne bad_stub
    cmp [rcx+K_CANCEL], rax
    jne bad_stub
    mov r11, active
ENDM

gemma_generate_cached PROC
    inc generated
    check_private
    cmp r8d, [r11+Script.prompt_len]
    jne bad_stub
    cmp r8d, SEQ_LIMIT-SUM_LIMIT
    ja bad_stub
    cmp DWORD PTR [r9+G_LIMIT], SUM_LIMIT
    jne bad_stub
    cmp QWORD PTR [r9+G_CAPACITY], SUM_LIMIT
    jne bad_stub
    cmp QWORD PTR [r9+G_CALLBACK], 0
    jne bad_stub
    mov eax, [r11+Script.folded]
    cmp [r10+C_CUT], eax
    jne bad_stub
    mov DWORD PTR [rcx+K_USED], -1
    mov eax, 13
    cmp DWORD PTR [r11+Script.kind], GEN_ERROR
    je generation_done
    mov DWORD PTR [r9+G_WRITTEN], 2
    mov eax, STOP_TURN
    cmp DWORD PTR [r11+Script.kind], MANUAL
    jne test_limit
    mov eax, STOP_EOS
test_limit:
    cmp DWORD PTR [r11+Script.kind], HIT_LIMIT
    jne set_reason
    mov DWORD PTR [r9+G_WRITTEN], SUM_LIMIT
    mov eax, STOP_LIMIT
set_reason:
    mov [r9+G_REASON], eax
    xor eax, eax
generation_done:
    ret
gemma_generate_cached ENDP

kv_clear PROC
    check_private
    cmp DWORD PTR [rcx+K_USED], -1
    jne bad_stub
    mov DWORD PTR [rcx+K_USED], 0
    xor eax, eax
    ret
kv_clear ENDP

kv_sync PROC
    inc rebuilt
    check_private
    cmp DWORD PTR [rcx+K_USED], 0
    jne bad_stub
    cmp r8d, [r11+Script.final_len]
    jne bad_stub
    lea rax, [r10+C_PROMPT]
    cmp rdx, rax
    jne bad_stub
    mov [rcx+K_USED], r8d
    mov eax, 31
    cmp DWORD PTR [r11+Script.kind], SYNC_ERROR
    je sync_done
    cmp DWORD PTR [r11+Script.kind], CANCEL_SYNC
    jne sync_ok
    mov rax, [rcx+K_CANCEL]
    mov DWORD PTR [rax], 1           ; cancellation wins even if sync returns 0
sync_ok:
    xor eax, eax
sync_done:
    ret
kv_sync ENDP

kv_close PROC
    cmp flag_ptr, 0
    jne bad_stub
    cmp QWORD PTR [rcx], 0
    je close_ok
    lea rax, candidate
    cmp [rcx], rax
    jne close_original
    inc released
    jmp clear_owner
close_original:
    lea rax, original
    cmp [rcx], rax
    jne bad_stub
    mov r10, active
    mov eax, 5
    cmp DWORD PTR [r10+Script.kind], CLOSE_ERROR
    je close_done
    inc published
clear_owner:
    mov QWORD PTR [rcx], 0
close_ok:
    xor eax, eax
close_done:
    ret
kv_close ENDP

timer_now PROC
    jmp bad_stub                     ; statistics disabled
timer_now ENDP
print_number PROC
    jmp bad_stub
print_number ENDP
write_utf8 PROC
    cmp r8d, -12
    jne bad_stub
    cmp capturing, 0
    je write_ok
    mov r8d, used_bytes
    lea eax, [r8+rdx]
    cmp eax, HISTORY_BYTES
    ja bad_stub
    mov used_bytes, eax
    lea r9, captured
    test edx, edx
    jz write_ok
copy_text:
    mov al, [rcx]
    mov [r9+r8], al
    inc rcx
    inc r8d
    dec edx
    jnz copy_text
write_ok:
    xor eax, eax
    ret
write_utf8 ENDP

entry_point PROC FRAME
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
    mov ebx, 1
    lea r12, session
    lea r13, scripts
    mov DWORD PTR [r12+C_CTX], 256
    lea rax, [r12+C_PROMPT]
    mov [r12+C_REQUEST+TO_DATA], rax
    mov QWORD PTR [r12+C_REQUEST+TO_CAPACITY], SEQ_LIMIT
    mov DWORD PTR [r12+C_NEXT], 2
make_log:
    mov eax, [r12+C_NMSG]
    imul edx, eax, MSG_SIZE
    mov QWORD PTR [r12+rdx+C_MSG+8], 1
    mov QWORD PTR [r12+rdx+C_MSG+16], 1
    add eax, 'A'
    mov [r12+C_TEXT], al
    inc eax
    mov [r12+C_TEXT+1], al
    mov rcx, r12
    call log_append
    test eax, eax
    jnz finish
    cmp DWORD PTR [r12+C_NMSG], NMSG
    jb make_log
    mov rax, [r12+C_HEAD]
    mov first_node, rax
    mov rax, [r12+C_TAIL]
    mov last_node, rax
    lea rsi, [r12+C_MSG]
    lea rdi, snapshot
    mov ecx, NMSG*MSG_SIZE/8
    rep movsq
    lea rax, [r12+C_TEXT]
    mov BYTE PTR [rax], 'G'
    mov [rdi], rax
    mov QWORD PTR [rdi+16], 1
run_case:
    mov active, r13
    lea rdi, reset_start
    xor eax, eax
    mov ecx, RESET_SIZE/4
    rep stosd
    mov DWORD PTR [r12+C_NMSG], NMSG
    mov DWORD PTR [r12+C_COUNT], 1
    mov QWORD PTR [r12+C_SLEN], SIZEOF prior
    lea rsi, prior
    lea rdi, [r12+C_SUM]
    mov ecx, SIZEOF prior
    rep movsb
    lea rax, original
    mov [r12+C_KV], rax
    mov DWORD PTR [rax+K_USED], 17
    mov DWORD PTR [r12+C_GEN+G_LIMIT], 32
    cmp DWORD PTR [r13+Script.kind], FULL_REPLY
    jne set_pending
    mov DWORD PTR [r12+C_GEN+G_LIMIT], 256
set_pending:
    lea rsi, snapshot
    lea rdi, [r12+C_MSG]
    mov ecx, SNAP_BYTES/8
    cmp DWORD PTR [r13+Script.kind], MANUAL
    setb BYTE PTR [rsi+NMSG*MSG_SIZE+8]
    rep movsq
    mov rcx, r12
    cmp DWORD PTR [r13+Script.kind], MANUAL
    jb automatic
    call chat_compact
    jmp check_result
automatic:
    call chat_prepare
check_result:
    cmp eax, [r13+Script.status]
    jne finish
    test eax, eax
    jnz unchanged
    cmp DWORD PTR [r13+Script.attempts], 0
    je unchanged
    cmp published, 1
    jne finish
    lea rax, candidate
    cmp [r12+C_KV], rax
    jne finish
    cmp QWORD PTR [rax+K_CANCEL], 0
    jne finish
    mov edx, [r13+Script.final_len]
    cmp [rax+K_USED], edx
    jne finish
    ; The accepted view must fit on a second pass without another generation.
    mov rcx, r12
    call chat_prepare
    test eax, eax
    jnz finish
    mov eax, [r13+Script.folded]
    mov dl, 'Z'
    jmp check_summary
unchanged:
    cmp published, 0
    jne finish
    lea rax, original
    cmp [r12+C_KV], rax
    jne finish
    cmp DWORD PTR [rax+K_USED], 17
    jne finish
    xor eax, eax
    mov dl, 'H'
check_summary:
    cmp QWORD PTR [r12+C_SLEN], SIZEOF prior
    jne finish
    lea rsi, [r12+C_SUM]
    lea rdi, prior
    mov ecx, SIZEOF prior-1
    repe cmpsb
    jne finish
    cmp [rsi], dl
    jne finish
    mov edx, published
    inc edx
    cmp [r12+C_COUNT], edx
    jne finish
    mov ecx, NMSG
    sub ecx, eax
    cmp [r12+C_NMSG], ecx
    jne finish
    inc ecx
    imul ecx, ecx, MSG_SIZE/8
    imul eax, eax, MSG_SIZE
    lea rsi, snapshot
    add rsi, rax
    lea rdi, [r12+C_MSG]
    repe cmpsq
    jne finish
    mov eax, [r13+Script.attempts]
    cmp generated, eax
    jne finish
    cmp opened, eax
    jne finish
    sub eax, published
    cmp released, eax
    jne finish
    mov eax, [r13+Script.rebuilds]
    cmp rebuilt, eax
    jne finish
    mov eax, armed
    cmp eax, 1
    ja finish
    cmp detached, eax
    jne finish
    cmp flag_ptr, 0
    jne finish
    cmp QWORD PTR [r12+C_TMP_KV], 0
    jne finish
    mov rax, first_node
    cmp [r12+C_HEAD], rax
    jne finish
    mov rax, last_node
    cmp [r12+C_TAIL], rax
    jne finish
    mov capturing, 1
    mov rcx, r12
    call chat_history
    test eax, eax
    jnz finish
    cmp broken, 0
    jne finish
    cmp used_bytes, HISTORY_BYTES
    jne finish
    lea rsi, transcript
    lea rdi, captured
    mov ecx, HISTORY_BYTES
    repe cmpsb
    jne finish
    add r13, SIZEOF Script
    inc ebx
    cmp ebx, NUM_TESTS
    jbe run_case
    mov rcx, r12
    call log_release
    test eax, eax
    jnz finish
    xor ebx, ebx
finish:
    mov ecx, ebx
    call ExitProcess
    int 3
entry_point ENDP
END
