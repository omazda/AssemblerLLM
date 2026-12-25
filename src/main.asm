; Generation and diagnostic CLI. All Win32 text at the boundary is UTF-16.
; The application uses UTF-8 internally. Save this source as UTF-8.
OPTION CASEMAP:NONE
INCLUDE model.inc

EXTERN ExitProcess:PROC, GetCommandLineW:PROC
EXTERN write_utf8:PROC, read_stdin_utf8:PROC
EXTERN alloc_pages:PROC, free_pages:PROC, map_readonly:PROC, unmap_file:PROC
EXTERN cpu_features:PROC, timer_now:PROC, timer_frequency:PROC
EXTERN query_topology:PROC
EXTERN model_open:PROC, model_close:PROC, model_read_f32:PROC
EXTERN token_command:PROC, chat_cli:PROC
PUBLIC entry_point, print_number

STDOUT_ID EQU -11
STDERR_ID EQU -12
TEST_BYTES EQU 100000h
ERROR_INVALID_DATA EQU 13
ASK_DEFAULT EQU 128
ASK_LIMIT   EQU 32768
CTX_MIN     EQU 256

.const
usage db 'Gemma ASM x64 | Gemma 3 1B IT',13,10
      db '  gemma.exe --chat "каталог" [--max-tokens N] [--context K] [--stats]',13,10
      db '  В чате Enter отправляет сообщение. /help — справка, /clear — очистка истории, /exit — выход.',13,10
      db '  K задаёт размер контекста чата от 256 до 32768 токенов (по умолчанию 32768).',13,10
      db '  В чате на ответ резервируется N токенов. Выберите N меньше K, оставив место для вопроса.',13,10
      db '  /compact создаёт сводку. /summary и /history выводят сводку и историю в stderr.',13,10
      db '  Во время создания сводки и пересчёта контекста Ctrl+C отменяет эту операцию.',13,10
      db '  gemma.exe --ask "каталог" [--max-tokens N] [--stats]',13,10
      db '  Для одного ответа введите запрос до пустой строки или передайте UTF-8 через stdin до EOF.',13,10
      db '  N задаёт предел новых токенов от 1 до 32768 (по умолчанию 128).',13,10
      db '  Ответ поступает в stdout. С ключом --stats статистика выводится в stderr.',13,10
      db 'Диагностика',13,10
      db '  gemma.exe --self-test      Проверить CPU, память и таймер',13,10
      db '  gemma.exe --cpu            Показать доступные ядра, маски и кэш L3',13,10
      db '  gemma.exe --echo           Повторять ввод до пустой строки в консоли или EOF в потоке',13,10
      db '  gemma.exe --probe "путь"   Прочитать размер, первый и последний байты файла',13,10
      db '  gemma.exe --model "папка"  Проверить конфигурацию и веса Gemma 3 1B IT',13,10
      db '  gemma.exe --layers "папка" Обработать запрос через 26 слоёв без генерации ответа',13,10
      db '  gemma.exe --encode "файл"  Прочитать UTF-8 и вывести номера токенов',13,10
      db '  gemma.exe --decode "файл"  Прочитать номера токенов и вывести UTF-8',13,10
      db '  gemma.exe --prompt "файл"  Подготовить токены запроса пользователя для Gemma',13,10
      db '  Для этих трёх команд укажите путь к tokenizer.json. Ввод до пустой строки или EOF.',13,10
      db '  gemma.exe --help           Вывести эту справку',13,10
usage_len EQU $ - usage
cmd_test  db '--self-test',0
cmd_cpu   db '--cpu',0
cmd_echo  db '--echo',0
cmd_help  db '--help',0
cmd_probe db '--probe',0
cmd_model db '--model',0
cmd_encode db '--encode',0
cmd_decode db '--decode',0
cmd_prompt db '--prompt',0
cmd_layers db '--layers',0
cmd_ask    db '--ask',0
cmd_chat   db '--chat',0
opt_limit  db '--max-tokens',0
opt_context db '--context',0
opt_stats  db '--stats',0
err_ask    db 'ask: Win32 error ',0
err_chat   db 'chat: Win32 error ',0
err_layers db 'layers: Win32 error ',0
err_token db 'tokenizer: Win32 error ',0
err_model db 'model: Win32 error ',0
key_layers db 'layers=',0
key_hidden db 'hidden_size=',0
key_vocab db 'vocab_size=',0
key_context db 'context=',0
key_count db 'tensors=',0
key_params db 'parameters=',0
key_start db 'data_start=',0
key_embed db 'embed_first_bf16_bits=',0
model_dtype db 'dtype=BF16',13,10
dtype_len EQU $ - model_dtype
err_probe db 'probe: Win32 error ',0
err_test  db 'self-test: Win32 error ',0
err_cpu   db 'cpu: Win32 error ',0
err_echo  db 'echo: Win32 error ',0
err_out   db 'stdout: Win32 error ',0
key_size  db 'size_bytes=',0
key_first db 'first_byte=',0
key_last  db 'last_byte=',0
key_avx   db 'AVX=',0
key_avx2  db 'AVX2=',0
key_fma   db 'FMA=',0
key_logical db 'logical_cpus=',0
key_cores   db 'physical_cores=',0
key_cache   db 'l3_count=',0
key_bytes   db 'l3_bytes=',0
key_mask    db 'process_mask=',0
key_one     db 'core_mask=',0
key_hz    db 'timer_hz=',0
key_ticks db 'elapsed_ticks=',0
key_alloc db 'memory_bytes=',0
test_ok   db 'self_test=ok',13,10
test_ok_len EQU $ - test_ok

.data?
; Win32 limits the entire command line to 32767 UTF-16 code units.
argument dw 32768 dup (?)

.code
; RCX = command-line cursor. Copy one word into argument, remove surrounding
; quotes and return the next non-space position in RAX. Quotes are not
; legal filename characters. Backslashes in paths are literal.
next_word PROC
    lea r9, argument
    xor r8d, r8d
word_skip:
    movzx edx, word ptr [rcx]
    cmp dx, ' '
    je skip_space
    cmp dx, 9
    jne word_scan
skip_space:
    add rcx, 2
    jmp word_skip
word_scan:
    movzx edx, word ptr [rcx]
    test dx, dx
    jz word_end
    cmp dx, '"'
    je toggle_quote
    test r8d, r8d
    jnz copy_char
    cmp dx, ' '
    je word_end
    cmp dx, 9
    je word_end
copy_char:
    mov [r9], dx
    add r9, 2
    add rcx, 2
    jmp word_scan
toggle_quote:
    xor r8d, 1
    add rcx, 2
    jmp word_scan
word_end:
    mov word ptr [r9], 0
    xor eax, eax
    test r8d, r8d
    jnz word_return               ; unmatched quote
word_tail:
    mov rax, rcx
    movzx edx, word ptr [rcx]
    add rcx, 2
    cmp dx, ' '
    je word_tail
    cmp dx, 9
    je word_tail
word_return:
    ret
next_word ENDP

; RCX = ASCII option. ZF set for an exact match with the UTF-16 argument.
matches PROC
    lea rdx, argument
match_loop:
    movzx eax, byte ptr [rcx]
    cmp ax, [rdx]
    jne match_done
    inc rcx
    add rdx, 2
    test eax, eax
    jnz match_loop
match_done:
    ret
matches ENDP

; RCX = command-line cursor before the directory, EDX = 1 for --chat.
; Return the directory in argument, EAX = token limit (0 on bad usage),
; EDX = stats flag, R10D = context size. The UTF-16 command line is immutable.
parse_ask PROC FRAME
    sub rsp, 48h
    .allocstack 48h
    .endprolog
    mov [rsp+20h], rcx
    mov dword ptr [rsp+28h], 0     ; zero means --max-tokens not seen
    mov dword ptr [rsp+2Ch], 0     ; --stats
    mov dword ptr [rsp+38h], 0     ; zero means --context not seen
    mov [rsp+3Ch], edx             ; --chat
    call next_word
    test rax, rax
    jz ask_invalid
    cmp word ptr [argument], 0
    je ask_invalid
    cmp dword ptr [argument], 002D002Dh  ; '--' in place of the directory
    je ask_invalid
ask_option:
    cmp word ptr [rax], 0
    je ask_ready
    mov rcx, rax
    call next_word
    test rax, rax
    jz ask_invalid
    mov [rsp+30h], rax
    lea rcx, opt_stats
    call matches
    jne ask_max
    cmp dword ptr [rsp+2Ch], 0
    jne ask_invalid
    mov dword ptr [rsp+2Ch], 1
    mov rax, [rsp+30h]
    jmp ask_option
ask_max:
    lea rcx, opt_limit
    call matches
    jne ask_context
    cmp dword ptr [rsp+28h], 0
    jne ask_invalid
    mov dword ptr [rsp+40h], 0
    jmp ask_value
ask_context:
    cmp dword ptr [rsp+3Ch], 0
    je ask_invalid
    lea rcx, opt_context
    call matches
    jne ask_invalid
    cmp dword ptr [rsp+38h], 0
    jne ask_invalid
    mov dword ptr [rsp+40h], 1
ask_value:
    mov rcx, [rsp+30h]
    call next_word
    test rax, rax
    jz ask_invalid
    lea rcx, argument
    xor r8d, r8d
ask_digit:
    movzx edx, word ptr [rcx]
    test edx, edx
    jz ask_number
    sub edx, '0'
    cmp edx, 9
    ja ask_invalid
    imul r8d, r8d, 10             ; previous value <= ASK_LIMIT
    add r8d, edx
    cmp r8d, ASK_LIMIT
    ja ask_invalid
    add rcx, 2
    jmp ask_digit
ask_number:
    test r8d, r8d
    jz ask_invalid
    cmp dword ptr [rsp+40h], 0
    je ask_store_limit
    cmp r8d, CTX_MIN
    jb ask_invalid
    mov [rsp+38h], r8d
    jmp ask_option
ask_store_limit:
    mov [rsp+28h], r8d
    jmp ask_option
ask_ready:
    ; Parsing options reused argument. Restore the exact directory word.
    mov rcx, [rsp+20h]
    call next_word
    mov eax, [rsp+28h]
    mov edx, [rsp+2Ch]
    mov r10d, [rsp+38h]
    test r10d, r10d
    jnz ask_has_context
    mov r10d, ASK_LIMIT
ask_has_context:
    test eax, eax
    jnz check_reserve
    mov eax, ASK_DEFAULT
check_reserve:
    cmp dword ptr [rsp+3Ch], 0
    je ask_return
    cmp eax, r10d
    jae ask_invalid
    jmp ask_return
ask_invalid:
    xor eax, eax
ask_return:
    add rsp, 48h
    ret
parse_ask ENDP

; RCX = zero-terminated prefix, RDX = uint64, R8D = standard handle ID.
; The stack buffer holds 20 digits plus CRLF.
print_number PROC FRAME
    sub rsp, 48h
    .allocstack 48h
    .endprolog
    mov [rsp+38h], r8d
    mov rax, rdx
    lea r9, [rsp+36h]
    mov word ptr [r9], 0A0Dh
    mov r10d, 10
next_digit:
    xor edx, edx
    div r10
    add dl, '0'
    dec r9
    mov [r9], dl
    test rax, rax
    jnz next_digit
    mov [rsp+40h], r9
    xor edx, edx
prefix_length:
    cmp byte ptr [rcx+rdx], 0
    je prefix_ready
    inc edx
    jmp prefix_length
prefix_ready:
    call write_utf8
    test eax, eax
    jnz number_done
    mov rcx, [rsp+40h]
    lea rdx, [rsp+38h]
    sub rdx, rcx
    mov r8d, [rsp+38h]
    call write_utf8
number_done:
    add rsp, 48h
    ret
print_number ENDP

; Caller supplies a uint64 in RDX and an error branch.
REPORT MACRO prefix:req, failed:req
    lea rcx, prefix
    mov r8d, STDOUT_ID
    call print_number
    test eax, eax
    jnz failed
ENDM

; RCX = UTF-16 path. Read the two endpoints before releasing the view.
probe PROC FRAME
    sub rsp, 48h
    .allocstack 48h
    .endprolog
    xor eax, eax
    mov [rsp+20h], rax
    mov [rsp+28h], rax
    lea rdx, [rsp+20h]
    call map_readonly
    test eax, eax
    jnz probe_done
    mov rdx, [rsp+28h]
    mov [rsp+30h], rdx
    test rdx, rdx
    jz close_view
    mov rcx, [rsp+20h]
    mov al, [rcx]
    mov [rsp+38h], al
    mov al, [rcx+rdx-1]
    mov [rsp+39h], al
close_view:
    lea rcx, [rsp+20h]
    call unmap_file
    test eax, eax
    jnz probe_done
    mov rdx, [rsp+30h]
    REPORT key_size, probe_done
    cmp qword ptr [rsp+30h], 0
    je probe_done
    movzx edx, byte ptr [rsp+38h]
    REPORT key_first, probe_done
    movzx edx, byte ptr [rsp+39h]
    REPORT key_last, probe_done
probe_done:
    add rsp, 48h
    ret
probe ENDP

; RCX = directory path. Publish diagnostics only after complete validation.
report_model PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 30h
    .allocstack 30h
    .endprolog
    mov qword ptr [rsp+20h], 0
    lea rdx, [rsp+20h]
    call model_open
    test eax, eax
    jnz model_done
    mov rbx, [rsp+20h]
    mov rcx, rbx
    mov edx, SLOT_EMBED
    xor r8d, r8d
    lea r9, [rsp+28h]
    call model_read_f32
    test eax, eax
    jnz release_model
    lea rcx, model_dtype
    mov edx, dtype_len
    mov r8d, STDOUT_ID
    call write_utf8
    test eax, eax
    jnz release_model
    mov edx, [rbx+M_LAYERS]
    REPORT key_layers, release_model
    mov edx, [rbx+M_HIDDEN]
    REPORT key_hidden, release_model
    mov edx, [rbx+M_VOCAB]
    REPORT key_vocab, release_model
    mov edx, [rbx+M_CONTEXT]
    REPORT key_context, release_model
    mov edx, TENSOR_COUNT
    REPORT key_count, release_model
    mov rdx, [rbx+M_SIZE]
    REPORT key_size, release_model
    mov rax, [rbx+M_VIEW]
    mov rdx, [rax]
    add rdx, 8
    REPORT key_start, release_model
    mov rax, [rbx+M_VIEW]
    mov rdx, [rbx+M_SIZE]
    sub rdx, [rax]
    sub rdx, 8
    shr rdx, 1
    REPORT key_params, release_model
    movzx edx, word ptr [rsp+2Ah]
    REPORT key_embed, release_model
release_model:
    mov ebx, eax
    lea rcx, [rsp+20h]
    call model_close
    test ebx, ebx
    cmovnz eax, ebx
model_done:
    add rsp, 30h
    pop rbx
    ret
report_model ENDP

; Check one byte per 4 KiB page and the upper bound of the allocation.
; Release on every path, including verification failure.
check_pages PROC FRAME
    sub rsp, 38h
    .allocstack 38h
    .endprolog
    mov qword ptr [rsp+20h], 0
    lea rdx, [rsp+20h]
    mov ecx, TEST_BYTES
    call alloc_pages
    test eax, eax
    jnz pages_done
    mov rcx, [rsp+20h]
    xor edx, edx
    mov byte ptr [rcx+TEST_BYTES-1], 0A5h
fill_page:
    mov [rcx], dl
    add rcx, 1000h
    inc edx
    cmp edx, TEST_BYTES / 1000h
    jb fill_page
    mov rcx, [rsp+20h]
    mov dword ptr [rsp+28h], ERROR_INVALID_DATA
    cmp byte ptr [rcx+TEST_BYTES-1], 0A5h
    jne release_pages
    xor edx, edx
verify_page:
    cmp [rcx], dl
    jne release_pages
    add rcx, 1000h
    inc edx
    cmp edx, TEST_BYTES / 1000h
    jb verify_page
    mov dword ptr [rsp+28h], 0
release_pages:
    lea rcx, [rsp+20h]
    call free_pages
    test eax, eax
    jnz pages_done
    mov eax, [rsp+28h]
pages_done:
    add rsp, 38h
    ret
check_pages ENDP

report_topology PROC FRAME
    sub rsp, 58h
    .allocstack 58h
    .endprolog
    lea rcx, [rsp+20h]
    call query_topology
    test eax, eax
    jnz report_done
    mov rdx, [rsp+20h]
    REPORT key_logical, report_done
    mov rdx, [rsp+28h]
    REPORT key_cores, report_done
    mov rdx, [rsp+30h]
    REPORT key_cache, report_done
    mov rdx, [rsp+38h]
    REPORT key_bytes, report_done
    mov rdx, [rsp+40h]
    REPORT key_mask, report_done
    mov rdx, [rsp+48h]
    REPORT key_one, report_done
report_done:
    add rsp, 58h
    ret
report_topology ENDP

self_test PROC FRAME
    sub rsp, 48h
    .allocstack 48h
    .endprolog
    call cpu_features
    mov [rsp+38h], eax
    lea rcx, [rsp+20h]
    call timer_frequency
    test eax, eax
    jnz test_done
    cmp qword ptr [rsp+20h], 0
    jle invalid_clock
    lea rcx, [rsp+28h]
    call timer_now
    test eax, eax
    jnz test_done
    call check_pages
    test eax, eax
    jnz test_done
    lea rcx, [rsp+30h]
    call timer_now
    test eax, eax
    jnz test_done
    mov rax, [rsp+28h]
    sub [rsp+30h], rax
    js invalid_clock
    mov edx, [rsp+38h]
    and edx, 1
    REPORT key_avx, test_done
    mov edx, [rsp+38h]
    shr edx, 1
    and edx, 1
    REPORT key_avx2, test_done
    mov edx, [rsp+38h]
    shr edx, 2
    and edx, 1
    REPORT key_fma, test_done
    mov rdx, [rsp+20h]
    REPORT key_hz, test_done
    mov rdx, [rsp+30h]
    REPORT key_ticks, test_done
    mov edx, TEST_BYTES
    REPORT key_alloc, test_done
    lea rcx, test_ok
    mov edx, test_ok_len
    mov r8d, STDOUT_ID
    call write_utf8
    jmp test_done
invalid_clock:
    mov eax, ERROR_INVALID_DATA
test_done:
    add rsp, 48h
    ret
self_test ENDP

entry_point PROC FRAME
    sub rsp, 38h
    .allocstack 38h
    .endprolog
    call GetCommandLineW
    mov rcx, rax
    call next_word                ; skip image name
    test rax, rax
    jz bad_usage
    cmp word ptr [rax], 0
    je help
    mov rcx, rax
    call next_word
    test rax, rax
    jz bad_usage
    mov [rsp+20h], rax
    cmp word ptr [rax], 0
    jne with_path
    lea rcx, cmd_help
    call matches
    je help
    lea rcx, cmd_test
    call matches
    je run_test
    lea rcx, cmd_cpu
    call matches
    je run_topology
    lea rcx, cmd_echo
    call matches
    jne bad_usage
    lea rcx, write_utf8
    mov edx, STDOUT_ID
    call read_stdin_utf8
    lea rcx, err_echo
    jmp finish
run_topology:
    call report_topology
    lea rcx, err_cpu
    jmp finish
run_test:
    call self_test
    lea rcx, err_test
    jmp finish
with_path:
    mov dword ptr [rsp+28h], 0
    lea rcx, cmd_ask
    call matches
    je run_ask
    lea rcx, cmd_chat
    call matches
    je run_chat
    lea rcx, cmd_probe
    call matches
    je read_path
    inc dword ptr [rsp+28h]
    lea rcx, cmd_model
    call matches
    je read_path
    inc dword ptr [rsp+28h]
    lea rcx, cmd_encode
    call matches
    je read_path
    inc dword ptr [rsp+28h]
    lea rcx, cmd_decode
    call matches
    je read_path
    inc dword ptr [rsp+28h]
    lea rcx, cmd_prompt
    call matches
    je read_path
    inc dword ptr [rsp+28h]
    lea rcx, cmd_layers
    call matches
    jne bad_usage
read_path:
    mov rcx, [rsp+20h]
    call next_word
    test rax, rax
    jz bad_usage
    cmp word ptr [rax], 0
    jne bad_usage
    cmp word ptr [argument], 0
    je bad_usage
    lea rcx, argument
    mov edx, [rsp+28h]
    cmp edx, 1
    je run_model
    ja run_token
    call probe
    lea rcx, err_probe
    jmp finish
run_model:
    call report_model
    lea rcx, err_model
    jmp finish
run_token:
    sub edx, 2
    call token_command
    lea rcx, err_token
    cmp dword ptr [rsp+28h], 5
    jne finish
    lea rcx, err_layers
    jmp finish
run_chat:
    mov dword ptr [rsp+28h], 1
run_ask:
    mov rcx, [rsp+20h]
    mov edx, [rsp+28h]
    call parse_ask
    test eax, eax
    jz bad_usage
    lea rcx, argument
    mov r8d, eax
    mov r9d, edx
    cmp dword ptr [rsp+28h], 0
    jne start_chat
    mov edx, 4
    call token_command
    lea rcx, err_ask
    jmp finish
start_chat:
    mov edx, r10d
    call chat_cli
    lea rcx, err_chat
    jmp finish
help:
    lea rcx, usage
    mov edx, usage_len
    mov r8d, STDOUT_ID
    call write_utf8
    lea rcx, err_out
finish:
    test eax, eax
    jz exit_ok
    mov edx, eax
    mov r8d, STDERR_ID
    call print_number
    mov ecx, 1
    jmp terminate
bad_usage:
    lea rcx, usage
    mov edx, usage_len
    mov r8d, STDERR_ID
    call write_utf8
    mov ecx, 2
    jmp terminate
exit_ok:
    xor ecx, ecx
terminate:
    call ExitProcess
    int 3
entry_point ENDP

END
