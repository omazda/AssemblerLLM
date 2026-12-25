; Strict config.json reader for the pinned Gemma 3 1B IT checkpoint.
; Key order and JSON whitespace may vary. All 30 fields are required.
OPTION CASEMAP:NONE

EXTERN json_next:PROC, text_equal:PROC, parse_uint:PROC
PUBLIC parse_config

JSON_STRING    EQU 256
JSON_LITERAL   EQU 257
CFG_NUMBER     EQU 1
CFG_ARCH       EQU 2
CFG_STOPS      EQU 3

; Each row holds an ASCIIZ key, kind, output index and expected value.
; Integers exported to the caller are stored as DWORDs in the schema.
; Other scalars must match the exact token spelling of this revision.
ROW_KIND       EQU 32
ROW_SLOT       EQU 36
ROW_VALUE      EQU 40
ROW_BYTES      EQU 64

config_field MACRO field_name:req, kind:req, expected:req, slot:=<0>
    LOCAL row_start
row_start LABEL BYTE
    BYTE field_name, 0
    BYTE (ROW_KIND - ($ - row_start)) DUP (0)
    DWORD kind, slot
    IF kind EQ CFG_NUMBER
        DWORD expected
    ELSE
        BYTE expected, 0
    ENDIF
    BYTE (ROW_BYTES - ($ - row_start)) DUP (0)
ENDM

.const
ALIGN 8
config_fields LABEL BYTE
    config_field "hidden_size",              CFG_NUMBER,   1152,     0
    config_field "intermediate_size",        CFG_NUMBER,   6912,     1
    config_field "num_hidden_layers",        CFG_NUMBER,   26,       2
    config_field "num_attention_heads",      CFG_NUMBER,   4,        3
    config_field "num_key_value_heads",      CFG_NUMBER,   1,        4
    config_field "head_dim",                 CFG_NUMBER,   256,      5
    config_field "vocab_size",               CFG_NUMBER,   262144,   6
    config_field "max_position_embeddings",  CFG_NUMBER,   32768,    7
    config_field "sliding_window",           CFG_NUMBER,   512,      8
    config_field "sliding_window_pattern",   CFG_NUMBER,   6,        9
    config_field "rope_local_base_freq",     CFG_NUMBER,   10000,   10
    config_field "rope_theta",               CFG_NUMBER,   1000000, 11
    config_field "query_pre_attn_scalar",    CFG_NUMBER,   256,     12
    config_field "bos_token_id",             CFG_NUMBER,   2,       13
    config_field "eos_token_id",             CFG_STOPS,    0
    config_field "architectures",            CFG_ARCH,     "Gemma3ForCausalLM"
    config_field "model_type",               JSON_STRING,  "gemma3_text"
    config_field "torch_dtype",              JSON_STRING,  "bfloat16"
    config_field "hidden_activation",        JSON_STRING,  "gelu_pytorch_tanh"
    config_field "cache_implementation",     JSON_STRING,  "hybrid"
    config_field "transformers_version",     JSON_STRING,  "4.50.0.dev0"
    config_field "attention_bias",           JSON_LITERAL, "false"
    config_field "attention_dropout",        JSON_LITERAL, "0.0"
    config_field "attn_logit_softcapping",   JSON_LITERAL, "null"
    config_field "final_logit_softcapping",  JSON_LITERAL, "null"
    config_field "initializer_range",        JSON_LITERAL, "0.02"
    config_field "pad_token_id",             JSON_LITERAL, "0"
    config_field "rms_norm_eps",             JSON_LITERAL, "1e-06"
    config_field "rope_scaling",             JSON_LITERAL, "null"
    config_field "use_cache",                JSON_LITERAL, "true"
FIELD_COUNT EQU ($ - config_fields) / ROW_BYTES
ALL_FIELDS  EQU (1 SHL FIELD_COUNT) - 1

; RSP+00..1F is shadow space, +20..2F the cursor, +30..6F staged output.
CURSOR      EQU 20h
VALUES      EQU 30h

expect_token MACRO token_kind:req
    lea rcx, [rsp+CURSOR]
    call json_next
    cmp eax, token_kind
    jne invalid_config
ENDM

; Every exported integer in this profile is positive. Reject leading zeros.
positive_number MACRO
    expect_token JSON_LITERAL
    test r8, r8
    jz invalid_config
    cmp BYTE PTR [rdx], '0'
    je invalid_config
    mov rcx, rdx
    mov rdx, r8
    call parse_uint
ENDM

.code
; RCX = JSON bytes, RDX = length, R8 = writable DWORD[16].
; EAX = 0, ERROR_INVALID_DATA (13), or ERROR_INVALID_PARAMETER (87).
; The output is committed only after the entire document is validated.
parse_config PROC FRAME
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
    sub rsp, 78h
    .allocstack 78h
    .endprolog

    mov eax, 87
    test rcx, rcx
    jz config_done
    test r8, r8
    jz config_done
    cmp rdx, 10000h
    ja invalid_config
    add rdx, rcx
    jc invalid_config
    mov [rsp+CURSOR], rcx
    mov [rsp+CURSOR+8], rdx
    mov r14, r8
    xor ebx, ebx                    ; One seen bit per schema row
    expect_token '{'

read_field:
    expect_token JSON_STRING
    mov r12, rdx
    mov r13, r8
    lea rdi, config_fields
    xor esi, esi
find_field:
    mov rcx, r12
    mov rdx, r13
    mov r8, rdi
    call text_equal
    test eax, eax
    jnz found_field
    add rdi, ROW_BYTES
    inc esi
    cmp esi, FIELD_COUNT
    jb find_field
    jmp invalid_config

found_field:
    bts ebx, esi
    jc invalid_config
    expect_token ':'
    cmp DWORD PTR [rdi+ROW_KIND], CFG_NUMBER
    je read_number
    cmp DWORD PTR [rdi+ROW_KIND], CFG_STOPS
    je read_stops
    cmp DWORD PTR [rdi+ROW_KIND], CFG_ARCH
    je read_architecture

    expect_token DWORD PTR [rdi+ROW_KIND]
    jmp compare_value
read_architecture:
    expect_token '['
    expect_token JSON_STRING
compare_value:
    mov rcx, rdx
    mov rdx, r8
    lea r8, [rdi+ROW_VALUE]
    call text_equal
    test eax, eax
    jz invalid_config
    cmp DWORD PTR [rdi+ROW_KIND], CFG_ARCH
    jne end_field
    expect_token ']'
    jmp end_field

read_number:
    positive_number
    mov edx, [rdi+ROW_VALUE]
    cmp rax, rdx                    ; Reject overflow before narrowing
    jne invalid_config
    mov ecx, [rdi+ROW_SLOT]
    mov [rsp+VALUES+rcx*4], eax
    jmp end_field

read_stops:
    expect_token '['
    positive_number
    cmp rax, 1
    jne invalid_config
    mov [rsp+VALUES+14*4], eax
    expect_token ','
    positive_number
    cmp rax, 106
    jne invalid_config
    mov [rsp+VALUES+15*4], eax
    expect_token ']'

end_field:
    lea rcx, [rsp+CURSOR]
    call json_next
    cmp eax, ','
    je read_field
    cmp eax, '}'
    jne invalid_config
    cmp ebx, ALL_FIELDS
    jne invalid_config
    expect_token 0

    lea rsi, [rsp+VALUES]
    mov rdi, r14
    mov ecx, 8
    rep movsq
    xor eax, eax
    jmp config_done

invalid_config:
    mov eax, 13
config_done:
    add rsp, 78h
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
parse_config ENDP

END
