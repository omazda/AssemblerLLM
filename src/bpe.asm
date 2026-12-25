; Raw Gemma 3 BPE. The input and immutable tokenizer are caller-owned.
; All mutable state, including the priority queue, belongs to this call.
OPTION CASEMAP:NONE
INCLUDE tokenizer.inc

EXTERN tok_find:PROC, tok_merge:PROC, tok_added:PROC, tok_utf8:PROC
EXTERN alloc_pages:PROC, free_pages:PROC
PUBLIC tok_encode

BYTE_BASE    EQU 238
ADDED_BIT    EQU 80000000h

; Offsets from the start of the node arena stay stable after unlinking.
; A negative link marks either end. Rank -1 invalidates queued candidates.
N_ID         EQU 0
N_PREV       EQU 4
N_NEXT       EQU 8
N_RANK       EQU 12
NODE_BYTES   EQU 16
NIL_LINK     EQU -NODE_BYTES

; State passed to bpe_schedule, above tok_encode's shadow space.
STATE        EQU 20h
S_CTX        EQU 0
S_NODES      EQU 8
S_HEAP       EQU 16
S_COUNT      EQU 24

; Heap key, compared unsigned: rank (20 bits), left node offset (24 bits),
; result ID (20 bits). A rank uniquely identifies a merge in tokenizer.json.
; At most 2^20 input bytes produce at most 2^20 nodes (16 bytes each).
ID_BITS      EQU 20
OFFSET_BITS  EQU 24
RANK_SHIFT   EQU ID_BITS + OFFSET_BITS
ID_MASK      EQU (1 SHL ID_BITS) - 1
OFFSET_MASK  EQU (1 SHL OFFSET_BITS) - 1

.const
space_marker BYTE 0E2h, 096h, 081h      ; U+2581

.code
; RCX = state, EDX = left node offset or NIL_LINK. Replace the node's
; current pair. Obsolete keys are discarded lazily when popped.
bpe_schedule PROC PRIVATE FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    test edx, edx
    js schedule_done
    mov rbx, rcx
    mov esi, edx
    mov rdi, [rbx+S_NODES]
    mov dword ptr [rdi+rsi+N_RANK], -1
    mov eax, [rdi+rsi+N_NEXT]
    test eax, eax
    js schedule_done
    mov edx, [rdi+rsi+N_ID]
    mov r8d, [rdi+rax+N_ID]
    mov eax, edx
    or eax, r8d
    js schedule_done                  ; No pair may cross an added token.
    mov rcx, [rbx+S_CTX]
    call tok_merge
    test eax, eax
    js schedule_done

    mov [rdi+rsi+N_RANK], eax
    shl rax, RANK_SHIFT
    shl rsi, ID_BITS
    or rax, rsi
    mov edx, edx
    or rax, rdx
    mov rcx, [rbx+S_HEAP]
    mov edx, [rbx+S_COUNT]
    inc edx
    mov [rbx+S_COUNT], edx
sift_up:
    mov r8d, edx
    shr r8d, 1
    jz insert_key
    mov r9, [rcx+r8*8]
    cmp rax, r9
    jae insert_key
    mov [rcx+rdx*8], r9
    mov edx, r8d
    jmp sift_up
insert_key:
    mov [rcx+rdx*8], rax
schedule_done:
    add rsp, 20h
    pop rdi
    pop rsi
    pop rbx
    ret
bpe_schedule ENDP

; Caller supplies mapped user-mode ranges. Reject null, reserved low
; addresses, wraparound and non-user pointers before accessing a range.
encode_range MACRO base:req, bytes:req
    cmp base, 10000h
    jb encode_bad_args
    mov r11, base
    add r11, bytes
    jc encode_bad_args
    shr r11, 47
    jnz encode_bad_args
ENDM

; EAX = initial ID, R13 = node base, R14D = next free byte offset.
append_node MACRO
    mov [r13+r14+N_ID], eax
    lea edx, [r14-NODE_BYTES]
    mov [r13+r14+N_PREV], edx
    lea edx, [r14+NODE_BYTES]
    mov [r13+r14+N_NEXT], edx
    mov r14d, edx
ENDM

; RCX = tokenizer, RDX = UTF-8 bytes, R8 = length, R9 = output descriptor
; {DWORD *ids, QWORD capacity, QWORD written}. No implicit BOS or EOS.
; On error EAX is a Win32 code and written is zero. Raw IDs include TK_EXTRA.
tok_encode PROC FRAME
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
    sub rsp, 40h
    .allocstack 40h
    .endprolog

    encode_range r9, 24
    mov r12, r9
    mov qword ptr [r12+TO_WRITTEN], 0
    cmp r8, TK_LIMIT
    ja encode_too_large
    encode_range rcx, TK_BYTES
    mov rbx, rcx
    mov rax, [r12+TO_CAPACITY]
    mov r10, [r12+TO_DATA]
    mov r11, rax
    or r11, r10
    jz encode_destination_ready
    mov r11, rax
    shr r11, 62
    jnz encode_bad_args
    shl rax, 2
    encode_range r10, rax
encode_destination_ready:
    xor eax, eax
    test r8, r8
    jz encode_return
    encode_range rdx, r8
    mov rsi, rdx
    mov rdi, r8

    ; For n input bytes there are <= n-1 initial pairs and <= n-1 merges.
    ; Each merge pops one and adds at most two. A 1-based heap of 2*n
    ; QWORDs including the unused slot is sufficient, stale entries included.
    mov [rsp+STATE+S_CTX], rbx
    mov qword ptr [rsp+STATE+S_NODES], 0
    mov dword ptr [rsp+STATE+S_COUNT], 0
    mov rcx, rdi
    shl rcx, 5                      ; n * (16 bytes/node + 16 bytes/heap)
    lea rdx, [rsp+STATE+S_NODES]
    call alloc_pages
    test eax, eax
    jnz encode_return
    mov r13, [rsp+STATE+S_NODES]
    mov rax, rdi
    shl rax, 4
    add rax, r13
    mov [rsp+STATE+S_HEAP], rax
    xor r14d, r14d

read_piece:
    ; Added tokens match the original bytes, before space normalization.
    mov rcx, rbx
    mov rdx, rsi
    mov r8, rdi
    call tok_added
    test eax, eax
    js read_scalar
    mov r15d, edx
    or eax, ADDED_BIT
    jmp append_piece

read_scalar:
    mov rcx, rsi
    mov rdx, rdi
    call tok_utf8
    test eax, eax
    jz encode_invalid_utf8
    mov r15d, eax
    mov rcx, rbx
    mov rdx, rsi
    mov r8, r15
    cmp byte ptr [rsi], ' '
    jne find_piece
    lea rdx, space_marker
    mov r8d, 3
find_piece:
    call tok_find
    test eax, eax
    jns append_piece

    ; Unknown Unicode scalars expand to the original UTF-8 byte IDs.
    xor r10d, r10d
append_byte:
    movzx eax, byte ptr [rsi+r10]
    add eax, BYTE_BASE
    append_node
    inc r10d
    cmp r10d, r15d
    jb append_byte
    jmp advance_input
append_piece:
    append_node
advance_input:
    add rsi, r15
    sub rdi, r15
    jnz read_piece

    mov dword ptr [r13+r14+N_NEXT-NODE_BYTES], NIL_LINK
    mov r15d, r14d
    shr r15d, 4                     ; Number of live nodes.
    xor esi, esi
seed_queue:
    lea rcx, [rsp+STATE]
    mov edx, esi
    call bpe_schedule
    add esi, NODE_BYTES
    cmp esi, r14d
    jb seed_queue

pop_pair:
    mov edx, [rsp+STATE+S_COUNT]
    test edx, edx
    jz encode_output
    mov rcx, [rsp+STATE+S_HEAP]
    mov rax, [rcx+8]                ; Old root.
    mov r8, [rcx+rdx*8]             ; Last key fills the hole.
    dec edx
    mov [rsp+STATE+S_COUNT], edx
    jz validate_pair
    mov r9d, 1
sift_down:
    lea r10d, [r9+r9]
    cmp r10d, edx
    ja place_last
    mov r11, [rcx+r10*8]
    je smaller_child
    cmp r11, [rcx+r10*8+8]
    jbe smaller_child
    inc r10d
    mov r11, [rcx+r10*8]
smaller_child:
    cmp r8, r11
    jbe place_last
    mov [rcx+r9*8], r11
    mov r9d, r10d
    jmp sift_down
place_last:
    mov [rcx+r9*8], r8

validate_pair:
    mov edi, eax
    and edi, ID_MASK
    shr rax, ID_BITS
    mov r14d, eax
    and r14d, OFFSET_MASK
    shr rax, OFFSET_BITS
    cmp [r13+r14+N_RANK], eax
    jne pop_pair                    ; Removed node or changed neighbor.

    ; Keep the left node. Invalidate and unlink its former right neighbor.
    mov [r13+r14+N_ID], edi
    mov eax, [r13+r14+N_NEXT]
    mov dword ptr [r13+rax+N_RANK], -1
    mov edx, [r13+rax+N_NEXT]
    mov [r13+r14+N_NEXT], edx
    test edx, edx
    js refresh_pairs
    mov [r13+rdx+N_PREV], r14d
refresh_pairs:
    dec r15d
    lea rcx, [rsp+STATE]
    mov edx, [r13+r14+N_PREV]
    call bpe_schedule
    lea rcx, [rsp+STATE]
    mov edx, r14d
    call bpe_schedule
    jmp pop_pair

encode_output:
    cmp r15, [r12+TO_CAPACITY]
    ja encode_overflow
    mov rdx, [r12+TO_DATA]
    xor ecx, ecx                    ; The first node always survives.
emit_id:
    mov eax, [r13+rcx+N_ID]
    and eax, ID_MASK
    mov [rdx], eax
    add rdx, 4
    mov ecx, [r13+rcx+N_NEXT]
    test ecx, ecx
    jns emit_id
    xor ebx, ebx
    jmp encode_free

encode_invalid_utf8:
    mov ebx, 1113
    jmp encode_free
encode_overflow:
    mov ebx, 122
encode_free:
    lea rcx, [rsp+STATE+S_NODES]
    call free_pages
    test ebx, ebx
    jnz encode_failed
    test eax, eax
    jnz encode_return
    mov [r12+TO_WRITTEN], r15
    jmp encode_return
encode_failed:
    mov eax, ebx
    jmp encode_return
encode_bad_args:
    mov eax, 87
    jmp encode_return
encode_too_large:
    mov eax, 223
encode_return:
    add rsp, 40h
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
tok_encode ENDP

END
