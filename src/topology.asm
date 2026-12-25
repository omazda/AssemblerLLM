; Win64 CPU topology for one active processor group. Read-only snapshot.
OPTION CASEMAP:NONE

EXTERN GetActiveProcessorGroupCount:PROC, GetCurrentProcess:PROC
EXTERN GetProcessAffinityMask:PROC, GetLogicalProcessorInformationEx:PROC
EXTERN GetLastError:PROC, alloc_pages:PROC, free_pages:PROC
PUBLIC query_topology

ERROR_INVALID_DATA        EQU 13
ERROR_NOT_SUPPORTED       EQU 50
ERROR_INVALID_PARAMETER   EQU 87
ERROR_INSUFFICIENT_BUFFER EQU 122

; WinNT.h, x64. All offsets include the 8-byte record header.
REL_CORE       EQU 0
REL_CACHE      EQU 2
REL_ALL        EQU 0FFFFh
CORE_SIZE      EQU 48
CORE_GROUPS    EQU 30
CORE_MASK      EQU 32
CORE_GROUP_ID  EQU 40
CACHE_SIZE     EQU 56
CACHE_LEVEL    EQU 8
CACHE_BYTES    EQU 12
CACHE_GROUPS   EQU 38
CACHE_MASK     EQU 40
CACHE_GROUP_ID EQU 48

; Stack locals. The last six QWORDs mirror the public result layout.
T_BUFFER       EQU 20h
T_LENGTH       EQU 28h
T_SYSTEM       EQU 30h
T_LOGICAL      EQU 40h
T_PHYSICAL     EQU 48h
T_L3_COUNT     EQU 50h
T_L3_BYTES     EQU 58h
T_PROCESS      EQU 60h
T_ONE_PER_CORE EQU 68h

.code

; RCX = writable array of six QWORDs: available logical CPUs, available
; cores, visible L3 caches, their total bytes, process mask, one CPU/core.
; EAX = 0 on success, otherwise a Win32 error. On error output is unchanged.
query_topology PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 70h
    .allocstack 70h
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz topology_done
    mov rbx, rcx

    ; A process mask alone may describe only the primary group on Win11.
    call GetActiveProcessorGroupCount
    test ax, ax
    jz topology_invalid
    cmp ax, 1
    ja topology_unsupported
    call GetCurrentProcess
    mov rcx, rax
    lea rdx, [rsp+T_PROCESS]
    lea r8, [rsp+T_SYSTEM]
    call GetProcessAffinityMask
    test eax, eax
    jz topology_api_error
    mov rax, [rsp+T_SYSTEM]
    and [rsp+T_PROCESS], rax
    jz topology_invalid

    mov qword ptr [rsp+T_BUFFER], 0
    mov dword ptr [rsp+T_LENGTH], 0
    mov ecx, REL_ALL
    xor edx, edx
    lea r8, [rsp+T_LENGTH]
    call GetLogicalProcessorInformationEx
    test eax, eax
    jnz topology_invalid
    call GetLastError
    cmp eax, ERROR_INSUFFICIENT_BUFFER
    jne topology_done

    mov edi, 2                  ; Bound retries if the required size changes.
topology_allocate:
    mov esi, [rsp+T_LENGTH]
    cmp esi, 8
    jb topology_invalid
    mov ecx, esi
    lea rdx, [rsp+T_BUFFER]
    call alloc_pages
    test eax, eax
    jnz topology_done
    mov ecx, REL_ALL
    mov rdx, [rsp+T_BUFFER]
    lea r8, [rsp+T_LENGTH]
    call GetLogicalProcessorInformationEx
    test eax, eax
    jnz topology_parse
    call GetLastError
    cmp eax, ERROR_INSUFFICIENT_BUFFER
    jne topology_release
    cmp [rsp+T_LENGTH], esi
    jbe topology_release
    test edi, edi
    jz topology_release
    dec edi
    lea rcx, [rsp+T_BUFFER]
    call free_pages
    test eax, eax
    jnz topology_done
    jmp topology_allocate

topology_parse:
    mov edi, [rsp+T_LENGTH]     ; Bytes left, never larger than allocation.
    cmp edi, esi
    ja topology_bad_record
    mov rsi, [rsp+T_BUFFER]
    mov r8, [rsp+T_PROCESS]
    xor r9d, r9d                ; Union of available core masks seen so far.
    mov [rsp+T_LOGICAL], r9
    mov [rsp+T_PHYSICAL], r9
    mov [rsp+T_L3_COUNT], r9
    mov [rsp+T_L3_BYTES], r9
    mov [rsp+T_ONE_PER_CORE], r9

topology_record:
    cmp edi, 8
    jb topology_bad_record
    mov ecx, [rsi+4]           ; Size, including header and variable payload.
    cmp ecx, 8
    jb topology_bad_record
    cmp ecx, edi
    ja topology_bad_record
    cmp dword ptr [rsi], REL_CORE
    je topology_core
    cmp dword ptr [rsi], REL_CACHE
    jne topology_next

    ; A shared cache is one record. Count its full capacity once if at
    ; least one allowed CPU uses it, even if only one sibling is allowed.
    cmp ecx, CACHE_SIZE
    jb topology_bad_record
    cmp byte ptr [rsi+CACHE_LEVEL], 3
    jne topology_next
    ; Older layouts reserve the group count word and have one GroupMask.
    cmp word ptr [rsi+CACHE_GROUPS], 1
    ja topology_other_group
    cmp word ptr [rsi+CACHE_GROUP_ID], 0
    jne topology_other_group
    test [rsi+CACHE_MASK], r8
    jz topology_next
    mov eax, [rsi+CACHE_BYTES]
    inc qword ptr [rsp+T_L3_COUNT]
    add [rsp+T_L3_BYTES], rax
    jmp topology_next

topology_core:
    cmp ecx, CORE_SIZE
    jb topology_bad_record
    cmp word ptr [rsi+CORE_GROUPS], 1
    jb topology_bad_record
    ja topology_other_group
    cmp word ptr [rsi+CORE_GROUP_ID], 0
    jne topology_other_group
    mov rax, [rsi+CORE_MASK]
    and rax, r8
    jz topology_next
    test r9, rax
    jnz topology_bad_record     ; One logical processor cannot own two cores.
    or r9, rax
    inc qword ptr [rsp+T_PHYSICAL]
    bsf rdx, rax                ; Select the lowest allowed sibling.
    bts qword ptr [rsp+T_ONE_PER_CORE], rdx

    ; Count available siblings without assuming POPCNT or contiguous IDs.
topology_sibling:
    inc qword ptr [rsp+T_LOGICAL]
    lea rdx, [rax-1]
    and rax, rdx
    jnz topology_sibling

topology_next:
    add rsi, rcx
    sub edi, ecx
    jnz topology_record
    cmp r9, r8                  ; Account for every allowed logical CPU.
    jne topology_bad_record
    xor eax, eax
    jmp topology_release

topology_bad_record:
    mov eax, ERROR_INVALID_DATA
    jmp topology_release
topology_other_group:
    mov eax, ERROR_NOT_SUPPORTED
topology_release:
    mov edi, eax
    lea rcx, [rsp+T_BUFFER]
    call free_pages
    test edi, edi
    jnz topology_saved_error
    test eax, eax
    jnz topology_done
    lea rsi, [rsp+T_LOGICAL]
    mov rdi, rbx
    mov ecx, 6
    rep movsq
    jmp topology_done

topology_saved_error:
    mov eax, edi
    jmp topology_done
topology_unsupported:
    mov eax, ERROR_NOT_SUPPORTED
    jmp topology_done
topology_invalid:
    mov eax, ERROR_INVALID_DATA
    jmp topology_done
topology_api_error:
    call GetLastError
topology_done:
    add rsp, 70h
    pop rdi
    pop rsi
    pop rbx
    ret
query_topology ENDP

END
