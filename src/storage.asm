; Win64 storage primitives. EAX is zero on success or a Win32 error code.
; The caller owns writable descriptor storage outside the managed region.
; Initialize every field to zero before first use. Do not copy a live
; descriptor or reuse it until release. Errors leave the descriptor intact.

OPTION CASEMAP:NONE

EXTERN VirtualAlloc:PROC
EXTERN VirtualFree:PROC
EXTERN CreateFileW:PROC
EXTERN GetFileSizeEx:PROC
EXTERN CreateFileMappingW:PROC
EXTERN MapViewOfFile:PROC
EXTERN UnmapViewOfFile:PROC
EXTERN CloseHandle:PROC
EXTERN GetLastError:PROC

PUBLIC alloc_pages, free_pages, map_readonly, unmap_file

ERROR_INVALID_PARAMETER EQU 87
MEM_COMMIT              EQU 1000h
MEM_RESERVE             EQU 2000h
MEM_RELEASE             EQU 8000h
PAGE_READWRITE          EQU 04h
PAGE_READONLY           EQU 02h
GENERIC_READ            EQU 80000000h
FILE_SHARE_READ         EQU 01h
OPEN_EXISTING           EQU 03h
FILE_ATTRIBUTE_NORMAL   EQU 80h
FILE_MAP_READ           EQU 04h

.code

; RCX = nonzero byte count (SIZE_T), RDX = address of QWORD base.
alloc_pages PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz alloc_done
    test rdx, rdx
    jz alloc_done
    cmp qword ptr [rdx], 0
    jne alloc_done

    mov rbx, rdx
    mov rdx, rcx
    xor ecx, ecx
    mov r8d, MEM_RESERVE OR MEM_COMMIT
    mov r9d, PAGE_READWRITE
    call VirtualAlloc
    test rax, rax
    jz alloc_failed
    mov [rbx], rax
    xor eax, eax
    jmp alloc_done

alloc_failed:
    call GetLastError
alloc_done:
    add rsp, 20h
    pop rbx
    ret
alloc_pages ENDP

; RCX = address of QWORD base returned by alloc_pages. Zero base is a no-op.
free_pages PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz free_done
    mov rbx, rcx
    mov rcx, [rbx]
    xor eax, eax
    test rcx, rcx
    jz free_done
    xor edx, edx
    mov r8d, MEM_RELEASE
    call VirtualFree
    test eax, eax
    jz free_failed
    xor eax, eax
    mov [rbx], rax
    jmp free_done

free_failed:
    call GetLastError
free_done:
    add rsp, 20h
    pop rbx
    ret
free_pages ENDP

; map_readonly stack locals follow the seven argument slots of CreateFileW.
MAP_SIZE    EQU 38h
MAP_FILE    EQU 40h
MAP_SECTION EQU 48h

; Keep the first error in EBX, even if a subsequent close also fails.
close_owned_handle MACRO slot
    LOCAL closed
    mov rcx, [rsp + slot]
    call CloseHandle
    test eax, eax
    jnz closed
    test ebx, ebx
    jnz closed
    call GetLastError
    mov ebx, eax
closed:
ENDM

; RCX = UTF-16Z path, RDX = address of {QWORD view, QWORD size_bytes}.
; Empty file: success with {0,0}. The view stays valid after both handles
; close. No terminator is implied beyond the last byte of the file.
map_readonly PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 50h
    .allocstack 50h
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz map_done
    test rdx, rdx
    jz map_done
    cmp qword ptr [rdx], 0
    jne map_done
    cmp qword ptr [rdx + 8], 0
    jne map_done

    mov rsi, rdx
    xor ebx, ebx
    xor edi, edi
    mov [rsp + MAP_SECTION], rdi
    mov edx, GENERIC_READ
    mov r8d, FILE_SHARE_READ
    xor r9d, r9d
    mov qword ptr [rsp + 20h], OPEN_EXISTING
    mov qword ptr [rsp + 28h], FILE_ATTRIBUTE_NORMAL
    mov qword ptr [rsp + 30h], 0
    call CreateFileW
    cmp rax, -1
    je map_open_failed
    mov [rsp + MAP_FILE], rax

    mov rcx, rax
    lea rdx, [rsp + MAP_SIZE]
    call GetFileSizeEx
    test eax, eax
    jz map_failed
    cmp qword ptr [rsp + MAP_SIZE], 0
    je map_close_file

    ; A zero maximum size uses the whole existing file.
    mov rcx, [rsp + MAP_FILE]
    xor edx, edx
    mov r8d, PAGE_READONLY
    xor r9d, r9d
    mov qword ptr [rsp + 20h], 0
    mov qword ptr [rsp + 28h], 0
    call CreateFileMappingW
    test rax, rax
    jz map_failed
    mov [rsp + MAP_SECTION], rax

    mov rcx, rax
    mov edx, FILE_MAP_READ
    xor r8d, r8d
    xor r9d, r9d
    mov rax, [rsp + MAP_SIZE]
    mov [rsp + 20h], rax
    call MapViewOfFile
    mov rdi, rax
    test rax, rax
    jnz map_close_section

map_failed:
    call GetLastError
    mov ebx, eax
    cmp qword ptr [rsp + MAP_SECTION], 0
    je map_close_file
map_close_section:
    close_owned_handle MAP_SECTION
map_close_file:
    close_owned_handle MAP_FILE
    test ebx, ebx
    jnz map_rollback
    mov rax, [rsp + MAP_SIZE]
    mov [rsi], rdi
    mov [rsi + 8], rax
    xor eax, eax
    jmp map_done

map_rollback:
    test rdi, rdi
    jz map_return_error
    mov rcx, rdi
    call UnmapViewOfFile
map_return_error:
    mov eax, ebx
    jmp map_done
map_open_failed:
    call GetLastError
map_done:
    add rsp, 50h
    pop rdi
    pop rsi
    pop rbx
    ret
map_readonly ENDP

; RCX = address of the same {view, size_bytes} pair. Safe to repeat.
unmap_file PROC FRAME
    push rbx
    .pushreg rbx
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz unmap_done
    mov rbx, rcx
    mov rcx, [rbx]
    test rcx, rcx
    jz unmap_clear
    call UnmapViewOfFile
    test eax, eax
    jz unmap_failed
unmap_clear:
    xor eax, eax
    mov [rbx], rax
    mov [rbx + 8], rax
    jmp unmap_done

unmap_failed:
    call GetLastError
unmap_done:
    add rsp, 20h
    pop rbx
    ret
unmap_file ENDP

END
