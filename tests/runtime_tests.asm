; Silent Win64 tests. EBX is the exit code of the current check.
OPTION CASEMAP:NONE

EXTERN ExitProcess:PROC
EXTERN GetModuleFileNameW:PROC
EXTERN GetProcessHandleCount:PROC
EXTERN VirtualQuery:PROC
EXTERN timer_frequency:PROC, timer_now:PROC
EXTERN alloc_pages:PROC, free_pages:PROC
EXTERN map_readonly:PROC, unmap_file:PROC
PUBLIC entry_point

ERROR_INVALID_PARAMETER EQU 87
MEM_COMMIT              EQU 1000h
MEM_FREE                EQU 10000h
PAGE_READONLY           EQU 2
ITERATIONS              EQU 128

.data?
frequency       QWORD ?
tick_before     QWORD ?
tick_after      QWORD ?
allocation      QWORD ?
mapping         QWORD 2 DUP (?)
saved_size      QWORD ?
region          QWORD 6 DUP (?)     ; Win64 MEMORY_BASIC_INFORMATION
handles_before  DWORD ?
handles_after   DWORD ?
exe_path        WORD 32768 DUP (?)

.code

; RDI keeps the original address even after the descriptor is cleared.
check_region MACRO expected_state
    mov rcx, rdi
    lea rdx, region
    mov r8d, SIZEOF region
    call VirtualQuery
    cmp rax, SIZEOF region
    jne finish
    cmp DWORD PTR [region+32], expected_state
    jne finish
ENDM

entry_point PROC FRAME
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    sub rsp, 20h
    .allocstack 20h
    .endprolog

    mov ebx, 1                      ; Positive counter frequency
    lea rcx, frequency
    call timer_frequency
    test eax, eax
    jnz finish
    cmp frequency, 0
    jle finish

    mov ebx, 2                      ; First timestamp
    lea rcx, tick_before
    call timer_now
    test eax, eax
    jnz finish

    mov ebx, 3                      ; Zero size must leave output empty
    xor ecx, ecx
    lea rdx, allocation
    call alloc_pages
    cmp eax, ERROR_INVALID_PARAMETER
    jne finish
    cmp allocation, 0
    jne finish

    mov ebx, 4                      ; Touch both ends of a multi-page range
    mov ecx, 8193
    lea rdx, allocation
    call alloc_pages
    test eax, eax
    jnz finish
    mov rdi, allocation
    test rdi, rdi
    jz finish
    mov BYTE PTR [rdi], 42
    mov BYTE PTR [rdi+8192], 99

    mov ebx, 5                      ; A live allocation cannot be replaced
    mov ecx, 1
    lea rdx, allocation
    call alloc_pages
    cmp eax, ERROR_INVALID_PARAMETER
    jne finish
    cmp allocation, rdi
    jne finish
    cmp BYTE PTR [rdi], 42
    jne finish
    cmp BYTE PTR [rdi+8192], 99
    jne finish

    mov ebx, 6                      ; Release memory and clear its owner
    lea rcx, allocation
    call free_pages
    test eax, eax
    jnz finish
    cmp allocation, 0
    jne finish
    check_region MEM_FREE

    mov ebx, 7                      ; Repeated free is a no-op
    lea rcx, allocation
    call free_pages
    test eax, eax
    jnz finish

    mov ebx, 8                      ; Use our own EXE as the test fixture
    xor ecx, ecx
    lea rdx, exe_path
    mov r8d, LENGTHOF exe_path
    call GetModuleFileNameW
    test eax, eax
    jz finish
    cmp eax, LENGTHOF exe_path
    jae finish

    mov esi, ITERATIONS + 1         ; Warm up once before counting handles
map_loop:
    mov ebx, 9                      ; Map a readable PE file
    lea rcx, exe_path
    lea rdx, mapping
    call map_readonly
    test eax, eax
    jnz finish
    mov rdi, mapping
    test rdi, rdi
    jz finish
    mov rax, [mapping+8]
    cmp rax, 2
    jb finish
    mov saved_size, rax
    check_region MEM_COMMIT
    cmp DWORD PTR [region+36], PAGE_READONLY
    jne finish
    cmp WORD PTR [rdi], 5A4Dh       ; MZ
    jne finish

    mov ebx, 10                     ; Reject overwriting either field
    lea rcx, exe_path
    lea rdx, mapping
    call map_readonly
    cmp eax, ERROR_INVALID_PARAMETER
    jne finish
    cmp mapping, rdi
    jne finish
    mov rax, saved_size
    cmp [mapping+8], rax
    jne finish

    mov ebx, 11                     ; Release the view, clear both fields
    lea rcx, mapping
    call unmap_file
    test eax, eax
    jnz finish
    mov rax, mapping
    or rax, [mapping+8]
    jnz finish
    check_region MEM_FREE

    mov ebx, 12                     ; Repeated unmap is a no-op
    lea rcx, mapping
    call unmap_file
    test eax, eax
    jnz finish

    dec esi
    jz count_after
    cmp esi, ITERATIONS
    jne map_loop
    mov ebx, 13                     ; Baseline after warm-up
    mov rcx, -1                     ; Current process pseudo-handle
    lea rdx, handles_before
    call GetProcessHandleCount
    test eax, eax
    jz finish
    jmp map_loop

count_after:
    mov ebx, 14                     ; Each cycle must close its handles
    mov rcx, -1
    lea rdx, handles_after
    call GetProcessHandleCount
    test eax, eax
    jz finish
    mov eax, handles_after
    cmp eax, handles_before
    jne finish

    mov ebx, 15                     ; Time must advance during the test
    lea rcx, tick_after
    call timer_now
    test eax, eax
    jnz finish
    mov rax, tick_after
    cmp rax, tick_before
    jle finish

    xor ebx, ebx
finish:
    mov ecx, ebx
    call ExitProcess
    int 3
entry_point ENDP

END
