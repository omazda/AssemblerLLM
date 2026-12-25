OPTION CASEMAP:NONE

EXTERN QueryPerformanceFrequency:PROC
EXTERN QueryPerformanceCounter:PROC
EXTERN GetLastError:PROC

PUBLIC cpu_features, timer_frequency, timer_now

ERROR_GEN_FAILURE       EQU 31
ERROR_INVALID_PARAMETER EQU 87

.code

; EAX reports usable AVX (bit 0), AVX2 (bit 1) and FMA3 (bit 2).
cpu_features PROC FRAME
    push rbx
    .pushreg rbx
    .endprolog

    xor r10d, r10d
    xor eax, eax
    cpuid
    mov r8d, eax                    ; Maximum basic CPUID leaf
    test eax, eax
    jz features_done

    mov eax, 1
    cpuid
    mov r9d, ecx
    and ecx, 1C000000h              ; XSAVE, OSXSAVE and AVX
    cmp ecx, 1C000000h
    jne features_done

    xor ecx, ecx
    xgetbv                          ; XCR0 must enable both XMM and YMM
    and eax, 6
    cmp eax, 6
    jne features_done

    mov r10d, 1
    test r9d, 1000h                 ; CPUID.1:ECX[12] = FMA3
    jz check_avx2
    or r10d, 4

check_avx2:
    cmp r8d, 7
    jb features_done
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, 20h                   ; CPUID.7.0:EBX[5] = AVX2
    jz features_done
    or r10d, 2

features_done:
    mov eax, r10d
    pop rbx
    ret
cpu_features ENDP

; RCX points to a writable QWORD. Return zero or a Win32 error in EAX.
DEFINE_TIMER MACRO routine:req, api:req
    LOCAL success, done
routine PROC FRAME
    sub rsp, 28h
    .allocstack 28h
    .endprolog

    mov eax, ERROR_INVALID_PARAMETER
    test rcx, rcx
    jz done
    call api
    test eax, eax
    jnz success
    call GetLastError
    test eax, eax
    jnz done
    mov eax, ERROR_GEN_FAILURE
    jmp done
success:
    xor eax, eax
done:
    add rsp, 28h
    ret
routine ENDP
ENDM

DEFINE_TIMER timer_frequency, QueryPerformanceFrequency
DEFINE_TIMER timer_now, QueryPerformanceCounter

END
