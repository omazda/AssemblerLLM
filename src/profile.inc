; Test DLL only. These intervals are disjoint, on the calling thread, and
; include dispatch and all waits. TSC deltas are used only as proportions.
; No counters or timestamp instructions in the normal EXE or test DLL.
P_NORM       EQU 13
P_ROPE       EQU 14
P_ATT        EQU 15
P_GELU       EQU 16
P_HEAD       EQU 17
P_TOTAL      EQU 18
IFDEF PERF_PROFILE
IFDEF PROFILE_OWNER
.data
ALIGN 16
PUBLIC bench_ticks
bench_ticks QWORD P_TOTAL+1 DUP (0)
ELSE
EXTERN bench_ticks:QWORD
ENDIF
ENDIF

stamp MACRO index:req, operation:req
IFDEF PERF_PROFILE
    mov r11, rax
    mov r10, rdx
    lfence
    rdtsc
    shl rdx, 32
    or rax, rdx
    operation qword ptr [bench_ticks+index*8], rax
    mov rdx, r10
    mov rax, r11
ENDIF
ENDM
