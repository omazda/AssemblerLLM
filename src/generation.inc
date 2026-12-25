; One greedy continuation, caller-owned output. The count includes a
; terminating token when the model selected one. Output is valid on success.
G_IDS           EQU 0        ; DWORD* generated ids (no prompt)
G_CAPACITY      EQU 8        ; QWORD elements
G_LIMIT         EQU 16       ; DWORD requested maximum new tokens
G_WRITTEN       EQU 20       ; DWORD number generated
G_REASON        EQU 24       ; DWORD STOP_*
G_RESERVED      EQU 28       ; DWORD zero
G_FIRST_LOGITS  EQU 32       ; optional FP32[262144] for reference tests
G_BYTES         EQU 40

STOP_EOS        EQU 1
STOP_TURN       EQU 2
STOP_LIMIT      EQU 3
STOP_CONTEXT    EQU 4
GEN_VOCAB       EQU 262144
