; Gemma 3 1B IT. Indices relative to FIRST_LAYER + layer*LAYER_STRIDE.
B_INPUT_NORM    EQU 0
B_DOWN          EQU 1
B_GATE          EQU 2
B_UP            EQU 3
B_ATT_POST      EQU 4
B_FF_POST       EQU 5
B_FF_PRE        EQU 6
B_K_NORM        EQU 7
B_K             EQU 8
B_O             EQU 9
B_Q_NORM        EQU 10
B_Q             EQU 11
B_V             EQU 12

; linear_f32 call descriptor
L_MATRIX        EQU 0
L_X             EQU 8
L_Y             EQU 16
L_N             EQU 24
L_ROWS          EQU 28
L_COLS          EQU 32

; attention_f32 call descriptor. Q is overwritten after computing scores.
A_QUERY         EQU 0
A_KEY           EQU 8
A_VALUE         EQU 16
A_SCORES        EQU 24
A_N             EQU 32
A_WINDOW        EQU 36
A_MODE          EQU 40

; gemma_forward options
F_OUTPUT        EQU 0
F_CAPACITY      EQU 8                 ; FP32 elements, not bytes
F_MODE          EQU 16
F_TRACE         EQU 20                ; 0 final only, 1 all 28 slices

; Workspace shared across layers. W_KV = 0 selects a standalone prefix.
W_BASE          EQU 0
W_MODE          EQU 8
W_LAYER         EQU 12
W_LOCAL         EQU 16
W_GLOBAL        EQU 24
W_KV            EQU 32                ; address of layer 0 key plane
W_SCORES        EQU 40                ; FP32[SEQ_LIMIT] in cached mode
W_PAST          EQU 48                ; rows before this chunk

H_WIDTH         EQU 1152
HEAD_SIZE       EQU 256
Q_WIDTH         EQU 1024
FF_WIDTH        EQU 6912
FF_TILE         EQU 128
SEQ_LIMIT       EQU 32768
NUM_BLOCKS      EQU 26
LOCAL_WINDOW    EQU 512
KV_PLANE        EQU SEQ_LIMIT*HEAD_SIZE*4
