; Gemma 3 1B IT. Live model storage is private to model_open/model_close.
; The 16 configuration fields are DWORDs in the order emitted by parse_config.
M_VIEW          EQU 0
M_SIZE          EQU 8
M_CONFIG        EQU 16
M_HIDDEN        EQU M_CONFIG
M_INTERMEDIATE  EQU M_CONFIG+4
M_LAYERS        EQU M_CONFIG+8
M_HEADS         EQU M_CONFIG+12
M_KV_HEADS      EQU M_CONFIG+16
M_HEAD_DIM      EQU M_CONFIG+20
M_VOCAB         EQU M_CONFIG+24
M_CONTEXT       EQU M_CONFIG+28
M_WINDOW        EQU M_CONFIG+32
M_PATTERN       EQU M_CONFIG+36
M_LOCAL_BASE    EQU M_CONFIG+40
M_ROPE_THETA    EQU M_CONFIG+44
M_QUERY_SCALAR  EQU M_CONFIG+48
M_BOS           EQU M_CONFIG+52
M_EOS0          EQU M_CONFIG+56
M_EOS1          EQU M_CONFIG+60
M_TENSORS       EQU M_CONFIG+64

; Direct index table. Both pointers refer to the read-only mapping.
T_DATA          EQU 0
T_BYTES         EQU 8
T_NAME          EQU 16
T_NAME_LEN      EQU 24
T_DIM0          EQU 28
T_DIM1          EQU 32
T_RANK          EQU 36
T_STRIDE        EQU 40

SLOT_EMBED      EQU 0
SLOT_NORM       EQU 1
FIRST_LAYER     EQU 2
LAYER_STRIDE    EQU 13
TENSOR_COUNT    EQU FIRST_LAYER + 26 * LAYER_STRIDE
WEIGHT_BYTES    EQU 1999771904
MODEL_BYTES     EQU M_TENSORS + TENSOR_COUNT * T_STRIDE
