; One session, one immutable model. The header and scratch precede a
; reserved range of 52 planes [32768,256], ordered K0,V0,K1,V1,...
K_MODEL         EQU 0
K_USED          EQU 8           ; valid prefix in each of the 26 layers
K_REUSED        EQU 12          ; rows retained by the latest kv_sync
K_CAP           EQU 16          ; positions committed per plane
K_MODE          EQU 20
K_DECODE        EQU 24
K_HEAD          EQU 28
K_WORK          EQU 32          ; W_* descriptor
K_TILE          EQU 88          ; maximum input rows per pass
K_CANCEL        EQU 96          ; optional borrowed DWORD, summary cache only
K_IDS           EQU 128
K_BATCH         EQU 128
K_STATES        EQU K_IDS + SEQ_LIMIT*4
K_LOCAL         EQU K_STATES + K_BATCH*H_WIDTH*4
K_GLOBAL        EQU K_LOCAL + K_BATCH*HEAD_SIZE*4
K_SCORES        EQU K_GLOBAL + K_BATCH*HEAD_SIZE*4
K_SCRATCH       EQU K_SCORES + SEQ_LIMIT*4
K_SCRATCH_END   EQU K_SCRATCH + K_BATCH*(H_WIDTH + 2*FF_WIDTH)*4
K_PLANES        EQU (K_SCRATCH_END + 65535) AND -65536
K_BYTES         EQU 2*NUM_BLOCKS*KV_PLANE
