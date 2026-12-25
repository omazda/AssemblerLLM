; One read-only (after construction) tokenizer context, no global state.
; Dictionary ids 0..262143 line up with model rows. Id 262144 belongs
; only to the raw tokenizer's extra image marker.
TK_VOCAB       EQU 262144
TK_EXTRA       EQU TK_VOCAB
TK_MERGES      EQU 514906
TK_MAX_PIECE   EQU 93
TK_LIMIT       EQU 1048576
TK_PIECE       EQU 0                 ; pointer, length, flags (16 bytes)
TK_LEN         EQU 8
TK_FLAGS       EQU 12
TK_ADDED       EQU 1
TK_SPECIAL     EQU 2
TK_WORDS       EQU (TK_VOCAB+1)*16   ; 2^19 DWORDs, id+1
TK_PAIRS       EQU TK_WORDS+524288*4 ; 2^20 records, key/rank+1/result
TK_STRINGS     EQU TK_PAIRS+1048576*16
TK_ARENA       EQU 2400000
TK_BYTES       EQU TK_STRINGS+TK_ARENA

; Output descriptor used by encode, decode and chat. Capacity and written
; are counts of output units (DWORD IDs or UTF-8 bytes), all fields QWORD.
TO_DATA        EQU 0
TO_CAPACITY    EQU 8
TO_WRITTEN     EQU 16
