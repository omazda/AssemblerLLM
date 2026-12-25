INCLUDE tokenizer.inc
INCLUDE blocks.inc
INCLUDE kv.inc
INCLUDE cached_generation.inc

; Single-threaded session. Only C_CANCEL is shared with the console handler.
C_MODEL     EQU 0
C_TOK       EQU 8
C_KV        EQU 16
C_STATS     EQU 24
C_NMSG      EQU 28                 ; active descriptors, always complete pairs
C_CTX       EQU 32
C_NEXT      EQU 36                 ; scratch cursor during the current turn
C_CONSUMED  EQU 40
C_CANCEL    EQU 44
C_HZ        EQU 48
C_START     EQU 56
C_FIRST     EQU 64
C_END       EQU 72
C_REQUEST   EQU 80                 ; TO_* prompt
C_GEN       EQU 104                ; extended G_* options for the answer
C_HEAD      EQU C_GEN + G_CACHED_BYTES
C_TAIL      EQU C_HEAD + 8         ; full transcript, independent of active view
C_TMP_KV    EQU C_TAIL + 8
C_SGEN      EQU C_TMP_KV + 8       ; separate generation, never streamed
C_T0        EQU C_SGEN + G_CACHED_BYTES
C_T1        EQU C_T0 + 8
C_T2        EQU C_T1 + 8
C_SLEN      EQU C_T2 + 8           ; QWORD, including label
C_NLEN      EQU C_SLEN + 8
C_COUNT     EQU C_NLEN + 8         ; summaries committed since /clear
C_CUT       EQU C_COUNT + 4        ; messages to fold
C_BEFORE    EQU C_CUT + 4          ; tokens before compression
C_SINPUT    EQU C_BEFORE + 4
MSG_SIZE    EQU 24
SUM_LIMIT   EQU 512
SUM_SPACE   EQU SUM_LIMIT*TK_MAX_PIECE + 256
C_SUM       EQU C_SINPUT + 4
C_NEW       EQU C_SUM + SUM_SPACE
C_MSG       EQU C_NEW + SUM_SPACE
C_VIEW      EQU C_MSG + SEQ_LIMIT*MSG_SIZE
C_PROMPT    EQU C_VIEW + SEQ_LIMIT*MSG_SIZE
C_REPLY     EQU C_PROMPT + SEQ_LIMIT*4
C_INPUT     EQU C_REPLY + SEQ_LIMIT*4  ; summary input, then scratch logits
C_TEXT      EQU C_INPUT + TK_LIMIT
C_MAX_TEXT  EQU TK_LIMIT + SEQ_LIMIT*TK_MAX_PIECE
C_BYTES     EQU C_TEXT + C_MAX_TEXT
.ERRNZ C_BYTES MOD 8
.ERRNZ TK_LIMIT - GEN_VOCAB*4
