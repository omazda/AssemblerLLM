; Cached generation extends the ordinary Generation descriptor in place.
IFNDEF G_BYTES
INCLUDE generation.inc
ENDIF

; Optional synchronous Win64 callback: EAX = status, zero to continue.
; RCX = opaque user value, RDX = borrowed read-only DWORD[count] containing
; all generated IDs, R8D = count, R9D = STOP_* on the last token or 0.
; The ID span is valid only during this call. Do not re-enter the same cache.
G_CALLBACK      EQU G_BYTES
G_USER          EQU G_CALLBACK + 8
G_CACHED_BYTES  EQU G_USER + 8
