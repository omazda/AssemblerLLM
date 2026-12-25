; Gemma 3 1B IT: 128 independent rotations across each head's two halves.
; These Win64 leaf functions leave RSP and all nonvolatile registers intact.
; Buffers are unaligned FP32 arrays owned by the caller.
OPTION CASEMAP:NONE
PUBLIC rope_prepare, rope_apply

MAX_POSITIONS EQU 32768
HALF_BYTES    EQU 128 * 4
HEAD_BYTES    EQU 2 * HALF_BYTES

.const
; Transformers 4.57.6 default RoPE, torch 2.10.0+cpu:
; inv_freq[i] = fp32(1 / fp32(base ** (i / 128))), i in [0, 127].
; Pin the resulting FP32 bits. A one-ULP error in the inverse frequency
; can otherwise grow into a noticeable phase error at the end of context.
ALIGN 16
frequency_10000 LABEL DWORD
    DWORD 3F800000h, 3F6E39F8h, 3F5DAFD7h, 3F4E4BADh, 3F3FF911h, 3F32A506h, 3F263DE0h, 3F1AB32Bh
    DWORD 3F0FF59Ah, 3F05F6EFh, 3EF953CFh, 3EE8045Fh, 3ED7E89Bh, 3EC8EB24h, 3EBAF81Bh, 3EADFCFFh
    DWORD 3EA1E89Bh, 3E96AAEAh, 3E8C3504h, 3E827909h, 3E72D423h, 3E61F835h, 3E5247EDh, 3E43AE7Ch
    DWORD 3E361887h, 3E297409h, 3E1DB040h, 3E12BD91h, 3E088D77h, 3DFE24E0h, 3DEC7FD6h, 3DDC1466h
    DWORD 3DCCCCCDh, 3DBE94C6h, 3DB15978h, 3DA50956h, 3D99940Dh, 3D8EEA6Bh, 3D84FE4Dh, 3D778513h
    DWORD 3D6655C2h, 3D5657E4h, 3D47763Fh, 3D399D19h, 3D2CBA15h, 3D20BC1Dh, 3D159348h, 3D0B30CCh
    DWORD 3D0186E3h, 3CF11177h, 3CE054D2h, 3CD0C1A8h, 3CC2434Fh, 3CB4C691h, 3CA8398Bh, 3C9C8B97h
    DWORD 3C91AD39h, 3C879008h, 3C7C4D33h, 3C6AC8E7h, 3C5A7BF2h, 3C4B50B3h, 3C3D3311h, 3C301052h
    DWORD 3C23D70Ah, 3C187705h, 3C0DE12Dh, 3C040779h, 3BF5B9B0h, 3BE4AA46h, 3BD4CA15h, 3BC6040Fh
    DWORD 3BB8449Ch, 3BAB7983h, 3B9F91CCh, 3B947DAEh, 3B8A2E77h, 3B80967Dh, 3B6F520Eh, 3B5EB47Ah
    DWORD 3B4F3E38h, 3B40DAC5h, 3B33770Fh, 3B270153h, 3B1B690Dh, 3B109EDBh, 3B06946Fh, 3AFA78F0h
    DWORD 3AE91528h, 3AD8E673h, 3AC9D75Ch, 3ABBD3EDh, 3AAEC98Eh, 3AA2A6F7h, 3A975C0Eh, 3A8CD9DBh
    DWORD 3A83126Fh, 3A73F1A3h, 3A6301E2h, 3A533F28h, 3A44948Ch, 3A36EE9Eh, 3A2A3B44h, 3A1E69A5h
    DWORD 3A136A16h, 3A092E02h, 39FF4FACh, 39ED95E2h, 39DD1725h, 39CDBD96h, 39BF74D7h, 39B229FBh
    DWORD 39A5CB60h, 399A489Eh, 398F9272h, 39859AA9h, 3978A815h, 39676492h, 395753E4h, 394860C1h
    DWORD 393A7753h, 392D8529h, 39217916h, 39164324h, 390BD472h, 39021F2Bh, 38F22CE2h, 38E15C91h

frequency_1000000 LABEL DWORD
    DWORD 3F800000h, 3F65CED3h, 3F4E4BADh, 3F39305Ch, 3F263DE0h, 3F153BA8h, 3F05F6EFh, 3EF0843Ch
    DWORD 3ED7E89Bh, 3EC1D182h, 3EADFCFFh, 3E9C2FE1h, 3E8C3504h, 3E7BB964h, 3E61F835h, 3E4AD998h
    DWORD 3E361887h, 3E23770Fh, 3E12BD91h, 3E03BA20h, 3DEC7FD6h, 3DD44D6Ch, 3DBE94C6h, 3DAB150Fh
    DWORD 3D99940Dh, 3D89DD84h, 3D778513h, 3D5E3201h, 3D47763Fh, 3D330DECh, 3D20BC1Dh, 3D104A21h
    DWORD 3D0186E3h, 3CE88C9Bh, 3CD0C1A8h, 3CBB65E3h, 3CA8398Bh, 3C970362h, 3C879008h, 3C7362B9h
    DWORD 3C5A7BF2h, 3C442163h, 3C301052h, 3C1E0CD7h, 3C0DE12Dh, 3BFEBA1Bh, 3BE4AA46h, 3BCD450Eh
    DWORD 3BB8449Ch, 3BA56A3Fh, 3B947DAEh, 3B854C64h, 3B6F520Eh, 3B56D5BFh, 3B40DAC5h, 3B2D1F81h
    DWORD 3B1B690Dh, 3B0B8287h, 3AFA78F0h, 3AE0D88Bh, 3AC9D75Ch, 3AB530B7h, 3AA2A6F7h, 3A9202C3h
    DWORD 3A83126Fh, 3A6B52C3h, 3A533F28h, 3A3DA229h, 3A2A3B44h, 3A18D08Bh, 3A092E02h, 39F649F8h
    DWORD 39DD1725h, 39C67853h, 39B229FBh, 399FEF7Eh, 398F9272h, 3980E1FEh, 39676492h, 394FB7E7h
    DWORD 393A7753h, 39276363h, 39164324h, 3906E374h, 38F22CE2h, 38D965CEh, 38C327B5h, 38AF302Fh
    DWORD 389D43A4h, 388D2C8Fh, 387D75D4h, 3863872Ch, 384C3FBEh, 38375A08h, 382497ABh, 3813C0A5h
    DWORD 3804A2B2h, 37EE2165h, 37D5C441h, 37BFE542h, 37AC431Dh, 379AA335h, 378AD0EDh, 37793A15h
    DWORD 375FBA4Fh, 3748D669h, 37344A0Eh, 3721D7E7h, 371148E3h, 37026B93h, 36EA2732h, 36D2323Bh
    DWORD 36BCB0C1h, 36A9628Eh, 36980E02h, 36887F60h, 36751070h, 365BFDB2h, 36457BABh, 3631472Ch
    DWORD 361F23E4h, 360EDBADh, 36003DECh, 35E63DFFh, 35CEAF79h, 35B989F2h, 35A68E4Ch, 359583DAh

.code
; RCX = output [count, 256] (128 cosines then 128 sines per position)
; EDX = first position, R8D = count, R9D = local or global base.
rope_prepare PROC
    mov eax, 87
    cmp rcx, 10000h
    jb prepare_return
    cmp edx, MAX_POSITIONS
    jae prepare_return
    lea r10d, [r8-1]
    cmp r10d, MAX_POSITIONS-1
    ja prepare_return
    lea r10d, [rdx+r8]
    cmp r10d, MAX_POSITIONS
    ja prepare_return
    imul r11d, r8d, HEAD_BYTES
    add r11, rcx
    jc prepare_return
    shr r11, 47
    jnz prepare_return
    lea r10, frequency_10000
    cmp r9d, 10000
    je prepare_position
    cmp r9d, 1000000
    jne prepare_return
    lea r10, frequency_1000000

prepare_position:
    cvtsi2ss xmm0, edx
    xor r11d, r11d
prepare_pair:
    ; Round the product to FP32 before sin and cos, as in Gemma3RotaryEmbedding.
    ; The first Win64 home slot holds the angle. FSINCOS leaves cos on top,
    ; then sin. Both are popped, with the x87 control word unchanged.
    movss xmm1, DWORD PTR [r10+r11]
    mulss xmm1, xmm0
    movss DWORD PTR [rsp+8], xmm1
    fld DWORD PTR [rsp+8]
    fsincos
    fstp DWORD PTR [rcx+r11]
    fstp DWORD PTR [rcx+r11+HALF_BYTES]
    add r11d, 4
    cmp r11d, HALF_BYTES
    jb prepare_pair
    add rcx, HEAD_BYTES
    inc edx
    dec r8d
    jnz prepare_position
    xor eax, eax
prepare_return:
    ret
rope_prepare ENDP

; RCX = in-place Q or K [count, heads, 256], RDX = prepared [count, 256].
; R8D = count, R9D = heads (4 for Q, 1 for K). Reject overlapping buffers.
rope_apply PROC
    mov eax, 87
    cmp rcx, 10000h
    jb apply_return
    cmp rdx, 10000h
    jb apply_return
    lea r10d, [r8-1]
    cmp r10d, MAX_POSITIONS-1
    ja apply_return
    cmp r9d, 1
    je check_buffers
    cmp r9d, 4
    jne apply_return

check_buffers:
    imul r10d, r8d, HEAD_BYTES
    mov r11d, r10d
    imul r11d, r9d
    add r10, rdx
    jc apply_return
    add r11, rcx
    jc apply_return
    mov rax, r10
    or rax, r11
    shr rax, 47
    mov eax, 87
    jnz apply_return
    cmp rcx, r10
    jae apply_position
    cmp rdx, r11
    jb apply_return

apply_position:
    mov r10d, r9d
apply_head:
    xor r11d, r11d
    ALIGN 16
apply_four:
    ; rotate_half(a,b) = (-b,a). Separate FP32 products and additions
    ; preserve the rounding of the eager PyTorch reference.
    movups xmm0, [rcx+r11]
    movups xmm1, [rcx+r11+HALF_BYTES]
    movups xmm2, [rdx+r11]
    movups xmm3, [rdx+r11+HALF_BYTES]
    movaps xmm4, xmm0
    movaps xmm5, xmm1
    mulps xmm0, xmm2
    mulps xmm1, xmm2
    mulps xmm4, xmm3
    mulps xmm5, xmm3
    subps xmm0, xmm5
    addps xmm1, xmm4
    movups [rcx+r11], xmm0
    movups [rcx+r11+HALF_BYTES], xmm1
    add r11d, 16
    cmp r11d, HALF_BYTES
    jb apply_four
    add rcx, HEAD_BYTES
    dec r10d
    jnz apply_head
    add rdx, HEAD_BYTES
    dec r8d
    jnz apply_position
    xor eax, eax
apply_return:
    ret
rope_apply ENDP

END
