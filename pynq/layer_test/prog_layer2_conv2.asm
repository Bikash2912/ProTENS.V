.slot 0
    MASK_SET    0xFFFF
    SET_PRECISION 0
    QUANT_CONFIG 22, 17545, 1

    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 196
    MOVI r0, 0
    AGU_CONFIG 1, r0, r1, 196
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 196

    MOVI r7, 196

conv1_tile_loop:
    SYS_CLEAR   0
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 3
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    SYS_LOAD_AGU 0, 1
    SYS_START
    AGU_ADV 0
    SYS_DRAIN_AGU 0
    AGU_ADV 2
    LOOP r7, conv1_tile_loop

    SYS_DRAIN   0x81F3

    ; Conv2 Tile 0
    QUANT_CONFIG 23, 24559, 1
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 49
    MOVI r0, 0
    MOVI r3, 1
    AGU_CONFIG 2, r0, r3, 49

    SYS_CLEAR   1
    MOVI r0, 9
    MOVI r1, 4
    AGU_CONFIG 1, r0, r1, 18

    MOVI r6, 18
conv2_k_loop:
    SYS_LOAD_AGU 0, 4
    SYS_START
    AGU_ADV 0
    AGU_ADV 1
    LOOP r6, conv2_k_loop

    SYS_DRAIN_AGU 0x10000
    AGU_ADV 2

    HALT
