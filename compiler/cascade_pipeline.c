#include "protensv.h"

void cascade_pipeline(void) {
    protensv_init(6);

    /* ========================================================================= */
    /* STAGE 1: P-NET FACE CANDIDATE DETECTOR (12x12x3)                          */
    /* ========================================================================= */
    /* Conv1 12x12x3 -> 10x10x10 + Fused MaxPool 2x2 -> 5x5x10 (Bank A -> Bank B) */
    conv2d(BANK_A, BANK_B, 12, 12, 3, 10, 3, 1, 0, 1120, 19, RELU, M4_ON);
    maxpool2d(10, 10, 2, 2);

    /* Conv2 5x5x10 -> 3x3x16 (Bank B -> Bank A) */
    conv2d(BANK_B, BANK_A, 5, 5, 10, 16, 3, 1, 0, 1680, 19, RELU, M4_ON);

    /* Conv3 3x3x16 -> 1x1x32 (Bank A -> Bank B) */
    conv2d(BANK_A, BANK_B, 3, 3, 16, 32, 3, 1, 0, 2350, 19, RELU, M4_OFF);

    /* Head 1: Face logits (1x1 conv 32 -> 2), published */
    conv1x1_publish(BANK_B, 1, 1, 32, 2, 3000, 19, NONE);

    /* Head 2: BBox offsets (1x1 conv 32 -> 4), published */
    conv1x1_publish(BANK_B, 1, 1, 32, 4, 3000, 19, NONE);

    /* ========================================================================= */
    /* STAGE 2: 0-LUT RGB TO GRAYSCALE CONVERSION (28x28x3 -> 28x28x1)           */
    /* Reads cropped RGB from Bank B -> Writes Grayscale to Bank A               */
    /* ========================================================================= */
    rgb_to_gray(BANK_B, BANK_A, 28, 28);

    /* ========================================================================= */
    /* STAGE 3: FACE-CNN 8-LAYER RECOGNIZER (M4 ACCELERATED)                     */
    /* ========================================================================= */
    /* Layer 0: Conv1 28x28x1 -> 26x26x8 (Bank A -> Bank B) */
    conv2d(BANK_A, BANK_B, 28, 28, 1, 8, 3, 1, 0, 1049, 19, RELU, M4_ON);

    /* Layer 1: Conv2 26x26x8 -> 24x24x8 + MaxPool 2x2 -> 12x12x8 (Bank B -> Bank A) */
    conv2d(BANK_B, BANK_A, 26, 26, 8, 8, 3, 1, 0, 627, 19, RELU, M4_ON);
    maxpool2d(24, 24, 2, 2);

    /* Layer 3: Conv3 12x12x8 -> 10x10x8 (Bank A -> Bank B) */
    conv2d(BANK_A, BANK_B, 12, 12, 8, 8, 3, 1, 0, 1884, 19, RELU, M4_ON);

    /* Layer 4: Conv4 10x10x8 -> 8x8x8 + MaxPool 2x2 -> 4x4x8 (Bank B -> Bank A) */
    conv2d(BANK_B, BANK_A, 10, 10, 8, 8, 3, 1, 0, 2983, 19, RELU, M4_ON);
    maxpool2d(8, 8, 2, 2);

    /* Layer 6: Global Average Pooling (4x4 = 16 pixels -> 1x8 embedding) */
    gap(16);

    /* Layer 7: Dense Classifier (8 features -> 6 Classes, published to ArgMax) */
    dense(BANK_A, BANK_B, 8, 6, 5364, 19, NONE);

    protensv_finish();
}
