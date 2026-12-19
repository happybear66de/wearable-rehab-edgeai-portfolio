/* Pure-C99/C11 Zero-Heap Static INT8 Inference Reference Kernel for DepthwiseSepTCN.
 * Target: ARM Cortex-M7 (STM32H723ZG) & Portable Host Parity Verification.
 */

#ifndef TCN_INT8_INFER_H
#define TCN_INT8_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TCN_KERNEL_IN_CHANNELS   9U
#define TCN_KERNEL_IN_LENGTH     128U
#define TCN_KERNEL_IN_ELEMS      (TCN_KERNEL_IN_CHANNELS * TCN_KERNEL_IN_LENGTH)
#define TCN_KERNEL_NUM_CLASSES   6U
#define TCN_KERNEL_ARENA_BYTES   8192U

/**
 * @brief Quantize a standardized FP32 [9][128] window into INT8 using ONNX QDQ input scale/zp.
 */
void tcn_int8_quantize_input(const float *input_f32, int8_t *input_q);

/**
 * @brief Dequantize INT8 logits[6] back to FP32 using ONNX QDQ output scale/zp.
 */
void tcn_int8_dequantize_logits(const int8_t *logits_q, float *logits_f32);

/**
 * @brief Pure integer INT8 forward pass (ZERO heap, ZERO float instructions inside).
 * @param input_q   Quantized input tensor, channel-first [9][128] (1,152 bytes).
 * @param logits_q  Quantized output logits [6] (6 bytes).
 * @return 0 on success, non-zero on null pointer.
 */
int tcn_int8_run_quantized(const int8_t *input_q, int8_t *logits_q);

/**
 * @brief Convenience FP32-I/O wrapper: quantizes input, runs pure-INT8 kernel, dequantizes logits.
 */
int tcn_int8_run_f32_io(const float *input_f32, float *logits_f32);

/**
 * @brief Argmax over quantized INT8 logits[6].
 */
uint8_t tcn_int8_argmax_s8(const int8_t *logits_q);

/**
 * @brief Return static activation arena size in bytes (8,192 B = 8.00 KB).
 */
size_t tcn_int8_arena_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* TCN_INT8_INFER_H */
