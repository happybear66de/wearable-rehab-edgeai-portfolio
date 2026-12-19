/* Standalone Pure-C11 Static INT8 Reference Kernel for DepthwiseSepTCN PTQ-INT8.
 *
 * Implements:
 *   - Conv1d (standard strided stem, dilated depthwise, 1x1 pointwise) with int32 MAC
 *     accumulators and per-channel Q31 fixed-point integer requantization (zero FP ops).
 *   - Asymmetric quantized Residual Add + fused ReLU.
 *   - Pure integer AvgPool1d (k=2, s=2) and GlobalAveragePool1d (L=16).
 *   - Fully-Connected (64 -> 6) with int32 MAC + per-channel Q31 requantization.
 *   - Static 32-byte-aligned activation arena (8,192 bytes total in .bss, ZERO heap).
 */

#include "tcn_int8_infer.h"
#include "depthwise_sep_tcn_weights.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define TCN_ALIGN32 __attribute__((aligned(32)))
#else
#define TCN_ALIGN32
#endif

/* Static Cortex-M7 D-Cache-line-aligned activation arena:
 *   s_buf_a    : 48 * 64 = 3,072 B
 *   s_buf_b    : 64 * 32 = 2,048 B
 *   s_buf_skip : 48 * 64 = 3,072 B
 *   Total      : 8,192 B (8.00 KB)
 */
TCN_ALIGN32 static int8_t s_buf_a[3072];
TCN_ALIGN32 static int8_t s_buf_b[2048];
TCN_ALIGN32 static int8_t s_buf_skip[3072];

static inline int8_t clamp_s8_range(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) {
        return (int8_t)lo;
    }
    if (v > hi) {
        return (int8_t)hi;
    }
    return (int8_t)v;
}

/**
 * @brief Portable, UB-free round-half-to-even arithmetic right shift for signed 64-bit values.
 */
static inline int32_t round_rshift_even_s64(int64_t val, int shift) {
    if (shift <= 0) {
        const int lshift = -shift;
        if (lshift >= 31) {
            return (val >= 0) ? INT32_MAX : INT32_MIN;
        }
        return (int32_t)(val * ((int64_t)1 << lshift));
    }
    if (shift >= 63) {
        return 0;
    }
    const int neg = (val < 0);
    const uint64_t mag = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    const uint64_t q = mag >> shift;
    const uint64_t mask = (1ULL << shift) - 1ULL;
    const uint64_t rem = mag & mask;
    const uint64_t half = 1ULL << (shift - 1);
    uint64_t rounded = q;
    if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
        rounded += 1ULL;
    }
    if (neg) {
        return (rounded >= 2147483648ULL) ? INT32_MIN : -(int32_t)rounded;
    }
    return (rounded >= 2147483647ULL) ? INT32_MAX : (int32_t)rounded;
}

static inline int8_t requantize_q31(int32_t acc,
                                    int32_t mult_q31,
                                    int8_t rshift,
                                    int32_t out_zp,
                                    int32_t act_min) {
    const int64_t prod = (int64_t)acc * (int64_t)mult_q31;
    const int32_t scaled = round_rshift_even_s64(prod, 31 + (int)rshift);
    return clamp_s8_range(scaled + out_zp, act_min, 127);
}

/**
 * @brief Standard 1D Convolution (channel-first [C][L]), int32 MAC + Q31 requant.
 */
static void conv1d_s8(const int8_t *in_data,
                      int in_ch,
                      int in_len,
                      int32_t in_zp,
                      int8_t *out_data,
                      int out_ch,
                      int out_len,
                      int kernel_size,
                      int stride,
                      int pad,
                      int dilation,
                      const int8_t *weights,
                      const int32_t *bias,
                      const int32_t *mult,
                      const int8_t *rshift,
                      int32_t out_zp,
                      int32_t act_min) {
    for (int oc = 0; oc < out_ch; ++oc) {
        const int8_t *w_oc = &weights[(size_t)oc * (size_t)(in_ch * kernel_size)];
        int8_t *y_oc = &out_data[(size_t)oc * (size_t)out_len];
        const int32_t b = bias[oc];
        const int32_t m = mult[oc];
        const int8_t rs = rshift[oc];

        for (int t = 0; t < out_len; ++t) {
            int32_t acc = b;
            const int base_t = t * stride - pad;
            for (int ic = 0; ic < in_ch; ++ic) {
                const int8_t *x_ic = &in_data[(size_t)ic * (size_t)in_len];
                const int8_t *w_ic = &w_oc[(size_t)ic * (size_t)kernel_size];
                for (int k = 0; k < kernel_size; ++k) {
                    const int in_t = base_t + k * dilation;
                    if (in_t >= 0 && in_t < in_len) {
                        acc += ((int32_t)x_ic[in_t] - in_zp) * (int32_t)w_ic[k];
                    }
                }
            }
            y_oc[t] = requantize_q31(acc, m, rs, out_zp, act_min);
        }
    }
}

/**
 * @brief Dilated Depthwise 1D Convolution (groups = C), int32 MAC + Q31 requant.
 */
static void depthwise_conv1d_s8(const int8_t *in_data,
                                int channels,
                                int length,
                                int32_t in_zp,
                                int8_t *out_data,
                                int kernel_size,
                                int pad,
                                int dilation,
                                const int8_t *weights,
                                const int32_t *bias,
                                const int32_t *mult,
                                const int8_t *rshift,
                                int32_t out_zp,
                                int32_t act_min) {
    for (int c = 0; c < channels; ++c) {
        const int8_t *x_c = &in_data[(size_t)c * (size_t)length];
        int8_t *y_c = &out_data[(size_t)c * (size_t)length];
        const int8_t *w_c = &weights[(size_t)c * (size_t)kernel_size];
        const int32_t b = bias[c];
        const int32_t m = mult[c];
        const int8_t rs = rshift[c];

        for (int t = 0; t < length; ++t) {
            int32_t acc = b;
            const int base_t = t - pad;
            for (int k = 0; k < kernel_size; ++k) {
                const int in_t = base_t + k * dilation;
                if (in_t >= 0 && in_t < length) {
                    acc += ((int32_t)x_c[in_t] - in_zp) * (int32_t)w_c[k];
                }
            }
            y_c[t] = requantize_q31(acc, m, rs, out_zp, act_min);
        }
    }
}

/**
 * @brief Pointwise 1x1 1D Convolution, int32 MAC + Q31 requant.
 */
static void pointwise_conv1d_s8(const int8_t *in_data,
                                int in_ch,
                                int length,
                                int32_t in_zp,
                                int8_t *out_data,
                                int out_ch,
                                const int8_t *weights,
                                const int32_t *bias,
                                const int32_t *mult,
                                const int8_t *rshift,
                                int32_t out_zp,
                                int32_t act_min) {
    for (int oc = 0; oc < out_ch; ++oc) {
        const int8_t *w_oc = &weights[(size_t)oc * (size_t)in_ch];
        int8_t *y_oc = &out_data[(size_t)oc * (size_t)length];
        const int32_t b = bias[oc];
        const int32_t m = mult[oc];
        const int8_t rs = rshift[oc];

        for (int t = 0; t < length; ++t) {
            int32_t acc = b;
            for (int ic = 0; ic < in_ch; ++ic) {
                acc += ((int32_t)in_data[(size_t)ic * (size_t)length + (size_t)t] - in_zp) *
                       (int32_t)w_oc[ic];
            }
            y_oc[t] = requantize_q31(acc, m, rs, out_zp, act_min);
        }
    }
}

/**
 * @brief Asymmetric Quantized Elementwise Residual Add + Fused ReLU (in-place safe).
 */
static void residual_add_relu_s8(const int8_t *a,
                                 const int8_t *b,
                                 int8_t *out,
                                 size_t count,
                                 int32_t zp_a,
                                 int32_t zp_b,
                                 int64_t mult_a,
                                 int64_t mult_b,
                                 int shift,
                                 int32_t zp_out,
                                 int32_t act_min) {
    for (size_t i = 0; i < count; ++i) {
        const int64_t sum = ((int64_t)((int32_t)a[i] - zp_a) * mult_a) +
                            ((int64_t)((int32_t)b[i] - zp_b) * mult_b);
        const int32_t q = round_rshift_even_s64(sum, shift) + zp_out;
        out[i] = clamp_s8_range(q, act_min, 127);
    }
}

/**
 * @brief Pure-integer 1D AveragePool (kernel=2, stride=2, same input/output scale & zp).
 */
static void avgpool1d_k2s2_s8(const int8_t *in_data,
                              int channels,
                              int in_len,
                              int8_t *out_data) {
    const int out_len = in_len / 2;
    for (int c = 0; c < channels; ++c) {
        const int8_t *x_c = &in_data[(size_t)c * (size_t)in_len];
        int8_t *y_c = &out_data[(size_t)c * (size_t)out_len];
        for (int t = 0; t < out_len; ++t) {
            const int32_t s = (int32_t)x_c[2 * t] + (int32_t)x_c[2 * t + 1];
            const int32_t avg = round_rshift_even_s64((int64_t)s, 1);
            y_c[t] = clamp_s8_range(avg, -128, 127);
        }
    }
}

/**
 * @brief Pure-integer GlobalAveragePool1d over temporal axis with Q31 requantization.
 */
static void global_avgpool1d_s8(const int8_t *in_data,
                                int channels,
                                int length,
                                int32_t in_zp,
                                int8_t *out_data,
                                int32_t mult_q31,
                                int8_t rshift,
                                int32_t out_zp) {
    for (int c = 0; c < channels; ++c) {
        const int8_t *x_c = &in_data[(size_t)c * (size_t)length];
        int32_t acc = 0;
        for (int t = 0; t < length; ++t) {
            acc += ((int32_t)x_c[t] - in_zp);
        }
        out_data[c] = requantize_q31(acc, mult_q31, rshift, out_zp, -128);
    }
}

/**
 * @brief Pure-integer Fully Connected (Gemm transB=1), int32 MAC + Q31 requant.
 */
static void fully_connected_s8(const int8_t *in_data,
                               int in_features,
                               int32_t in_zp,
                               int8_t *out_data,
                               int out_features,
                               const int8_t *weights,
                               const int32_t *bias,
                               const int32_t *mult,
                               const int8_t *rshift,
                               int32_t out_zp,
                               int32_t act_min) {
    for (int oc = 0; oc < out_features; ++oc) {
        const int8_t *w_oc = &weights[(size_t)oc * (size_t)in_features];
        int32_t acc = bias[oc];
        for (int ic = 0; ic < in_features; ++ic) {
            acc += ((int32_t)in_data[ic] - in_zp) * (int32_t)w_oc[ic];
        }
        out_data[oc] = requantize_q31(acc, mult[oc], rshift[oc], out_zp, act_min);
    }
}

/* ========================================================================= */
/* Public API                                                                */
/* ========================================================================= */

void tcn_int8_quantize_input(const float *input_f32, int8_t *input_q) {
    if (input_f32 == NULL || input_q == NULL) {
        return;
    }
    for (size_t i = 0; i < TCN_KERNEL_IN_ELEMS; ++i) {
        const float scaled = input_f32[i] * TCN_INPUT_INV_SCALE;
        /* Round-to-nearest-even matching IEEE-754 / ONNX QuantizeLinear */
        const float floored = (scaled >= 0.0f) ? (float)((int32_t)scaled)
                                               : (float)((int32_t)scaled - ((scaled != (float)((int32_t)scaled)) ? 1 : 0));
        const float frac = scaled - floored;
        int32_t q_int = (int32_t)floored;
        if (frac > 0.5f || (frac == 0.5f && ((q_int & 1) != 0))) {
            q_int += 1;
        }
        input_q[i] = clamp_s8_range(q_int + TCN_INPUT_ZP, -128, 127);
    }
}

void tcn_int8_dequantize_logits(const int8_t *logits_q, float *logits_f32) {
    if (logits_q == NULL || logits_f32 == NULL) {
        return;
    }
    for (size_t c = 0; c < TCN_KERNEL_NUM_CLASSES; ++c) {
        logits_f32[c] = (float)((int32_t)logits_q[c] - TCN_LOGITS_ZP) * TCN_LOGITS_SCALE;
    }
}

int tcn_int8_run_quantized(const int8_t *input_q, int8_t *logits_q) {
    if (input_q == NULL || logits_q == NULL) {
        return -1;
    }

    /* 1. Stem: [9, 128] -> [32, 64] (k=5, s=2, p=2) + ReLU -> s_buf_a (2,048 B) */
    conv1d_s8(input_q, 9, 128, TCN_STEM_IN_ZP,
              s_buf_a, 32, 64, 5, 2, 2, 1,
              TCN_STEM_WEIGHT, TCN_STEM_BIAS, TCN_STEM_MULT, TCN_STEM_RSHIFT,
              TCN_STEM_OUT_ZP, TCN_STEM_ACT_MIN);

    /* 2. Block 1: [32, 64] -> [48, 64] (k=5, d=1, p=2) */
    pointwise_conv1d_s8(s_buf_a, 32, 64, TCN_B1_SKIP_IN_ZP,
                        s_buf_skip, 48,
                        TCN_B1_SKIP_WEIGHT, TCN_B1_SKIP_BIAS, TCN_B1_SKIP_MULT, TCN_B1_SKIP_RSHIFT,
                        TCN_B1_SKIP_OUT_ZP, TCN_B1_SKIP_ACT_MIN);
    depthwise_conv1d_s8(s_buf_a, 32, 64, TCN_B1_DW_IN_ZP,
                        s_buf_b, 5, 2, 1,
                        TCN_B1_DW_WEIGHT, TCN_B1_DW_BIAS, TCN_B1_DW_MULT, TCN_B1_DW_RSHIFT,
                        TCN_B1_DW_OUT_ZP, TCN_B1_DW_ACT_MIN);
    pointwise_conv1d_s8(s_buf_b, 32, 64, TCN_B1_PW_IN_ZP,
                        s_buf_a, 48,
                        TCN_B1_PW_WEIGHT, TCN_B1_PW_BIAS, TCN_B1_PW_MULT, TCN_B1_PW_RSHIFT,
                        TCN_B1_PW_OUT_ZP, TCN_B1_PW_ACT_MIN);
    residual_add_relu_s8(s_buf_a, s_buf_skip, s_buf_a, 48U * 64U,
                         TCN_B1_ADD_ZPA, TCN_B1_ADD_ZPB,
                         TCN_B1_ADD_MULT_A, TCN_B1_ADD_MULT_B, TCN_B1_ADD_SHIFT,
                         TCN_B1_ADD_ZPOUT, TCN_B1_ADD_ACT_MIN);

    /* 3. Pool 1: [48, 64] -> [48, 32] -> s_buf_b (1,536 B) */
    avgpool1d_k2s2_s8(s_buf_a, 48, 64, s_buf_b);

    /* 4. Block 2: [48, 32] -> [64, 32] (k=5, d=2, p=4) */
    pointwise_conv1d_s8(s_buf_b, 48, 32, TCN_B2_SKIP_IN_ZP,
                        s_buf_skip, 64,
                        TCN_B2_SKIP_WEIGHT, TCN_B2_SKIP_BIAS, TCN_B2_SKIP_MULT, TCN_B2_SKIP_RSHIFT,
                        TCN_B2_SKIP_OUT_ZP, TCN_B2_SKIP_ACT_MIN);
    depthwise_conv1d_s8(s_buf_b, 48, 32, TCN_B2_DW_IN_ZP,
                        s_buf_a, 5, 4, 2,
                        TCN_B2_DW_WEIGHT, TCN_B2_DW_BIAS, TCN_B2_DW_MULT, TCN_B2_DW_RSHIFT,
                        TCN_B2_DW_OUT_ZP, TCN_B2_DW_ACT_MIN);
    pointwise_conv1d_s8(s_buf_a, 48, 32, TCN_B2_PW_IN_ZP,
                        s_buf_b, 64,
                        TCN_B2_PW_WEIGHT, TCN_B2_PW_BIAS, TCN_B2_PW_MULT, TCN_B2_PW_RSHIFT,
                        TCN_B2_PW_OUT_ZP, TCN_B2_PW_ACT_MIN);
    residual_add_relu_s8(s_buf_b, s_buf_skip, s_buf_b, 64U * 32U,
                         TCN_B2_ADD_ZPA, TCN_B2_ADD_ZPB,
                         TCN_B2_ADD_MULT_A, TCN_B2_ADD_MULT_B, TCN_B2_ADD_SHIFT,
                         TCN_B2_ADD_ZPOUT, TCN_B2_ADD_ACT_MIN);

    /* 5. Block 3: [64, 32] -> [64, 32] (k=5, d=4, p=8, identity skip in s_buf_b) */
    depthwise_conv1d_s8(s_buf_b, 64, 32, TCN_B3_DW_IN_ZP,
                        s_buf_a, 5, 8, 4,
                        TCN_B3_DW_WEIGHT, TCN_B3_DW_BIAS, TCN_B3_DW_MULT, TCN_B3_DW_RSHIFT,
                        TCN_B3_DW_OUT_ZP, TCN_B3_DW_ACT_MIN);
    pointwise_conv1d_s8(s_buf_a, 64, 32, TCN_B3_PW_IN_ZP,
                        s_buf_skip, 64,
                        TCN_B3_PW_WEIGHT, TCN_B3_PW_BIAS, TCN_B3_PW_MULT, TCN_B3_PW_RSHIFT,
                        TCN_B3_PW_OUT_ZP, TCN_B3_PW_ACT_MIN);
    residual_add_relu_s8(s_buf_skip, s_buf_b, s_buf_a, 64U * 32U,
                         TCN_B3_ADD_ZPA, TCN_B3_ADD_ZPB,
                         TCN_B3_ADD_MULT_A, TCN_B3_ADD_MULT_B, TCN_B3_ADD_SHIFT,
                         TCN_B3_ADD_ZPOUT, TCN_B3_ADD_ACT_MIN);

    /* 6. Pool 2: [64, 32] -> [64, 16] -> s_buf_b (1,024 B) */
    avgpool1d_k2s2_s8(s_buf_a, 64, 32, s_buf_b);

    /* 7. Block 4: [64, 16] -> [64, 16] (k=3, d=2, p=2, identity skip in s_buf_b) */
    depthwise_conv1d_s8(s_buf_b, 64, 16, TCN_B4_DW_IN_ZP,
                        s_buf_a, 3, 2, 2,
                        TCN_B4_DW_WEIGHT, TCN_B4_DW_BIAS, TCN_B4_DW_MULT, TCN_B4_DW_RSHIFT,
                        TCN_B4_DW_OUT_ZP, TCN_B4_DW_ACT_MIN);
    pointwise_conv1d_s8(s_buf_a, 64, 16, TCN_B4_PW_IN_ZP,
                        s_buf_skip, 64,
                        TCN_B4_PW_WEIGHT, TCN_B4_PW_BIAS, TCN_B4_PW_MULT, TCN_B4_PW_RSHIFT,
                        TCN_B4_PW_OUT_ZP, TCN_B4_PW_ACT_MIN);
    residual_add_relu_s8(s_buf_skip, s_buf_b, s_buf_a, 64U * 16U,
                         TCN_B4_ADD_ZPA, TCN_B4_ADD_ZPB,
                         TCN_B4_ADD_MULT_A, TCN_B4_ADD_MULT_B, TCN_B4_ADD_SHIFT,
                         TCN_B4_ADD_ZPOUT, TCN_B4_ADD_ACT_MIN);

    /* 8. GlobalAveragePool1d: [64, 16] -> [64] -> s_buf_b */
    global_avgpool1d_s8(s_buf_a, 64, 16, TCN_GAP_IN_ZP,
                        s_buf_b, TCN_GAP_MULT, TCN_GAP_RSHIFT, TCN_GAP_OUT_ZP);

    /* 9. Classifier FC: [64] -> [6] -> logits_q */
    fully_connected_s8(s_buf_b, 64, TCN_FC_IN_ZP,
                       logits_q, 6,
                       TCN_FC_WEIGHT, TCN_FC_BIAS, TCN_FC_MULT, TCN_FC_RSHIFT,
                       TCN_FC_OUT_ZP, TCN_FC_ACT_MIN);

    return 0;
}

int tcn_int8_run_f32_io(const float *input_f32, float *logits_f32) {
    if (input_f32 == NULL || logits_f32 == NULL) {
        return -1;
    }
    int8_t in_q[TCN_KERNEL_IN_ELEMS];
    int8_t out_q[TCN_KERNEL_NUM_CLASSES];
    tcn_int8_quantize_input(input_f32, in_q);
    if (tcn_int8_run_quantized(in_q, out_q) != 0) {
        return -1;
    }
    tcn_int8_dequantize_logits(out_q, logits_f32);
    return 0;
}

uint8_t tcn_int8_argmax_s8(const int8_t *logits_q) {
    uint8_t best = 0U;
    int8_t best_val = logits_q[0];
    for (uint8_t c = 1U; c < TCN_KERNEL_NUM_CLASSES; ++c) {
        if (logits_q[c] > best_val) {
            best_val = logits_q[c];
            best = c;
        }
    }
    return best;
}

size_t tcn_int8_arena_bytes(void) {
    return sizeof(s_buf_a) + sizeof(s_buf_b) + sizeof(s_buf_skip);
}
