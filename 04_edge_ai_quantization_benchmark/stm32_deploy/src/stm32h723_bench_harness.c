/**
 * @file    stm32h723_bench_harness.c
 * @brief   Ready-to-flash ARM Cortex-M7 (STM32H723ZG @ 550 MHz) STEdgeAI /
 *          CMSIS-NN & Standalone Pure-C INT8 on-target inference accuracy &
 *          DWT->CYCCNT latency harness.
 *
 * Build Modes:
 *   Mode A (Default — STM32CubeIDE + X-CUBE-AI / STEdgeAI Core v2.x):
 *     1. Generate network.c / network.h / network_data.c / network_data.h using
 *        stm32_deploy/run_stedgeai.sh for the desired exported_models/<model>.onnx file.
 *     2. Enable I-Cache (SCB_EnableICache()) and D-Cache (SCB_EnableDCache()) at 550 MHz.
 *     3. Invoke edge_ai_benchmark_run() from main().
 *
 *   Mode B (-DUSE_C_INT8_REF_KERNEL — Standalone Zero-Heap Pure-C INT8 Cortex-M7 Build):
 *     Cross-compiles directly with arm-none-eabi-gcc (-mcpu=cortex-m7 -mfpu=fpv5-d16)
 *     against c_int8_kernel/tcn_int8_infer.c with ZERO proprietary runtime dependencies.
 *     Pass -DEDGE_AI_BAREMETAL_MINIMAL_IO to disable stdio printf and guarantee 0 heap
 *     (_sbrk/malloc/free absent) while storing results in g_edge_ai_bench_result.
 *
 * Timing Methodology:
 *   - Hardware cycle counter: ARMv7E-M CoreDebug->DEMCR + DWT->CYCCNT (1 cycle = 1.818 ns @ 550 MHz).
 *   - 100 warmup inferences (cache/branch-predictor stabilization) followed by
 *     500 timed inference calls with __DSB()/__ISB() serialization barriers.
 *   - Functional parity verified over 10 real unseen UCI HAR test windows exported
 *     directly from Python in stm32_deploy/inc/sample_test_vectors.h.
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifndef EDGE_AI_BAREMETAL_MINIMAL_IO
#include <stdio.h>
#define BENCH_PRINTF(...) printf(__VA_ARGS__)
#else
#define BENCH_PRINTF(...) ((void)0)
#endif

#ifndef USE_C_INT8_REF_KERNEL
/* Default Mode A: STM32CubeH7 HAL + CMSIS + STEdgeAI generated network headers */
#include "stm32h7xx_hal.h"
#include "core_cm7.h"
#include "ai_platform.h"
#include "network.h"
#include "network_data.h"
#else
/* Mode B: Standalone ARMv7E-M Cortex-M7 DWT/CoreDebug MMIO + Pure-C INT8 Kernel */
#include "tcn_int8_infer.h"

typedef struct {
    volatile uint32_t DHCSR;
    volatile uint32_t DCRSR;
    volatile uint32_t DCRDR;
    volatile uint32_t DEMCR;
} ArmCoreDebugRegs;

typedef struct {
    volatile uint32_t CTRL;
    volatile uint32_t CYCCNT;
    volatile uint32_t CPICNT;
    volatile uint32_t EXCCNT;
    volatile uint32_t SLEEPCNT;
    volatile uint32_t LSUCNT;
    volatile uint32_t FOLDCNT;
    volatile uint32_t PCSR;
    uint32_t RESERVED0[999];
    volatile uint32_t LAR;
} ArmDwtRegs;

#define CoreDebug                 ((ArmCoreDebugRegs *)0xE000EDF0UL)
#define DWT                       ((ArmDwtRegs *)0xE0001000UL)
#define CoreDebug_DEMCR_TRCENA_Msk (1UL << 24)
#define DWT_CTRL_CYCCNTENA_Msk    (1UL << 0)

static inline void __DSB(void) { __asm volatile("dsb 0xF" ::: "memory"); }
static inline void __ISB(void) { __asm volatile("isb 0xF" ::: "memory"); }
static inline uint32_t HAL_RCC_GetSysClockFreq(void) { return 550000000UL; }
#endif

/* Auto-generated preprocessing constants and 10 real unseen UCI HAR test windows */
#include "norm_stats.h"
#include "sample_test_vectors.h"

/* Benchmark configuration */
#define BENCH_WARMUP_RUNS          100U
#define BENCH_TIMED_RUNS           500U
#define STM32H723_DEFAULT_HZ       550000000UL
#define CORTEX_M7_DWT_UNLOCK_KEY   0xC5ACCE55UL

typedef struct {
    uint32_t match_ref;
    uint32_t match_gt;
    float worst_logit_err;
    uint32_t min_cycles;
    uint32_t max_cycles;
    uint64_t sum_cycles;
    uint32_t completed;
} EdgeAiBenchResult;

volatile EdgeAiBenchResult g_edge_ai_bench_result = {0};

#ifndef USE_C_INT8_REF_KERNEL
/* Align activation pool to 32-byte Cortex-M7 cache line boundary */
AI_ALIGNED(32)
static ai_u8 s_activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];

AI_ALIGNED(32)
static ai_u8 s_in_buf[AI_NETWORK_IN_1_SIZE_BYTES];

AI_ALIGNED(32)
static ai_u8 s_out_buf[AI_NETWORK_OUT_1_SIZE_BYTES];

static ai_handle s_network = AI_HANDLE_NULL;
static ai_buffer *s_ai_input = NULL;
static ai_buffer *s_ai_output = NULL;
#else
__attribute__((aligned(32))) static int8_t s_in_q[TCN_KERNEL_IN_ELEMS];
__attribute__((aligned(32))) static int8_t s_out_q[TCN_KERNEL_NUM_CLASSES];
#endif

/**
 * @brief Enable ARM Cortex-M7 DWT hardware cycle counter (DWT->CYCCNT).
 */
static void dwt_cyccnt_init(void) {
    /* Enable TRC (Trace) in Debug Exception and Monitor Control Register */
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    __DSB();

    /* Cortex-M7 requires unlocking DWT Lock Access Register before writing CTRL */
    DWT->LAR = CORTEX_M7_DWT_UNLOCK_KEY;
    __DSB();

    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    __DSB();
    __ISB();
}

static inline uint32_t dwt_read_cycles(void) {
    __DSB();
    __ISB();
    return DWT->CYCCNT;
}

static uint8_t argmax_f32(const float *logits, size_t n) {
    uint8_t best_idx = 0U;
    float best_val = logits[0];
    for (size_t i = 1U; i < n; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = (uint8_t)i;
        }
    }
    return best_idx;
}

#ifndef USE_C_INT8_REF_KERNEL
static int8_t clamp_s8(int32_t v) {
    if (v > 127) {
        return 127;
    }
    if (v < -128) {
        return -128;
    }
    return (int8_t)v;
}

/**
 * @brief Pack a standardized float32 [9][128] window into STEdgeAI input buffer
 *        (handles both float32 I/O and quantized int8 QDQ I/O transparently).
 */
static void pack_input_tensor(const float *src_f32, const ai_buffer *in_desc, ai_u8 *dst_raw) {
    const ai_buffer_format fmt = AI_BUFFER_FMT_GET_TYPE(in_desc->format);
    if (fmt == AI_BUFFER_FMT_TYPE_FLOAT) {
        memcpy(dst_raw, src_f32, IMU_INPUT_ELEMS * sizeof(float));
        return;
    }

    if (fmt == AI_BUFFER_FMT_TYPE_Q && in_desc->meta_info != NULL &&
        in_desc->meta_info->intq_info != NULL &&
        in_desc->meta_info->intq_info->size > 0U) {
        const float scale = in_desc->meta_info->intq_info->info[0].scale;
        const int32_t zp = in_desc->meta_info->intq_info->info[0].zeropoint;
        int8_t *dst_s8 = (int8_t *)dst_raw;
        for (size_t i = 0U; i < IMU_INPUT_ELEMS; ++i) {
            const int32_t q = (int32_t)lroundf(src_f32[i] / scale) + zp;
            dst_s8[i] = clamp_s8(q);
        }
    } else {
        /* Fallback copy if custom format */
        memcpy(dst_raw, src_f32, AI_NETWORK_IN_1_SIZE_BYTES);
    }
}

/**
 * @brief Unpack STEdgeAI output logits to float32[6] for accuracy/error reporting.
 */
static void unpack_output_logits(const ai_buffer *out_desc, const ai_u8 *src_raw, float *dst_f32) {
    const ai_buffer_format fmt = AI_BUFFER_FMT_GET_TYPE(out_desc->format);
    if (fmt == AI_BUFFER_FMT_TYPE_FLOAT) {
        memcpy(dst_f32, src_raw, IMU_NUM_CLASSES * sizeof(float));
        return;
    }

    if (fmt == AI_BUFFER_FMT_TYPE_Q && out_desc->meta_info != NULL &&
        out_desc->meta_info->intq_info != NULL &&
        out_desc->meta_info->intq_info->size > 0U) {
        const float scale = out_desc->meta_info->intq_info->info[0].scale;
        const int32_t zp = out_desc->meta_info->intq_info->info[0].zeropoint;
        const int8_t *src_s8 = (const int8_t *)src_raw;
        for (size_t i = 0U; i < IMU_NUM_CLASSES; ++i) {
            dst_f32[i] = ((float)((int32_t)src_s8[i] - zp)) * scale;
        }
    } else {
        memset(dst_f32, 0, IMU_NUM_CLASSES * sizeof(float));
    }
}

static int network_init(void) {
    ai_error err = ai_network_create(&s_network, AI_NETWORK_DATA_CONFIG);
    if (err.type != AI_ERROR_NONE) {
        BENCH_PRINTF("[ERR] ai_network_create failed: type=%d code=%d\r\n", err.type, err.code);
        return -1;
    }

    const ai_network_params params = {
        AI_NETWORK_DATA_WEIGHTS(ai_network_data_weights_get()),
        AI_NETWORK_DATA_ACTIVATIONS(s_activations)
    };

    if (!ai_network_init(s_network, &params)) {
        err = ai_network_get_error(s_network);
        BENCH_PRINTF("[ERR] ai_network_init failed: type=%d code=%d\r\n", err.type, err.code);
        return -2;
    }

    s_ai_input = ai_network_inputs_get(s_network, NULL);
    s_ai_output = ai_network_outputs_get(s_network, NULL);
    s_ai_input[0].data = AI_HANDLE_PTR(s_in_buf);
    s_ai_output[0].data = AI_HANDLE_PTR(s_out_buf);
    return 0;
}
#endif

/**
 * @brief Execute full STM32H723 on-target validation + DWT->CYCCNT latency benchmark.
 */
void edge_ai_benchmark_run(void) {
    dwt_cyccnt_init();

    uint32_t sysclk_hz = HAL_RCC_GetSysClockFreq();
    if (sysclk_hz == 0U) {
        sysclk_hz = STM32H723_DEFAULT_HZ;
    }
    const double cycles_per_ms = (double)sysclk_hz / 1000.0;
    (void)cycles_per_ms;

    BENCH_PRINTF("\r\n====================================================================\r\n");
#ifndef USE_C_INT8_REF_KERNEL
    BENCH_PRINTF(" STM32H723ZG Cortex-M7 Edge AI Benchmark (STEdgeAI / CMSIS-NN)\r\n");
    BENCH_PRINTF(" SYSCLK           : %lu Hz (%.2f MHz)\r\n",
                 (unsigned long)sysclk_hz, (double)sysclk_hz / 1e6);
    BENCH_PRINTF(" Weights ROM      : %u bytes (%.2f KB)\r\n",
                 (unsigned)AI_NETWORK_DATA_WEIGHTS_SIZE,
                 (double)AI_NETWORK_DATA_WEIGHTS_SIZE / 1024.0);
    BENCH_PRINTF(" Activations RAM  : %u bytes (%.2f KB)\r\n",
                 (unsigned)AI_NETWORK_DATA_ACTIVATIONS_SIZE,
                 (double)AI_NETWORK_DATA_ACTIVATIONS_SIZE / 1024.0);
#else
    BENCH_PRINTF(" STM32H723ZG Cortex-M7 Edge AI Benchmark (Pure-C INT8 Kernel)\r\n");
    BENCH_PRINTF(" SYSCLK           : %lu Hz (%.2f MHz)\r\n",
                 (unsigned long)sysclk_hz, (double)sysclk_hz / 1e6);
    BENCH_PRINTF(" Activations RAM  : %u bytes (%.2f KB)\r\n",
                 (unsigned)tcn_int8_arena_bytes(),
                 (double)tcn_int8_arena_bytes() / 1024.0);
#endif
    BENCH_PRINTF("====================================================================\r\n");

#ifndef USE_C_INT8_REF_KERNEL
    if (network_init() != 0) {
        return;
    }
#endif

    /* Phase 1: Functional parity on 10 real unseen UCI HAR test windows */
    uint32_t match_ref = 0U;
    uint32_t match_gt = 0U;
    float worst_logit_err = 0.0f;

    BENCH_PRINTF("\r\n[Phase 1] Verifying %u real UCI HAR unseen test vectors...\r\n",
                 (unsigned)BENCH_NUM_TEST_VECTORS);

    for (uint32_t v = 0U; v < BENCH_NUM_TEST_VECTORS; ++v) {
        float mcu_logits[IMU_NUM_CLASSES];
#ifndef USE_C_INT8_REF_KERNEL
        pack_input_tensor(BENCH_TEST_INPUTS[v], &s_ai_input[0], s_in_buf);
        const ai_i32 n_batch = ai_network_run(s_network, s_ai_input, s_ai_output);
        if (n_batch != 1) {
            const ai_error err = ai_network_get_error(s_network);
            BENCH_PRINTF("[ERR] ai_network_run failed on vec %lu: type=%d code=%d\r\n",
                         (unsigned long)v, err.type, err.code);
            return;
        }
        unpack_output_logits(&s_ai_output[0], s_out_buf, mcu_logits);
#else
        tcn_int8_quantize_input(BENCH_TEST_INPUTS[v], s_in_q);
        if (tcn_int8_run_quantized(s_in_q, s_out_q) != 0) {
            return;
        }
        tcn_int8_dequantize_logits(s_out_q, mcu_logits);
#endif
        const uint8_t mcu_pred = argmax_f32(mcu_logits, IMU_NUM_CLASSES);

        float max_err = 0.0f;
        for (size_t c = 0U; c < IMU_NUM_CLASSES; ++c) {
            const float diff = fabsf(mcu_logits[c] - BENCH_REF_ONNX_INT8_LOGITS[v][c]);
            if (diff > max_err) {
                max_err = diff;
            }
        }
        if (max_err > worst_logit_err) {
            worst_logit_err = max_err;
        }
        if (mcu_pred == BENCH_REF_ONNX_INT8_PREDS[v]) {
            match_ref++;
        }
        if (mcu_pred == BENCH_TRUE_LABELS[v]) {
            match_gt++;
        }

        BENCH_PRINTF("  vec[%lu] test_idx=%4u | true=%u (%-18s) | ref=%u | mcu=%u | max|dz|=%.4f\r\n",
                     (unsigned long)v,
                     (unsigned)BENCH_UCI_TEST_INDICES[v],
                     (unsigned)BENCH_TRUE_LABELS[v],
                     IMU_CLASS_NAMES[BENCH_TRUE_LABELS[v]],
                     (unsigned)BENCH_REF_ONNX_INT8_PREDS[v],
                     (unsigned)mcu_pred,
                     max_err);
    }

    BENCH_PRINTF("  -> Top-1 Match vs Host ONNX INT8 : %lu / %u\r\n",
                 (unsigned long)match_ref, (unsigned)BENCH_NUM_TEST_VECTORS);
    BENCH_PRINTF("  -> Top-1 Accuracy vs GroundTruth : %lu / %u\r\n",
                 (unsigned long)match_gt, (unsigned)BENCH_NUM_TEST_VECTORS);
    BENCH_PRINTF("  -> Worst Logit Delta vs Host Ref : %.5f\r\n", worst_logit_err);

    /* Phase 2: Warmup + 500-run DWT->CYCCNT cycle-accurate latency measurement */
    BENCH_PRINTF("\r\n[Phase 2] Timing %u warmup + %u timed inference calls...\r\n",
                 (unsigned)BENCH_WARMUP_RUNS, (unsigned)BENCH_TIMED_RUNS);

    for (uint32_t w = 0U; w < BENCH_WARMUP_RUNS; ++w) {
#ifndef USE_C_INT8_REF_KERNEL
        pack_input_tensor(BENCH_TEST_INPUTS[w % BENCH_NUM_TEST_VECTORS], &s_ai_input[0], s_in_buf);
        (void)ai_network_run(s_network, s_ai_input, s_ai_output);
#else
        tcn_int8_quantize_input(BENCH_TEST_INPUTS[w % BENCH_NUM_TEST_VECTORS], s_in_q);
        (void)tcn_int8_run_quantized(s_in_q, s_out_q);
#endif
    }

    uint32_t min_cycles = UINT32_MAX;
    uint32_t max_cycles = 0U;
    uint64_t sum_cycles = 0ULL;

    for (uint32_t r = 0U; r < BENCH_TIMED_RUNS; ++r) {
#ifndef USE_C_INT8_REF_KERNEL
        pack_input_tensor(BENCH_TEST_INPUTS[r % BENCH_NUM_TEST_VECTORS], &s_ai_input[0], s_in_buf);
        const uint32_t t0 = dwt_read_cycles();
        const ai_i32 n_batch = ai_network_run(s_network, s_ai_input, s_ai_output);
        const uint32_t t1 = dwt_read_cycles();
        if (n_batch != 1) {
            BENCH_PRINTF("[ERR] ai_network_run failed during timing run %lu\r\n", (unsigned long)r);
            return;
        }
#else
        tcn_int8_quantize_input(BENCH_TEST_INPUTS[r % BENCH_NUM_TEST_VECTORS], s_in_q);
        const uint32_t t0 = dwt_read_cycles();
        const int rc = tcn_int8_run_quantized(s_in_q, s_out_q);
        const uint32_t t1 = dwt_read_cycles();
        if (rc != 0) {
            return;
        }
#endif

        const uint32_t delta = (uint32_t)(t1 - t0); /* Unsigned wrap-safe 32-bit delta */
        if (delta < min_cycles) {
            min_cycles = delta;
        }
        if (delta > max_cycles) {
            max_cycles = delta;
        }
        sum_cycles += (uint64_t)delta;
    }

    g_edge_ai_bench_result.match_ref = match_ref;
    g_edge_ai_bench_result.match_gt = match_gt;
    g_edge_ai_bench_result.worst_logit_err = worst_logit_err;
    g_edge_ai_bench_result.min_cycles = min_cycles;
    g_edge_ai_bench_result.max_cycles = max_cycles;
    g_edge_ai_bench_result.sum_cycles = sum_cycles;
    g_edge_ai_bench_result.completed = 1U;

#ifndef EDGE_AI_BAREMETAL_MINIMAL_IO
    const double mean_cycles = (double)sum_cycles / (double)BENCH_TIMED_RUNS;
    const double min_ms = (double)min_cycles / cycles_per_ms;
    const double mean_ms = mean_cycles / cycles_per_ms;
    const double max_ms = (double)max_cycles / cycles_per_ms;

    BENCH_PRINTF("  Cycles (DWT->CYCCNT) : min=%lu | mean=%.1f | max=%lu\r\n",
                 (unsigned long)min_cycles, mean_cycles, (unsigned long)max_cycles);
    BENCH_PRINTF("  Latency (ms/window)  : min=%.4f | mean=%.4f | max=%.4f\r\n",
                 min_ms, mean_ms, max_ms);
    BENCH_PRINTF("  Real-time Headroom   : %.2f%% of 1280 ms (50% overlap @ 50 Hz)\r\n",
                 100.0 * mean_ms / 1280.0);
#ifndef USE_C_INT8_REF_KERNEL
    BENCH_PRINTF("  CSV_ROW: %.1f,%.4f,%.2f,%.2f,%lu/%u\r\n",
                 mean_cycles,
                 mean_ms,
                 (double)AI_NETWORK_DATA_WEIGHTS_SIZE / 1024.0,
                 (double)AI_NETWORK_DATA_ACTIVATIONS_SIZE / 1024.0,
                 (unsigned long)match_ref,
                 (unsigned)BENCH_NUM_TEST_VECTORS);
#endif
    BENCH_PRINTF("====================================================================\r\n");
#endif
}
