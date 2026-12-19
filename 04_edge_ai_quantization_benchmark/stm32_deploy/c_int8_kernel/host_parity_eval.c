/* Host Parity & ASan/UBSan Verification Harness for Pure-C INT8 DepthwiseSepTCN Kernel.
 *
 * Modes:
 *   1) ./host_parity_eval --sample-vectors
 *        Verifies all 10 real unseen UCI HAR vectors in ../inc/sample_test_vectors.h
 *        against host ONNX Runtime INT8 reference logits & predictions.
 *   2) ./host_parity_eval --batch <in_f32.bin> <out_logits_f32.bin> <num_windows>
 *        Evaluates all N unseen UCI HAR float32[N][9][128] windows and writes float32[N][6] logits.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tcn_int8_infer.h"
#include "norm_stats.h"
#include "sample_test_vectors.h"

static uint8_t argmax_f32(const float *v, size_t n) {
    uint8_t best = 0U;
    float best_val = v[0];
    for (size_t i = 1U; i < n; ++i) {
        if (v[i] > best_val) {
            best_val = v[i];
            best = (uint8_t)i;
        }
    }
    return best;
}

static int run_sample_vectors(void) {
    uint32_t match_ref = 0U;
    uint32_t match_gt = 0U;
    float max_abs_err = 0.0f;
    double sum_abs_err = 0.0;

    printf("=== Pure-C INT8 Kernel: 10 Embedded Sample Test Vectors ===\n");
    printf("Static Activation Arena: %zu bytes (%.2f KB)\n",
           tcn_int8_arena_bytes(), (double)tcn_int8_arena_bytes() / 1024.0);

    for (uint32_t v = 0U; v < BENCH_NUM_TEST_VECTORS; ++v) {
        float logits[IMU_NUM_CLASSES];
        if (tcn_int8_run_f32_io(BENCH_TEST_INPUTS[v], logits) != 0) {
            fprintf(stderr, "[ERR] tcn_int8_run_f32_io failed on vec %u\n", v);
            return 1;
        }
        const uint8_t pred = argmax_f32(logits, IMU_NUM_CLASSES);
        float vec_max = 0.0f;
        for (size_t c = 0U; c < IMU_NUM_CLASSES; ++c) {
            const float diff = fabsf(logits[c] - BENCH_REF_ONNX_INT8_LOGITS[v][c]);
            if (diff > vec_max) vec_max = diff;
            if (diff > max_abs_err) max_abs_err = diff;
            sum_abs_err += (double)diff;
        }
        if (pred == BENCH_REF_ONNX_INT8_PREDS[v]) match_ref++;
        if (pred == BENCH_TRUE_LABELS[v]) match_gt++;

        printf("  vec[%u] idx=%4u | true=%u | ort_int8=%u | c_int8=%u | max|dz|=%.6f\n",
               v, (unsigned)BENCH_UCI_TEST_INDICES[v],
               (unsigned)BENCH_TRUE_LABELS[v],
               (unsigned)BENCH_REF_ONNX_INT8_PREDS[v],
               (unsigned)pred, vec_max);
    }

    const double mean_abs_err = sum_abs_err / (double)(BENCH_NUM_TEST_VECTORS * IMU_NUM_CLASSES);
    printf("  -> Top-1 Match vs ORT INT8 : %u / %u\n", match_ref, (unsigned)BENCH_NUM_TEST_VECTORS);
    printf("  -> Top-1 Acc vs GroundTruth: %u / %u\n", match_gt, (unsigned)BENCH_NUM_TEST_VECTORS);
    printf("  -> Mean |dLogit| vs ORT    : %.6f\n", mean_abs_err);
    printf("  -> Max  |dLogit| vs ORT    : %.6f\n", max_abs_err);

    return (match_ref == BENCH_NUM_TEST_VECTORS) ? 0 : 2;
}

static int run_batch(const char *in_path, const char *out_path, size_t n_win) {
    FILE *fin = fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "[ERR] Cannot open input file: %s\n", in_path);
        return 1;
    }
    FILE *fout = fopen(out_path, "wb");
    if (!fout) {
        fclose(fin);
        fprintf(stderr, "[ERR] Cannot open output file: %s\n", out_path);
        return 1;
    }

    float in_win[TCN_KERNEL_IN_ELEMS];
    float out_logits[TCN_KERNEL_NUM_CLASSES];

    for (size_t i = 0; i < n_win; ++i) {
        if (fread(in_win, sizeof(float), TCN_KERNEL_IN_ELEMS, fin) != TCN_KERNEL_IN_ELEMS) {
            fprintf(stderr, "[ERR] Short read at window %zu\n", i);
            fclose(fin);
            fclose(fout);
            return 1;
        }
        if (tcn_int8_run_f32_io(in_win, out_logits) != 0) {
            fprintf(stderr, "[ERR] Kernel error at window %zu\n", i);
            fclose(fin);
            fclose(fout);
            return 1;
        }
        if (fwrite(out_logits, sizeof(float), TCN_KERNEL_NUM_CLASSES, fout) != TCN_KERNEL_NUM_CLASSES) {
            fprintf(stderr, "[ERR] Short write at window %zu\n", i);
            fclose(fin);
            fclose(fout);
            return 1;
        }
    }

    fclose(fin);
    fclose(fout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--sample-vectors") == 0) {
        return run_sample_vectors();
    }
    if (argc == 5 && strcmp(argv[1], "--batch") == 0) {
        const size_t n_win = (size_t)strtoull(argv[4], NULL, 10);
        return run_batch(argv[2], argv[3], n_win);
    }
    fprintf(stderr, "Usage:\n  %s --sample-vectors\n  %s --batch <in.bin> <out.bin> <n_windows>\n",
            argv[0], argv[0]);
    return 1;
}
