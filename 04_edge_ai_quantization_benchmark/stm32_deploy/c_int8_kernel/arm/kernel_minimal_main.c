/* Minimal deployable Cortex-M7 runner linking ONLY tcn_int8_infer.o + startup
 * (excludes the 46 KB embedded 10-window sample_test_vectors.h test fixture)
 * to measure pure deployable model Flash + static SRAM footprint on STM32H723ZG.
 */

#include <stdint.h>
#include "tcn_int8_infer.h"

__attribute__((aligned(32))) static int8_t g_in_q[TCN_KERNEL_IN_ELEMS];
__attribute__((aligned(32))) static int8_t g_out_q[TCN_KERNEL_NUM_CLASSES];
static volatile uint8_t g_pred_sink = 0U;

int main(void) {
  for (uint32_t i = 0U; i < TCN_KERNEL_IN_ELEMS; ++i) {
    g_in_q[i] = (int8_t)((int32_t)(i & 0x3FU) - 32);
  }
  if (tcn_int8_run_quantized(g_in_q, g_out_q) == 0) {
    g_pred_sink = tcn_int8_argmax_s8(g_out_q);
  }
  return 0;
}
