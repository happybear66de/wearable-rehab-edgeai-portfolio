#include <cstddef>
#include <cstdint>
#include "edsp/ring_buffer.hpp"

namespace {
edsp::PingPongDmaBuffer<float, 128> g_dma;
}

extern "C" void mod_dma_reset(void) noexcept {
  g_dma.reset();
}

extern "C" float* mod_dma_raw_ptr(void) noexcept {
  return g_dma.raw_dma_buffer();
}

extern "C" void mod_dma_ht_isr(void) noexcept {
  g_dma.on_half_transfer_isr();
}

extern "C" void mod_dma_tc_isr(void) noexcept {
  g_dma.on_transfer_complete_isr();
}

extern "C" bool mod_dma_consume(float* dst) noexcept {
  return g_dma.consume_ready_block_copy(dst);
}

extern "C" bool mod_dma_sim_push(float sample, float* first_out) noexcept {
  if (g_dma.dma_push_sample_sim(sample)) {
    edsp::PingPongDmaBuffer<float, 128>::BlockView view{};
    if (g_dma.acquire_ready_block(view)) {
      *first_out = view.data[0];
      return true;
    }
  }
  return false;
}
