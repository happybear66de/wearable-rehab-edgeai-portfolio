#include <cstddef>
#include <cstdint>
#include "edsp/ring_buffer.hpp"

namespace {
edsp::RingBuffer<float, 256> g_rb;
}

extern "C" void mod_rb_reset(void) noexcept {
  g_rb.reset();
}

extern "C" bool mod_rb_push(float v) noexcept {
  return g_rb.push(v);
}

extern "C" bool mod_rb_pop(float* out) noexcept {
  return g_rb.pop(*out);
}

extern "C" std::size_t mod_rb_push_block(const float* src, std::size_t n) noexcept {
  return g_rb.push_block(src, n);
}

extern "C" std::size_t mod_rb_pop_block(float* dst, std::size_t n) noexcept {
  return g_rb.pop_block(dst, n);
}
