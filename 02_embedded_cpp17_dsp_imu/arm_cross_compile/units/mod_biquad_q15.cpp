#include <cstddef>
#include <cstdint>
#include "edsp/biquad_cascade.hpp"

namespace {
edsp::BiquadCascadeQ15<2> g_bqc_q15;
}

extern "C" void mod_biquad_q15_init(const edsp::BiquadCoeffs* s0,
                                    const edsp::BiquadCoeffs* s1) noexcept {
  g_bqc_q15.set_section_from_float(0, *s0);
  g_bqc_q15.set_section_from_float(1, *s1);
  g_bqc_q15.reset();
}

extern "C" std::int16_t mod_biquad_q15_step(std::int16_t x) noexcept {
  return g_bqc_q15.process(x);
}

extern "C" void mod_biquad_q15_block(const std::int16_t* in,
                                     std::int16_t* out,
                                     std::size_t n) noexcept {
  g_bqc_q15.process_block(in, out, n);
}

extern "C" float mod_biquad_q15_float_roundtrip(float x) noexcept {
  const std::int16_t q = edsp::float_to_q15(x);
  return edsp::q15_to_float(g_bqc_q15.process(q));
}
