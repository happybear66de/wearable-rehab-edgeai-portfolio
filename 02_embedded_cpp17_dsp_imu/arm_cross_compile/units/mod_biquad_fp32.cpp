#include <cstddef>
#include "edsp/biquad_cascade.hpp"

namespace {
edsp::BiquadCascade<1> g_notch;
edsp::BiquadCascade<2> g_bp4;
edsp::BiquadCascade<2> g_lp4;
}

extern "C" void mod_biquad_fp32_init(float fs_hz) noexcept {
  g_notch = edsp::design_notch_2nd_order(fs_hz, 50.0f, 20.0f);
  g_bp4 = edsp::design_butterworth_bandpass_4th_order(fs_hz, 20.0f, 150.0f);
  g_lp4 = edsp::design_butterworth_lowpass_4th_order(fs_hz, 100.0f);
}

extern "C" float mod_biquad_fp32_step(float x) noexcept {
  float y = g_notch.process(x);
  y = g_bp4.process(y);
  return g_lp4.process(y);
}

extern "C" void mod_biquad_fp32_block(const float* in, float* out, std::size_t n) noexcept {
  g_notch.process_block(in, out, n);
  g_bp4.process_block(out, out, n);
}
