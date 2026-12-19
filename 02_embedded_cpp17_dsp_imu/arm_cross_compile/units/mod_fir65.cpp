#include <cstddef>
#include "edsp/fir_filter.hpp"

namespace {
edsp::FirFilter<65> g_fir65;
}

extern "C" void mod_fir65_init(float fs_hz, float fc_hz) noexcept {
  g_fir65 = edsp::design_lowpass_fir<65>(fs_hz, fc_hz, edsp::FirWindow::BlackmanHarris);
}

extern "C" float mod_fir65_step(float x) noexcept {
  return g_fir65.process(x);
}

extern "C" void mod_fir65_block(const float* in, float* out, std::size_t n) noexcept {
  g_fir65.process_block(in, out, n);
}
