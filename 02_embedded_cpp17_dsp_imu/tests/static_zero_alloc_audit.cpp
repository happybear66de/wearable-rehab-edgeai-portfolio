// Translation unit strictly exercising every header in include/edsp/
// Compiled with: -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -c
// Verified via `nm -u` to prove ZERO linker references to heap allocators
// (malloc, calloc, realloc, free, operator new, operator delete) or C++ EH/RTTI.

#include <cstdint>

#include "edsp/biquad_cascade.hpp"
#include "edsp/dual_imu_kinematics.hpp"
#include "edsp/fir_filter.hpp"
#include "edsp/ring_buffer.hpp"

struct EdspPipelineContext {
  edsp::RingBuffer<float, 64> rb;
  edsp::PingPongDmaBuffer<float, 32> dma;
  edsp::BiquadCascade<1> notch;
  edsp::BiquadCascade<2> lp4;
  edsp::BiquadCascade<2> hp4;
  edsp::BiquadCascade<2> bp4;
  edsp::BiquadQ15 bq15;
  edsp::BiquadCascadeQ15<2> bqc15;
  edsp::FirFilter<65> fir65;
  edsp::ImuPacketParser parser;
  edsp::DualImuKneeEstimator knee;
};

extern "C" void edsp_static_audit_init(EdspPipelineContext* ctx) noexcept {
  ctx->rb.reset();
  ctx->dma.reset();
  ctx->notch = edsp::design_notch_2nd_order(1000.0f, 50.0f, 20.0f);
  ctx->lp4 = edsp::design_butterworth_lowpass_4th_order(1000.0f, 100.0f);
  ctx->hp4 = edsp::design_butterworth_highpass_4th_order(1000.0f, 20.0f);
  ctx->bp4 = edsp::design_butterworth_bandpass_4th_order(1000.0f, 20.0f, 150.0f);
  ctx->bq15.set_coeffs_from_float(ctx->lp4.section_coeffs(0));
  ctx->bqc15.set_section_from_float(0, ctx->lp4.section_coeffs(0));
  ctx->bqc15.set_section_from_float(1, ctx->lp4.section_coeffs(1));
  ctx->fir65 = edsp::design_lowpass_fir<65>(8000.0f, 700.0f);
  ctx->parser.reset();
  ctx->knee.configure(0.005f, 0.985f, 1.0f);
  ctx->knee.reset();
}

extern "C" float edsp_static_audit_step(EdspPipelineContext* ctx,
                                        float sample,
                                        std::uint8_t rx_byte) noexcept {
  ctx->rb.push(sample);
  float x = 0.0f;
  ctx->rb.pop(x);

  float y = ctx->notch.process(x);
  y = ctx->lp4.process(y);
  y = ctx->hp4.process(y);
  y = ctx->bp4.process(y);
  y = ctx->fir65.process(y);

  const std::int16_t q = ctx->bq15.process(edsp::float_to_q15(y));
  y += edsp::q15_to_float(ctx->bqc15.process(q));

  if (ctx->dma.dma_push_sample_sim(y)) {
    edsp::PingPongDmaBuffer<float, 32>::BlockView view{};
    if (ctx->dma.acquire_ready_block(view)) {
      y += view.data[0];
    }
  }

  edsp::DualImuFrame frame{};
  if (ctx->parser.feed_byte(rx_byte, frame)) {
    const auto st = ctx->knee.update(frame);
    y += st.knee_flexion_deg + st.knee_velocity_dps;
  }

  return y;
}
