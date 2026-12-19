/* Full bare-metal ARM Cortex-M4F / Cortex-M7 linked image exercising all EDSP modules.
 * Used to measure exact linked Flash (.text + .rodata) and SRAM (.data + .bss) bytes
 * and verify zero heap / exception / RTTI symbols across the entire linked ELF.
 */

#include <cstddef>
#include <cstdint>
#include "edsp/biquad_cascade.hpp"
#include "edsp/dual_imu_kinematics.hpp"

extern "C" {
void mod_rb_reset(void) noexcept;
bool mod_rb_push(float v) noexcept;
bool mod_rb_pop(float* out) noexcept;
std::size_t mod_rb_push_block(const float* src, std::size_t n) noexcept;
std::size_t mod_rb_pop_block(float* dst, std::size_t n) noexcept;

void mod_dma_reset(void) noexcept;
float* mod_dma_raw_ptr(void) noexcept;
void mod_dma_ht_isr(void) noexcept;
void mod_dma_tc_isr(void) noexcept;
bool mod_dma_consume(float* dst) noexcept;
bool mod_dma_sim_push(float sample, float* first_out) noexcept;

void mod_biquad_fp32_init(float fs_hz) noexcept;
float mod_biquad_fp32_step(float x) noexcept;
void mod_biquad_fp32_block(const float* in, float* out, std::size_t n) noexcept;

void mod_biquad_q15_init(const edsp::BiquadCoeffs* s0, const edsp::BiquadCoeffs* s1) noexcept;
std::int16_t mod_biquad_q15_step(std::int16_t x) noexcept;
void mod_biquad_q15_block(const std::int16_t* in, std::int16_t* out, std::size_t n) noexcept;
float mod_biquad_q15_float_roundtrip(float x) noexcept;

void mod_fir65_init(float fs_hz, float fc_hz) noexcept;
float mod_fir65_step(float x) noexcept;
void mod_fir65_block(const float* in, float* out, std::size_t n) noexcept;

void mod_imu_parser_reset(void) noexcept;
void mod_imu_encode(const edsp::DualImuFrame* frame, std::uint8_t* out58) noexcept;
bool mod_imu_feed_byte(std::uint8_t byte, edsp::DualImuFrame* out_frame) noexcept;
std::uint16_t mod_crc16(const std::uint8_t* data, std::size_t len) noexcept;

void mod_knee_init(float dt_s, float alpha, float ki_bias) noexcept;
float mod_knee_update(const edsp::DualImuFrame* frame, float* out_vel_dps) noexcept;
}

static volatile float g_sink_f32 = 0.0f;
static volatile std::uint16_t g_sink_u16 = 0U;
static float g_scratch_blk[128];
static std::int16_t g_q15_blk[32];

int main(void) {
  mod_rb_reset();
  mod_dma_reset();
  mod_biquad_fp32_init(1000.0f);

  const edsp::BiquadCoeffs q0 = edsp::compute_lowpass_section_coeffs(200.0f, 25.0f, 1.847759);
  const edsp::BiquadCoeffs q1 = edsp::compute_lowpass_section_coeffs(200.0f, 25.0f, 0.765367);
  mod_biquad_q15_init(&q0, &q1);

  mod_fir65_init(8000.0f, 700.0f);
  mod_imu_parser_reset();
  mod_knee_init(0.005f, 0.985f, 1.0f);

  edsp::DualImuFrame tx_frame{};
  tx_frame.timestamp_us = 5000U;
  tx_frame.seq = 1U;
  tx_frame.thigh.az = 1.0f;
  tx_frame.shank.az = 1.0f;

  std::uint8_t wire[edsp::ImuPacketParser::kPacketSize];
  mod_imu_encode(&tx_frame, wire);
  g_sink_u16 = mod_crc16(wire, edsp::ImuPacketParser::kPacketSize - 2U);

  edsp::DualImuFrame rx_frame{};
  float vel = 0.0f;
  for (std::size_t i = 0; i < edsp::ImuPacketParser::kPacketSize; ++i) {
    if (mod_imu_feed_byte(wire[i], &rx_frame)) {
      g_sink_f32 = mod_knee_update(&rx_frame, &vel) + vel;
    }
  }

  for (std::size_t n = 0; n < 128; ++n) {
    const float sample = 0.01f * static_cast<float>(n);
    (void)mod_rb_push(sample);
    float popped = 0.0f;
    (void)mod_rb_pop(&popped);
    float y = mod_biquad_fp32_step(popped);
    y = mod_fir65_step(y);
    y += mod_biquad_q15_float_roundtrip(y);
    float first_dma = 0.0f;
    if (mod_dma_sim_push(y, &first_dma)) {
      g_sink_f32 = first_dma;
    }
    g_scratch_blk[n] = y;
    if (n < 32) {
      g_q15_blk[n] = mod_biquad_q15_step(static_cast<std::int16_t>(n * 100));
    }
  }

  (void)mod_rb_push_block(g_scratch_blk, 32);
  (void)mod_rb_pop_block(g_scratch_blk, 32);
  mod_biquad_fp32_block(g_scratch_blk, g_scratch_blk, 32);
  mod_fir65_block(g_scratch_blk, g_scratch_blk, 32);
  mod_biquad_q15_block(g_q15_blk, g_q15_blk, 32);
  mod_dma_ht_isr();
  (void)mod_dma_consume(g_scratch_blk);
  mod_dma_tc_isr();
  g_sink_f32 += mod_dma_raw_ptr()[0];

  return 0;
}
