#ifndef EDSP_BIQUAD_CASCADE_HPP
#define EDSP_BIQUAD_CASCADE_HPP

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace edsp {

namespace detail {
constexpr double kPi = 3.14159265358979323846264338327950288;
}  // namespace detail

/**
 * @brief Normalized second-order IIR (biquad) transfer function coefficients.
 *
 * Uses the standard DSP textbook / SciPy SOS sign convention (a0 normalized to 1):
 *
 *           b0 + b1 * z^-1 + b2 * z^-2
 *   H(z) = ----------------------------
 *           1  + a1 * z^-1 + a2 * z^-2
 *
 * Note: CMSIS-DSP `arm_biquad_cascade_df2T_f32` negates a1 and a2 in its coefficient
 * array; here we keep textbook positive-denominator signs and explicitly subtract
 * a1*y and a2*y inside the recurrence.
 */
struct BiquadCoeffs {
  float b0{1.0f};
  float b1{0.0f};
  float b2{0.0f};
  float a1{0.0f};
  float a2{0.0f};
};

/**
 * @brief Single Direct Form II Transposed (DF2T) floating-point biquad section.
 *
 * DF2T is preferred over DF2 for single-precision FP32 because the numerator zeros
 * are applied prior to state feedback, avoiding large intermediate state gain in
 * high-Q resonant or narrowband notch sections.
 */
class BiquadSection {
 public:
  BiquadSection() noexcept = default;
  explicit BiquadSection(const BiquadCoeffs& coeffs) noexcept : coeffs_(coeffs) {}

  void set_coeffs(const BiquadCoeffs& coeffs) noexcept { coeffs_ = coeffs; }
  const BiquadCoeffs& coeffs() const noexcept { return coeffs_; }

  void reset() noexcept {
    s1_ = 0.0f;
    s2_ = 0.0f;
  }

  inline float process(float x) noexcept {
    const float y = coeffs_.b0 * x + s1_;
    s1_ = coeffs_.b1 * x - coeffs_.a1 * y + s2_;
    s2_ = coeffs_.b2 * x - coeffs_.a2 * y;
    return y;
  }

 private:
  BiquadCoeffs coeffs_{};
  float s1_{0.0f};
  float s2_{0.0f};
};

/**
 * @brief Zero-allocation cascade of compile-time fixed NumSections DF2T biquads.
 */
template <std::size_t NumSections>
class BiquadCascade {
  static_assert(NumSections >= 1, "BiquadCascade requires NumSections >= 1.");

 public:
  static constexpr std::size_t kNumSections = NumSections;

  BiquadCascade() noexcept = default;

  static constexpr std::size_t num_sections() noexcept { return kNumSections; }

  void set_section(std::size_t index, const BiquadCoeffs& coeffs) noexcept {
    if (index < kNumSections) {
      sections_[index].set_coeffs(coeffs);
    }
  }

  const BiquadCoeffs& section_coeffs(std::size_t index) const noexcept {
    return sections_[index].coeffs();
  }

  void reset() noexcept {
    for (std::size_t i = 0; i < kNumSections; ++i) {
      sections_[i].reset();
    }
  }

  inline float process(float x) noexcept {
    float val = x;
    for (std::size_t i = 0; i < kNumSections; ++i) {
      val = sections_[i].process(val);
    }
    return val;
  }

  /**
   * @brief Filter a contiguous block of samples (in-place `in == out` is safe).
   */
  void process_block(const float* in, float* out, std::size_t count) noexcept {
    if (in == nullptr || out == nullptr) {
      return;
    }
    for (std::size_t n = 0; n < count; ++n) {
      out[n] = process(in[n]);
    }
  }

 private:
  BiquadSection sections_[kNumSections]{};
};

// ============================================================================
// Bilinear-Transform IIR Filter Design Factories (Zero Heap Allocation)
// ============================================================================

/**
 * @brief Compute exact bilinear-transform 2nd-order IIR Notch biquad coefficients.
 *
 * Places conjugate zeros directly on the unit circle at +/- 2*pi*f0/fs, yielding
 * mathematically infinite attenuation at notch_freq_hz and unity gain at DC/Nyquist.
 */
inline BiquadCoeffs compute_notch_2nd_order_coeffs(float sample_rate_hz,
                                                   float notch_freq_hz,
                                                   float q_factor) noexcept {
  if (sample_rate_hz <= 0.0f || notch_freq_hz <= 0.0f ||
      notch_freq_hz >= 0.5f * sample_rate_hz || q_factor <= 0.0f) {
    return BiquadCoeffs{};
  }

  const double w0 = 2.0 * detail::kPi * static_cast<double>(notch_freq_hz) /
                    static_cast<double>(sample_rate_hz);
  const double cos_w0 = std::cos(w0);
  const double sin_w0 = std::sin(w0);
  const double alpha = sin_w0 / (2.0 * static_cast<double>(q_factor));
  const double a0 = 1.0 + alpha;

  BiquadCoeffs c{};
  c.b0 = static_cast<float>(1.0 / a0);
  c.b1 = static_cast<float>((-2.0 * cos_w0) / a0);
  c.b2 = static_cast<float>(1.0 / a0);
  c.a1 = static_cast<float>((-2.0 * cos_w0) / a0);
  c.a2 = static_cast<float>((1.0 - alpha) / a0);
  return c;
}

inline BiquadCascade<1> design_notch_2nd_order(float sample_rate_hz,
                                               float notch_freq_hz,
                                               float q_factor) noexcept {
  BiquadCascade<1> cascade;
  cascade.set_section(
      0, compute_notch_2nd_order_coeffs(sample_rate_hz, notch_freq_hz, q_factor));
  return cascade;
}

/**
 * @brief Compute a single pre-warped bilinear 2nd-order lowpass section with damping d = 1/Q.
 */
inline BiquadCoeffs compute_lowpass_section_coeffs(float sample_rate_hz,
                                                   float cutoff_hz,
                                                   double damping_d) noexcept {
  if (sample_rate_hz <= 0.0f || cutoff_hz <= 0.0f ||
      cutoff_hz >= 0.5f * sample_rate_hz || damping_d <= 0.0) {
    return BiquadCoeffs{};
  }

  const double k = std::tan(detail::kPi * static_cast<double>(cutoff_hz) /
                            static_cast<double>(sample_rate_hz));
  const double k2 = k * k;
  const double a0 = 1.0 + damping_d * k + k2;

  BiquadCoeffs c{};
  c.b0 = static_cast<float>(k2 / a0);
  c.b1 = static_cast<float>((2.0 * k2) / a0);
  c.b2 = static_cast<float>(k2 / a0);
  c.a1 = static_cast<float>((2.0 * (k2 - 1.0)) / a0);
  c.a2 = static_cast<float>((1.0 - damping_d * k + k2) / a0);
  return c;
}

/**
 * @brief Compute a single pre-warped bilinear 2nd-order highpass section with damping d = 1/Q.
 */
inline BiquadCoeffs compute_highpass_section_coeffs(float sample_rate_hz,
                                                    float cutoff_hz,
                                                    double damping_d) noexcept {
  if (sample_rate_hz <= 0.0f || cutoff_hz <= 0.0f ||
      cutoff_hz >= 0.5f * sample_rate_hz || damping_d <= 0.0) {
    return BiquadCoeffs{};
  }

  const double k = std::tan(detail::kPi * static_cast<double>(cutoff_hz) /
                            static_cast<double>(sample_rate_hz));
  const double k2 = k * k;
  const double a0 = 1.0 + damping_d * k + k2;

  BiquadCoeffs c{};
  c.b0 = static_cast<float>(1.0 / a0);
  c.b1 = static_cast<float>(-2.0 / a0);
  c.b2 = static_cast<float>(1.0 / a0);
  c.a1 = static_cast<float>((2.0 * (k2 - 1.0)) / a0);
  c.a2 = static_cast<float>((1.0 - damping_d * k + k2) / a0);
  return c;
}

/**
 * @brief Design a 2nd-order Butterworth lowpass filter (damping = sqrt(2), Q = 0.7071).
 */
inline BiquadCascade<1> design_butterworth_lowpass_2nd_order(
    float sample_rate_hz, float cutoff_hz) noexcept {
  BiquadCascade<1> cascade;
  const double sqrt2 = 1.41421356237309504880;
  cascade.set_section(
      0, compute_lowpass_section_coeffs(sample_rate_hz, cutoff_hz, sqrt2));
  return cascade;
}

/**
 * @brief Design a 4th-order Butterworth lowpass filter (2 cascaded biquads).
 *
 * Sections are ordered lower-Q first (Q0 = 0.5412, d0 = 2*sin(3*pi/8)) followed by
 * higher-Q (Q1 = 1.3066, d1 = 2*sin(pi/8)) to minimize intermediate signal peaking.
 */
inline BiquadCascade<2> design_butterworth_lowpass_4th_order(
    float sample_rate_hz, float cutoff_hz) noexcept {
  BiquadCascade<2> cascade;
  const double d0 = 2.0 * std::sin(3.0 * detail::kPi / 8.0);  // ~1.847759 (Q=0.5412)
  const double d1 = 2.0 * std::sin(1.0 * detail::kPi / 8.0);  // ~0.765367 (Q=1.3066)
  cascade.set_section(
      0, compute_lowpass_section_coeffs(sample_rate_hz, cutoff_hz, d0));
  cascade.set_section(
      1, compute_lowpass_section_coeffs(sample_rate_hz, cutoff_hz, d1));
  return cascade;
}

/**
 * @brief Design a 4th-order Butterworth highpass filter (2 cascaded biquads).
 */
inline BiquadCascade<2> design_butterworth_highpass_4th_order(
    float sample_rate_hz, float cutoff_hz) noexcept {
  BiquadCascade<2> cascade;
  const double d0 = 2.0 * std::sin(3.0 * detail::kPi / 8.0);
  const double d1 = 2.0 * std::sin(1.0 * detail::kPi / 8.0);
  cascade.set_section(
      0, compute_highpass_section_coeffs(sample_rate_hz, cutoff_hz, d0));
  cascade.set_section(
      1, compute_highpass_section_coeffs(sample_rate_hz, cutoff_hz, d1));
  return cascade;
}

/**
 * @brief Design an exact 4th-order Butterworth bandpass filter (2 cascaded biquads).
 *
 * Transforms a 2nd-order analog Butterworth lowpass prototype via exact pre-warped
 * LP-to-BP mapping p = (s^2 + Omega0^2) / (B * s), then maps all four stable s-plane
 * poles to the z-plane via bilinear transform z = (1 + s) / (1 - s).
 * Guarantees 0.0 dB gain at geometric center frequency and -3.01 dB at both edges.
 */
inline BiquadCascade<2> design_butterworth_bandpass_4th_order(
    float sample_rate_hz, float low_hz, float high_hz) noexcept {
  BiquadCascade<2> cascade;
  if (sample_rate_hz <= 0.0f || low_hz <= 0.0f || high_hz <= low_hz ||
      high_hz >= 0.5f * sample_rate_hz) {
    return cascade;
  }

  const double fs = static_cast<double>(sample_rate_hz);
  const double w1 = std::tan(detail::kPi * static_cast<double>(low_hz) / fs);
  const double w2 = std::tan(detail::kPi * static_cast<double>(high_hz) / fs);
  const double bw = w2 - w1;
  const double w0_sq = w1 * w2;
  const double w0 = std::sqrt(w0_sq);

  // 2nd-order Butterworth LP prototype upper half-plane pole: p0 = (-1 + j) / sqrt(2)
  const double inv_sqrt2 = 0.70710678118654752440;
  const std::complex<double> p0(-inv_sqrt2, inv_sqrt2);

  // Solve s^2 - (bw * p0) * s + w0^2 = 0 -> two distinct s-plane poles (their
  // complex conjugates come from p0*, giving 4 poles / 2 conjugate biquad pairs).
  const std::complex<double> bp = bw * p0;
  const std::complex<double> disc = std::sqrt(bp * bp - 4.0 * w0_sq);
  const std::complex<double> s_a = 0.5 * (bp + disc);
  const std::complex<double> s_b = 0.5 * (bp - disc);

  // Bilinear transform: z = (1 + s) / (1 - s)
  const std::complex<double> one(1.0, 0.0);
  std::complex<double> z_poles[2] = {
      (one + s_a) / (one - s_a),
      (one + s_b) / (one - s_b),
  };

  // Order lower pole radius (lower Q) first for better intermediate dynamic range.
  if (std::abs(z_poles[0]) > std::abs(z_poles[1])) {
    const std::complex<double> tmp = z_poles[0];
    z_poles[0] = z_poles[1];
    z_poles[1] = tmp;
  }

  // Digital geometric center frequency where analog prototype p = 0 (gain = 1).
  const double omega_c = 2.0 * std::atan(w0);
  const std::complex<double> z_c_inv(std::cos(omega_c), -std::sin(omega_c));
  const std::complex<double> z_c_inv2 = z_c_inv * z_c_inv;

  for (std::size_t i = 0; i < 2; ++i) {
    const double a1 = -2.0 * z_poles[i].real();
    const double a2 = std::norm(z_poles[i]);  // |z_k|^2

    // Each bandpass section carries one zero at DC (z = +1) and one at Nyquist (z = -1):
    // numerator = g * (1 - z^-2). Normalize each section to unity gain at omega_c.
    const std::complex<double> num = one - z_c_inv2;
    const std::complex<double> den = one + a1 * z_c_inv + a2 * z_c_inv2;
    const double gain = std::abs(den) / std::abs(num);

    BiquadCoeffs c{};
    c.b0 = static_cast<float>(gain);
    c.b1 = 0.0f;
    c.b2 = static_cast<float>(-gain);
    c.a1 = static_cast<float>(a1);
    c.a2 = static_cast<float>(a2);
    cascade.set_section(i, c);
  }

  return cascade;
}

// ============================================================================
// Fixed-Point Q15 Saturating Biquad (Cortex-M / CMSIS-DSP Q15 Style)
// ============================================================================

/**
 * @brief Saturate signed 32-bit value to Q15 range [-32768, 32767] (Cortex-M __SSAT16).
 */
inline std::int16_t saturate_q15(std::int32_t value) noexcept {
  if (value > 32767) {
    return 32767;
  }
  if (value < -32768) {
    return -32768;
  }
  return static_cast<std::int16_t>(value);
}

/**
 * @brief Convert normalized float in [-1.0, +1.0) to Q15 int16_t with rounding & saturation.
 */
inline std::int16_t float_to_q15(float x) noexcept {
  const double scaled = static_cast<double>(x) * 32768.0;
  const double rounded = (scaled >= 0.0) ? (scaled + 0.5) : (scaled - 0.5);
  if (rounded >= 32767.0) {
    return 32767;
  }
  if (rounded <= -32768.0) {
    return -32768;
  }
  return static_cast<std::int16_t>(rounded);
}

/**
 * @brief Convert Q15 int16_t sample back to normalized float in [-1.0, +0.9999695].
 */
inline float q15_to_float(std::int16_t x) noexcept {
  return static_cast<float>(x) / 32768.0f;
}

/**
 * @brief Fixed-point Q15 biquad coefficients with CMSIS-DSP style power-of-two post_shift.
 *
 * Floating-point coefficients are down-scaled by 2^(-post_shift) so every coefficient
 * fits strictly within [-1.0, +1.0) Q15. During MAC accumulation, the output is shifted
 * right by (15 - post_shift) bits with rounding and saturated back to int16_t.
 */
struct BiquadCoeffsQ15 {
  std::int16_t b0{16384};
  std::int16_t b1{0};
  std::int16_t b2{0};
  std::int16_t a1{0};
  std::int16_t a2{0};
  std::uint8_t post_shift{1};  // Typical value = 1 (Q14 coeffs) since |a1|,|b1| < 2
};

inline BiquadCoeffsQ15 quantize_biquad_to_q15(const BiquadCoeffs& c) noexcept {
  auto abs_d = [](float v) -> double { return std::fabs(static_cast<double>(v)); };
  double max_c = abs_d(c.b0);
  if (abs_d(c.b1) > max_c) max_c = abs_d(c.b1);
  if (abs_d(c.b2) > max_c) max_c = abs_d(c.b2);
  if (abs_d(c.a1) > max_c) max_c = abs_d(c.a1);
  if (abs_d(c.a2) > max_c) max_c = abs_d(c.a2);

  std::uint8_t shift = 0;
  while (shift < 7 && (max_c / static_cast<double>(1U << shift)) >= 0.9999) {
    ++shift;
  }

  const double scale = 32768.0 / static_cast<double>(1U << shift);
  auto quant = [scale](float v) -> std::int16_t {
    const double scaled = static_cast<double>(v) * scale;
    const double rounded = (scaled >= 0.0) ? (scaled + 0.5) : (scaled - 0.5);
    if (rounded >= 32767.0) return 32767;
    if (rounded <= -32768.0) return -32768;
    return static_cast<std::int16_t>(rounded);
  };

  BiquadCoeffsQ15 q{};
  q.b0 = quant(c.b0);
  q.b1 = quant(c.b1);
  q.b2 = quant(c.b2);
  q.a1 = quant(c.a1);
  q.a2 = quant(c.a2);
  q.post_shift = shift;
  return q;
}

/**
 * @brief Fixed-point Q15 Direct Form I biquad section (CMSIS-DSP Q15 style).
 *
 * Uses Direct Form I (DF1) with wide accumulator + rounding + Q15 saturation, matching
 * CMSIS-DSP `arm_biquad_cascade_df1_q15`: DF1 avoids internal node overflow before
 * output saturation, making it far safer than DF2 for fixed-point MCU implementations.
 */
class BiquadQ15 {
 public:
  BiquadQ15() noexcept = default;
  explicit BiquadQ15(const BiquadCoeffsQ15& coeffs) noexcept : coeffs_(coeffs) {}
  explicit BiquadQ15(const BiquadCoeffs& float_coeffs) noexcept
      : coeffs_(quantize_biquad_to_q15(float_coeffs)) {}

  void set_coeffs(const BiquadCoeffsQ15& coeffs) noexcept { coeffs_ = coeffs; }
  void set_coeffs_from_float(const BiquadCoeffs& float_coeffs) noexcept {
    coeffs_ = quantize_biquad_to_q15(float_coeffs);
  }
  const BiquadCoeffsQ15& coeffs() const noexcept { return coeffs_; }

  void reset() noexcept {
    x1_ = 0;
    x2_ = 0;
    y1_ = 0;
    y2_ = 0;
  }

  inline std::int16_t process(std::int16_t x) noexcept {
    // 16x16 -> 32-bit products accumulated in 64-bit register (prevents signed
    // 32-bit intermediate overflow, mirroring CMSIS-DSP q63_t MAC register).
    std::int64_t acc = 0;
    acc += static_cast<std::int64_t>(static_cast<std::int32_t>(coeffs_.b0) *
                                     static_cast<std::int32_t>(x));
    acc += static_cast<std::int64_t>(static_cast<std::int32_t>(coeffs_.b1) *
                                     static_cast<std::int32_t>(x1_));
    acc += static_cast<std::int64_t>(static_cast<std::int32_t>(coeffs_.b2) *
                                     static_cast<std::int32_t>(x2_));
    acc -= static_cast<std::int64_t>(static_cast<std::int32_t>(coeffs_.a1) *
                                     static_cast<std::int32_t>(y1_));
    acc -= static_cast<std::int64_t>(static_cast<std::int32_t>(coeffs_.a2) *
                                     static_cast<std::int32_t>(y2_));

    const std::uint8_t rshift =
        (coeffs_.post_shift < 15) ? static_cast<std::uint8_t>(15 - coeffs_.post_shift)
                                  : static_cast<std::uint8_t>(0);

    // Symmetric round-to-nearest using non-negative bit-shifts (portable C++17, no sdiv).
    std::int64_t scaled = acc;
    if (rshift > 0) {
      const std::int64_t half = static_cast<std::int64_t>(1) << (rshift - 1);
      if (acc >= 0) {
        scaled = (acc + half) >> rshift;
      } else {
        scaled = -(((-acc) + half) >> rshift);
      }
    }

    // Clamp safely to int32_t before Q15 saturation.
    if (scaled > 32767) {
      scaled = 32767;
    } else if (scaled < -32768) {
      scaled = -32768;
    }
    const std::int16_t y = saturate_q15(static_cast<std::int32_t>(scaled));

    x2_ = x1_;
    x1_ = x;
    y2_ = y1_;
    y1_ = y;
    return y;
  }

  void process_block(const std::int16_t* in,
                     std::int16_t* out,
                     std::size_t count) noexcept {
    if (in == nullptr || out == nullptr) {
      return;
    }
    for (std::size_t n = 0; n < count; ++n) {
      out[n] = process(in[n]);
    }
  }

 private:
  BiquadCoeffsQ15 coeffs_{};
  std::int16_t x1_{0};
  std::int16_t x2_{0};
  std::int16_t y1_{0};
  std::int16_t y2_{0};
};

/**
 * @brief Fixed-point Q15 cascaded biquad filter (zero heap allocation).
 */
template <std::size_t NumSections>
class BiquadCascadeQ15 {
  static_assert(NumSections >= 1, "BiquadCascadeQ15 requires NumSections >= 1.");

 public:
  static constexpr std::size_t kNumSections = NumSections;

  BiquadCascadeQ15() noexcept = default;

  void set_section(std::size_t index, const BiquadCoeffsQ15& coeffs) noexcept {
    if (index < kNumSections) {
      sections_[index].set_coeffs(coeffs);
    }
  }

  void set_section_from_float(std::size_t index, const BiquadCoeffs& coeffs) noexcept {
    if (index < kNumSections) {
      sections_[index].set_coeffs_from_float(coeffs);
    }
  }

  void reset() noexcept {
    for (std::size_t i = 0; i < kNumSections; ++i) {
      sections_[i].reset();
    }
  }

  inline std::int16_t process(std::int16_t x) noexcept {
    std::int16_t val = x;
    for (std::size_t i = 0; i < kNumSections; ++i) {
      val = sections_[i].process(val);
    }
    return val;
  }

  void process_block(const std::int16_t* in,
                     std::int16_t* out,
                     std::size_t count) noexcept {
    if (in == nullptr || out == nullptr) {
      return;
    }
    for (std::size_t n = 0; n < count; ++n) {
      out[n] = process(in[n]);
    }
  }

 private:
  BiquadQ15 sections_[kNumSections]{};
};

}  // namespace edsp

#endif  // EDSP_BIQUAD_CASCADE_HPP
