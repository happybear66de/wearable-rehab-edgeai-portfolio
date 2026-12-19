#ifndef EDSP_FIR_FILTER_HPP
#define EDSP_FIR_FILTER_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace edsp {

namespace fir_detail {
constexpr double kPi = 3.14159265358979323846264338327950288;

enum class WindowKind : std::uint8_t {
  Hamming = 0,
  Hann = 1,
  Blackman = 2,
  BlackmanHarris = 3
};

inline double compute_window(WindowKind kind,
                             std::size_t n,
                             std::size_t num_taps) noexcept {
  if (num_taps <= 1) {
    return 1.0;
  }
  const double phi =
      (2.0 * kPi * static_cast<double>(n)) / static_cast<double>(num_taps - 1);
  switch (kind) {
    case WindowKind::Hamming:
      return 0.54 - 0.46 * std::cos(phi);
    case WindowKind::Hann:
      return 0.50 - 0.50 * std::cos(phi);
    case WindowKind::Blackman:
      return 0.42 - 0.50 * std::cos(phi) + 0.08 * std::cos(2.0 * phi);
    case WindowKind::BlackmanHarris:
      return 0.35875 - 0.48829 * std::cos(phi) + 0.14128 * std::cos(2.0 * phi) -
             0.01168 * std::cos(3.0 * phi);
  }
  return 1.0;
}

inline double ideal_lowpass_sample(double fc_norm, double offset) noexcept {
  if (std::fabs(offset) < 1e-12) {
    return 2.0 * fc_norm;
  }
  return std::sin(2.0 * kPi * fc_norm * offset) / (kPi * offset);
}
}  // namespace fir_detail

using FirWindow = fir_detail::WindowKind;

/**
 * @brief Zero-allocation compile-time-sized FIR filter using a mirrored circular delay line.
 *
 * By mirroring each incoming sample at `delay_[pos]` and `delay_[pos + NumTaps]` while
 * stepping `pos` backward, the active delay window `delay_[pos .. pos + NumTaps - 1]`
 * is always contiguous in forward memory order. This eliminates branch/modulo wrap logic
 * inside the inner MAC loop and enables clean auto-vectorization (NEON / Cortex-M FPU).
 */
template <std::size_t NumTaps>
class FirFilter {
  static_assert(NumTaps >= 1, "FirFilter requires NumTaps >= 1.");

 public:
  static constexpr std::size_t kNumTaps = NumTaps;

  FirFilter() noexcept {
    coeffs_[0] = 1.0f;
    reset();
  }

  static constexpr std::size_t num_taps() noexcept { return kNumTaps; }

  void set_coeffs(const float (&coeffs)[kNumTaps]) noexcept {
    for (std::size_t i = 0; i < kNumTaps; ++i) {
      coeffs_[i] = coeffs[i];
    }
  }

  void set_coeff(std::size_t idx, float value) noexcept {
    if (idx < kNumTaps) {
      coeffs_[idx] = value;
    }
  }

  const float* coeffs() const noexcept { return coeffs_; }

  void reset() noexcept {
    for (std::size_t i = 0; i < 2 * kNumTaps; ++i) {
      delay_[i] = 0.0f;
    }
    write_pos_ = 0;
  }

  inline float process(float x) noexcept {
    write_pos_ = (write_pos_ == 0) ? (kNumTaps - 1) : (write_pos_ - 1);
    delay_[write_pos_] = x;
    delay_[write_pos_ + kNumTaps] = x;

    const float* const state = &delay_[write_pos_];
    const float* const h = coeffs_;

    float acc = 0.0f;
    for (std::size_t k = 0; k < kNumTaps; ++k) {
      acc += h[k] * state[k];
    }
    return acc;
  }

  void process_block(const float* in, float* out, std::size_t count) noexcept {
    if (in == nullptr || out == nullptr) {
      return;
    }
    for (std::size_t n = 0; n < count; ++n) {
      out[n] = process(in[n]);
    }
  }

 private:
  alignas(16) float coeffs_[kNumTaps]{};
  alignas(16) float delay_[2 * kNumTaps]{};
  std::size_t write_pos_{0};
};

/**
 * @brief Design a linear-phase windowed-sinc FIR lowpass filter (zero heap allocation).
 *
 * Example: NumTaps = 65, sample_rate_hz = 8000, cutoff_hz = 700, BlackmanHarris window
 * delivers sharp linear-phase transition and > 75 dB stopband attenuation at 1100 Hz
 * (matching STM32H723 audio/biosignal DSP requirements).
 */
template <std::size_t NumTaps>
inline FirFilter<NumTaps> design_lowpass_fir(
    float sample_rate_hz,
    float cutoff_hz,
    FirWindow window = FirWindow::BlackmanHarris) noexcept {
  FirFilter<NumTaps> fir;
  if (sample_rate_hz <= 0.0f || cutoff_hz <= 0.0f ||
      cutoff_hz >= 0.5f * sample_rate_hz) {
    return fir;
  }

  const double fc_norm =
      static_cast<double>(cutoff_hz) / static_cast<double>(sample_rate_hz);
  const double half_order = 0.5 * static_cast<double>(NumTaps - 1);

  double tmp[NumTaps]{};
  double sum = 0.0;
  for (std::size_t n = 0; n < NumTaps; ++n) {
    const double offset = static_cast<double>(n) - half_order;
    const double h = fir_detail::ideal_lowpass_sample(fc_norm, offset) *
                     fir_detail::compute_window(window, n, NumTaps);
    tmp[n] = h;
    sum += h;
  }

  const double inv_sum = (std::fabs(sum) > 1e-12) ? (1.0 / sum) : 1.0;
  for (std::size_t n = 0; n < NumTaps; ++n) {
    fir.set_coeff(n, static_cast<float>(tmp[n] * inv_sum));
  }
  return fir;
}

/**
 * @brief Design a linear-phase windowed-sinc FIR bandpass filter (zero heap allocation).
 */
template <std::size_t NumTaps>
inline FirFilter<NumTaps> design_bandpass_fir(
    float sample_rate_hz,
    float low_hz,
    float high_hz,
    FirWindow window = FirWindow::BlackmanHarris) noexcept {
  FirFilter<NumTaps> fir;
  if (sample_rate_hz <= 0.0f || low_hz <= 0.0f || high_hz <= low_hz ||
      high_hz >= 0.5f * sample_rate_hz) {
    return fir;
  }

  const double fs = static_cast<double>(sample_rate_hz);
  const double f_low = static_cast<double>(low_hz) / fs;
  const double f_high = static_cast<double>(high_hz) / fs;
  const double half_order = 0.5 * static_cast<double>(NumTaps - 1);

  double tmp[NumTaps]{};
  for (std::size_t n = 0; n < NumTaps; ++n) {
    const double offset = static_cast<double>(n) - half_order;
    const double h = (fir_detail::ideal_lowpass_sample(f_high, offset) -
                      fir_detail::ideal_lowpass_sample(f_low, offset)) *
                     fir_detail::compute_window(window, n, NumTaps);
    tmp[n] = h;
  }

  // Normalize to unity gain at center passband frequency f_mid = (low + high) / 2.
  const double w_mid = 2.0 * fir_detail::kPi * 0.5 * (f_low + f_high);
  double re = 0.0;
  double im = 0.0;
  for (std::size_t n = 0; n < NumTaps; ++n) {
    const double angle = w_mid * static_cast<double>(n);
    re += tmp[n] * std::cos(angle);
    im -= tmp[n] * std::sin(angle);
  }
  const double mag = std::sqrt(re * re + im * im);
  const double inv_mag = (mag > 1e-12) ? (1.0 / mag) : 1.0;

  for (std::size_t n = 0; n < NumTaps; ++n) {
    fir.set_coeff(n, static_cast<float>(tmp[n] * inv_mag));
  }
  return fir;
}

}  // namespace edsp

#endif  // EDSP_FIR_FILTER_HPP
