#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "edsp/biquad_cascade.hpp"
#include "edsp/dual_imu_kinematics.hpp"
#include "edsp/ring_buffer.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

// Deterministic xorshift32 PRNG + Box-Muller Gaussian (zero heap, reproducible).
struct DeterministicRng {
  std::uint32_t state{0x12345678U};

  float uniform01() noexcept {
    std::uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return static_cast<float>((x & 0x00FFFFFFU) + 1U) / 16777217.0f;
  }

  float gaussian(float stddev) noexcept {
    const float u1 = uniform01();
    const float u2 = uniform01();
    const float mag = std::sqrt(-2.0f * std::log(u1));
    return stddev * mag * std::cos(static_cast<float>(2.0 * kPi) * u2);
  }
};

// Prevent compiler from eliminating benchmarked DSP computations.
inline void do_not_optimize_sink(float v) noexcept {
  volatile float sink = v;
  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  const char* csv_path = nullptr;
  int duration_sec = 10;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--csv") == 0 && (i + 1) < argc) {
      csv_path = argv[++i];
    } else if (std::strcmp(argv[i], "--seconds") == 0 && (i + 1) < argc) {
      duration_sec = std::atoi(argv[++i]);
      if (duration_sec < 1) duration_sec = 1;
      if (duration_sec > 120) duration_sec = 120;
    }
  }

  constexpr float kBioFs = 1000.0f;
  constexpr float kImuFs = 200.0f;
  constexpr float kImuDt = 1.0f / kImuFs;
  constexpr std::size_t kBioHalfSize = 128;
  constexpr int kBioPerImu = 5;  // 1000 Hz / 200 Hz

  const std::size_t total_bio_samples =
      static_cast<std::size_t>(duration_sec) * 1000U;
  // Round to exact multiple of kBioHalfSize so final DMA block flushes cleanly.
  const std::size_t aligned_bio_samples =
      ((total_bio_samples + kBioHalfSize - 1) / kBioHalfSize) * kBioHalfSize;

  edsp::PingPongDmaBuffer<float, kBioHalfSize> bio_dma;
  auto notch_50hz = edsp::design_notch_2nd_order(kBioFs, 50.0f, 20.0f);
  auto emg_bp = edsp::design_butterworth_bandpass_4th_order(kBioFs, 20.0f, 150.0f);

  edsp::ImuPacketParser imu_parser;
  edsp::DualImuKneeEstimator knee_estimator(kImuDt, 0.985f, 1.0f);

  FILE* csv_file = nullptr;
  bool close_csv = false;
  if (csv_path != nullptr) {
    if (std::strcmp(csv_path, "-") == 0) {
      csv_file = stdout;
    } else {
      csv_file = std::fopen(csv_path, "w");
      if (csv_file == nullptr) {
        std::fprintf(stderr, "Error: failed to open CSV output path: %s\n",
                     csv_path);
        return 1;
      }
      close_csv = true;
    }
    std::fprintf(csv_file,
                 "time_s,raw_bio,filtered_bio,true_knee_deg,est_knee_deg,"
                 "est_knee_vel_dps,packet_crc_ok\n");
  }

  DeterministicRng rng{0xA5A5F00DU};

  // Fixed stack buffers for per-DMA-block processing & synchronized telemetry export.
  float block_raw[kBioHalfSize]{};
  float block_filt[kBioHalfSize]{};
  std::uint8_t packet_buf[edsp::ImuPacketParser::kPacketSize]{};

  double bio_dsp_ns_total = 0.0;
  double imu_dsp_ns_total = 0.0;
  std::size_t bio_processed = 0;
  std::size_t imu_frames_sent = 0;
  std::size_t imu_corrupted_injected = 0;
  std::size_t imu_valid_frames = 0;

  double sq_err_sum = 0.0;
  std::size_t sq_err_count = 0;

  double raw_50hz_re = 0.0, raw_50hz_im = 0.0;
  double filt_50hz_re = 0.0, filt_50hz_im = 0.0;
  std::size_t dft_samples = 0;

  float latest_est_knee = 0.0f;
  float latest_est_vel = 0.0f;
  std::uint16_t seq = 0;

  // True squat motion parameters: 0.25 Hz squat cycle (4 s per rep), 0..90 deg flexion.
  constexpr double kSquatFreqHz = 0.25;
  constexpr double kThighMaxDeg = -65.0;
  constexpr double kShankMaxDeg = 25.0;
  constexpr float kThighGyroBias = 1.5f;   // deg/s uncalibrated DC bias
  constexpr float kShankGyroBias = -1.2f;  // deg/s uncalibrated DC bias

  for (std::size_t n = 0; n < aligned_bio_samples; ++n) {
    const double t = static_cast<double>(n) / static_cast<double>(kBioFs);

    // Squat activation envelope: 0..1 smooth raised-cosine
    const double phase = 0.5 * (1.0 - std::cos(2.0 * kPi * kSquatFreqHz * t));

    // Synthetic sEMG burst (65 Hz + 105 Hz modulated by squat effort)
    // corrupted by 0.80 V 50 Hz mains hum, DC wander, and 350 Hz switching noise.
    const double clean_emg =
        (0.05 + 0.35 * phase) *
        (0.6 * std::sin(2.0 * kPi * 65.0 * t) +
         0.4 * std::sin(2.0 * kPi * 105.0 * t));
    const double mains_50hz = 0.80 * std::sin(2.0 * kPi * 50.0 * t);
    const double dc_wander = 0.50 + 0.25 * std::sin(2.0 * kPi * 0.20 * t);
    const double hf_noise = 0.25 * std::sin(2.0 * kPi * 350.0 * t);
    const float raw_bio =
        static_cast<float>(clean_emg + mains_50hz + dc_wander + hf_noise);

    const bool dma_irq = bio_dma.dma_push_sample_sim(raw_bio);
    if (dma_irq) {
      edsp::PingPongDmaBuffer<float, kBioHalfSize>::BlockView view{};
      if (bio_dma.acquire_ready_block(view)) {
        std::memcpy(block_raw, view.data, sizeof(block_raw));

        const auto t0 = std::chrono::steady_clock::now();
        notch_50hz.process_block(block_raw, block_filt, kBioHalfSize);
        emg_bp.process_block(block_filt, block_filt, kBioHalfSize);
        const auto t1 = std::chrono::steady_clock::now();

        bio_dsp_ns_total += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                .count());
        do_not_optimize_sink(block_filt[kBioHalfSize - 1]);

        const std::size_t block_start_n = n + 1 - kBioHalfSize;
        for (std::size_t k = 0; k < kBioHalfSize; ++k) {
          const std::size_t sample_idx = block_start_n + k;
          const double ts =
              static_cast<double>(sample_idx) / static_cast<double>(kBioFs);

          // Discard first 2 seconds for steady-state 50 Hz DFT attenuation check.
          if (sample_idx >= 2000U) {
            const double w50 = 2.0 * kPi * 50.0 * ts;
            const double c = std::cos(w50);
            const double s = std::sin(w50);
            raw_50hz_re += static_cast<double>(block_raw[k]) * c;
            raw_50hz_im -= static_cast<double>(block_raw[k]) * s;
            filt_50hz_re += static_cast<double>(block_filt[k]) * c;
            filt_50hz_im -= static_cast<double>(block_filt[k]) * s;
            ++dft_samples;
          }

          // Run 200 Hz dual-IMU frame ingestion on every 5th biosignal sample.
          if ((sample_idx % kBioPerImu) == 0) {
            const double p =
                0.5 * (1.0 - std::cos(2.0 * kPi * kSquatFreqHz * ts));
            const double dp_dt =
                0.5 * (2.0 * kPi * kSquatFreqHz) *
                std::sin(2.0 * kPi * kSquatFreqHz * ts);

            const double sway_deg = 4.0 * std::sin(2.0 * kPi * 0.15 * ts);
            const double sway_vel =
                4.0 * (2.0 * kPi * 0.15) * std::cos(2.0 * kPi * 0.15 * ts);

            const double thigh_deg = kThighMaxDeg * p + sway_deg;
            const double shank_deg = kShankMaxDeg * p + sway_deg;
            const double thigh_vel = kThighMaxDeg * dp_dt + sway_vel;
            const double shank_vel = kShankMaxDeg * dp_dt + sway_vel;
            const double true_knee = shank_deg - thigh_deg;

            const double thigh_rad = thigh_deg * (kPi / 180.0);
            const double shank_rad = shank_deg * (kPi / 180.0);

            edsp::DualImuFrame tx_frame{};
            tx_frame.seq = seq++;
            tx_frame.timestamp_us =
                static_cast<std::uint32_t>(sample_idx * 1000U);

            tx_frame.thigh.ax =
                static_cast<float>(-std::sin(thigh_rad)) + rng.gaussian(0.10f);
            tx_frame.thigh.ay = rng.gaussian(0.05f);
            tx_frame.thigh.az =
                static_cast<float>(std::cos(thigh_rad)) + rng.gaussian(0.10f);
            tx_frame.thigh.gx = rng.gaussian(0.4f);
            tx_frame.thigh.gy =
                static_cast<float>(thigh_vel) + kThighGyroBias + rng.gaussian(0.5f);
            tx_frame.thigh.gz = rng.gaussian(0.4f);

            tx_frame.shank.ax =
                static_cast<float>(-std::sin(shank_rad)) + rng.gaussian(0.10f);
            tx_frame.shank.ay = rng.gaussian(0.05f);
            tx_frame.shank.az =
                static_cast<float>(std::cos(shank_rad)) + rng.gaussian(0.10f);
            tx_frame.shank.gx = rng.gaussian(0.4f);
            tx_frame.shank.gy =
                static_cast<float>(shank_vel) + kShankGyroBias + rng.gaussian(0.5f);
            tx_frame.shank.gz = rng.gaussian(0.4f);

            edsp::ImuPacketParser::encode(tx_frame, packet_buf);
            ++imu_frames_sent;

            // Inject 1% realistic UART bit-flip corruption to verify live CRC rejection.
            if ((imu_frames_sent % 100U) == 0U) {
              packet_buf[20] ^= 0x04U;
              ++imu_corrupted_injected;
            }

            edsp::DualImuFrame rx_frame{};
            bool crc_ok = false;

            const auto i0 = std::chrono::steady_clock::now();
            for (std::size_t b = 0; b < edsp::ImuPacketParser::kPacketSize; ++b) {
              if (imu_parser.feed_byte(packet_buf[b], rx_frame)) {
                crc_ok = true;
              }
            }
            if (crc_ok) {
              const auto knee = knee_estimator.update(rx_frame);
              latest_est_knee = knee.knee_flexion_deg;
              latest_est_vel = knee.knee_velocity_dps;
              ++imu_valid_frames;
              // Evaluate steady-state error after initial 2s bias convergence window.
              if (ts >= 2.0) {
                const double err =
                    static_cast<double>(latest_est_knee) - true_knee;
                sq_err_sum += err * err;
                ++sq_err_count;
              }
            }
            const auto i1 = std::chrono::steady_clock::now();
            imu_dsp_ns_total += static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(i1 - i0)
                    .count());
            do_not_optimize_sink(latest_est_knee);

            if (csv_file != nullptr) {
              std::fprintf(csv_file, "%.4f,%.6f,%.6f,%.4f,%.4f,%.4f,%d\n",
                           ts, static_cast<double>(block_raw[k]),
                           static_cast<double>(block_filt[k]), true_knee,
                           static_cast<double>(latest_est_knee),
                           static_cast<double>(latest_est_vel),
                           crc_ok ? 1 : 0);
            }
          }
        }
        bio_processed += kBioHalfSize;
      }
    }
  }

  if (close_csv && csv_file != nullptr) {
    std::fclose(csv_file);
  }

  const double raw_50hz_mag =
      std::sqrt(raw_50hz_re * raw_50hz_re + raw_50hz_im * raw_50hz_im);
  const double filt_50hz_mag =
      std::sqrt(filt_50hz_re * filt_50hz_re + filt_50hz_im * filt_50hz_im);
  const double notch_50hz_atten_db =
      (dft_samples > 0 && filt_50hz_mag > 1e-12)
          ? (20.0 * std::log10(raw_50hz_mag / filt_50hz_mag))
          : 0.0;

  const double bio_ns_per_sample =
      bio_dsp_ns_total / static_cast<double>(bio_processed);
  const double bio_msps = 1000.0 / bio_ns_per_sample;

  const double imu_ns_per_frame =
      imu_dsp_ns_total / static_cast<double>(imu_frames_sent);
  const double imu_mfps = 1000.0 / imu_ns_per_frame;

  const double knee_rmse_deg =
      (sq_err_count > 0) ? std::sqrt(sq_err_sum / static_cast<double>(sq_err_count))
                         : 0.0;

  FILE* report = (csv_path != nullptr && std::strcmp(csv_path, "-") == 0)
                     ? stderr
                     : stdout;
  std::fprintf(report, "=== EDSP Real-Time Stream Demo Summary ===\n");
  std::fprintf(report,
               "Biosignal Pipeline : PingPongDmaBuffer<128> -> 50Hz Notch -> "
               "4th-Order Butterworth BP (20-150 Hz)\n");
  std::fprintf(report, "  Samples Processed: %zu (HT ISRs: %zu, TC ISRs: %zu, Overruns: %zu)\n",
               bio_processed, bio_dma.ht_isr_count(), bio_dma.tc_isr_count(),
               bio_dma.overrun_count());
  std::fprintf(report, "  50 Hz Rejection  : %.2f dB (steady-state DFT ratio)\n",
               notch_50hz_atten_db);
  std::fprintf(report, "  DSP Throughput   : %.2f ns/sample (%.2f M samples/sec)\n",
               bio_ns_per_sample, bio_msps);
  std::fprintf(report, "\nDual-IMU Pipeline  : 58B Framed UART + CRC-16 -> DualImuKneeEstimator\n");
  std::fprintf(report,
               "  Packets Sent     : %zu | Valid: %zu | Corrupted Injected: %zu | "
               "CRC Rejected: %zu\n",
               imu_frames_sent, imu_valid_frames, imu_corrupted_injected,
               imu_parser.crc_error_count());
  std::fprintf(report, "  Knee Angle RMSE  : %.3f deg (0-90 deg squat, t >= 2s)\n",
               knee_rmse_deg);
  std::fprintf(report, "  Est. Gyro Biases : thigh=%.3f deg/s (true +1.500), "
                       "shank=%.3f deg/s (true -1.200)\n",
               static_cast<double>(knee_estimator.thigh_filter().gyro_bias_dps()),
               static_cast<double>(knee_estimator.shank_filter().gyro_bias_dps()));
  std::fprintf(report, "  Frame Throughput : %.2f ns/frame (%.2f M frames/sec)\n",
               imu_ns_per_frame, imu_mfps);
  if (csv_path != nullptr && std::strcmp(csv_path, "-") != 0) {
    std::fprintf(report, "  CSV Exported To  : %s\n", csv_path);
  }
  return 0;
}
