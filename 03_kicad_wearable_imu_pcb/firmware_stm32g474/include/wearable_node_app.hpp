#ifndef WEARABLE_NODE_APP_HPP
#define WEARABLE_NODE_APP_HPP

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "board_rev2_pins.hpp"
#include "edsp/biquad_cascade.hpp"
#include "edsp/dual_imu_kinematics.hpp"
#include "edsp/ring_buffer.hpp"
#include "icm42688p_driver.hpp"

/**
 * @file wearable_node_app.hpp
 * @brief Unified Rev 2.0 STM32G474 wearable acquisition firmware integrating
 *        Module 02 EDSP DSP/IMU kernels with Module 03 Rev 2.0 dual-IMU + AFE hardware.
 *
 * Pipeline:
 *   1. On-board ICM-42688-P (U4, SPI1 PA4..PA7, PB0 EXTI0 DRDY @ 1 kHz)
 *    + Off-board ICM-42688-P (J3, SPI2 PB12..PB15)
 *    -> 5:1 decimation to 200 Hz DualImuFrame -> edsp::DualImuKneeEstimator
 *    -> Lock-free SPSC edsp::RingBuffer<DualImuFrame, 32>
 *    -> edsp::ImuPacketParser::encode (58B CRC-16/CCITT) -> USART1 (PA9/PA10, J5)
 *    + PB9 Status Heartbeat LED (D4) toggle every 200 frames (1 Hz)
 *
 *   2. Analog Biosignal AFE (J4 -> 1.59 kHz RC AAF -> PA0 ADC1_IN1 @ 1 kHz DMA)
 *    -> edsp::PingPongDmaBuffer<uint16_t, 128> (HT/TC ISR zero-copy handoff)
 *    -> edsp::BiquadCascade<1> (50 Hz Notch, Q=20)
 *    -> edsp::BiquadCascade<2> (4th-order Butterworth sEMG BP 20-450 Hz)
 *    -> Block RMS envelope (mV)
 */

namespace wearable {

struct NodeDiagnostics {
  ImuStatus imu1_init_status{ImuStatus::NotInitialized};
  ImuStatus imu2_init_status{ImuStatus::NotInitialized};
  std::uint32_t drdy_isr_count{0U};
  std::uint32_t imu_frames_200hz{0U};
  std::uint32_t spi_read_errors{0U};
  std::uint32_t uart_packets_sent{0U};
  std::uint32_t uart_tx_errors{0U};
  std::uint32_t bio_blocks_processed{0U};
  std::uint32_t led_toggles{0U};
  float last_bio_rms_mv{0.0f};
  float last_imu1_temp_c{25.0f};
  float last_imu2_temp_c{25.0f};
  edsp::DualImuKneeEstimator::KneeState knee{};
};

template <typename Imu1Spi, typename Imu2Spi, typename BoardHal>
class WearableNodeApp {
 public:
  static constexpr std::size_t kAdcHalfSamples = 128U;  // 128 ms @ 1 kHz per Ping/Pong half
  static constexpr std::size_t kImuQueueCapacity = 32U;
  static constexpr std::uint32_t kImuOdrHz = 1000U;
  static constexpr std::uint32_t kTelemetryDecimation = 5U;  // 1000 Hz / 5 = 200 Hz
  static constexpr float kTelemetryDtS = 0.005f;             // 200 Hz -> 5 ms
  static constexpr float kBioFsHz = 1000.0f;
  static constexpr std::uint32_t kHeartbeatFrames = 200U;    // 1 Hz LED toggle @ 200 Hz

  WearableNodeApp(Imu1Spi& spi1, Imu2Spi& spi2, BoardHal& hal) noexcept
      : imu1_(spi1, hal), imu2_(spi2, hal), hal_(hal) {}

  WearableNodeApp(const WearableNodeApp&) = delete;
  WearableNodeApp& operator=(const WearableNodeApp&) = delete;

  /**
   * @brief Initialize DSP filters, dual ICM-42688-P sensors, and knee kinematics estimator.
   * @return true iff BOTH IMU #1 (U4 on SPI1) and IMU #2 (J3 on SPI2) pass WHO_AM_I == 0x47.
   */
  bool init() noexcept {
    diag_ = NodeDiagnostics{};
    drdy_pending_.store(0U, std::memory_order_relaxed);
    decim_counter_ = 0U;
    seq_counter_ = 0U;

    adc_dma_.reset();
    imu_queue_.reset();

    // Design biosignal DSP chain: 50 Hz notch (Q=20) + 4th-order Butterworth BP (20-450 Hz)
    bio_notch_ = edsp::design_notch_2nd_order(kBioFsHz, 50.0f, 20.0f);
    bio_bp_ = edsp::design_butterworth_bandpass_4th_order(kBioFsHz, 20.0f, 450.0f);

    // Configure Dual-IMU sagittal knee flexion estimator for 200 Hz telemetry rate
    knee_.configure(kTelemetryDtS, 0.985f, 1.0f);
    knee_.reset();

    // Initialize on-board IMU #1 (U4, SPI1, EXTI0 DRDY enabled) and off-board IMU #2 (J3, SPI2)
    diag_.imu1_init_status = imu1_.init(true);
    diag_.imu2_init_status = imu2_.init(false);

    const bool ok =
        (diag_.imu1_init_status == ImuStatus::Ok) &&
        (diag_.imu2_init_status == ImuStatus::Ok);
    hal_.set_status_led(ok);
    return ok;
  }

  // ---- Hardware ISR entry points (safe to call from EXTI0 / DMA1_CH1 IRQs) ----

  /**
   * @brief Called from PB0 (EXTI0) rising-edge ISR when U4 ICM-42688-P asserts INT1 DRDY.
   */
  inline void on_imu1_drdy_isr() noexcept {
    drdy_pending_.fetch_add(1U, std::memory_order_release);
  }

  /**
   * @brief Called from ADC1 circular DMA Half-Transfer (HT) ISR (Ping half ready).
   */
  inline void on_adc_dma_half_transfer_isr() noexcept {
    adc_dma_.on_half_transfer_isr();
  }

  /**
   * @brief Called from ADC1 circular DMA Transfer-Complete (TC) ISR (Pong half ready).
   */
  inline void on_adc_dma_transfer_complete_isr() noexcept {
    adc_dma_.on_transfer_complete_isr();
  }

  /**
   * @brief Raw contiguous uint16_t DMA buffer pointer (256 samples = 2 x 128) for ADC1 DMA CMAR.
   */
  std::uint16_t* adc_dma_raw_buffer() noexcept {
    return adc_dma_.raw_dma_buffer();
  }

  // ---- Deterministic Main-Loop Polling Tasks (Zero Heap Allocation) ----

  /**
   * @brief Service pending IMU DRDY triggers: burst-read SPI1 (U4) & SPI2 (J3),
   *        decimate 1 kHz -> 200 Hz, update knee estimator, push into SPSC queue.
   * @return true if a new 200 Hz DualImuFrame was enqueued.
   */
  bool service_imu() noexcept {
    const std::uint32_t pending = drdy_pending_.exchange(0U, std::memory_order_acquire);
    if (pending == 0U) {
      return false;
    }
    diag_.drdy_isr_count += pending;

    Icm42688pSample s1{};
    Icm42688pSample s2{};
    const ImuStatus st1 = imu1_.read_burst(s1);
    const ImuStatus st2 = imu2_.read_burst(s2);
    if (st1 != ImuStatus::Ok || st2 != ImuStatus::Ok) {
      ++diag_.spi_read_errors;
      return false;
    }

    diag_.last_imu1_temp_c = s1.temp_c;
    diag_.last_imu2_temp_c = s2.temp_c;

    ++decim_counter_;
    if (decim_counter_ < kTelemetryDecimation) {
      return false;
    }
    decim_counter_ = 0U;

    edsp::DualImuFrame frame{};
    frame.timestamp_us = hal_.micros();
    frame.seq = seq_counter_++;
    frame.reserved = 0U;
    frame.thigh = s1.to_edsp_sample();
    frame.shank = s2.to_edsp_sample();

    diag_.knee = knee_.update(frame);
    ++diag_.imu_frames_200hz;
    (void)imu_queue_.push(frame);
    return true;
  }

  /**
   * @brief Drain queued 200 Hz DualImuFrames, encode 58B CRC-16 packets, transmit on USART1.
   * @return Number of 58-byte packets transmitted.
   */
  std::size_t service_telemetry() noexcept {
    std::size_t sent = 0U;
    edsp::DualImuFrame frame{};
    std::uint8_t packet[edsp::ImuPacketParser::kPacketSize]{};

    while (imu_queue_.pop(frame)) {
      edsp::ImuPacketParser::encode(frame, packet);
      if (hal_.uart_write(packet, edsp::ImuPacketParser::kPacketSize)) {
        ++diag_.uart_packets_sent;
        ++sent;
        if ((diag_.uart_packets_sent % kHeartbeatFrames) == 0U) {
          hal_.toggle_status_led();
          ++diag_.led_toggles;
        }
      } else {
        ++diag_.uart_tx_errors;
      }
    }
    return sent;
  }

  /**
   * @brief Process ready ADC1 Ping or Pong biosignal DMA half through 50 Hz Notch
   *        and 4th-order 20-450 Hz Butterworth sEMG bandpass filter.
   * @return true if a 128-sample block was processed.
   */
  bool service_biosignal_dma() noexcept {
    edsp::PingPongDmaBuffer<std::uint16_t, kAdcHalfSamples>::BlockView view{};
    if (!adc_dma_.acquire_ready_block(view)) {
      return false;
    }

    constexpr float kMidCode = 2048.0f;
    constexpr float kMvPerLsb =
        (board_rev2::kVddaVolts * 1000.0f) / static_cast<float>(board_rev2::kAdcFullScale);

    float sum_sq = 0.0f;
    for (std::size_t i = 0U; i < view.length; ++i) {
      // Convert 12-bit unipolar ADC code centered at VDDA/2 to signed millivolts
      const float mv = (static_cast<float>(view.data[i]) - kMidCode) * kMvPerLsb;
      const float notched = bio_notch_.process(mv);
      const float bandpassed = bio_bp_.process(notched);
      bio_filtered_blk_[i] = bandpassed;
      sum_sq += bandpassed * bandpassed;
    }

    diag_.last_bio_rms_mv = std::sqrt(sum_sq / static_cast<float>(view.length));
    ++diag_.bio_blocks_processed;
    return true;
  }

  /**
   * @brief Convenience single-step poll combining IMU, biosignal DMA, and UART telemetry.
   */
  void poll_once() noexcept {
    (void)service_imu();
    (void)service_biosignal_dma();
    (void)service_telemetry();
  }

  const NodeDiagnostics& diagnostics() const noexcept { return diag_; }
  const float* last_filtered_bio_block() const noexcept { return bio_filtered_blk_; }
  std::size_t adc_dma_overruns() const noexcept { return adc_dma_.overrun_count(); }
  std::size_t imu_queue_overruns() const noexcept { return imu_queue_.overrun_count(); }
  edsp::PingPongDmaBuffer<std::uint16_t, kAdcHalfSamples>& adc_dma_buffer() noexcept {
    return adc_dma_;
  }

 private:
  Icm42688pDriver<Imu1Spi, BoardHal> imu1_;
  Icm42688pDriver<Imu2Spi, BoardHal> imu2_;
  BoardHal& hal_;

  edsp::PingPongDmaBuffer<std::uint16_t, kAdcHalfSamples> adc_dma_{};
  edsp::RingBuffer<edsp::DualImuFrame, kImuQueueCapacity> imu_queue_{};
  edsp::BiquadCascade<1> bio_notch_{};
  edsp::BiquadCascade<2> bio_bp_{};
  edsp::DualImuKneeEstimator knee_{};

  float bio_filtered_blk_[kAdcHalfSamples]{};
  std::atomic<std::uint32_t> drdy_pending_{0U};
  std::uint32_t decim_counter_{0U};
  std::uint16_t seq_counter_{0U};
  NodeDiagnostics diag_{};
};

}  // namespace wearable

#endif  // WEARABLE_NODE_APP_HPP
