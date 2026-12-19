#ifndef EDSP_DUAL_IMU_KINEMATICS_HPP
#define EDSP_DUAL_IMU_KINEMATICS_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace edsp {

/**
 * @brief 6-axis IMU sample (accelerometer + gyroscope).
 *
 * Sagittal-plane wearable knee-brace mounting convention (upright standing = 0 deg):
 * - +Z: aligned with limb segment axis pointing upward (standing: az = +1g, ax = 0).
 * - +X: pointing anterior (forward).
 * - +Y: pointing lateral (right-hand rotation about +Y pitches +Z toward +X).
 *
 * Units:
 * - ax, ay, az: linear acceleration in g (or m/s^2; atan2(-ax, az) is scale-invariant).
 * - gx, gy, gz: angular rate in degrees per second (deg/s).
 */
struct ImuSample6Axis {
  float ax{0.0f};
  float ay{0.0f};
  float az{1.0f};
  float gx{0.0f};
  float gy{0.0f};
  float gz{0.0f};
};

/**
 * @brief Synchronized 12-channel dual-IMU frame (thigh + shank), zero implicit padding.
 */
struct DualImuFrame {
  std::uint32_t timestamp_us{0};
  std::uint16_t seq{0};
  std::uint16_t reserved{0};
  ImuSample6Axis thigh{};
  ImuSample6Axis shank{};
};

static_assert(std::is_trivially_copyable<ImuSample6Axis>::value,
              "ImuSample6Axis must be trivially copyable.");
static_assert(std::is_trivially_copyable<DualImuFrame>::value,
              "DualImuFrame must be trivially copyable.");
static_assert(sizeof(DualImuFrame) == 56,
              "DualImuFrame must have deterministic 56-byte zero-padding layout.");

// ============================================================================
// CRC-16/CCITT-FALSE (Poly 0x1021, Init 0xFFFF, Check("123456789") == 0x29B1)
// ============================================================================

namespace crc_detail {

struct Crc16Table {
  std::uint16_t entries[256]{};
};

constexpr Crc16Table make_crc16_ccitt_table() noexcept {
  Crc16Table t{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint16_t crc = static_cast<std::uint16_t>(i << 8);
    for (int bit = 0; bit < 8; ++bit) {
      if ((crc & 0x8000U) != 0U) {
        crc = static_cast<std::uint16_t>((crc << 1) ^ 0x1021U);
      } else {
        crc = static_cast<std::uint16_t>(crc << 1);
      }
    }
    t.entries[i] = crc;
  }
  return t;
}

inline constexpr Crc16Table kCrc16CcittTable = make_crc16_ccitt_table();

inline void write_u16_le(std::uint8_t* dst, std::uint16_t v) noexcept {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFU);
  dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
}

inline void write_u32_le(std::uint8_t* dst, std::uint32_t v) noexcept {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFU);
  dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
  dst[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFU);
  dst[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFU);
}

inline void write_f32_le(std::uint8_t* dst, float v) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  write_u32_le(dst, bits);
}

inline std::uint16_t read_u16_le(const std::uint8_t* src) noexcept {
  return static_cast<std::uint16_t>(static_cast<std::uint16_t>(src[0]) |
                                    (static_cast<std::uint16_t>(src[1]) << 8));
}

inline std::uint32_t read_u32_le(const std::uint8_t* src) noexcept {
  return static_cast<std::uint32_t>(src[0]) |
         (static_cast<std::uint32_t>(src[1]) << 8) |
         (static_cast<std::uint32_t>(src[2]) << 16) |
         (static_cast<std::uint32_t>(src[3]) << 24);
}

inline float read_f32_le(const std::uint8_t* src) noexcept {
  const std::uint32_t bits = read_u32_le(src);
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

}  // namespace crc_detail

/**
 * @brief Compute CRC-16/CCITT-FALSE checksum using a compile-time ROM lookup table.
 */
inline std::uint16_t crc16_ccitt(const std::uint8_t* data,
                                 std::size_t length) noexcept {
  std::uint16_t crc = 0xFFFFU;
  if (data == nullptr) {
    return crc;
  }
  for (std::size_t i = 0; i < length; ++i) {
    const std::uint8_t idx =
        static_cast<std::uint8_t>((crc >> 8) ^ static_cast<std::uint16_t>(data[i]));
    crc = static_cast<std::uint16_t>((crc << 8) ^
                                     crc_detail::kCrc16CcittTable.entries[idx]);
  }
  return crc;
}

// ============================================================================
// Binary Framed 12-Channel Dual-IMU Packet Encoder & Streaming Parser
// ============================================================================

/**
 * @brief Streaming byte-by-byte binary IMU packet parser with CRC-16 verification.
 *
 * Wire format (58 bytes total, little-endian):
 *   [0]      : 0xAA (Sync byte 0)
 *   [1]      : 0x55 (Sync byte 1)
 *   [2..3]   : uint16_t seq
 *   [4..7]   : uint32_t timestamp_us
 *   [8..31]  : Thigh 6-axis floats (ax, ay, az, gx, gy, gz)
 *   [32..55] : Shank 6-axis floats (ax, ay, az, gx, gy, gz)
 *   [56..57] : uint16_t CRC-16/CCITT-FALSE over bytes [0..55]
 */
class ImuPacketParser {
 public:
  static constexpr std::uint8_t kSync0 = 0xAAU;
  static constexpr std::uint8_t kSync1 = 0x55U;
  static constexpr std::size_t kHeaderSize = 2;
  static constexpr std::size_t kMetaSize = 6;     // seq (2) + timestamp_us (4)
  static constexpr std::size_t kPayloadSize = 48; // 12 * float32
  static constexpr std::size_t kCrcSize = 2;
  static constexpr std::size_t kPacketSize =
      kHeaderSize + kMetaSize + kPayloadSize + kCrcSize;  // 58 bytes

  ImuPacketParser() noexcept = default;

  /**
   * @brief Encode a DualImuFrame into a 58-byte framed binary packet with CRC-16.
   */
  static void encode(const DualImuFrame& frame,
                     std::uint8_t (&out_packet)[kPacketSize]) noexcept {
    out_packet[0] = kSync0;
    out_packet[1] = kSync1;
    crc_detail::write_u16_le(&out_packet[2], frame.seq);
    crc_detail::write_u32_le(&out_packet[4], frame.timestamp_us);

    const float channels[12] = {
        frame.thigh.ax, frame.thigh.ay, frame.thigh.az,
        frame.thigh.gx, frame.thigh.gy, frame.thigh.gz,
        frame.shank.ax, frame.shank.ay, frame.shank.az,
        frame.shank.gx, frame.shank.gy, frame.shank.gz,
    };
    for (std::size_t i = 0; i < 12; ++i) {
      crc_detail::write_f32_le(&out_packet[8 + i * 4], channels[i]);
    }

    const std::uint16_t crc = crc16_ccitt(out_packet, kPacketSize - kCrcSize);
    crc_detail::write_u16_le(&out_packet[kPacketSize - kCrcSize], crc);
  }

  void reset() noexcept {
    state_ = State::WaitSync0;
    pos_ = 0;
    valid_packet_count_ = 0;
    crc_error_count_ = 0;
    sync_drop_count_ = 0;
  }

  /**
   * @brief Feed one received UART/SPI/BLE byte into the streaming parser FSM.
   * @return true when a complete packet passes CRC-16 verification (written to out_frame).
   */
  bool feed_byte(std::uint8_t byte, DualImuFrame& out_frame) noexcept {
    switch (state_) {
      case State::WaitSync0:
        if (byte == kSync0) {
          rx_buf_[0] = byte;
          state_ = State::WaitSync1;
        } else {
          ++sync_drop_count_;
        }
        return false;

      case State::WaitSync1:
        if (byte == kSync1) {
          rx_buf_[1] = byte;
          pos_ = 2;
          state_ = State::ReadBody;
        } else if (byte == kSync0) {
          // Handle consecutive 0xAA bytes (e.g., 0xAA 0xAA 0x55) without losing sync.
          ++sync_drop_count_;
        } else {
          sync_drop_count_ += 2;
          state_ = State::WaitSync0;
        }
        return false;

      case State::ReadBody:
        rx_buf_[pos_++] = byte;
        if (pos_ < kPacketSize) {
          return false;
        }

        // Complete frame received: verify CRC-16/CCITT-FALSE.
        pos_ = 0;
        state_ = State::WaitSync0;

        const std::uint16_t rx_crc =
            crc_detail::read_u16_le(&rx_buf_[kPacketSize - kCrcSize]);
        const std::uint16_t calc_crc =
            crc16_ccitt(rx_buf_, kPacketSize - kCrcSize);
        if (rx_crc != calc_crc) {
          ++crc_error_count_;
          return false;
        }

        deserialize(rx_buf_, out_frame);
        ++valid_packet_count_;
        return true;
    }
    return false;
  }

  /**
   * @brief Feed a raw byte buffer, decoding up to @p max_frames verified frames.
   */
  std::size_t feed_bytes(const std::uint8_t* data,
                         std::size_t length,
                         DualImuFrame* out_frames,
                         std::size_t max_frames) noexcept {
    if (data == nullptr || out_frames == nullptr || max_frames == 0) {
      return 0;
    }
    std::size_t decoded = 0;
    for (std::size_t i = 0; i < length; ++i) {
      DualImuFrame frame{};
      if (feed_byte(data[i], frame)) {
        if (decoded < max_frames) {
          out_frames[decoded++] = frame;
        }
      }
    }
    return decoded;
  }

  std::size_t valid_packet_count() const noexcept { return valid_packet_count_; }
  std::size_t crc_error_count() const noexcept { return crc_error_count_; }
  std::size_t sync_drop_count() const noexcept { return sync_drop_count_; }

 private:
  enum class State : std::uint8_t { WaitSync0 = 0, WaitSync1 = 1, ReadBody = 2 };

  static void deserialize(const std::uint8_t (&buf)[kPacketSize],
                          DualImuFrame& out) noexcept {
    out.seq = crc_detail::read_u16_le(&buf[2]);
    out.reserved = 0;
    out.timestamp_us = crc_detail::read_u32_le(&buf[4]);

    out.thigh.ax = crc_detail::read_f32_le(&buf[8]);
    out.thigh.ay = crc_detail::read_f32_le(&buf[12]);
    out.thigh.az = crc_detail::read_f32_le(&buf[16]);
    out.thigh.gx = crc_detail::read_f32_le(&buf[20]);
    out.thigh.gy = crc_detail::read_f32_le(&buf[24]);
    out.thigh.gz = crc_detail::read_f32_le(&buf[28]);

    out.shank.ax = crc_detail::read_f32_le(&buf[32]);
    out.shank.ay = crc_detail::read_f32_le(&buf[36]);
    out.shank.az = crc_detail::read_f32_le(&buf[40]);
    out.shank.gx = crc_detail::read_f32_le(&buf[44]);
    out.shank.gy = crc_detail::read_f32_le(&buf[48]);
    out.shank.gz = crc_detail::read_f32_le(&buf[52]);
  }

  State state_{State::WaitSync0};
  std::size_t pos_{0};
  std::uint8_t rx_buf_[kPacketSize]{};
  std::size_t valid_packet_count_{0};
  std::size_t crc_error_count_{0};
  std::size_t sync_drop_count_{0};
};

// ============================================================================
// Sagittal-Plane Complementary Pitch Filter & Dual-IMU Knee Flexion Estimator
// ============================================================================

/**
 * @brief Zero-allocation complementary filter for sagittal-plane segment pitch angle.
 *
 * Fuses high-frequency gyroscope rate integration (gy) with low-frequency gravity
 * inclinometer angle atan2(-ax, az), plus an optional Mahony-style slow integral
 * gyro-bias observer (`ki_bias > 0`) that eliminates steady-state drift from
 * uncalibrated MEMS gyroscope DC bias.
 */
class ComplementaryPitchFilter {
 public:
  static constexpr float kRadToDeg = 57.2957795130823208768f;
  static constexpr float kMaxGyroBiasDps = 25.0f;

  /**
   * @param dt_s     Sampling period in seconds (e.g., 0.005f for 200 Hz).
   * @param alpha    High-pass gyro weight in (0, 1) (e.g., 0.985f -> tau ~ 0.33 s at 200 Hz).
   * @param ki_bias  Integral gyro-bias correction gain in s^-2 (0.0f disables bias tracking).
   */
  explicit ComplementaryPitchFilter(float dt_s = 0.005f,
                                    float alpha = 0.985f,
                                    float ki_bias = 1.0f) noexcept
      : dt_s_(dt_s), alpha_(alpha), ki_bias_(ki_bias) {}

  void configure(float dt_s, float alpha, float ki_bias = 1.0f) noexcept {
    dt_s_ = dt_s;
    alpha_ = alpha;
    ki_bias_ = ki_bias;
  }

  void set_gyro_bias(float bias_dps) noexcept { gyro_bias_dps_ = bias_dps; }

  void reset() noexcept {
    angle_deg_ = 0.0f;
    angular_vel_dps_ = 0.0f;
    gyro_bias_dps_ = 0.0f;
    initialized_ = false;
  }

  inline float update(const ImuSample6Axis& sample) noexcept {
    const float acc_angle_deg = std::atan2(-sample.ax, sample.az) * kRadToDeg;
    if (!initialized_) {
      angle_deg_ = acc_angle_deg;
      angular_vel_dps_ = sample.gy - gyro_bias_dps_;
      initialized_ = true;
      return angle_deg_;
    }

    const float corrected_gyro = sample.gy - gyro_bias_dps_;
    const float gyro_pred = angle_deg_ + corrected_gyro * dt_s_;
    angle_deg_ = alpha_ * gyro_pred + (1.0f - alpha_) * acc_angle_deg;
    angular_vel_dps_ = corrected_gyro;

    if (ki_bias_ > 0.0f) {
      const float innovation = acc_angle_deg - angle_deg_;
      gyro_bias_dps_ -= ki_bias_ * innovation * dt_s_;
      if (gyro_bias_dps_ > kMaxGyroBiasDps) {
        gyro_bias_dps_ = kMaxGyroBiasDps;
      } else if (gyro_bias_dps_ < -kMaxGyroBiasDps) {
        gyro_bias_dps_ = -kMaxGyroBiasDps;
      }
    }

    return angle_deg_;
  }

  float angle_deg() const noexcept { return angle_deg_; }
  float angular_velocity_dps() const noexcept { return angular_vel_dps_; }
  float gyro_bias_dps() const noexcept { return gyro_bias_dps_; }
  float dt_s() const noexcept { return dt_s_; }
  float alpha() const noexcept { return alpha_; }

 private:
  float dt_s_{0.005f};
  float alpha_{0.985f};
  float ki_bias_{1.0f};
  float angle_deg_{0.0f};
  float angular_vel_dps_{0.0f};
  float gyro_bias_dps_{0.0f};
  bool initialized_{false};
};

/**
 * @brief Real-time knee joint flexion/extension estimator from dual 6-axis IMUs.
 *
 * Computes relative sagittal knee angle:
 *   knee_flexion_deg = shank_pitch_deg - thigh_pitch_deg
 *   knee_velocity_dps = shank_gy_corr - thigh_gy_corr
 *
 * Common-mode trunk/whole-body inclination cancels identically across both sensors.
 */
class DualImuKneeEstimator {
 public:
  struct KneeState {
    float thigh_pitch_deg{0.0f};
    float shank_pitch_deg{0.0f};
    float knee_flexion_deg{0.0f};
    float knee_velocity_dps{0.0f};
  };

  explicit DualImuKneeEstimator(float dt_s = 0.005f,
                                float alpha = 0.985f,
                                float ki_bias = 1.0f) noexcept
      : thigh_filter_(dt_s, alpha, ki_bias), shank_filter_(dt_s, alpha, ki_bias) {}

  void configure(float dt_s, float alpha, float ki_bias = 1.0f) noexcept {
    thigh_filter_.configure(dt_s, alpha, ki_bias);
    shank_filter_.configure(dt_s, alpha, ki_bias);
  }

  void reset() noexcept {
    thigh_filter_.reset();
    shank_filter_.reset();
    state_ = KneeState{};
  }

  inline KneeState update(const ImuSample6Axis& thigh,
                          const ImuSample6Axis& shank) noexcept {
    state_.thigh_pitch_deg = thigh_filter_.update(thigh);
    state_.shank_pitch_deg = shank_filter_.update(shank);
    state_.knee_flexion_deg = state_.shank_pitch_deg - state_.thigh_pitch_deg;
    state_.knee_velocity_dps = shank_filter_.angular_velocity_dps() -
                               thigh_filter_.angular_velocity_dps();
    return state_;
  }

  inline KneeState update(const DualImuFrame& frame) noexcept {
    return update(frame.thigh, frame.shank);
  }

  const KneeState& state() const noexcept { return state_; }
  const ComplementaryPitchFilter& thigh_filter() const noexcept {
    return thigh_filter_;
  }
  const ComplementaryPitchFilter& shank_filter() const noexcept {
    return shank_filter_;
  }

 private:
  ComplementaryPitchFilter thigh_filter_{};
  ComplementaryPitchFilter shank_filter_{};
  KneeState state_{};
};

}  // namespace edsp

#endif  // EDSP_DUAL_IMU_KINEMATICS_HPP
