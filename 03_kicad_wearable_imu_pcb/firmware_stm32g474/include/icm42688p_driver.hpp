#ifndef WEARABLE_ICM42688P_DRIVER_HPP
#define WEARABLE_ICM42688P_DRIVER_HPP

#include <cstddef>
#include <cstdint>

#include "board_rev2_pins.hpp"
#include "edsp/dual_imu_kinematics.hpp"

/**
 * @file icm42688p_driver.hpp
 * @brief Zero-heap, zero-virtual C++17 driver for TDK InvenSense ICM-42688-P
 *        over SPI (Mode 0 / Mode 3, up to 24 MHz).
 */

namespace wearable {

enum class ImuStatus : std::uint8_t {
  Ok = 0,
  BusError = 1,
  WrongWhoAmI = 2,
  NotInitialized = 3
};

struct Icm42688pSample {
  std::int16_t raw_temp{0};
  std::int16_t raw_ax{0};
  std::int16_t raw_ay{0};
  std::int16_t raw_az{0};
  std::int16_t raw_gx{0};
  std::int16_t raw_gy{0};
  std::int16_t raw_gz{0};

  float temp_c{25.0f};
  // Acceleration in g (and SI helper below)
  float ax_g{0.0f};
  float ay_g{0.0f};
  float az_g{1.0f};
  // Acceleration in m/s^2
  float ax_mps2{0.0f};
  float ay_mps2{0.0f};
  float az_mps2{icm42688p::kGravityMps2};
  // Angular rate in deg/s and rad/s
  float gx_dps{0.0f};
  float gy_dps{0.0f};
  float gz_dps{0.0f};
  float gx_rads{0.0f};
  float gy_rads{0.0f};
  float gz_rads{0.0f};

  edsp::ImuSample6Axis to_edsp_sample() const noexcept {
    edsp::ImuSample6Axis s{};
    s.ax = ax_g;
    s.ay = ay_g;
    s.az = az_g;
    s.gx = gx_dps;
    s.gy = gy_dps;
    s.gz = gz_dps;
    return s;
  }
};

template <typename SpiBus, typename BoardHal>
class Icm42688pDriver {
 public:
  Icm42688pDriver(SpiBus& spi, BoardHal& hal) noexcept : spi_(spi), hal_(hal) {}

  Icm42688pDriver(const Icm42688pDriver&) = delete;
  Icm42688pDriver& operator=(const Icm42688pDriver&) = delete;

  /**
   * @brief Reset, verify WHO_AM_I == 0x47, and configure ±16 g / ±2000 dps @ 1 kHz ODR
   *        with active-high push-pull INT1 DRDY enabled.
   */
  ImuStatus init(bool enable_int1_drdy = true) noexcept {
    initialized_ = false;
    last_who_am_i_ = 0U;

    // 1. Select Register Bank 0
    if (!spi_.write_reg(icm42688p::kRegBankSel, 0x00U)) {
      return ImuStatus::BusError;
    }

    // 2. Software reset (ICM-42688-P requires >= 1 ms recovery time)
    if (!spi_.write_reg(icm42688p::kRegDeviceConfig, icm42688p::kSoftResetCmd)) {
      return ImuStatus::BusError;
    }
    hal_.delay_ms(2U);

    // 3. Verify WHO_AM_I == 0x47
    std::uint8_t who = 0U;
    if (!spi_.read_reg(icm42688p::kRegWhoAmI, who)) {
      return ImuStatus::BusError;
    }
    last_who_am_i_ = who;
    if (who != icm42688p::kWhoAmIExpected) {
      return ImuStatus::WrongWhoAmI;
    }

    // 4. Configure INT1 hardware DRDY output (push-pull active-high pulsed)
    if (enable_int1_drdy) {
      if (!spi_.write_reg(icm42688p::kRegIntConfig, icm42688p::kInt1PushPullHigh)) {
        return ImuStatus::BusError;
      }
      if (!spi_.write_reg(icm42688p::kRegIntSource0, icm42688p::kIntSourceDrdyInt1)) {
        return ImuStatus::BusError;
      }
    }

    // 5. Configure Gyro: ±2000 dps, 1 kHz ODR; Accel: ±16 g, 1 kHz ODR
    if (!spi_.write_reg(icm42688p::kRegGyroConfig0, icm42688p::kGyroCfg2000Dps1kHz)) {
      return ImuStatus::BusError;
    }
    if (!spi_.write_reg(icm42688p::kRegAccelConfig0, icm42688p::kAccelCfg16g1kHz)) {
      return ImuStatus::BusError;
    }

    // 6. Enable Accel + Gyro in Low-Noise (LN) mode (requires >= 200 us before register writes)
    if (!spi_.write_reg(icm42688p::kRegPwrMgmt0, icm42688p::kPwrMgmt0LnBoth)) {
      return ImuStatus::BusError;
    }
    hal_.delay_ms(1U);

    initialized_ = true;
    return ImuStatus::Ok;
  }

  /**
   * @brief Atomic 14-byte SPI burst read starting at TEMP_DATA1 (0x1D..0x2A):
   *        TEMP[2] + ACCEL_X/Y/Z[6] + GYRO_X/Y/Z[6] (big-endian int16).
   */
  ImuStatus read_burst(Icm42688pSample& out) noexcept {
    if (!initialized_) {
      return ImuStatus::NotInitialized;
    }

    std::uint8_t raw[icm42688p::kBurstDataBytes]{};
    if (!spi_.read_burst(icm42688p::kRegTempData1, raw, icm42688p::kBurstDataBytes)) {
      return ImuStatus::BusError;
    }

    out.raw_temp = parse_be16(&raw[0]);
    out.raw_ax   = parse_be16(&raw[2]);
    out.raw_ay   = parse_be16(&raw[4]);
    out.raw_az   = parse_be16(&raw[6]);
    out.raw_gx   = parse_be16(&raw[8]);
    out.raw_gy   = parse_be16(&raw[10]);
    out.raw_gz   = parse_be16(&raw[12]);

    constexpr float kInvAccel = 1.0f / icm42688p::kAccelLsbPerG;
    constexpr float kInvGyro  = 1.0f / icm42688p::kGyroLsbPerDps;
    constexpr float kInvTemp  = 1.0f / icm42688p::kTempLsbPerDegC;

    out.temp_c  = static_cast<float>(out.raw_temp) * kInvTemp + icm42688p::kTempOffsetDegC;
    out.ax_g    = static_cast<float>(out.raw_ax) * kInvAccel;
    out.ay_g    = static_cast<float>(out.raw_ay) * kInvAccel;
    out.az_g    = static_cast<float>(out.raw_az) * kInvAccel;

    out.ax_mps2 = out.ax_g * icm42688p::kGravityMps2;
    out.ay_mps2 = out.ay_g * icm42688p::kGravityMps2;
    out.az_mps2 = out.az_g * icm42688p::kGravityMps2;

    out.gx_dps  = static_cast<float>(out.raw_gx) * kInvGyro;
    out.gy_dps  = static_cast<float>(out.raw_gy) * kInvGyro;
    out.gz_dps  = static_cast<float>(out.raw_gz) * kInvGyro;

    out.gx_rads = out.gx_dps * icm42688p::kDegToRad;
    out.gy_rads = out.gy_dps * icm42688p::kDegToRad;
    out.gz_rads = out.gz_dps * icm42688p::kDegToRad;

    ++read_count_;
    return ImuStatus::Ok;
  }

  bool is_initialized() const noexcept { return initialized_; }
  std::uint8_t last_who_am_i() const noexcept { return last_who_am_i_; }
  std::uint32_t read_count() const noexcept { return read_count_; }

 private:
  static inline std::int16_t parse_be16(const std::uint8_t* b) noexcept {
    const std::uint16_t u = static_cast<std::uint16_t>(
        (static_cast<std::uint16_t>(b[0]) << 8U) | static_cast<std::uint16_t>(b[1]));
    return static_cast<std::int16_t>(u);
  }

  SpiBus& spi_;
  BoardHal& hal_;
  bool initialized_{false};
  std::uint8_t last_who_am_i_{0U};
  std::uint32_t read_count_{0U};
};

}  // namespace wearable

#endif  // WEARABLE_ICM42688P_DRIVER_HPP
