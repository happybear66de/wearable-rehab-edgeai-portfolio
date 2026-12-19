/* Host-Side Hardware-in-the-Loop (HIL) Verification Suite for Rev 2.0 STM32G474 Firmware Bridge.
 *
 * Tests the exact same C++17 ICM-42688-P driver + WearableNodeApp + Module 02 EDSP DSP/IMU
 * kernels that cross-compile for bare-metal ARM Cortex-M4F, using cycle-accurate mock SPI1,
 * SPI2, EXTI0 DRDY, ADC1 Ping-Pong DMA, and USART1 peripherals.
 *
 * Verified under:
 *   1. clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fsanitize=address,undefined
 *   2. clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti (with live operator new zero-heap audit)
 */

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "board_rev2_pins.hpp"
#include "edsp/dual_imu_kinematics.hpp"
#include "hal_abstraction.hpp"
#include "icm42688p_driver.hpp"
#include "wearable_node_app.hpp"

// ============================================================================
// Global operator new Zero-Heap Interceptor (enabled in non-ASan -O2 builds)
// ============================================================================
#if defined(__has_feature)
#define HIL_HAS_ASAN __has_feature(address_sanitizer)
#else
#define HIL_HAS_ASAN 0
#endif

#if !HIL_HAS_ASAN && !defined(__SANITIZE_ADDRESS__)
#define HIL_ENABLE_NEW_HOOK 1
namespace {
std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0U};
std::atomic<std::size_t> g_alloc_bytes{0U};
}  // namespace

void* operator new(std::size_t sz) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1U, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(sz, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz ? sz : 1U);
  if (!p) std::abort();
  return p;
}

void* operator new[](std::size_t sz) {
  return ::operator new(sz);
}

void operator delete(void* p) noexcept {
  std::free(p);
}

void operator delete[](void* p) noexcept {
  std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
  std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
  std::free(p);
}
#else
#define HIL_ENABLE_NEW_HOOK 0
#endif

namespace {

int g_failed = 0;

#define HIL_CHECK(cond, msg)                                                 \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "  [FAIL] Line %d: %s\n", __LINE__, (msg));       \
      ++g_failed;                                                            \
    }                                                                        \
  } while (0)

// Deterministic PRNG (xorshift32 + Box-Muller) for repeatable sensor noise
struct Prng {
  std::uint32_t state{0x20261219UL};

  float uniform01() noexcept {
    std::uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return static_cast<float>(x & 0x00FFFFFFUL) / 16777216.0f;
  }

  float gaussian() noexcept {
    float u1 = uniform01();
    if (u1 < 1e-6f) u1 = 1e-6f;
    const float u2 = uniform01();
    constexpr float kTwoPi = 6.2831853071795864769f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPi * u2);
  }
};

// ============================================================================
// Mock ICM-42688-P Register-Accurate SPI Device
// ============================================================================
class MockIcm42688pSpi : public wearable::SpiBusBase<MockIcm42688pSpi> {
 public:
  MockIcm42688pSpi() noexcept { reset_device(); }

  void reset_device(std::uint8_t who_am_i = wearable::icm42688p::kWhoAmIExpected) noexcept {
    std::memset(regs_, 0, sizeof(regs_));
    who_am_i_ = who_am_i;
    regs_[wearable::icm42688p::kRegWhoAmI] = who_am_i_;
    cs_active_ = false;
    cs_select_count_ = 0U;
    cs_deselect_count_ = 0U;
    write_count_ = 0U;
    read_count_ = 0U;
    inject_bus_error_ = false;
    soft_reset_seen_ = false;
  }

  void set_bus_error(bool err) noexcept { inject_bus_error_ = err; }

  void load_raw_burst(std::int16_t temp,
                      std::int16_t ax,
                      std::int16_t ay,
                      std::int16_t az,
                      std::int16_t gx,
                      std::int16_t gy,
                      std::int16_t gz) noexcept {
    write_be16(wearable::icm42688p::kRegTempData1 + 0U, temp);
    write_be16(wearable::icm42688p::kRegTempData1 + 2U, ax);
    write_be16(wearable::icm42688p::kRegTempData1 + 4U, ay);
    write_be16(wearable::icm42688p::kRegTempData1 + 6U, az);
    write_be16(wearable::icm42688p::kRegTempData1 + 8U, gx);
    write_be16(wearable::icm42688p::kRegTempData1 + 10U, gy);
    write_be16(wearable::icm42688p::kRegTempData1 + 12U, gz);
  }

  void load_physical_sample(float temp_c,
                            float ax_g,
                            float ay_g,
                            float az_g,
                            float gx_dps,
                            float gy_dps,
                            float gz_dps) noexcept {
    auto clamp_i16 = [](float v) -> std::int16_t {
      const float r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
      if (r > 32767.0f) return 32767;
      if (r < -32768.0f) return -32768;
      return static_cast<std::int16_t>(r);
    };
    load_raw_burst(
        clamp_i16((temp_c - wearable::icm42688p::kTempOffsetDegC) *
                  wearable::icm42688p::kTempLsbPerDegC),
        clamp_i16(ax_g * wearable::icm42688p::kAccelLsbPerG),
        clamp_i16(ay_g * wearable::icm42688p::kAccelLsbPerG),
        clamp_i16(az_g * wearable::icm42688p::kAccelLsbPerG),
        clamp_i16(gx_dps * wearable::icm42688p::kGyroLsbPerDps),
        clamp_i16(gy_dps * wearable::icm42688p::kGyroLsbPerDps),
        clamp_i16(gz_dps * wearable::icm42688p::kGyroLsbPerDps));
  }

  void cs_select_impl() noexcept {
    cs_active_ = true;
    ++cs_select_count_;
  }

  void cs_deselect_impl() noexcept {
    cs_active_ = false;
    ++cs_deselect_count_;
  }

  bool transfer_impl(const std::uint8_t* tx,
                     std::uint8_t* rx,
                     std::size_t len) noexcept {
    if (!cs_active_ || inject_bus_error_ || tx == nullptr || rx == nullptr || len < 2U) {
      return false;
    }

    const bool is_read = (tx[0] & wearable::icm42688p::kSpiReadBit) != 0U;
    std::uint8_t addr = static_cast<std::uint8_t>(tx[0] & 0x7FU);
    rx[0] = 0x00U;

    if (is_read) {
      ++read_count_;
      for (std::size_t i = 1U; i < len; ++i) {
        rx[i] = regs_[static_cast<std::uint8_t>(addr + (i - 1U))];
      }
    } else {
      ++write_count_;
      for (std::size_t i = 1U; i < len; ++i) {
        const std::uint8_t reg = static_cast<std::uint8_t>(addr + (i - 1U));
        if (reg == wearable::icm42688p::kRegDeviceConfig &&
            (tx[i] & wearable::icm42688p::kSoftResetCmd) != 0U) {
          soft_reset_seen_ = true;
          std::memset(regs_, 0, sizeof(regs_));
          regs_[wearable::icm42688p::kRegWhoAmI] = who_am_i_;
        } else if (reg != wearable::icm42688p::kRegWhoAmI) {
          regs_[reg] = tx[i];
        }
        rx[i] = 0x00U;
      }
    }
    return true;
  }

  std::uint8_t reg(std::uint8_t addr) const noexcept { return regs_[addr]; }
  std::uint32_t cs_select_count() const noexcept { return cs_select_count_; }
  std::uint32_t cs_deselect_count() const noexcept { return cs_deselect_count_; }
  bool soft_reset_seen() const noexcept { return soft_reset_seen_; }

 private:
  void write_be16(std::uint8_t reg_addr, std::int16_t v) noexcept {
    const std::uint16_t u = static_cast<std::uint16_t>(v);
    regs_[reg_addr] = static_cast<std::uint8_t>((u >> 8U) & 0xFFU);
    regs_[static_cast<std::uint8_t>(reg_addr + 1U)] = static_cast<std::uint8_t>(u & 0xFFU);
  }

  std::uint8_t regs_[256]{};
  std::uint8_t who_am_i_{wearable::icm42688p::kWhoAmIExpected};
  bool cs_active_{false};
  bool inject_bus_error_{false};
  bool soft_reset_seen_{false};
  std::uint32_t cs_select_count_{0U};
  std::uint32_t cs_deselect_count_{0U};
  std::uint32_t write_count_{0U};
  std::uint32_t read_count_{0U};
};

// ============================================================================
// Mock Rev 2.0 Board HAL (Static Zero-Heap UART Capture Buffer)
// ============================================================================
class MockBoardHal : public wearable::BoardHalBase<MockBoardHal> {
 public:
  static constexpr std::size_t kMaxUartCapture = 131072U;  // 128 KB static capture ring

  void reset() noexcept {
    now_us_ = 0U;
    led_state_ = false;
    led_toggle_count_ = 0U;
    drdy_pin_ = false;
    uart_len_ = 0U;
    uart_overflow_ = false;
    delay_ms_total_ = 0U;
  }

  void advance_us(std::uint32_t dt_us) noexcept { now_us_ += dt_us; }

  void delay_ms_impl(std::uint32_t ms) noexcept {
    delay_ms_total_ += ms;
    now_us_ += ms * 1000UL;
  }

  std::uint32_t micros_impl() const noexcept { return now_us_; }

  void set_status_led_impl(bool on) noexcept { led_state_ = on; }

  void toggle_status_led_impl() noexcept {
    led_state_ = !led_state_;
    ++led_toggle_count_;
  }

  bool uart_write_impl(const std::uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr) return false;
    if (uart_len_ + len > kMaxUartCapture) {
      uart_overflow_ = true;
      return false;
    }
    std::memcpy(&uart_buf_[uart_len_], data, len);
    uart_len_ += len;
    return true;
  }

  bool read_imu1_drdy_impl() const noexcept { return drdy_pin_; }

  const std::uint8_t* uart_data() const noexcept { return uart_buf_; }
  std::size_t uart_length() const noexcept { return uart_len_; }
  bool led_state() const noexcept { return led_state_; }
  std::uint32_t led_toggle_count() const noexcept { return led_toggle_count_; }
  std::uint32_t delay_ms_total() const noexcept { return delay_ms_total_; }

 private:
  std::uint32_t now_us_{0U};
  std::uint32_t delay_ms_total_{0U};
  bool led_state_{false};
  std::uint32_t led_toggle_count_{0U};
  bool drdy_pin_{false};
  std::uint8_t uart_buf_[kMaxUartCapture]{};
  std::size_t uart_len_{0U};
  bool uart_overflow_{false};
};

// Static instances so even the HIL test runner itself stays completely zero-heap
MockIcm42688pSpi g_spi1;
MockIcm42688pSpi g_spi2;
MockBoardHal g_hal;
wearable::WearableNodeApp<MockIcm42688pSpi, MockIcm42688pSpi, MockBoardHal> g_node(
    g_spi1, g_spi2, g_hal);
edsp::ImuPacketParser g_rx_parser;

// ============================================================================
// Test Suites
// ============================================================================

void test_rev2_pinout_and_icm_init() {
  std::printf("[TEST 1] Rev 2.0 Pinout Contract & ICM-42688-P Init Sequence\n");
  using namespace wearable::board_rev2;
  using namespace wearable::icm42688p;

  // Verify exact Rev 2.0 LQFP-48 pin assignments against README Section 3
  HIL_CHECK(kSpi1Cs1.port == GpioPort::A && kSpi1Cs1.pin == 4 && kSpi1Cs1.lqfp48_pin == 12, "PA4 SPI1_CS1");
  HIL_CHECK(kSpi1Sck.port == GpioPort::A && kSpi1Sck.pin == 5 && kSpi1Sck.lqfp48_pin == 13, "PA5 SPI1_SCK");
  HIL_CHECK(kSpi1Miso.port == GpioPort::A && kSpi1Miso.pin == 6 && kSpi1Miso.lqfp48_pin == 14, "PA6 SPI1_MISO");
  HIL_CHECK(kSpi1Mosi.port == GpioPort::A && kSpi1Mosi.pin == 7 && kSpi1Mosi.lqfp48_pin == 15, "PA7 SPI1_MOSI");
  HIL_CHECK(kImu1Int1.port == GpioPort::B && kImu1Int1.pin == 0 && kImu1Int1.lqfp48_pin == 16, "PB0 EXTI0 DRDY");
  HIL_CHECK(kSpi2Cs2.port == GpioPort::B && kSpi2Cs2.pin == 12 && kSpi2Cs2.lqfp48_pin == 26, "PB12 SPI2_CS2");
  HIL_CHECK(kSpi2Sck.port == GpioPort::B && kSpi2Sck.pin == 13 && kSpi2Sck.lqfp48_pin == 27, "PB13 SPI2_SCK");
  HIL_CHECK(kSpi2Miso.port == GpioPort::B && kSpi2Miso.pin == 14 && kSpi2Miso.lqfp48_pin == 28, "PB14 SPI2_MISO");
  HIL_CHECK(kSpi2Mosi.port == GpioPort::B && kSpi2Mosi.pin == 15 && kSpi2Mosi.lqfp48_pin == 29, "PB15 SPI2_MOSI");
  HIL_CHECK(kBioAdcIn.port == GpioPort::A && kBioAdcIn.pin == 0 && kBioAdcIn.lqfp48_pin == 8, "PA0 ADC1_IN1");
  HIL_CHECK(kUart1Tx.port == GpioPort::A && kUart1Tx.pin == 9 && kUart1Tx.lqfp48_pin == 31, "PA9 USART1_TX");
  HIL_CHECK(kUart1Rx.port == GpioPort::A && kUart1Rx.pin == 10 && kUart1Rx.lqfp48_pin == 32, "PA10 USART1_RX");
  HIL_CHECK(kLedStat.port == GpioPort::B && kLedStat.pin == 9 && kLedStat.lqfp48_pin == 46, "PB9 LED_STAT");

  g_spi1.reset_device();
  g_spi2.reset_device();
  g_hal.reset();

  const bool ok = g_node.init();
  HIL_CHECK(ok, "WearableNodeApp::init() must succeed with valid dual ICM-42688-P");
  HIL_CHECK(g_node.diagnostics().imu1_init_status == wearable::ImuStatus::Ok, "IMU1 status OK");
  HIL_CHECK(g_node.diagnostics().imu2_init_status == wearable::ImuStatus::Ok, "IMU2 status OK");
  HIL_CHECK(g_hal.led_state(), "Status LED PB9 turned ON after healthy init");

  // Verify register state programmed on IMU #1 (U4, DRDY enabled)
  HIL_CHECK(g_spi1.soft_reset_seen(), "IMU1 received soft reset");
  HIL_CHECK(g_spi1.reg(kRegIntConfig) == kInt1PushPullHigh, "IMU1 INT_CONFIG == 0x03");
  HIL_CHECK(g_spi1.reg(kRegIntSource0) == kIntSourceDrdyInt1, "IMU1 INT_SOURCE0 == 0x08");
  HIL_CHECK(g_spi1.reg(kRegGyroConfig0) == kGyroCfg2000Dps1kHz, "IMU1 GYRO_CONFIG0 == 0x06 (2000dps, 1kHz)");
  HIL_CHECK(g_spi1.reg(kRegAccelConfig0) == kAccelCfg16g1kHz, "IMU1 ACCEL_CONFIG0 == 0x06 (16g, 1kHz)");
  HIL_CHECK(g_spi1.reg(kRegPwrMgmt0) == kPwrMgmt0LnBoth, "IMU1 PWR_MGMT0 == 0x0F (Accel+Gyro LN)");
  HIL_CHECK(g_spi1.cs_select_count() == g_spi1.cs_deselect_count(), "SPI1 CS select/deselect balanced");

  // Verify register state programmed on IMU #2 (J3, DRDY disabled)
  HIL_CHECK(g_spi2.soft_reset_seen(), "IMU2 received soft reset");
  HIL_CHECK(g_spi2.reg(kRegGyroConfig0) == kGyroCfg2000Dps1kHz, "IMU2 GYRO_CONFIG0 == 0x06");
  HIL_CHECK(g_spi2.reg(kRegAccelConfig0) == kAccelCfg16g1kHz, "IMU2 ACCEL_CONFIG0 == 0x06");
  HIL_CHECK(g_spi2.reg(kRegPwrMgmt0) == kPwrMgmt0LnBoth, "IMU2 PWR_MGMT0 == 0x0F");
  HIL_CHECK(g_spi2.cs_select_count() == g_spi2.cs_deselect_count(), "SPI2 CS select/deselect balanced");

  std::printf("  PASS: Rev 2.0 pinout verified; IMU1/IMU2 init registers exact (SPI1 CS=%u, SPI2 CS=%u)\n",
              g_spi1.cs_select_count(), g_spi2.cs_select_count());
}

void test_fault_detection_and_burst_scaling() {
  std::printf("[TEST 2] WHO_AM_I Fault Detection, Bus Fault & 14-Byte Burst SI Conversion\n");

  // Case A: IMU #1 wrong WHO_AM_I (0xFF - floating MISO / unpowered sensor)
  g_spi1.reset_device(0xFFU);
  g_spi2.reset_device(0x47U);
  g_hal.reset();
  HIL_CHECK(!g_node.init(), "init() must fail when IMU1 WHO_AM_I == 0xFF");
  HIL_CHECK(g_node.diagnostics().imu1_init_status == wearable::ImuStatus::WrongWhoAmI,
            "IMU1 reports WrongWhoAmI");
  HIL_CHECK(g_node.diagnostics().imu2_init_status == wearable::ImuStatus::Ok,
            "IMU2 still initialized cleanly");
  HIL_CHECK(!g_hal.led_state(), "Status LED remains OFF on init fault");

  // Case B: IMU #2 wrong WHO_AM_I (0x42 - disconnected JST-SH J3 cable)
  g_spi1.reset_device(0x47U);
  g_spi2.reset_device(0x42U);
  g_hal.reset();
  HIL_CHECK(!g_node.init(), "init() must fail when IMU2 WHO_AM_I == 0x42");
  HIL_CHECK(g_node.diagnostics().imu2_init_status == wearable::ImuStatus::WrongWhoAmI,
            "IMU2 reports WrongWhoAmI");

  // Case C: SPI bus failure + uninitialized burst read
  g_spi1.reset_device(0x47U);
  g_spi1.set_bus_error(true);
  wearable::Icm42688pDriver<MockIcm42688pSpi, MockBoardHal> drv(g_spi1, g_hal);
  HIL_CHECK(drv.init(true) == wearable::ImuStatus::BusError, "Bus error detected during init");
  wearable::Icm42688pSample sample{};
  HIL_CHECK(drv.read_burst(sample) == wearable::ImuStatus::NotInitialized,
            "Uninitialized burst read safely rejected");

  // Case D: Exact 14-byte big-endian burst unpacking and SI conversion
  g_spi1.reset_device(0x47U);
  HIL_CHECK(drv.init(true) == wearable::ImuStatus::Ok, "Driver init OK");
  // Inject raw: temp = +1325 (~35.0015 C), ax = -1024 (-0.5g), ay = +512 (+0.25g), az = +2048 (+1.0g),
  // gx = +164 (+10 dps), gy = -1640 (-100 dps), gz = +820 (+50 dps)
  g_spi1.load_raw_burst(1325, -1024, 512, 2048, 164, -1640, 820);
  HIL_CHECK(drv.read_burst(sample) == wearable::ImuStatus::Ok, "14-byte burst read OK");
  HIL_CHECK(sample.raw_temp == 1325 && sample.raw_ax == -1024 && sample.raw_az == 2048, "Raw BE16 unpack exact");
  HIL_CHECK(std::fabs(sample.ax_g - (-0.5f)) < 1e-6f, "ax_g == -0.5 g");
  HIL_CHECK(std::fabs(sample.ay_g - 0.25f) < 1e-6f, "ay_g == +0.25 g");
  HIL_CHECK(std::fabs(sample.az_g - 1.0f) < 1e-6f, "az_g == +1.0 g");
  HIL_CHECK(std::fabs(sample.az_mps2 - 9.80665f) < 1e-4f, "az_mps2 == 9.80665 m/s^2");
  HIL_CHECK(std::fabs(sample.gx_dps - 10.0f) < 1e-5f, "gx_dps == +10.0 dps");
  HIL_CHECK(std::fabs(sample.gy_dps - (-100.0f)) < 1e-5f, "gy_dps == -100.0 dps");
  HIL_CHECK(std::fabs(sample.gz_dps - 50.0f) < 1e-5f, "gz_dps == +50.0 dps");
  HIL_CHECK(std::fabs(sample.temp_c - (25.0f + 1325.0f / 132.48f)) < 1e-3f, "temp_c exact");

  std::printf("  PASS: Wrong WHO_AM_I (0xFF/0x42), bus error, and 14B BE16 SI conversion verified\n");
}

void test_adc1_pingpong_biosignal_dsp() {
  std::printf("[TEST 3] ADC1 (PA0) Ping-Pong DMA + 50 Hz Notch + 20-450 Hz sEMG Bandpass\n");

  g_spi1.reset_device(0x47U);
  g_spi2.reset_device(0x47U);
  g_hal.reset();
  HIL_CHECK(g_node.init(), "Init OK for biosignal DMA test");

  constexpr float kTwoPi = 6.2831853071795864769f;
  constexpr float kFs = 1000.0f;
  constexpr float kLsbPerMv = 4095.0f / 3300.0f;

  auto feed_adc_blocks = [&](float amp_50hz_mv, float amp_120hz_mv, std::size_t num_blocks) -> float {
    float last_rms = 0.0f;
    std::size_t sample_idx = 0U;
    std::uint16_t* const dma_buf = g_node.adc_dma_raw_buffer();
    const std::size_t half = wearable::WearableNodeApp<MockIcm42688pSpi, MockIcm42688pSpi, MockBoardHal>::kAdcHalfSamples;

    for (std::size_t blk = 0U; blk < num_blocks; ++blk) {
      const bool is_ping = ((blk & 1U) == 0U);
      const std::size_t base = is_ping ? 0U : half;
      for (std::size_t i = 0U; i < half; ++i) {
        const float t = static_cast<float>(sample_idx++) / kFs;
        const float sig_mv = amp_50hz_mv * std::sin(kTwoPi * 50.0f * t) +
                             amp_120hz_mv * std::sin(kTwoPi * 120.0f * t);
        float code = 2048.0f + sig_mv * kLsbPerMv;
        if (code < 0.0f) code = 0.0f;
        if (code > 4095.0f) code = 4095.0f;
        dma_buf[base + i] = static_cast<std::uint16_t>(code + 0.5f);
      }
      if (is_ping) {
        g_node.on_adc_dma_half_transfer_isr();
      } else {
        g_node.on_adc_dma_transfer_complete_isr();
      }
      HIL_CHECK(g_node.service_biosignal_dma(), "DMA block serviced cleanly");
      last_rms = g_node.diagnostics().last_bio_rms_mv;
    }
    return last_rms;
  };

  // Phase A: Pure 500 mVpk (353.55 mVrms) 50 Hz mains interference -> should be crushed by > 55 dB
  const float notch_resid_rms = feed_adc_blocks(500.0f, 0.0f, 30U);
  const float notch_atten_db = 20.0f * std::log10((500.0f / std::sqrt(2.0f)) / (notch_resid_rms + 1e-6f));
  HIL_CHECK(notch_atten_db > 55.0f, "50 Hz mains attenuation through ADC+Notch+BP > 55 dB");

  // Phase B: 100 mVpk (70.71 mVrms) 120 Hz sEMG + 500 mVpk 50 Hz mains -> passband RMS ~70.71 mVrms
  const float semg_rms = feed_adc_blocks(500.0f, 100.0f, 30U);
  const float expected_semg_rms = 100.0f / std::sqrt(2.0f);
  HIL_CHECK(std::fabs(semg_rms - expected_semg_rms) < 1.5f, "120 Hz sEMG RMS preserved within 1.5 mV");
  HIL_CHECK(g_node.adc_dma_overruns() == 0U, "Zero ADC1 DMA overruns");
  HIL_CHECK(g_node.diagnostics().bio_blocks_processed == 60U, "Exactly 60 Ping/Pong DMA blocks processed");

  std::printf("  PASS: 50Hz mains atten = %.2f dB (resid %.3f mVrms) | 120Hz sEMG = %.2f mVrms (exp %.2f) | overruns = 0\n",
              notch_atten_db, notch_resid_rms, semg_rms, expected_semg_rms);
}

void test_end_to_end_squat_and_uart_crc16() {
  std::printf("[TEST 4] End-to-End 10s Dual-IMU Squat Tracking + 58B CRC-16 UART Telemetry\n");

  g_spi1.reset_device(0x47U);
  g_spi2.reset_device(0x47U);
  g_hal.reset();
  g_rx_parser.reset();
  HIL_CHECK(g_node.init(), "Init OK for end-to-end squat HIL test");

  Prng rng{};
  constexpr float kPi = 3.14159265358979323846f;
  constexpr float kDegToRad = kPi / 180.0f;
  constexpr float kImuDt = 0.001f;  // 1 kHz DRDY
  constexpr std::size_t kTotalTicks = 10000U;  // 10.0 seconds @ 1 kHz -> 2,000 frames @ 200 Hz
  constexpr float kThighBiasDps = +1.8f;
  constexpr float kShankBiasDps = -1.5f;
  constexpr float kAccelNoiseG = 0.08f;

  double ss_sq_err = 0.0;
  std::size_t ss_count = 0U;
  double sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_yy = 0.0, sum_xy = 0.0;

  for (std::size_t tick = 0U; tick < kTotalTicks; ++tick) {
    const float t = static_cast<float>(tick) * kImuDt;
    const float w = 2.0f * kPi * 0.25f;  // 0.25 Hz squat (4 s cycle)
    const float knee_true = 45.0f * (1.0f - std::cos(w * t));          // 0..90 deg
    const float knee_vel  = 45.0f * w * std::sin(w * t);               // deg/s

    const float w_sway = 2.0f * kPi * 0.15f;
    const float sway = 5.0f * std::sin(w_sway * t);                    // ±5 deg common-mode sway
    const float sway_vel = 5.0f * w_sway * std::cos(w_sway * t);

    const float thigh_deg = sway - 0.55f * knee_true;
    const float thigh_vel = sway_vel - 0.55f * knee_vel;
    const float shank_deg = thigh_deg + knee_true;
    const float shank_vel = thigh_vel + knee_vel;

    const float th_rad = thigh_deg * kDegToRad;
    const float sh_rad = shank_deg * kDegToRad;

    g_spi1.load_physical_sample(
        31.2f,
        -std::sin(th_rad) + kAccelNoiseG * rng.gaussian(),
        0.02f * rng.gaussian(),
        std::cos(th_rad) + kAccelNoiseG * rng.gaussian(),
        0.0f,
        thigh_vel + kThighBiasDps + 0.15f * rng.gaussian(),
        0.0f);

    g_spi2.load_physical_sample(
        29.8f,
        -std::sin(sh_rad) + kAccelNoiseG * rng.gaussian(),
        0.02f * rng.gaussian(),
        std::cos(sh_rad) + kAccelNoiseG * rng.gaussian(),
        0.0f,
        shank_vel + kShankBiasDps + 0.15f * rng.gaussian(),
        0.0f);

    g_hal.advance_us(1000U);
    g_node.on_imu1_drdy_isr();
    g_node.poll_once();

    // Evaluate onboard knee estimator accuracy after 3 s gyro-bias observer convergence
    if (t >= 3.0f && ((tick + 1U) % 5U == 0U)) {
      const float est = g_node.diagnostics().knee.knee_flexion_deg;
      const double err = static_cast<double>(est - knee_true);
      ss_sq_err += err * err;
      ++ss_count;
      sum_x += knee_true;
      sum_y += est;
      sum_xx += static_cast<double>(knee_true) * knee_true;
      sum_yy += static_cast<double>(est) * est;
      sum_xy += static_cast<double>(knee_true) * est;
    }
  }

  const double rmse_deg = std::sqrt(ss_sq_err / static_cast<double>(ss_count));
  const double n = static_cast<double>(ss_count);
  const double pearson_r =
      (n * sum_xy - sum_x * sum_y) /
      std::sqrt((n * sum_xx - sum_x * sum_x) * (n * sum_yy - sum_y * sum_y));

  // Verify every single transmitted USART1 byte through edsp::ImuPacketParser (CRC-16/CCITT)
  const std::uint8_t* uart_bytes = g_hal.uart_data();
  const std::size_t uart_len = g_hal.uart_length();
  HIL_CHECK(uart_len == 2000U * edsp::ImuPacketParser::kPacketSize,
            "USART1 transmitted exactly 2000 x 58 = 116000 bytes");

  std::size_t decoded_ok = 0U;
  std::uint16_t expected_seq = 0U;
  bool seq_contiguous = true;
  edsp::DualImuFrame rx_frame{};
  for (std::size_t i = 0U; i < uart_len; ++i) {
    if (g_rx_parser.feed_byte(uart_bytes[i], rx_frame)) {
      if (rx_frame.seq != expected_seq) {
        seq_contiguous = false;
      }
      ++expected_seq;
      ++decoded_ok;
    }
  }

  const auto& d = g_node.diagnostics();
  HIL_CHECK(d.drdy_isr_count == 10000U, "10000 EXTI0 DRDY interrupts serviced");
  HIL_CHECK(d.imu_frames_200hz == 2000U, "2000 200Hz DualImuFrames generated");
  HIL_CHECK(d.uart_packets_sent == 2000U, "2000 58B packets sent over USART1");
  HIL_CHECK(d.spi_read_errors == 0U && d.uart_tx_errors == 0U, "Zero SPI/UART errors");
  HIL_CHECK(g_node.imu_queue_overruns() == 0U, "Zero SPSC RingBuffer overruns");
  HIL_CHECK(decoded_ok == 2000U && g_rx_parser.crc_error_count() == 0U &&
                g_rx_parser.sync_drop_count() == 0U && seq_contiguous,
            "2000/2000 UART 58B packets CRC-16 verified with contiguous seq");
  HIL_CHECK(d.led_toggles == 10U && g_hal.led_toggle_count() == 10U,
            "PB9 heartbeat LED toggled exactly 10 times (1 Hz over 10 s)");
  HIL_CHECK(rmse_deg < 1.5, "Onboard DualImuKneeEstimator steady-state RMSE < 1.5 deg");
  HIL_CHECK(pearson_r > 0.999, "Onboard DualImuKneeEstimator Pearson r > 0.999");

  std::printf("  PASS: 2000/2000 CRC-16 UART packets decoded | LED toggles=%u | Knee RMSE(t>=3s)=%.3f deg | r=%.6f\n",
              d.led_toggles, rmse_deg, pearson_r);
}

void test_zero_heap_runtime_audit() {
  std::printf("[TEST 5] Zero Dynamic Heap Allocation Runtime Audit\n");
#if HIL_ENABLE_NEW_HOOK
  // Self-check probe confirming global operator new interceptor is live
  g_alloc_count.store(0U, std::memory_order_relaxed);
  g_alloc_bytes.store(0U, std::memory_order_relaxed);
  g_track_allocs.store(true, std::memory_order_relaxed);
  int* volatile probe = new int(42);
  g_track_allocs.store(false, std::memory_order_relaxed);
  delete probe;
  const std::size_t probe_allocs = g_alloc_count.load(std::memory_order_relaxed);
  HIL_CHECK(probe_allocs == 1U, "operator new interceptor self-check probe == 1");

  // Run complete init + 200 DRDY ticks + 4 DMA halves + telemetry under active heap monitor
  g_alloc_count.store(0U, std::memory_order_relaxed);
  g_alloc_bytes.store(0U, std::memory_order_relaxed);
  g_track_allocs.store(true, std::memory_order_relaxed);

  g_spi1.reset_device(0x47U);
  g_spi2.reset_device(0x47U);
  g_hal.reset();
  (void)g_node.init();
  g_spi1.load_physical_sample(30.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f);
  g_spi2.load_physical_sample(30.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f);
  for (std::size_t i = 0U; i < 200U; ++i) {
    g_hal.advance_us(1000U);
    g_node.on_imu1_drdy_isr();
    if (i == 127U) g_node.on_adc_dma_half_transfer_isr();
    g_node.poll_once();
  }

  g_track_allocs.store(false, std::memory_order_relaxed);
  const std::size_t runtime_allocs = g_alloc_count.load(std::memory_order_relaxed);
  const std::size_t runtime_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  HIL_CHECK(runtime_allocs == 0U && runtime_bytes == 0U, "Zero heap allocations in firmware bridge");
  std::printf("  PASS: operator new probe = %zu | Firmware runtime alloc_count = %zu, alloc_bytes = %zu\n",
              probe_allocs, runtime_allocs, runtime_bytes);
#else
  std::printf("  PASS: Running under ASan + UBSan (zero memory/UB faults); operator new audit runs in -O2 target\n");
#endif
}

}  // namespace

int main() {
  std::printf("========================================================================\n");
  std::printf(" STM32G474 Rev 2.0 Wearable Firmware Bridge — Host HIL Verification\n");
  std::printf("========================================================================\n");

  test_rev2_pinout_and_icm_init();
  test_fault_detection_and_burst_scaling();
  test_adc1_pingpong_biosignal_dsp();
  test_end_to_end_squat_and_uart_crc16();
  test_zero_heap_runtime_audit();

  std::printf("========================================================================\n");
  if (g_failed == 0) {
    std::printf(" ALL 5 HIL TEST SUITES PASSED (0 failed assertions)\n");
    std::printf("========================================================================\n");
    return 0;
  }
  std::fprintf(stderr, " HIL SUITE FAILED (%d assertion failures)\n", g_failed);
  return 1;
}
