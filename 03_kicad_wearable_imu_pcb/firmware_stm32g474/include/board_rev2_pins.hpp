#ifndef WEARABLE_BOARD_REV2_PINS_HPP
#define WEARABLE_BOARD_REV2_PINS_HPP

#include <cstdint>

/**
 * @file board_rev2_pins.hpp
 * @brief Single-source-of-truth STM32G474CET6 (LQFP-48) Rev 2.0 PCB pinout &
 *        TDK InvenSense ICM-42688-P register map constants.
 *
 * Matches 03_kicad_wearable_imu_pcb/README.md Section 3 (Rev 2.0) 1:1.
 */

namespace wearable {

namespace board_rev2 {

// MCU & Clock constants (ST DS12288 / RM0440)
inline constexpr std::uint32_t kHseFreqHz = 24000000UL;   // Y1: 24 MHz crystal on PF0/PF1
inline constexpr std::uint32_t kSysClkTargetHz = 170000000UL;  // 170 MHz PLL target
inline constexpr float kVddaVolts = 3.30f;                // Damped FB1 + R16 (1.0 Ohm) VDDA
inline constexpr std::uint16_t kAdcFullScale = 4095U;     // 12-bit STM32G4 ADC1

enum class GpioPort : std::uint8_t { A = 0, B = 1, C = 2, F = 5, G = 6 };

struct PinSpec {
  GpioPort port;
  std::uint8_t pin;
  std::uint8_t lqfp48_pin;
  std::uint8_t af;  // Alternate function index (0xFF for GPIO/Analog)
};

// On-board IMU #1 (U4: ICM-42688-P, Thigh / Primary) -> SPI1 + PB0 EXTI0
inline constexpr PinSpec kSpi1Cs1   = {GpioPort::A,  4, 12, 0xFFU};  // PA4 (software CS + 10k R10 pull-up)
inline constexpr PinSpec kSpi1Sck   = {GpioPort::A,  5, 13, 5U};     // PA5 AF5 SPI1_SCK
inline constexpr PinSpec kSpi1Miso  = {GpioPort::A,  6, 14, 5U};     // PA6 AF5 SPI1_MISO
inline constexpr PinSpec kSpi1Mosi  = {GpioPort::A,  7, 15, 5U};     // PA7 AF5 SPI1_MOSI
inline constexpr PinSpec kImu1Int1  = {GpioPort::B,  0, 16, 0xFFU};  // PB0 EXTI0 hardware DRDY

// Off-board IMU #2 (J3: JST-SH 6-pin, Shank) -> SPI2 via 4x 22 Ohm damping (R11-R14)
inline constexpr PinSpec kSpi2Cs2   = {GpioPort::B, 12, 26, 0xFFU};  // PB12 (software CS)
inline constexpr PinSpec kSpi2Sck   = {GpioPort::B, 13, 27, 5U};     // PB13 AF5 SPI2_SCK
inline constexpr PinSpec kSpi2Miso  = {GpioPort::B, 14, 28, 5U};     // PB14 AF5 SPI2_MISO
inline constexpr PinSpec kSpi2Mosi  = {GpioPort::B, 15, 29, 5U};     // PB15 AF5 SPI2_MOSI

// Analog Biosignal Front-End (J4 -> R15 1k + C17 100nF, fc = 1.59 kHz) -> ADC1_IN1
inline constexpr PinSpec kBioAdcIn  = {GpioPort::A,  0,  8, 0xFFU};  // PA0 ADC1_IN1 (analog mode)
inline constexpr std::uint8_t kBioAdcChannel = 1U;

// Telemetry UART / BLE wireless bridge (J5) -> USART1
inline constexpr PinSpec kUart1Tx   = {GpioPort::A,  9, 31, 7U};     // PA9  AF7 USART1_TX
inline constexpr PinSpec kUart1Rx   = {GpioPort::A, 10, 32, 7U};     // PA10 AF7 USART1_RX

// Status Heartbeat LED (D4 Blue via R9 1k) -> PB9
inline constexpr PinSpec kLedStat   = {GpioPort::B,  9, 46, 0xFFU};  // PB9 push-pull output

// USB FS (J6 via USBLC6-2SC6 U5), SWD (J2), BOOT0 (SW2), HSE (Y1), NRST (SW1)
inline constexpr PinSpec kUsbDm     = {GpioPort::A, 11, 33, 10U};
inline constexpr PinSpec kUsbDp     = {GpioPort::A, 12, 34, 10U};
inline constexpr PinSpec kSwdio     = {GpioPort::A, 13, 37, 0U};
inline constexpr PinSpec kSwclk     = {GpioPort::A, 14, 38, 0U};
inline constexpr PinSpec kBoot0     = {GpioPort::B,  8, 45, 0xFFU};
inline constexpr PinSpec kHseIn     = {GpioPort::F,  0,  5, 0xFFU};
inline constexpr PinSpec kHseOut    = {GpioPort::F,  1,  6, 0xFFU};
inline constexpr PinSpec kNrst      = {GpioPort::G, 10,  7, 0xFFU};

}  // namespace board_rev2

namespace icm42688p {

// TDK InvenSense ICM-42688-P Register Map (Bank 0, DS-000347)
inline constexpr std::uint8_t kSpiReadBit         = 0x80U;
inline constexpr std::uint8_t kRegDeviceConfig    = 0x11U;
inline constexpr std::uint8_t kRegDriveConfig     = 0x13U;
inline constexpr std::uint8_t kRegIntConfig       = 0x14U;
inline constexpr std::uint8_t kRegTempData1       = 0x1DU;  // 14B burst start: TEMP(2)+ACCEL(6)+GYRO(6)
inline constexpr std::uint8_t kRegAccelDataX1     = 0x1FU;  // 12B accel+gyro start
inline constexpr std::uint8_t kRegGyroDataX1      = 0x25U;
inline constexpr std::uint8_t kRegIntStatus       = 0x2DU;
inline constexpr std::uint8_t kRegPwrMgmt0        = 0x4EU;
inline constexpr std::uint8_t kRegGyroConfig0     = 0x4FU;
inline constexpr std::uint8_t kRegAccelConfig0    = 0x50U;
inline constexpr std::uint8_t kRegIntConfig0      = 0x63U;
inline constexpr std::uint8_t kRegIntConfig1      = 0x64U;
inline constexpr std::uint8_t kRegIntSource0      = 0x65U;
inline constexpr std::uint8_t kRegWhoAmI          = 0x75U;
inline constexpr std::uint8_t kRegBankSel         = 0x76U;

// Expected chip identifier & register configuration values
inline constexpr std::uint8_t kWhoAmIExpected     = 0x47U;
inline constexpr std::uint8_t kSoftResetCmd       = 0x01U;  // DEVICE_CONFIG[0] = SOFT_RESET_CONFIG
inline constexpr std::uint8_t kInt1PushPullHigh   = 0x03U;  // INT1 active-high (bit0=1), push-pull (bit1=1), pulsed (bit2=0)
inline constexpr std::uint8_t kIntSourceDrdyInt1  = 0x08U;  // INT_SOURCE0[3] = UI_DRDY_INT1_EN
inline constexpr std::uint8_t kPwrMgmt0LnBoth     = 0x0FU;  // GYRO_MODE=11 (LN), ACCEL_MODE=11 (LN)
inline constexpr std::uint8_t kGyroCfg2000Dps1kHz = 0x06U;  // FS_SEL=000 (±2000 dps), ODR=0110 (1 kHz)
inline constexpr std::uint8_t kAccelCfg16g1kHz    = 0x06U;  // FS_SEL=000 (±16 g), ODR=0110 (1 kHz)

// Burst geometry & datasheet sensitivity scale factors
inline constexpr std::size_t kBurstDataBytes      = 14U;    // TEMP(2) + ACCEL(6) + GYRO(6)
inline constexpr float kAccelLsbPerG              = 2048.0f;   // ±16 g full-scale
inline constexpr float kGyroLsbPerDps             = 16.4f;     // ±2000 dps full-scale
inline constexpr float kTempLsbPerDegC            = 132.48f;
inline constexpr float kTempOffsetDegC            = 25.0f;
inline constexpr float kGravityMps2               = 9.80665f;
inline constexpr float kDegToRad                  = 0.01745329251994329577f;

}  // namespace icm42688p

}  // namespace wearable

#endif  // WEARABLE_BOARD_REV2_PINS_HPP
