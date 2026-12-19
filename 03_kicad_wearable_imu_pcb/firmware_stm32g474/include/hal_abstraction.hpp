#ifndef WEARABLE_HAL_ABSTRACTION_HPP
#define WEARABLE_HAL_ABSTRACTION_HPP

#include <cstddef>
#include <cstdint>

/**
 * @file hal_abstraction.hpp
 * @brief Zero-virtual-overhead CRTP hardware abstraction layer for SPI, GPIO,
 *        ADC trigger/DMA, and UART telemetry.
 *
 * Allows the exact same ICM-42688-P driver and WearableNodeApp C++17 code to
 * compile both for bare-metal ARM Cortex-M4F (STM32G474CET6, zero vtables /
 * zero RTTI / zero heap) and for host-side Hardware-in-the-Loop (HIL) tests.
 */

namespace wearable {

template <typename Derived>
class SpiBusBase {
 public:
  inline void cs_select() noexcept {
    static_cast<Derived*>(this)->cs_select_impl();
  }

  inline void cs_deselect() noexcept {
    static_cast<Derived*>(this)->cs_deselect_impl();
  }

  inline bool transfer(const std::uint8_t* tx,
                       std::uint8_t* rx,
                       std::size_t len) noexcept {
    return static_cast<Derived*>(this)->transfer_impl(tx, rx, len);
  }

  inline bool write_reg(std::uint8_t reg, std::uint8_t value) noexcept {
    const std::uint8_t tx[2] = {static_cast<std::uint8_t>(reg & 0x7FU), value};
    std::uint8_t rx[2] = {0U, 0U};
    cs_select();
    const bool ok = transfer(tx, rx, 2U);
    cs_deselect();
    return ok;
  }

  inline bool read_reg(std::uint8_t reg, std::uint8_t& out_value) noexcept {
    const std::uint8_t tx[2] = {static_cast<std::uint8_t>(reg | 0x80U), 0x00U};
    std::uint8_t rx[2] = {0U, 0U};
    cs_select();
    const bool ok = transfer(tx, rx, 2U);
    cs_deselect();
    if (ok) {
      out_value = rx[1];
    }
    return ok;
  }

  inline bool read_burst(std::uint8_t start_reg,
                         std::uint8_t* dst,
                         std::size_t len) noexcept {
    if (dst == nullptr || len == 0U || len > 32U) {
      return false;
    }
    std::uint8_t tx[33]{};
    std::uint8_t rx[33]{};
    tx[0] = static_cast<std::uint8_t>(start_reg | 0x80U);
    cs_select();
    const bool ok = transfer(tx, rx, len + 1U);
    cs_deselect();
    if (ok) {
      for (std::size_t i = 0U; i < len; ++i) {
        dst[i] = rx[i + 1U];
      }
    }
    return ok;
  }
};

template <typename Derived>
class BoardHalBase {
 public:
  inline void delay_ms(std::uint32_t ms) noexcept {
    static_cast<Derived*>(this)->delay_ms_impl(ms);
  }

  inline std::uint32_t micros() const noexcept {
    return static_cast<const Derived*>(this)->micros_impl();
  }

  inline void set_status_led(bool on) noexcept {
    static_cast<Derived*>(this)->set_status_led_impl(on);
  }

  inline void toggle_status_led() noexcept {
    static_cast<Derived*>(this)->toggle_status_led_impl();
  }

  inline bool uart_write(const std::uint8_t* data, std::size_t len) noexcept {
    return static_cast<Derived*>(this)->uart_write_impl(data, len);
  }

  inline bool read_imu1_drdy() const noexcept {
    return static_cast<const Derived*>(this)->read_imu1_drdy_impl();
  }
};

}  // namespace wearable

#endif  // WEARABLE_HAL_ABSTRACTION_HPP
