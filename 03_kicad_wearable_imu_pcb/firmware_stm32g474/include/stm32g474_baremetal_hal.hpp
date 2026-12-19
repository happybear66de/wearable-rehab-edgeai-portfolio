#ifndef WEARABLE_STM32G474_BAREMETAL_HAL_HPP
#define WEARABLE_STM32G474_BAREMETAL_HAL_HPP

#include <cstddef>
#include <cstdint>

#include "board_rev2_pins.hpp"
#include "hal_abstraction.hpp"

/**
 * @file stm32g474_baremetal_hal.hpp
 * @brief Register-level STM32G474CET6 (RM0440) CRTP HAL drivers implementing
 *        the Rev 2.0 PCB pinout (SPI1 PA4..PA7 + PB0 EXTI0, SPI2 PB12..PB15,
 *        ADC1_IN1 PA0 + DMA1_CH1, USART1 PA9/PA10, PB9 LED_STAT, TIM2 1 MHz clock).
 */

namespace wearable {
namespace stm32g4 {

struct GpioRegs {
  volatile std::uint32_t MODER;
  volatile std::uint32_t OTYPER;
  volatile std::uint32_t OSPEEDR;
  volatile std::uint32_t PUPDR;
  volatile std::uint32_t IDR;
  volatile std::uint32_t ODR;
  volatile std::uint32_t BSRR;
  volatile std::uint32_t LCKR;
  volatile std::uint32_t AFR[2];
  volatile std::uint32_t BRR;
};

struct RccRegs {
  volatile std::uint32_t CR;
  volatile std::uint32_t ICSCR;
  volatile std::uint32_t CFGR;
  volatile std::uint32_t PLLCFGR;
  volatile std::uint32_t RESERVED0[2];
  volatile std::uint32_t CIER;
  volatile std::uint32_t CIFR;
  volatile std::uint32_t CICR;
  volatile std::uint32_t RESERVED1;
  volatile std::uint32_t AHB1RSTR;
  volatile std::uint32_t AHB2RSTR;
  volatile std::uint32_t AHB3RSTR;
  volatile std::uint32_t RESERVED2;
  volatile std::uint32_t APB1RSTR1;
  volatile std::uint32_t APB1RSTR2;
  volatile std::uint32_t APB2RSTR;
  volatile std::uint32_t RESERVED3;
  volatile std::uint32_t AHB1ENR;
  volatile std::uint32_t AHB2ENR;
  volatile std::uint32_t AHB3ENR;
  volatile std::uint32_t RESERVED4;
  volatile std::uint32_t APB1ENR1;
  volatile std::uint32_t APB1ENR2;
  volatile std::uint32_t APB2ENR;
};

struct SpiRegs {
  volatile std::uint32_t CR1;
  volatile std::uint32_t CR2;
  volatile std::uint32_t SR;
  volatile std::uint32_t DR;
};

struct UsartRegs {
  volatile std::uint32_t CR1;
  volatile std::uint32_t CR2;
  volatile std::uint32_t CR3;
  volatile std::uint32_t BRR;
  volatile std::uint32_t GTPR;
  volatile std::uint32_t RTOR;
  volatile std::uint32_t RQR;
  volatile std::uint32_t ISR;
  volatile std::uint32_t ICR;
  volatile std::uint32_t RDR;
  volatile std::uint32_t TDR;
};

struct TimRegs {
  volatile std::uint32_t CR1;
  volatile std::uint32_t CR2;
  volatile std::uint32_t SMCR;
  volatile std::uint32_t DIER;
  volatile std::uint32_t SR;
  volatile std::uint32_t EGR;
  volatile std::uint32_t CCMR1;
  volatile std::uint32_t CCMR2;
  volatile std::uint32_t CCER;
  volatile std::uint32_t CNT;
  volatile std::uint32_t PSC;
  volatile std::uint32_t ARR;
};

struct ExtiRegs {
  volatile std::uint32_t IMR1;
  volatile std::uint32_t EMR1;
  volatile std::uint32_t RTSR1;
  volatile std::uint32_t FTSR1;
  volatile std::uint32_t SWIER1;
  volatile std::uint32_t PR1;
};

struct SyscfgRegs {
  volatile std::uint32_t MEMRMP;
  volatile std::uint32_t CFGR1;
  volatile std::uint32_t EXTICR[4];
};

struct DmaChannelRegs {
  volatile std::uint32_t CCR;
  volatile std::uint32_t CNDTR;
  volatile std::uint32_t CPAR;
  volatile std::uint32_t CMAR;
  volatile std::uint32_t RESERVED;
};

struct DmaRegs {
  volatile std::uint32_t ISR;
  volatile std::uint32_t IFCR;
  DmaChannelRegs CH[8];
};

struct AdcRegs {
  volatile std::uint32_t ISR;
  volatile std::uint32_t IER;
  volatile std::uint32_t CR;
  volatile std::uint32_t CFGR;
  volatile std::uint32_t CFGR2;
  volatile std::uint32_t SMPR1;
  volatile std::uint32_t SMPR2;
  volatile std::uint32_t RESERVED0;
  volatile std::uint32_t TR1;
  volatile std::uint32_t TR2;
  volatile std::uint32_t TR3;
  volatile std::uint32_t RESERVED1;
  volatile std::uint32_t SQR1;
  volatile std::uint32_t SQR2;
  volatile std::uint32_t SQR3;
  volatile std::uint32_t SQR4;
  volatile std::uint32_t DR;
};

// RM0440 Memory-Mapped Peripheral Base Addresses
inline constexpr std::uintptr_t kRccBase     = 0x40021000UL;
inline constexpr std::uintptr_t kGpioABase   = 0x48000000UL;
inline constexpr std::uintptr_t kGpioBBase   = 0x48000400UL;
inline constexpr std::uintptr_t kSpi1Base    = 0x40013000UL;
inline constexpr std::uintptr_t kSpi2Base    = 0x40003800UL;
inline constexpr std::uintptr_t kUsart1Base  = 0x40013800UL;
inline constexpr std::uintptr_t kTim2Base    = 0x40000000UL;
inline constexpr std::uintptr_t kSyscfgBase  = 0x40010000UL;
inline constexpr std::uintptr_t kExtiBase    = 0x40010400UL;
inline constexpr std::uintptr_t kDma1Base    = 0x40020000UL;
inline constexpr std::uintptr_t kDmamux1Base = 0x40020800UL;
inline constexpr std::uintptr_t kAdc1Base    = 0x50000000UL;
inline constexpr std::uintptr_t kNvicIser0   = 0xE000E100UL;

inline RccRegs* rcc() noexcept { return reinterpret_cast<RccRegs*>(kRccBase); }
inline GpioRegs* gpioa() noexcept { return reinterpret_cast<GpioRegs*>(kGpioABase); }
inline GpioRegs* gpiob() noexcept { return reinterpret_cast<GpioRegs*>(kGpioBBase); }
inline SpiRegs* spi1() noexcept { return reinterpret_cast<SpiRegs*>(kSpi1Base); }
inline SpiRegs* spi2() noexcept { return reinterpret_cast<SpiRegs*>(kSpi2Base); }
inline UsartRegs* usart1() noexcept { return reinterpret_cast<UsartRegs*>(kUsart1Base); }
inline TimRegs* tim2() noexcept { return reinterpret_cast<TimRegs*>(kTim2Base); }
inline SyscfgRegs* syscfg() noexcept { return reinterpret_cast<SyscfgRegs*>(kSyscfgBase); }
inline ExtiRegs* exti() noexcept { return reinterpret_cast<ExtiRegs*>(kExtiBase); }
inline DmaRegs* dma1() noexcept { return reinterpret_cast<DmaRegs*>(kDma1Base); }
inline AdcRegs* adc1() noexcept { return reinterpret_cast<AdcRegs*>(kAdc1Base); }

inline void configure_gpio_pin(GpioRegs* port,
                               std::uint8_t pin,
                               std::uint32_t mode,
                               std::uint8_t af = 0U,
                               std::uint32_t speed = 2U) noexcept {
  const std::uint32_t shift2 = static_cast<std::uint32_t>(pin) * 2U;
  port->MODER = (port->MODER & ~(0x3UL << shift2)) | ((mode & 0x3UL) << shift2);
  port->OSPEEDR = (port->OSPEEDR & ~(0x3UL << shift2)) | ((speed & 0x3UL) << shift2);
  if (mode == 2U) {
    const std::size_t idx = (pin < 8U) ? 0U : 1U;
    const std::uint32_t af_shift = static_cast<std::uint32_t>(pin & 7U) * 4U;
    port->AFR[idx] = (port->AFR[idx] & ~(0xFUL << af_shift)) |
                     (static_cast<std::uint32_t>(af & 0xFU) << af_shift);
  }
}

template <std::uintptr_t SpiBaseAddr, std::uintptr_t CsPortAddr, std::uint8_t CsPin>
class BareMetalSpiBus : public SpiBusBase<BareMetalSpiBus<SpiBaseAddr, CsPortAddr, CsPin>> {
 public:
  void init_master_8bit(std::uint32_t br_div_code = 3U) noexcept {
    // Default CS high (inactive)
    cs_deselect_impl();

    SpiRegs* const spi = reinterpret_cast<SpiRegs*>(SpiBaseAddr);
    spi->CR1 = 0U;
    // CR2: FRXTH=1 (bit 12, 8-bit RXNE threshold), DS=0111 (bits 11:8, 8-bit frame)
    spi->CR2 = (1UL << 12) | (7UL << 8);
    // CR1: SSM=1 (bit 9), SSI=1 (bit 8), MSTR=1 (bit 2), BR[2:0] (bits 5:3), SPE=1 (bit 6)
    spi->CR1 = (1UL << 9) | (1UL << 8) | ((br_div_code & 0x7UL) << 3) | (1UL << 2) | (1UL << 6);
  }

  inline void cs_select_impl() noexcept {
    GpioRegs* const port = reinterpret_cast<GpioRegs*>(CsPortAddr);
    port->BSRR = (1UL << (static_cast<std::uint32_t>(CsPin) + 16U));
  }

  inline void cs_deselect_impl() noexcept {
    GpioRegs* const port = reinterpret_cast<GpioRegs*>(CsPortAddr);
    port->BSRR = (1UL << static_cast<std::uint32_t>(CsPin));
  }

  inline bool transfer_impl(const std::uint8_t* tx,
                            std::uint8_t* rx,
                            std::size_t len) noexcept {
    SpiRegs* const spi = reinterpret_cast<SpiRegs*>(SpiBaseAddr);
    volatile std::uint8_t* const dr8 = reinterpret_cast<volatile std::uint8_t*>(&spi->DR);
    constexpr std::uint32_t kSrRxne = (1UL << 0);
    constexpr std::uint32_t kSrTxe  = (1UL << 1);
    constexpr std::uint32_t kSrBsy  = (1UL << 7);

    for (std::size_t i = 0U; i < len; ++i) {
      std::uint32_t guard = 100000UL;
      while (((spi->SR & kSrTxe) == 0U) && (guard-- > 0U)) {}
      if (guard == 0U) {
        return false;
      }
      *dr8 = (tx != nullptr) ? tx[i] : 0x00U;

      guard = 100000UL;
      while (((spi->SR & kSrRxne) == 0U) && (guard-- > 0U)) {}
      if (guard == 0U) {
        return false;
      }
      const std::uint8_t byte = *dr8;
      if (rx != nullptr) {
        rx[i] = byte;
      }
    }

    std::uint32_t bsy_guard = 100000UL;
    while (((spi->SR & kSrBsy) != 0U) && (bsy_guard-- > 0U)) {}
    return bsy_guard > 0U;
  }
};

using Rev2Spi1Bus = BareMetalSpiBus<kSpi1Base, kGpioABase, board_rev2::kSpi1Cs1.pin>;
using Rev2Spi2Bus = BareMetalSpiBus<kSpi2Base, kGpioBBase, board_rev2::kSpi2Cs2.pin>;

class Rev2BoardHal : public BoardHalBase<Rev2BoardHal> {
 public:
  /**
   * @brief Initialize Rev 2.0 clocks, GPIO pinmux (SPI1, SPI2, EXTI0, PA0 ADC1,
   *        USART1 PA9/PA10, PB9 LED_STAT), TIM2 1 MHz microsecond counter, and ADC1 DMA.
   */
  void init_peripherals(std::uint16_t* adc_dma_buf,
                        std::size_t adc_total_samples,
                        std::uint32_t pclk_hz = 16000000UL,
                        std::uint32_t uart_baud = 921600UL) noexcept {
    RccRegs* const r = rcc();
    // Enable DMA1 + DMAMUX1, GPIOA + GPIOB + ADC12, TIM2 + SPI2, SYSCFG + SPI1 + USART1
    r->AHB1ENR  |= (1UL << 0) | (1UL << 2);
    r->AHB2ENR  |= (1UL << 0) | (1UL << 1) | (1UL << 13);
    r->APB1ENR1 |= (1UL << 0) | (1UL << 14);
    r->APB2ENR  |= (1UL << 0) | (1UL << 12) | (1UL << 14);

    // SPI1 pins: PA4 (CS1 GPIO out), PA5/PA6/PA7 (AF5)
    configure_gpio_pin(gpioa(), board_rev2::kSpi1Cs1.pin, 1U, 0U, 3U);
    configure_gpio_pin(gpioa(), board_rev2::kSpi1Sck.pin, 2U, board_rev2::kSpi1Sck.af, 3U);
    configure_gpio_pin(gpioa(), board_rev2::kSpi1Miso.pin, 2U, board_rev2::kSpi1Miso.af, 3U);
    configure_gpio_pin(gpioa(), board_rev2::kSpi1Mosi.pin, 2U, board_rev2::kSpi1Mosi.af, 3U);

    // IMU1 INT1 DRDY: PB0 input -> EXTI0 rising-edge interrupt
    configure_gpio_pin(gpiob(), board_rev2::kImu1Int1.pin, 0U, 0U, 1U);
    syscfg()->EXTICR[0] = (syscfg()->EXTICR[0] & ~0xFUL) | 0x1UL;  // PB0 -> EXTI0
    exti()->RTSR1 |= (1UL << 0);
    exti()->IMR1  |= (1UL << 0);

    // SPI2 pins: PB12 (CS2 GPIO out), PB13/PB14/PB15 (AF5)
    configure_gpio_pin(gpiob(), board_rev2::kSpi2Cs2.pin, 1U, 0U, 3U);
    configure_gpio_pin(gpiob(), board_rev2::kSpi2Sck.pin, 2U, board_rev2::kSpi2Sck.af, 3U);
    configure_gpio_pin(gpiob(), board_rev2::kSpi2Miso.pin, 2U, board_rev2::kSpi2Miso.af, 3U);
    configure_gpio_pin(gpiob(), board_rev2::kSpi2Mosi.pin, 2U, board_rev2::kSpi2Mosi.af, 3U);

    // Analog biosignal AFE input: PA0 (ADC1_IN1) analog mode (MODER = 11)
    configure_gpio_pin(gpioa(), board_rev2::kBioAdcIn.pin, 3U, 0U, 0U);

    // USART1 telemetry: PA9 (TX AF7), PA10 (RX AF7)
    configure_gpio_pin(gpioa(), board_rev2::kUart1Tx.pin, 2U, board_rev2::kUart1Tx.af, 2U);
    configure_gpio_pin(gpioa(), board_rev2::kUart1Rx.pin, 2U, board_rev2::kUart1Rx.af, 2U);
    usart1()->CR1 = 0U;
    usart1()->BRR = (pclk_hz + (uart_baud / 2U)) / uart_baud;
    usart1()->CR1 = (1UL << 0) | (1UL << 2) | (1UL << 3);  // UE | RE | TE

    // Status Heartbeat LED (D4): PB9 push-pull output
    configure_gpio_pin(gpiob(), board_rev2::kLedStat.pin, 1U, 0U, 1U);
    set_status_led_impl(false);

    // Free-running 32-bit 1 MHz microsecond timer (TIM2)
    tim2()->CR1 = 0U;
    tim2()->PSC = (pclk_hz / 1000000UL) - 1UL;
    tim2()->ARR = 0xFFFFFFFFUL;
    tim2()->EGR = 1UL;  // UG
    tim2()->CR1 = 1UL;  // CEN

    // Configure DMA1 Channel 1 circular ping-pong transfer from ADC1->DR
    volatile std::uint32_t* const dmamux_c0 =
        reinterpret_cast<volatile std::uint32_t*>(kDmamux1Base);
    *dmamux_c0 = 5UL;  // RM0440 Table 91: DMAREQ_ID 5 = ADC1

    DmaChannelRegs& ch1 = dma1()->CH[0];
    ch1.CCR = 0U;
    ch1.CPAR = static_cast<std::uint32_t>(kAdc1Base + 0x40UL);  // ADC1->DR
    ch1.CMAR = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(adc_dma_buf));
    ch1.CNDTR = static_cast<std::uint32_t>(adc_total_samples);
    // PSIZE=16b (01), MSIZE=16b (01), MINC=1, CIRC=1, HTIE=1, TCIE=1, EN=1
    ch1.CCR = (1UL << 10) | (1UL << 8) | (1UL << 7) | (1UL << 5) |
              (1UL << 2) | (1UL << 1) | (1UL << 0);

    // Configure ADC1 Channel 1 (PA0) circular DMA mode
    adc1()->SQR1 = (static_cast<std::uint32_t>(board_rev2::kBioAdcChannel) << 6);  // SQ1 = IN1, L=0 (1 conv)
    adc1()->CFGR = (1UL << 1) | (1UL << 0);  // DMACFG=1 (circular), DMAEN=1

    // Enable NVIC IRQ6 (EXTI0) and IRQ11 (DMA1_Channel1)
    volatile std::uint32_t* const nvic_iser0 =
        reinterpret_cast<volatile std::uint32_t*>(kNvicIser0);
    *nvic_iser0 = (1UL << 6) | (1UL << 11);
  }

  inline void delay_ms_impl(std::uint32_t ms) noexcept {
    const std::uint32_t start = micros_impl();
    const std::uint32_t wait_us = ms * 1000UL;
    while (static_cast<std::uint32_t>(micros_impl() - start) < wait_us) {
      __asm volatile("nop");
    }
  }

  inline std::uint32_t micros_impl() const noexcept {
    return tim2()->CNT;
  }

  inline void set_status_led_impl(bool on) noexcept {
    constexpr std::uint32_t bit = 1UL << board_rev2::kLedStat.pin;
    gpiob()->BSRR = on ? bit : (bit << 16U);
  }

  inline void toggle_status_led_impl() noexcept {
    constexpr std::uint32_t bit = 1UL << board_rev2::kLedStat.pin;
    const bool is_high = (gpiob()->ODR & bit) != 0U;
    set_status_led_impl(!is_high);
  }

  inline bool uart_write_impl(const std::uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr) {
      return false;
    }
    UsartRegs* const u = usart1();
    constexpr std::uint32_t kIsrTxe = (1UL << 7);
    for (std::size_t i = 0U; i < len; ++i) {
      std::uint32_t guard = 200000UL;
      while (((u->ISR & kIsrTxe) == 0U) && (guard-- > 0U)) {}
      if (guard == 0U) {
        return false;
      }
      u->TDR = data[i];
    }
    return true;
  }

  inline bool read_imu1_drdy_impl() const noexcept {
    return (gpiob()->IDR & (1UL << board_rev2::kImu1Int1.pin)) != 0U;
  }
};

}  // namespace stm32g4
}  // namespace wearable

#endif  // WEARABLE_STM32G474_BAREMETAL_HAL_HPP
