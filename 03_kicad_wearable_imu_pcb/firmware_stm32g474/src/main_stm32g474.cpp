/* Bare-metal STM32G474CET6 (ARM Cortex-M4F) Rev 2.0 Wearable Node Entrypoint.
 * Integrates:
 *   - SPI1 (PA4..PA7) + PB0 EXTI0 -> On-board ICM-42688-P (U4, Thigh)
 *   - SPI2 (PB12..PB15)           -> Off-board ICM-42688-P (J3, Shank)
 *   - ADC1_IN1 (PA0) + DMA1_CH1   -> Biosignal AFE (J4, 1.59 kHz RC AAF) -> EDSP 50Hz Notch + 20-450Hz BP
 *   - USART1 (PA9/PA10)           -> 58B CRC-16/CCITT Binary Telemetry Stream (J5)
 *   - PB9                         -> Blue Status Heartbeat LED (D4)
 */

#include <cstdint>

#include "stm32g474_baremetal_hal.hpp"
#include "wearable_node_app.hpp"

namespace {
wearable::stm32g4::Rev2Spi1Bus g_spi1;
wearable::stm32g4::Rev2Spi2Bus g_spi2;
wearable::stm32g4::Rev2BoardHal g_board_hal;
wearable::WearableNodeApp<wearable::stm32g4::Rev2Spi1Bus,
                          wearable::stm32g4::Rev2Spi2Bus,
                          wearable::stm32g4::Rev2BoardHal>
    g_app(g_spi1, g_spi2, g_board_hal);
}  // namespace

extern "C" void EXTI0_IRQHandler(void) {
  auto* const e = wearable::stm32g4::exti();
  if ((e->PR1 & (1UL << 0)) != 0U) {
    e->PR1 = (1UL << 0);  // Clear EXTI0 pending bit
    g_app.on_imu1_drdy_isr();
  }
}

extern "C" void DMA1_Channel1_IRQHandler(void) {
  auto* const d = wearable::stm32g4::dma1();
  const std::uint32_t isr = d->ISR;
  constexpr std::uint32_t kHtif1 = (1UL << 2);
  constexpr std::uint32_t kTcif1 = (1UL << 1);

  if ((isr & kHtif1) != 0U) {
    d->IFCR = kHtif1;
    g_app.on_adc_dma_half_transfer_isr();
  }
  if ((isr & kTcif1) != 0U) {
    d->IFCR = kTcif1;
    g_app.on_adc_dma_transfer_complete_isr();
  }
}

int main(void) {
  g_board_hal.init_peripherals(
      g_app.adc_dma_raw_buffer(),
      wearable::WearableNodeApp<wearable::stm32g4::Rev2Spi1Bus,
                                wearable::stm32g4::Rev2Spi2Bus,
                                wearable::stm32g4::Rev2BoardHal>::kAdcHalfSamples * 2U);
  g_spi1.init_master_8bit(2U);  // SPI1 clock prescaler /8
  g_spi2.init_master_8bit(2U);  // SPI2 clock prescaler /8

  const bool init_ok = g_app.init();
  if (!init_ok) {
    // Fast fault blink on PB9 LED_STAT if either ICM-42688-P fails WHO_AM_I == 0x47
    while (true) {
      g_board_hal.toggle_status_led();
      g_board_hal.delay_ms(100U);
    }
  }

  // Deterministic zero-heap superloop servicing EXTI0 IMU DRDY, ADC1 Ping-Pong DMA, and USART1 TX
  while (true) {
    g_app.poll_once();
  }
}
