/* Minimal STM32G474CET6 (ARM Cortex-M4F) startup & NVIC vector table.
 * Wires EXTI0_IRQHandler (IRQ6, PB0 ICM-42688-P DRDY) and
 * DMA1_Channel1_IRQHandler (IRQ11, PA0 ADC1_IN1 circular ping-pong DMA).
 */

#include <stdint.h>

extern uint32_t _estack;
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;

typedef void (*init_fn_t)(void);
extern init_fn_t __init_array_start[];
extern init_fn_t __init_array_end[];

extern int main(void);

void Reset_Handler(void);
void Default_Handler(void);
void EXTI0_IRQHandler(void) __attribute__((weak, alias("Default_Handler")));
void DMA1_Channel1_IRQHandler(void) __attribute__((weak, alias("Default_Handler")));

void Default_Handler(void) {
  while (1) {
    __asm volatile("nop");
  }
}

void Reset_Handler(void) {
  /* Enable hardware FPU CP10/CP11 on Cortex-M4F */
  volatile uint32_t *const scb_cpacr = (volatile uint32_t *)0xE000ED88UL;
  *scb_cpacr |= (0xFUL << 20);
  __asm volatile("dsb" ::: "memory");
  __asm volatile("isb" ::: "memory");

  uint32_t *src = &_sidata;
  uint32_t *dst = &_sdata;
  while (dst < &_edata) {
    *dst++ = *src++;
  }

  dst = &_sbss;
  while (dst < &_ebss) {
    *dst++ = 0U;
  }

  for (init_fn_t *fn = __init_array_start; fn < __init_array_end; ++fn) {
    (*fn)();
  }

  (void)main();

  while (1) {
    __asm volatile("wfi");
  }
}

/* Vector table: 16 Cortex-M4 core exceptions + first 16 STM32G474 NVIC IRQs (covers IRQ6 & IRQ11) */
__attribute__((section(".isr_vector"), used))
const uint32_t g_pfnVectors[32] = {
    (uint32_t)&_estack,
    (uint32_t)Reset_Handler,
    (uint32_t)Default_Handler, /* NMI */
    (uint32_t)Default_Handler, /* HardFault */
    (uint32_t)Default_Handler, /* MemManage */
    (uint32_t)Default_Handler, /* BusFault */
    (uint32_t)Default_Handler, /* UsageFault */
    0U, 0U, 0U, 0U,
    (uint32_t)Default_Handler, /* SVCall */
    (uint32_t)Default_Handler, /* DebugMon */
    0U,
    (uint32_t)Default_Handler, /* PendSV */
    (uint32_t)Default_Handler, /* SysTick */
    /* External IRQs (STM32G474 RM0440 Table 93) */
    (uint32_t)Default_Handler,          /* IRQ0  : WWDG */
    (uint32_t)Default_Handler,          /* IRQ1  : PVD_PVM */
    (uint32_t)Default_Handler,          /* IRQ2  : RTC_TAMP_LSECSS */
    (uint32_t)Default_Handler,          /* IRQ3  : RTC_WKUP */
    (uint32_t)Default_Handler,          /* IRQ4  : FLASH */
    (uint32_t)Default_Handler,          /* IRQ5  : RCC */
    (uint32_t)EXTI0_IRQHandler,         /* IRQ6  : EXTI0 (PB0 IMU1_INT1 DRDY) */
    (uint32_t)Default_Handler,          /* IRQ7  : EXTI1 */
    (uint32_t)Default_Handler,          /* IRQ8  : EXTI2 */
    (uint32_t)Default_Handler,          /* IRQ9  : EXTI3 */
    (uint32_t)Default_Handler,          /* IRQ10 : EXTI4 */
    (uint32_t)DMA1_Channel1_IRQHandler, /* IRQ11 : DMA1_CH1 (PA0 ADC1_IN1 Ping-Pong) */
    (uint32_t)Default_Handler,          /* IRQ12 : DMA1_CH2 */
    (uint32_t)Default_Handler,          /* IRQ13 : DMA1_CH3 */
    (uint32_t)Default_Handler,          /* IRQ14 : DMA1_CH4 */
    (uint32_t)Default_Handler           /* IRQ15 : DMA1_CH5 */
};
