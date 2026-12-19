/* Minimal STM32H723ZG (ARM Cortex-M7) startup with CP10/CP11 FPU enable. */

#include <stdint.h>

extern uint32_t _estack;
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;

extern int main(void);

void Reset_Handler(void);
void Default_Handler(void);

void Default_Handler(void) {
  while (1) {
    __asm volatile("nop");
  }
}

void Reset_Handler(void) {
  /* Enable Cortex-M7 CP10/CP11 hardware FPU */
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

  (void)main();

  while (1) {
    __asm volatile("wfi");
  }
}

__attribute__((section(".isr_vector"), used))
const uint32_t g_pfnVectors[16] = {
    (uint32_t)&_estack,
    (uint32_t)Reset_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    0U, 0U, 0U, 0U,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    0U,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler
};
