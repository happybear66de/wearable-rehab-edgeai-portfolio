/* Minimal bare-metal ARM Cortex-M4F startup (STM32G474 / STM32F407) */
#include <stdint.h>

extern uint32_t _estack;
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;

int main(void);
void Reset_Handler(void);
void Default_Handler(void);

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
    (uint32_t)Default_Handler,
};

void Reset_Handler(void) {
  /* Enable Cortex-M4F FPU (CPACR CP10 & CP11 full access) */
  volatile uint32_t *cpacr = (volatile uint32_t *)0xE000ED88U;
  *cpacr |= (0xFU << 20);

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
  }
}

void Default_Handler(void) {
  while (1) {
  }
}
