/* Minimal ARM Cortex-M4F / Cortex-M7 bare-metal startup file for EDSP footprint audit.
 * Zero heap, zero libc runtime initialization bloat; enables hardware FPU (CP10/CP11),
 * copies .data, zeroes .bss, runs static C++ constructors (if any), and calls main().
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

void Default_Handler(void) {
  while (1) {
    __asm volatile("nop");
  }
}

void Reset_Handler(void) {
  /* Enable CP10 and CP11 full access (hardware FPU on Cortex-M4F / Cortex-M7) */
  volatile uint32_t *const scb_cpacr = (volatile uint32_t *)0xE000ED88UL;
  *scb_cpacr |= (0xFUL << 20);
  __asm volatile("dsb" ::: "memory");
  __asm volatile("isb" ::: "memory");

  /* Copy initialized .data from Flash to SRAM */
  uint32_t *src = &_sidata;
  uint32_t *dst = &_sdata;
  while (dst < &_edata) {
    *dst++ = *src++;
  }

  /* Zero-initialize .bss */
  dst = &_sbss;
  while (dst < &_ebss) {
    *dst++ = 0U;
  }

  /* Invoke static C++ constructors if present */
  for (init_fn_t *fn = __init_array_start; fn < __init_array_end; ++fn) {
    (*fn)();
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
    (uint32_t)Default_Handler  /* SysTick */
};
