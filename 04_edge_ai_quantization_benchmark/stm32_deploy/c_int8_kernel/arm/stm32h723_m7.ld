/* Bare-metal linker script for STM32H723ZG (ARM Cortex-M7, 550 MHz)
 * Flash   : 1024 KB @ 0x08000000
 * DTCMRAM :  128 KB @ 0x20000000
 * AXISRAM :  320 KB @ 0x24000000
 */

ENTRY(Reset_Handler)

MEMORY
{
  FLASH   (rx) : ORIGIN = 0x08000000, LENGTH = 1024K
  DTCMRAM (rw) : ORIGIN = 0x20000000, LENGTH = 128K
  AXISRAM (rw) : ORIGIN = 0x24000000, LENGTH = 320K
}

_estack = ORIGIN(AXISRAM) + LENGTH(AXISRAM);

SECTIONS
{
  .isr_vector :
  {
    . = ALIGN(4);
    KEEP(*(.isr_vector))
    . = ALIGN(4);
  } > FLASH

  .text :
  {
    . = ALIGN(4);
    *(.text)
    *(.text*)
    *(.glue_7)
    *(.glue_7t)
    *(.eh_frame)
    . = ALIGN(4);
    _etext = .;
  } > FLASH

  .rodata :
  {
    . = ALIGN(4);
    *(.rodata)
    *(.rodata*)
    . = ALIGN(4);
  } > FLASH

  _sidata = LOADADDR(.data);

  .data :
  {
    . = ALIGN(4);
    _sdata = .;
    *(.data)
    *(.data*)
    . = ALIGN(4);
    _edata = .;
  } > AXISRAM AT > FLASH

  .bss (NOLOAD) :
  {
    . = ALIGN(32);
    _sbss = .;
    *(.bss)
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    _ebss = .;
  } > AXISRAM

  /DISCARD/ :
  {
    *(.ARM.exidx*)
    *(.ARM.extab*)
    *(.comment)
  }
}
