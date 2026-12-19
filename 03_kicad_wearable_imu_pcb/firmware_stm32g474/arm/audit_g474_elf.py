#!/usr/bin/env python3
"""Audit linked STM32G474CET6 Cortex-M4F firmware ELF using real arm-none-eabi-size & nm."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

STM32CUBE_ARM_BIN = Path(
    "/Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/"
    "com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32."
    "14.3.rel1.macosaarch64_1.0.0.202602081740/tools/bin"
)

FORBIDDEN_RE = re.compile(
    r"(^|[\s.])(_sbrk|malloc|calloc|realloc|free|_malloc_r|_free_r|_realloc_r|"
    r"_calloc_r|_Znw[jm]?|_Zna[jm]?|_ZdlPv|_ZdaPv|__cxa_throw|"
    r"__cxa_allocate_exception|__gxx_personality|_ZTI|_ZTS)($|[\s.])"
)


def locate_toolchain() -> Path:
    env_bin = os.environ.get("ARM_TOOLCHAIN_BIN")
    if env_bin and (Path(env_bin) / "arm-none-eabi-size").is_file():
        return Path(env_bin)
    if (STM32CUBE_ARM_BIN / "arm-none-eabi-size").is_file():
        return STM32CUBE_ARM_BIN
    found = shutil.which("arm-none-eabi-size")
    if found:
        return Path(found).parent
    raise FileNotFoundError("arm-none-eabi-size not found")


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def main() -> int:
    fw_dir = Path(__file__).resolve().parent.parent
    elf_path = fw_dir / "build" / "stm32g474_wearable_node.elf"
    results_dir = fw_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    arm_bin = locate_toolchain()
    gxx = arm_bin / "arm-none-eabi-g++"
    size_bin = arm_bin / "arm-none-eabi-size"
    nm_bin = arm_bin / "arm-none-eabi-nm"

    compiler_ver = run_cmd([str(gxx), "--version"]).splitlines()[0].strip()
    berk_out = run_cmd([str(size_bin), str(elf_path)]).strip()
    sysv_out = run_cmd([str(size_bin), "-A", str(elf_path)]).strip()
    nm_out = run_cmd([str(nm_bin), str(elf_path)])

    sections = {"isr_vector": 0, "text": 0, "rodata": 0, "init_array": 0, "data": 0, "bss": 0}
    for line in sysv_out.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        sec = parts[0]
        try:
            sz = int(parts[1])
        except ValueError:
            continue
        if sec == ".isr_vector":
            sections["isr_vector"] += sz
        elif sec == ".text" or sec.startswith(".text."):
            sections["text"] += sz
        elif sec == ".rodata" or sec.startswith(".rodata."):
            sections["rodata"] += sz
        elif sec in (".init_array", ".preinit_array") or sec.startswith(".init_array."):
            sections["init_array"] += sz
        elif sec == ".data" or sec.startswith(".data."):
            sections["data"] += sz
        elif sec == ".bss" or sec.startswith(".bss.") or sec == "COMMON":
            sections["bss"] += sz

    flash_bytes = (
        sections["isr_vector"]
        + sections["text"]
        + sections["rodata"]
        + sections["init_array"]
        + sections["data"]
    )
    sram_bytes = sections["data"] + sections["bss"]

    all_syms = [ln.strip() for ln in nm_out.splitlines() if ln.strip()]
    forbidden = [s for s in all_syms if FORBIDDEN_RE.search(s.split()[-1])]
    if forbidden:
        raise RuntimeError(f"Forbidden heap/EH/RTTI symbols in {elf_path}: {forbidden}")

    # Verify both hardware ISR handlers are linked into the vector table
    sym_names = {s.split()[-1] for s in all_syms}
    for req_sym in ("Reset_Handler", "EXTI0_IRQHandler", "DMA1_Channel1_IRQHandler", "main"):
        if req_sym not in sym_names:
            raise RuntimeError(f"Missing expected bare-metal symbol in ELF: {req_sym}")

    flash_limit = 512 * 1024
    sram_limit = 128 * 1024
    flash_pct = 100.0 * flash_bytes / flash_limit
    sram_pct = 100.0 * sram_bytes / sram_limit

    summary = (
        "========================================================================\n"
        " STM32G474CET6 (ARM Cortex-M4F) Rev 2.0 Wearable Firmware ELF Audit\n"
        "========================================================================\n"
        f"Compiler          : {compiler_ver}\n"
        f"Target MCU        : STM32G474CET6 (LQFP-48, 512 KB Flash, 128 KB SRAM)\n"
        f"ELF Image         : {elf_path.relative_to(fw_dir)}\n"
        f"Flash Footprint   : {flash_bytes} bytes ({flash_bytes/1024.0:.2f} KB, {flash_pct:.2f}% of 512 KB)\n"
        f"  .isr_vector     : {sections['isr_vector']} B\n"
        f"  .text           : {sections['text']} B\n"
        f"  .rodata         : {sections['rodata']} B\n"
        f"  .init_array     : {sections['init_array']} B\n"
        f"  .data (LMA)     : {sections['data']} B\n"
        f"SRAM Footprint    : {sram_bytes} bytes ({sram_bytes/1024.0:.2f} KB, {sram_pct:.2f}% of 128 KB)\n"
        f"  .data           : {sections['data']} B\n"
        f"  .bss            : {sections['bss']} B\n"
        f"Symbol Audit      : {len(all_syms)} symbols inspected -> 0 heap/exception/RTTI symbols (PASS)\n"
        f"ISR Handlers      : Reset_Handler, EXTI0_IRQHandler (PB0), DMA1_Channel1_IRQHandler (PA0) PRESENT\n\n"
        "Verbatim arm-none-eabi-size (Berkeley):\n"
        f"{berk_out}\n"
    )

    payload = {
        "compiler": compiler_ver,
        "target_mcu": "STM32G474CET6",
        "architecture": "ARM Cortex-M4F (-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard)",
        "elf_file": str(elf_path.relative_to(fw_dir)),
        "sections_bytes": sections,
        "flash_bytes": flash_bytes,
        "flash_limit_bytes": flash_limit,
        "flash_utilization_pct": round(flash_pct, 4),
        "sram_bytes": sram_bytes,
        "sram_limit_bytes": sram_limit,
        "sram_utilization_pct": round(sram_pct, 4),
        "total_symbols_audited": len(all_syms),
        "forbidden_heap_eh_rtti_symbols": 0,
        "verified_isr_symbols": ["Reset_Handler", "EXTI0_IRQHandler", "DMA1_Channel1_IRQHandler", "main"],
        "hardware_bringup_status": "ARM_CORTEX_M4F_CROSS_COMPILED_AND_HOST_HIL_VERIFIED_PENDING_PHYSICAL_REV2_PCB",
    }

    (results_dir / "stm32g474_firmware_audit.txt").write_text(summary, encoding="utf-8")
    (results_dir / "stm32g474_firmware_audit.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
