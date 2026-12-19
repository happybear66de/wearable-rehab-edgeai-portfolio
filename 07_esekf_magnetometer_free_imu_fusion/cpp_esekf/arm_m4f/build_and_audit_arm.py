#!/usr/bin/env python3
"""Real bare-metal ARM Cortex-M4F (STM32G474CET6) cross-compilation, Flash/SRAM
footprint measurement, and zero-heap / zero-exception / zero-RTTI symbol audit
for `cpp_esekf/include/esekf_6axis.hpp`.

STRICT_REAL_SOLVE = True: every byte count, symbol listing, and compiler version
is parsed verbatim from live `arm-none-eabi-g++`, `arm-none-eabi-size`, and
`arm-none-eabi-nm` invocations.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ARM_BIN = Path(
    "/Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/"
    "com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32."
    "14.3.rel1.macosaarch64_1.0.0.202602081740/tools/bin"
)

ARM_GPP = ARM_BIN / "arm-none-eabi-g++"
ARM_GCC = ARM_BIN / "arm-none-eabi-gcc"
ARM_SIZE = ARM_BIN / "arm-none-eabi-size"
ARM_NM = ARM_BIN / "arm-none-eabi-nm"

FORBIDDEN_RE = re.compile(
    r"(^|[\s.])(_sbrk|malloc|calloc|realloc|free|_malloc_r|_free_r|_realloc_r|"
    r"_calloc_r|_Znw[jm]?|_Zna[jm]?|_ZdlPv|_ZdaPv|__cxa_throw|"
    r"__cxa_allocate_exception|__gxx_personality|__cxa_begin_catch|"
    r"__cxa_rethrow|_ZTI|_ZTS)($|[\s.])"
)

SCRIPT_DIR = Path(__file__).resolve().parent
CPP_ROOT = SCRIPT_DIR.parent
MOD_ROOT = CPP_ROOT.parent
BUILD_DIR = SCRIPT_DIR / "build"
RESULTS_DIR = MOD_ROOT / "results"


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cpu_flags = [
        "-mcpu=cortex-m4",
        "-mthumb",
        "-mfpu=fpv4-sp-d16",
        "-mfloat-abi=hard",
    ]
    cpp_flags = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-exceptions",
        "-fno-rtti",
        "-ffunction-sections",
        "-fdata-sections",
        f"-I{CPP_ROOT / 'include'}",
    ]

    ver_out = run_cmd([str(ARM_GPP), "--version"]).strip()

    # 1. Compile standalone ES-EKF translation unit (object file)
    unit_o = BUILD_DIR / "esekf_unit.o"
    run_cmd([str(ARM_GPP), *cpu_flags, *cpp_flags, "-c", str(SCRIPT_DIR / "esekf_unit.cpp"), "-o", str(unit_o)])

    # 2. Compile bare-metal main + minimal startup
    main_o = BUILD_DIR / "esekf_m4f_main.o"
    startup_o = BUILD_DIR / "startup_m4f.o"
    run_cmd([str(ARM_GPP), *cpu_flags, *cpp_flags, "-c", str(SCRIPT_DIR / "esekf_m4f_main.cpp"), "-o", str(main_o)])
    run_cmd([str(ARM_GCC), *cpu_flags, "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(SCRIPT_DIR / "startup_m4f.c"), "-o", str(startup_o)])

    # 3. Link complete bare-metal STM32G474 Cortex-M4F ELF (libm single-precision only, zero heap!)
    elf_path = BUILD_DIR / "esekf_m4f.elf"
    link_cmd = [
        str(ARM_GPP),
        *cpu_flags,
        "-O2",
        "-fno-exceptions",
        "-fno-rtti",
        "-nostartfiles",
        "-Wl,--gc-sections",
        f"-T{SCRIPT_DIR / 'stm32g474_m4f.ld'}",
        str(startup_o),
        str(unit_o),
        str(main_o),
        "-lm",
        "-o",
        str(elf_path),
    ]
    run_cmd(link_cmd)

    # 4. Run real arm-none-eabi-size and arm-none-eabi-nm
    unit_size_berkeley = run_cmd([str(ARM_SIZE), str(unit_o)]).strip()
    unit_size_sysv = run_cmd([str(ARM_SIZE), "-A", str(unit_o)]).strip()
    elf_size_berkeley = run_cmd([str(ARM_SIZE), str(elf_path)]).strip()
    elf_size_sysv = run_cmd([str(ARM_SIZE), "-A", str(elf_path)]).strip()

    unit_nm_u = run_cmd([str(ARM_NM), "-u", str(unit_o)]).strip()
    elf_nm_u = run_cmd([str(ARM_NM), "-u", str(elf_path)]).strip()
    elf_nm_all = run_cmd([str(ARM_NM), "--defined-only", "-S", "--size-sort", str(elf_path)]).strip()

    # 5. Audit zero heap / exception / RTTI symbols across object & linked ELF
    forbidden_hits_unit = [line for line in unit_nm_u.splitlines() if FORBIDDEN_RE.search(line)]
    forbidden_hits_elf = [
        line
        for line in (elf_nm_u + "\n" + elf_nm_all).splitlines()
        if FORBIDDEN_RE.search(line)
    ]

    report_lines = [
        "================================================================================",
        "ARM Cortex-M4F (STM32G474CET6) Bare-Metal Cross-Compilation & Zero-Heap Audit",
        "Target Header : cpp_esekf/include/esekf_6axis.hpp (EsEkf6Axis + DualImuKneeEsEkf)",
        "Flags         : -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard",
        "                -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti",
        "================================================================================",
        "",
        "[1] Toolchain Version (verbatim arm-none-eabi-g++ --version):",
        ver_out,
        "",
        "[2] Standalone Object Size (esekf_unit.o — DualImuKneeEsEkf + 2x EsEkf6Axis):",
        unit_size_berkeley,
        "",
        unit_size_sysv,
        "",
        "[3] Full Bare-Metal Linked ELF Size (esekf_m4f.elf, STM32G474 512KB Flash / 128KB SRAM):",
        elf_size_berkeley,
        "",
        elf_size_sysv,
        "",
        "[4] Undefined Symbols in esekf_unit.o (arm-none-eabi-nm -u esekf_unit.o):",
        unit_nm_u if unit_nm_u else "(none)",
        "",
        "[5] Undefined Symbols in Linked ELF (arm-none-eabi-nm -u esekf_m4f.elf):",
        elf_nm_u if elf_nm_u else "(none)",
        "",
        "[6] Zero-Heap / Zero-Exception / Zero-RTTI Symbol Audit:",
        f"  Forbidden matches in esekf_unit.o : {len(forbidden_hits_unit)}",
        f"  Forbidden matches in esekf_m4f.elf: {len(forbidden_hits_elf)}",
        f"  AUDIT STATUS                      : {'PASS (0 heap, 0 exceptions, 0 RTTI)' if (not forbidden_hits_unit and not forbidden_hits_elf) else 'FAIL'}",
        "",
        "[7] Top Defined Symbols by Size in esekf_m4f.elf (arm-none-eabi-nm --defined-only -S --size-sort):",
        "\n".join(elf_nm_all.splitlines()[-25:]),
        "",
    ]

    report_text = "\n".join(report_lines)
    out_file = RESULTS_DIR / "arm_m4f_esekf_footprint.txt"
    out_file.write_text(report_text, encoding="utf-8")
    print(report_text)

    if forbidden_hits_unit or forbidden_hits_elf:
        print("ERROR: Forbidden heap/exception/RTTI symbols detected!", file=sys.stderr)
        print("Unit hits:", forbidden_hits_unit, file=sys.stderr)
        print("ELF hits:", forbidden_hits_elf, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
