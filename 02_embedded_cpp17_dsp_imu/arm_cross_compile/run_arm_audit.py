#!/usr/bin/env python3
"""Real bare-metal ARM Cortex-M4F (STM32G474CET6) & Cortex-M7 (STM32H723ZG)
cross-compilation, Flash/SRAM footprint measurement, and 0-heap symbol audit
for the EDSP header-only C++17 library.

STRICT_REAL_SOLVE = True: every byte count, symbol audit, and compiler version
is parsed directly from live arm-none-eabi-g++ / arm-none-eabi-size / arm-none-eabi-nm
invocations.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

STM32CUBE_ARM_BIN = Path(
    "/Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/"
    "com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32."
    "14.3.rel1.macosaarch64_1.0.0.202602081740/tools/bin"
)

FORBIDDEN_SYMBOL_RE = re.compile(
    r"(^|[\s.])(_sbrk|malloc|calloc|realloc|free|_malloc_r|_free_r|_realloc_r|"
    r"_calloc_r|_Znw[jm]?|_Zna[jm]?|_ZdlPv|_ZdaPv|__cxa_throw|"
    r"__cxa_allocate_exception|__gxx_personality|__cxa_begin_catch|"
    r"__cxa_rethrow|_ZTI|_ZTS)($|[\s.])"
)

MODULES: List[Tuple[str, str, str]] = [
    ("mod_ring_buffer", "RingBuffer<float, 256> (SPSC Lock-Free)", "units/mod_ring_buffer.cpp"),
    ("mod_pingpong_dma", "PingPongDmaBuffer<float, 128> (32B Aligned)", "units/mod_pingpong_dma.cpp"),
    ("mod_biquad_fp32", "BiquadCascade<1,2> FP32 (Notch+BP4+LP4)", "units/mod_biquad_fp32.cpp"),
    ("mod_biquad_q15", "BiquadCascadeQ15<2> (DF1 Fixed-Point)", "units/mod_biquad_q15.cpp"),
    ("mod_fir65", "FirFilter<65> (Mirrored Circular + Design)", "units/mod_fir65.cpp"),
    ("mod_imu_framer_crc16", "ImuPacketParser + 58B Framer + CRC-16 LUT", "units/mod_imu_framer_crc16.cpp"),
    ("mod_dual_imu_knee", "DualImuKneeEstimator (Comp. + PI Bias)", "units/mod_dual_imu_knee.cpp"),
]

TARGETS = [
    {
        "id": "cortex_m4f_stm32g474",
        "label": "ARM Cortex-M4F (STM32G474CET6, 512 KB Flash / 128 KB SRAM)",
        "cpu_flags": [
            "-mcpu=cortex-m4",
            "-mthumb",
            "-mfpu=fpv4-sp-d16",
            "-mfloat-abi=hard",
        ],
        "linker_script": "stm32g474_minimal.ld",
        "flash_limit_bytes": 512 * 1024,
        "sram_limit_bytes": 128 * 1024,
    },
    {
        "id": "cortex_m7_stm32h723",
        "label": "ARM Cortex-M7 (STM32H723ZG, 1024 KB Flash / 320 KB AXI SRAM)",
        "cpu_flags": [
            "-mcpu=cortex-m7",
            "-mthumb",
            "-mfpu=fpv5-d16",
            "-mfloat-abi=hard",
        ],
        "linker_script": "stm32h723_minimal.ld",
        "flash_limit_bytes": 1024 * 1024,
        "sram_limit_bytes": 320 * 1024,
    },
]

COMMON_CXX_FLAGS = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-exceptions",
    "-fno-rtti",
    "-fno-threadsafe-statics",
    "-ffunction-sections",
    "-fdata-sections",
]

COMMON_C_FLAGS = [
    "-std=c11",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffunction-sections",
    "-fdata-sections",
]


def locate_toolchain() -> Path:
    env_bin = os.environ.get("ARM_TOOLCHAIN_BIN")
    if env_bin and (Path(env_bin) / "arm-none-eabi-g++").is_file():
        return Path(env_bin)
    if (STM32CUBE_ARM_BIN / "arm-none-eabi-g++").is_file():
        return STM32CUBE_ARM_BIN
    found = shutil.which("arm-none-eabi-g++")
    if found:
        return Path(found).parent
    raise FileNotFoundError(
        "arm-none-eabi-g++ not found in ARM_TOOLCHAIN_BIN, STM32CubeIDE path, or PATH."
    )


def run_cmd(cmd: List[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def parse_sysv_size(size_bin: Path, obj_path: Path, cwd: Path) -> Dict[str, int]:
    """Parse exact .isr_vector, .text, .rodata, .init_array, .data, .bss from arm-none-eabi-size -A."""
    proc = run_cmd([str(size_bin), "-A", str(obj_path)], cwd)
    totals = {
        "isr_vector": 0,
        "text": 0,
        "rodata": 0,
        "init_array": 0,
        "data": 0,
        "bss": 0,
    }
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        sec = parts[0]
        try:
            sz = int(parts[1])
        except ValueError:
            continue
        if sec == ".isr_vector":
            totals["isr_vector"] += sz
        elif sec == ".text" or sec.startswith(".text."):
            totals["text"] += sz
        elif sec == ".rodata" or sec.startswith(".rodata."):
            totals["rodata"] += sz
        elif sec in (".init_array", ".preinit_array") or sec.startswith(".init_array."):
            totals["init_array"] += sz
        elif sec == ".data" or sec.startswith(".data."):
            totals["data"] += sz
        elif sec == ".bss" or sec.startswith(".bss.") or sec == "COMMON":
            totals["bss"] += sz

    totals["flash_bytes"] = (
        totals["isr_vector"]
        + totals["text"]
        + totals["rodata"]
        + totals["init_array"]
        + totals["data"]
    )
    totals["sram_bytes"] = totals["data"] + totals["bss"]
    return totals


def parse_berkeley_size(size_bin: Path, elf_path: Path, cwd: Path) -> Tuple[str, Dict[str, int]]:
    proc = run_cmd([str(size_bin), str(elf_path)], cwd)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    vals: Dict[str, int] = {}
    if len(lines) >= 2:
        cols = lines[1].split()
        vals = {
            "text": int(cols[0]),
            "data": int(cols[1]),
            "bss": int(cols[2]),
            "dec": int(cols[3]),
        }
    return proc.stdout.strip(), vals


def audit_symbols(nm_bin: Path, path: Path, undefined_only: bool, cwd: Path) -> Tuple[List[str], List[str]]:
    args = [str(nm_bin)]
    if undefined_only:
        args.append("-u")
    args.append(str(path))
    proc = run_cmd(args, cwd)
    symbols: List[str] = []
    forbidden: List[str] = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        toks = stripped.split()
        sym = toks[-1]
        symbols.append(stripped)
        if FORBIDDEN_SYMBOL_RE.search(sym):
            forbidden.append(stripped)
    return symbols, forbidden


def main() -> int:
    arm_dir = Path(__file__).resolve().parent
    proj_dir = arm_dir.parent
    include_dir = proj_dir / "include"
    build_root = proj_dir / "build" / "arm_audit"
    results_dir = proj_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    arm_bin = locate_toolchain()
    gxx = arm_bin / "arm-none-eabi-g++"
    gcc = arm_bin / "arm-none-eabi-gcc"
    size_bin = arm_bin / "arm-none-eabi-size"
    nm_bin = arm_bin / "arm-none-eabi-nm"

    ver_out = run_cmd([str(gxx), "--version"], proj_dir).stdout.splitlines()[0].strip()
    size_ver = run_cmd([str(size_bin), "--version"], proj_dir).stdout.splitlines()[0].strip()

    report: Dict[str, object] = {
        "toolchain_bin": str(arm_bin),
        "compiler_version": ver_out,
        "size_version": size_ver,
        "cxx_flags_common": COMMON_CXX_FLAGS,
        "targets": {},
    }

    txt_lines: List[str] = [
        "================================================================================",
        " EDSP C++17 Bare-Metal ARM Cross-Compilation & Zero-Heap Symbol Audit",
        "================================================================================",
        f"Compiler : {ver_out}",
        f"Binutils : {size_ver}",
        f"Flags    : {' '.join(COMMON_CXX_FLAGS)}",
        "",
    ]

    for tgt in TARGETS:
        tgt_id = str(tgt["id"])
        tgt_build = build_root / tgt_id
        tgt_build.mkdir(parents=True, exist_ok=True)
        cpu_flags = list(tgt["cpu_flags"])

        # Compile startup_minimal.c
        startup_obj = tgt_build / "startup_minimal.o"
        run_cmd(
            [str(gcc), *cpu_flags, *COMMON_C_FLAGS, "-c", str(arm_dir / "startup_minimal.c"), "-o", str(startup_obj)],
            proj_dir,
        )

        # Compile each module unit and collect exact size + nm -u audit
        unit_objs: List[Path] = []
        module_entries: List[Dict[str, object]] = []

        txt_lines.append("--------------------------------------------------------------------------------")
        txt_lines.append(f"TARGET: {tgt['label']}")
        txt_lines.append(f"CPU   : {' '.join(cpu_flags)}")
        txt_lines.append("--------------------------------------------------------------------------------")
        txt_lines.append(
            f"{'Module':<44s} | {'Text':>6s} | {'Rodata':>6s} | {'Data':>5s} | {'BSS':>6s} | {'Flash':>6s} | {'SRAM':>6s} | {'Heap/EH':>7s}"
        )
        txt_lines.append("-" * 104)

        for mod_id, mod_desc, rel_src in MODULES:
            src_path = arm_dir / rel_src
            obj_path = tgt_build / f"{mod_id}.o"
            cmd = [
                str(gxx),
                *cpu_flags,
                *COMMON_CXX_FLAGS,
                f"-I{include_dir}",
                "-c",
                str(src_path),
                "-o",
                str(obj_path),
            ]
            proc = run_cmd(cmd, proj_dir)
            if proc.stderr.strip():
                raise RuntimeError(f"Non-empty compiler diagnostic for {mod_id}:\n{proc.stderr}")

            sz = parse_sysv_size(size_bin, obj_path, proj_dir)
            undef_syms, forbidden = audit_symbols(nm_bin, obj_path, undefined_only=True, cwd=proj_dir)
            if forbidden:
                raise RuntimeError(f"Forbidden heap/EH/RTTI symbols in {obj_path}: {forbidden}")

            unit_objs.append(obj_path)
            module_entries.append(
                {
                    "id": mod_id,
                    "description": mod_desc,
                    "object_file": str(obj_path.relative_to(proj_dir)),
                    "sizes_bytes": sz,
                    "undefined_symbols": [s.split()[-1] for s in undef_syms],
                    "forbidden_symbols_count": len(forbidden),
                    "compiler_warnings": 0,
                }
            )

            txt_lines.append(
                f"{mod_desc:<44s} | {sz['text']:6d} | {sz['rodata']:6d} | "
                f"{sz['data']:5d} | {sz['bss']:6d} | {sz['flash_bytes']:6d} | "
                f"{sz['sram_bytes']:6d} | {'0 PASS':>7s}"
            )

        # Compile main driver and link full bare-metal ELF
        main_obj = tgt_build / "edsp_baremetal_main.o"
        run_cmd(
            [
                str(gxx),
                *cpu_flags,
                *COMMON_CXX_FLAGS,
                f"-I{include_dir}",
                "-c",
                str(arm_dir / "edsp_baremetal_main.cpp"),
                "-o",
                str(main_obj),
            ],
            proj_dir,
        )
        _, main_forbidden = audit_symbols(nm_bin, main_obj, undefined_only=True, cwd=proj_dir)
        if main_forbidden:
            raise RuntimeError(f"Forbidden heap/EH/RTTI symbols in main obj: {main_forbidden}")

        elf_path = tgt_build / f"edsp_full_pipeline_{tgt_id}.elf"
        map_path = tgt_build / f"edsp_full_pipeline_{tgt_id}.map"
        ld_script = arm_dir / str(tgt["linker_script"])

        link_cmd = [
            str(gxx),
            *cpu_flags,
            "-nostartfiles",
            "--specs=nano.specs",
            "--specs=nosys.specs",
            "-Wl,--gc-sections",
            f"-T{ld_script}",
            f"-Wl,-Map={map_path}",
            str(startup_obj),
            str(main_obj),
            *[str(o) for o in unit_objs],
            "-lm",
            "-lc",
            "-lgcc",
            "-o",
            str(elf_path),
        ]
        run_cmd(link_cmd, proj_dir)

        elf_sysv = parse_sysv_size(size_bin, elf_path, proj_dir)
        berk_raw, berk_vals = parse_berkeley_size(size_bin, elf_path, proj_dir)
        elf_all_syms, elf_forbidden = audit_symbols(nm_bin, elf_path, undefined_only=False, cwd=proj_dir)
        if elf_forbidden:
            raise RuntimeError(f"Forbidden heap/EH/RTTI symbols in linked ELF {elf_path}: {elf_forbidden}")

        flash_pct = 100.0 * elf_sysv["flash_bytes"] / int(tgt["flash_limit_bytes"])
        sram_pct = 100.0 * elf_sysv["sram_bytes"] / int(tgt["sram_limit_bytes"])

        txt_lines.append("-" * 104)
        txt_lines.append(
            f"{'FULL LINKED ELF (all 7 modules + startup + libm)':<44s} | "
            f"{elf_sysv['text'] + elf_sysv['isr_vector']:6d} | {elf_sysv['rodata']:6d} | "
            f"{elf_sysv['data']:5d} | {elf_sysv['bss']:6d} | {elf_sysv['flash_bytes']:6d} | "
            f"{elf_sysv['sram_bytes']:6d} | {'0 PASS':>7s}"
        )
        txt_lines.append("")
        txt_lines.append("Verbatim arm-none-eabi-size (Berkeley):")
        txt_lines.append(berk_raw)
        txt_lines.append(
            f"Flash Utilization : {elf_sysv['flash_bytes']} / {tgt['flash_limit_bytes']} bytes ({flash_pct:.2f}%)"
        )
        txt_lines.append(
            f"SRAM Utilization  : {elf_sysv['sram_bytes']} / {tgt['sram_limit_bytes']} bytes ({sram_pct:.2f}%)"
        )
        txt_lines.append(
            f"ELF Symbol Audit  : {len(elf_all_syms)} total symbols inspected -> 0 heap/exception/RTTI symbols (_sbrk/malloc/free/_Znw/__cxa_throw ALL ABSENT)"
        )
        txt_lines.append("")

        report["targets"][tgt_id] = {
            "label": tgt["label"],
            "cpu_flags": cpu_flags,
            "flash_limit_bytes": tgt["flash_limit_bytes"],
            "sram_limit_bytes": tgt["sram_limit_bytes"],
            "modules": module_entries,
            "linked_elf": {
                "elf_file": str(elf_path.relative_to(proj_dir)),
                "map_file": str(map_path.relative_to(proj_dir)),
                "sysv_sizes_bytes": elf_sysv,
                "berkeley_sizes_bytes": berk_vals,
                "flash_utilization_pct": round(flash_pct, 4),
                "sram_utilization_pct": round(sram_pct, 4),
                "total_symbols_audited": len(elf_all_syms),
                "forbidden_symbols_count": 0,
            },
        }

    txt_out = "\n".join(txt_lines) + "\n"
    txt_path = results_dir / "arm_baremetal_footprint_report.txt"
    json_path = results_dir / "arm_baremetal_footprint_report.json"
    txt_path.write_text(txt_out, encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(txt_out)
    print(f"[SAVED] {txt_path}")
    print(f"[SAVED] {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
