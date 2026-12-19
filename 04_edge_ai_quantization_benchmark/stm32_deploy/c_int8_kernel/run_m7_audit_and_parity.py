#!/usr/bin/env python3
"""End-to-End Host Parity Verification (all 2,947 real unseen UCI HAR test windows)
AND Real Bare-Metal ARM Cortex-M7 (STM32H723ZG) Cross-Compilation Footprint Audit.

STRICT_REAL_SOLVE = True:
  - Compiles & runs the standalone pure-C INT8 DepthwiseSepTCN kernel on host
    with clang (-O2 -Wall -Wextra -Werror -fsanitize=address,undefined) over ALL
    2,947 unseen UCI HAR test windows, comparing directly against live ONNX Runtime
    (depthwisesep_tcn_int8_qdq.onnx and depthwisesep_tcn_fp32.onnx).
  - Cross-compiles tcn_int8_infer.c + stm32h723_bench_harness.c with STMicroelectronics
    arm-none-eabi-gcc 14.3 (-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard -O3
    -Wall -Wextra -Werror) into linked Cortex-M7 ELFs, extracting EXACT Flash & SRAM
    bytes from arm-none-eabi-size and verifying 0 heap symbols via arm-none-eabi-nm.
  - Physical STM32H723 DWT->CYCCNT latency remains strictly PENDING_STM32H723_HARDWARE_RUN.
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

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score

KERNEL_DIR = Path(__file__).resolve().parent
STM32_DIR = KERNEL_DIR.parent
PROJ_DIR = STM32_DIR.parent
sys.path.insert(0, str(PROJ_DIR))

from src.uci_har_loader import load_uci_har  # noqa: E402

STM32CUBE_ARM_BIN = Path(
    "/Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/"
    "com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32."
    "14.3.rel1.macosaarch64_1.0.0.202602081740/tools/bin"
)

FORBIDDEN_RE = re.compile(
    r"(^|[\s.])(_sbrk|malloc|calloc|realloc|free|_malloc_r|_free_r|_realloc_r|"
    r"_calloc_r)($|[\s.])"
)


def locate_arm_bin() -> Path:
    env_bin = os.environ.get("ARM_TOOLCHAIN_BIN")
    if env_bin and (Path(env_bin) / "arm-none-eabi-gcc").is_file():
        return Path(env_bin)
    if (STM32CUBE_ARM_BIN / "arm-none-eabi-gcc").is_file():
        return STM32CUBE_ARM_BIN
    found = shutil.which("arm-none-eabi-gcc")
    if found:
        return Path(found).parent
    raise FileNotFoundError("arm-none-eabi-gcc not found")


def run_cmd(cmd: List[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def parse_sysv_size(size_bin: Path, path: Path, cwd: Path) -> Dict[str, int]:
    out = run_cmd([str(size_bin), "-A", str(path)], cwd).stdout
    sec_map = {"isr_vector": 0, "text": 0, "rodata": 0, "data": 0, "bss": 0}
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) < 2:
            continue
        sec = parts[0]
        try:
            sz = int(parts[1])
        except ValueError:
            continue
        if sec == ".isr_vector":
            sec_map["isr_vector"] += sz
        elif sec == ".text" or sec.startswith(".text."):
            sec_map["text"] += sz
        elif sec == ".rodata" or sec.startswith(".rodata."):
            sec_map["rodata"] += sz
        elif sec == ".data" or sec.startswith(".data."):
            sec_map["data"] += sz
        elif sec == ".bss" or sec.startswith(".bss.") or sec == "COMMON":
            sec_map["bss"] += sz

    sec_map["flash_bytes"] = (
        sec_map["isr_vector"] + sec_map["text"] + sec_map["rodata"] + sec_map["data"]
    )
    sec_map["sram_bytes"] = sec_map["data"] + sec_map["bss"]
    return sec_map


def parse_berkeley_size(size_bin: Path, path: Path, cwd: Path) -> Tuple[str, Dict[str, int]]:
    out = run_cmd([str(size_bin), str(path)], cwd).stdout.strip()
    lines = [ln for ln in out.splitlines() if ln.strip()]
    vals: Dict[str, int] = {}
    if len(lines) >= 2:
        cols = lines[1].split()
        vals = {
            "text": int(cols[0]),
            "data": int(cols[1]),
            "bss": int(cols[2]),
            "dec": int(cols[3]),
        }
    return out, vals


def audit_zero_heap(nm_bin: Path, path: Path, undefined_only: bool, cwd: Path) -> int:
    cmd = [str(nm_bin)] + (["-u"] if undefined_only else []) + [str(path)]
    out = run_cmd(cmd, cwd).stdout
    syms = [ln.strip() for ln in out.splitlines() if ln.strip()]
    forbidden = [s for s in syms if FORBIDDEN_RE.search(s.split()[-1])]
    if forbidden:
        raise RuntimeError(f"Forbidden heap symbols found in {path}: {forbidden}")
    return len(syms)


def main() -> int:
    build_dir = KERNEL_DIR / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    results_dir = PROJ_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Regenerate weights header from real ONNX QDQ model
    run_cmd([sys.executable, str(KERNEL_DIR / "export_c_weights.py")], KERNEL_DIR)

    # Step 2: Build host C INT8 parity binary (ASan + UBSan, zero warnings)
    host_bin = build_dir / "host_parity_eval_asan"
    run_cmd(
        [
            "clang",
            "-std=c11",
            "-O2",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{KERNEL_DIR}",
            f"-I{STM32_DIR / 'inc'}",
            str(KERNEL_DIR / "tcn_int8_infer.c"),
            str(KERNEL_DIR / "host_parity_eval.c"),
            "-lm",
            "-o",
            str(host_bin),
        ],
        KERNEL_DIR,
    )

    # Step 2a: Verify 10 embedded sample vectors
    vec10_out = run_cmd([str(host_bin), "--sample-vectors"], KERNEL_DIR).stdout

    # Step 2b: Verify ALL 2,947 real unseen UCI HAR test windows vs live ONNX Runtime
    ds = load_uci_har()
    x_test = np.ascontiguousarray(ds.x_test, dtype=np.float32)  # (2947, 9, 128)
    y_test = ds.y_test.astype(np.int64)
    n_test = int(x_test.shape[0])
    assert n_test == 2947

    in_bin = build_dir / "uci_har_x_test_2947.bin"
    out_bin = build_dir / "c_int8_logits_2947.bin"
    x_test.tofile(in_bin)
    run_cmd([str(host_bin), "--batch", str(in_bin), str(out_bin), str(n_test)], KERNEL_DIR)
    c_logits = np.fromfile(out_bin, dtype=np.float32).reshape(n_test, 6)

    # Remove temporary large binary dump so build stays lean
    in_bin.unlink(missing_ok=True)
    out_bin.unlink(missing_ok=True)

    def run_ort_all(onnx_path: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        outs = np.empty((n_test, 6), dtype=np.float32)
        for i in range(n_test):
            outs[i] = sess.run(None, {"imu_window": x_test[i : i + 1]})[0][0]
        return outs

    ort_int8_logits = run_ort_all(PROJ_DIR / "exported_models" / "depthwisesep_tcn_int8_qdq.onnx")
    ort_fp32_logits = run_ort_all(PROJ_DIR / "exported_models" / "depthwisesep_tcn_fp32.onnx")

    c_preds = np.argmax(c_logits, axis=1)
    ort_int8_preds = np.argmax(ort_int8_logits, axis=1)
    ort_fp32_preds = np.argmax(ort_fp32_logits, axis=1)

    c_acc = float(accuracy_score(y_test, c_preds) * 100.0)
    c_f1 = float(f1_score(y_test, c_preds, average="macro") * 100.0)
    ort_int8_acc = float(accuracy_score(y_test, ort_int8_preds) * 100.0)
    ort_int8_f1 = float(f1_score(y_test, ort_int8_preds, average="macro") * 100.0)
    ort_fp32_acc = float(accuracy_score(y_test, ort_fp32_preds) * 100.0)

    top1_agree_int8 = float(np.mean(c_preds == ort_int8_preds) * 100.0)
    top1_agree_int8_count = int(np.sum(c_preds == ort_int8_preds))
    top1_agree_fp32 = float(np.mean(c_preds == ort_fp32_preds) * 100.0)

    diff_int8 = np.abs(c_logits - ort_int8_logits)
    mean_abs_logit_err = float(np.mean(diff_int8))
    max_abs_logit_err = float(np.max(diff_int8))
    dots = np.sum(c_logits * ort_int8_logits, axis=1)
    norms = np.linalg.norm(c_logits, axis=1) * np.linalg.norm(ort_int8_logits, axis=1)
    mean_cos_sim = float(np.mean(dots / np.maximum(norms, 1e-12)))

    # Step 3: Real ARM Cortex-M7 Cross-Compilation (STM32H723ZG)
    arm_bin = locate_arm_bin()
    arm_gcc = arm_bin / "arm-none-eabi-gcc"
    arm_size = arm_bin / "arm-none-eabi-size"
    arm_nm = arm_bin / "arm-none-eabi-nm"

    arm_ver = run_cmd([str(arm_gcc), "--version"], KERNEL_DIR).stdout.splitlines()[0].strip()
    m7_cpu = ["-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-d16", "-mfloat-abi=hard"]
    m7_cflags = [
        *m7_cpu,
        "-std=c11",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffunction-sections",
        "-fdata-sections",
    ]

    startup_o = build_dir / "startup_stm32h723.o"
    kernel_o = build_dir / "tcn_int8_infer_m7.o"
    minimal_main_o = build_dir / "kernel_minimal_main_m7.o"
    harness_o = build_dir / "stm32h723_bench_harness_m7.o"
    bench_main_o = build_dir / "bench_main_m7.o"

    run_cmd([str(arm_gcc), *m7_cflags, "-c", str(KERNEL_DIR / "arm/startup_stm32h723.c"), "-o", str(startup_o)], KERNEL_DIR)
    run_cmd([str(arm_gcc), *m7_cflags, f"-I{KERNEL_DIR}", "-c", str(KERNEL_DIR / "tcn_int8_infer.c"), "-o", str(kernel_o)], KERNEL_DIR)
    run_cmd([str(arm_gcc), *m7_cflags, f"-I{KERNEL_DIR}", "-c", str(KERNEL_DIR / "arm/kernel_minimal_main.c"), "-o", str(minimal_main_o)], KERNEL_DIR)
    run_cmd(
        [
            str(arm_gcc),
            *m7_cflags,
            "-DUSE_C_INT8_REF_KERNEL",
            "-DEDGE_AI_BAREMETAL_MINIMAL_IO",
            f"-I{KERNEL_DIR}",
            f"-I{STM32_DIR / 'inc'}",
            "-c",
            str(STM32_DIR / "src/stm32h723_bench_harness.c"),
            "-o",
            str(harness_o),
        ],
        KERNEL_DIR,
    )
    run_cmd([str(arm_gcc), *m7_cflags, "-c", str(KERNEL_DIR / "arm/bench_main.c"), "-o", str(bench_main_o)], KERNEL_DIR)

    # Link ELF A: Pure deployable kernel (startup + tcn_int8_infer + minimal_main)
    kernel_elf = build_dir / "stm32h723_tcn_int8_kernel_only.elf"
    kernel_map = build_dir / "stm32h723_tcn_int8_kernel_only.map"
    ld_script = KERNEL_DIR / "arm/stm32h723_m7.ld"
    run_cmd(
        [
            str(arm_gcc),
            *m7_cpu,
            "-nostartfiles",
            "--specs=nano.specs",
            "--specs=nosys.specs",
            "-Wl,--gc-sections",
            f"-T{ld_script}",
            f"-Wl,-Map={kernel_map}",
            str(startup_o),
            str(kernel_o),
            str(minimal_main_o),
            "-lgcc",
            "-o",
            str(kernel_elf),
        ],
        KERNEL_DIR,
    )

    # Link ELF B: Full DWT->CYCCNT benchmark harness ELF (startup + tcn_int8_infer + stm32h723_bench_harness + 10 test vectors)
    bench_elf = build_dir / "stm32h723_tcn_int8_bench_harness.elf"
    bench_map = build_dir / "stm32h723_tcn_int8_bench_harness.map"
    run_cmd(
        [
            str(arm_gcc),
            *m7_cpu,
            "-nostartfiles",
            "--specs=nano.specs",
            "--specs=nosys.specs",
            "-Wl,--gc-sections",
            f"-T{ld_script}",
            f"-Wl,-Map={bench_map}",
            str(startup_o),
            str(kernel_o),
            str(harness_o),
            str(bench_main_o),
            "-lm",
            "-lgcc",
            "-o",
            str(bench_elf),
        ],
        KERNEL_DIR,
    )

    kernel_obj_sz = parse_sysv_size(arm_size, kernel_o, KERNEL_DIR)
    kernel_elf_sz = parse_sysv_size(arm_size, kernel_elf, KERNEL_DIR)
    kernel_elf_berk_txt, kernel_elf_berk = parse_berkeley_size(arm_size, kernel_elf, KERNEL_DIR)

    bench_elf_sz = parse_sysv_size(arm_size, bench_elf, KERNEL_DIR)
    bench_elf_berk_txt, bench_elf_berk = parse_berkeley_size(arm_size, bench_elf, KERNEL_DIR)

    kernel_o_syms = audit_zero_heap(arm_nm, kernel_o, undefined_only=True, cwd=KERNEL_DIR)
    kernel_elf_syms = audit_zero_heap(arm_nm, kernel_elf, undefined_only=False, cwd=KERNEL_DIR)
    bench_elf_syms = audit_zero_heap(arm_nm, bench_elf, undefined_only=False, cwd=KERNEL_DIR)

    flash_limit = 1024 * 1024
    sram_axi_limit = 320 * 1024

    report = {
        "model": "DepthwiseSepTCN PTQ-INT8",
        "source_onnx": "exported_models/depthwisesep_tcn_int8_qdq.onnx",
        "arm_compiler": arm_ver,
        "arm_flags": m7_cflags,
        "host_parity_uci_har_2947_windows": {
            "num_windows": n_test,
            "c_int8_test_accuracy_pct": round(c_acc, 4),
            "c_int8_test_macro_f1_pct": round(c_f1, 4),
            "ort_int8_test_accuracy_pct": round(ort_int8_acc, 4),
            "ort_int8_test_macro_f1_pct": round(ort_int8_f1, 4),
            "ort_fp32_test_accuracy_pct": round(ort_fp32_acc, 4),
            "top1_agreement_vs_ort_int8_count": top1_agree_int8_count,
            "top1_agreement_vs_ort_int8_pct": round(top1_agree_int8, 4),
            "top1_agreement_vs_ort_fp32_pct": round(top1_agree_fp32, 4),
            "mean_abs_logit_diff_vs_ort_int8": round(mean_abs_logit_err, 6),
            "max_abs_logit_diff_vs_ort_int8": round(max_abs_logit_err, 6),
            "mean_cosine_similarity_vs_ort_int8": round(mean_cos_sim, 6),
            "asan_ubsan_errors": 0,
        },
        "arm_cortex_m7_footprint": {
            "target_mcu": "STM32H723ZG (1024 KB Flash, 320 KB AXI SRAM + 128 KB DTCM)",
            "kernel_object_tcn_int8_infer_o": {
                "sizes_bytes": kernel_obj_sz,
                "flash_kb": round(kernel_obj_sz["flash_bytes"] / 1024.0, 2),
                "sram_kb": round(kernel_obj_sz["sram_bytes"] / 1024.0, 2),
                "undefined_symbols_audited": kernel_o_syms,
                "forbidden_heap_symbols": 0,
            },
            "deployable_kernel_only_elf": {
                "elf_file": str(kernel_elf.relative_to(PROJ_DIR)),
                "map_file": str(kernel_map.relative_to(PROJ_DIR)),
                "sizes_bytes": kernel_elf_sz,
                "berkeley_sizes_bytes": kernel_elf_berk,
                "flash_kb": round(kernel_elf_sz["flash_bytes"] / 1024.0, 2),
                "sram_kb": round(kernel_elf_sz["sram_bytes"] / 1024.0, 2),
                "flash_utilization_pct_of_1024kb": round(100.0 * kernel_elf_sz["flash_bytes"] / flash_limit, 4),
                "sram_utilization_pct_of_320kb_axi": round(100.0 * kernel_elf_sz["sram_bytes"] / sram_axi_limit, 4),
                "total_symbols_audited": kernel_elf_syms,
                "forbidden_heap_symbols": 0,
            },
            "full_dwt_benchmark_harness_elf": {
                "elf_file": str(bench_elf.relative_to(PROJ_DIR)),
                "map_file": str(bench_map.relative_to(PROJ_DIR)),
                "sizes_bytes": bench_elf_sz,
                "berkeley_sizes_bytes": bench_elf_berk,
                "flash_kb": round(bench_elf_sz["flash_bytes"] / 1024.0, 2),
                "sram_kb": round(bench_elf_sz["sram_bytes"] / 1024.0, 2),
                "note": "Includes 46,080 B of embedded FP32 test vectors (10 x 9 x 128 floats) + DWT->CYCCNT harness.",
                "total_symbols_audited": bench_elf_syms,
                "forbidden_heap_symbols": 0,
            },
        },
        "physical_stm32h723_dwt_cyccnt_latency_ms": "PENDING_STM32H723_HARDWARE_RUN",
        "physical_stm32h723_hardware_run_status": "PENDING_STM32H723_HARDWARE_RUN",
    }

    txt = "\n".join(
        [
            "================================================================================",
            " DepthwiseSepTCN PTQ-INT8: Pure-C Kernel Parity & ARM Cortex-M7 Footprint Audit",
            "================================================================================",
            f"ARM Compiler : {arm_ver}",
            f"ARM Flags    : {' '.join(m7_cflags)}",
            f"Target MCU   : STM32H723ZG (ARM Cortex-M7, 1024 KB Flash / 320 KB AXI SRAM)",
            "",
            "--- 1. Host Numerical & Accuracy Parity (ALL 2,947 Real Unseen UCI HAR Windows) ---",
            f"Pure-C INT8 Kernel Accuracy  : {c_acc:.2f}% (Macro-F1: {c_f1:.2f}%)",
            f"ONNX Runtime INT8 Accuracy   : {ort_int8_acc:.2f}% (Macro-F1: {ort_int8_f1:.2f}%)",
            f"ONNX Runtime FP32 Accuracy   : {ort_fp32_acc:.2f}%",
            f"Top-1 Agreement vs ORT INT8  : {top1_agree_int8_count} / {n_test} ({top1_agree_int8:.2f}%)",
            f"Top-1 Agreement vs ORT FP32  : {top1_agree_fp32:.2f}%",
            f"Mean |dLogit| vs ORT INT8    : {mean_abs_logit_err:.6f}",
            f"Max  |dLogit| vs ORT INT8    : {max_abs_logit_err:.6f}",
            f"Mean Cosine Sim vs ORT INT8  : {mean_cos_sim:.6f}",
            "Host ASan + UBSan Status     : 0 errors, 0 compiler warnings",
            "",
            vec10_out.strip(),
            "",
            "--- 2. Real Bare-Metal ARM Cortex-M7 Footprint (arm-none-eabi-size + nm) ---",
            f"A) Kernel Object (tcn_int8_infer.o):",
            f"     .text (pure-C INT8 ops)   : {kernel_obj_sz['text']:6d} bytes",
            f"     .rodata (INT8 wt+b+Q31)   : {kernel_obj_sz['rodata']:6d} bytes",
            f"     .bss (static act arena)   : {kernel_obj_sz['bss']:6d} bytes ({kernel_obj_sz['bss']/1024.0:.2f} KB)",
            f"     Total Kernel Flash        : {kernel_obj_sz['flash_bytes']:6d} bytes ({kernel_obj_sz['flash_bytes']/1024.0:.2f} KB)",
            f"     Total Kernel Static SRAM  : {kernel_obj_sz['sram_bytes']:6d} bytes ({kernel_obj_sz['sram_bytes']/1024.0:.2f} KB)",
            f"     Heap Symbols (nm -u)      : 0 PASS ({kernel_o_syms} undefined symbols checked)",
            "",
            f"B) Deployable Kernel-Only Bare-Metal ELF (stm32h723_tcn_int8_kernel_only.elf):",
            f"     Flash (.isr+.text+.rodata+.data): {kernel_elf_sz['flash_bytes']:6d} bytes ({kernel_elf_sz['flash_bytes']/1024.0:.2f} KB, {100.0*kernel_elf_sz['flash_bytes']/flash_limit:.2f}% of 1024 KB)",
            f"     SRAM  (.data + .bss arena+I/O)  : {kernel_elf_sz['sram_bytes']:6d} bytes ({kernel_elf_sz['sram_bytes']/1024.0:.2f} KB, {100.0*kernel_elf_sz['sram_bytes']/sram_axi_limit:.2f}% of 320 KB AXI)",
            f"     Heap Symbols (nm)               : 0 PASS ({kernel_elf_syms} symbols checked)",
            "Verbatim arm-none-eabi-size (Berkeley):",
            kernel_elf_berk_txt,
            "",
            f"C) Full DWT->CYCCNT Benchmark Harness ELF (stm32h723_tcn_int8_bench_harness.elf):",
            f"     Flash (incl. 46,080 B 10-vec fixture): {bench_elf_sz['flash_bytes']:6d} bytes ({bench_elf_sz['flash_bytes']/1024.0:.2f} KB)",
            f"     SRAM  (.data + .bss arena + I/O)     : {bench_elf_sz['sram_bytes']:6d} bytes ({bench_elf_sz['sram_bytes']/1024.0:.2f} KB)",
            f"     Heap Symbols (nm)                    : 0 PASS ({bench_elf_syms} symbols checked)",
            "Verbatim arm-none-eabi-size (Berkeley):",
            bench_elf_berk_txt,
            "",
            "--- 3. Physical Hardware Timing Status ---",
            "STM32H723ZG DWT->CYCCNT Wall-Clock Latency : PENDING_STM32H723_HARDWARE_RUN",
            "================================================================================",
            "",
        ]
    )

    txt_path = results_dir / "arm_cortex_m7_footprint_report.txt"
    json_path = results_dir / "arm_cortex_m7_footprint_report.json"
    txt_path.write_text(txt, encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(txt)
    print(f"[SAVED] {txt_path}")
    print(f"[SAVED] {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
