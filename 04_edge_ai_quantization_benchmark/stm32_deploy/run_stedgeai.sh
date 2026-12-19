#!/usr/bin/env bash
# ==============================================================================
# STEdgeAI Core CLI (v2.x) Analysis & C Code Generation Script for STM32H723ZG
# ==============================================================================
# Usage:
#   ./stm32_deploy/run_stedgeai.sh                  # Analyze + generate all INT8 QDQ models
#   ./stm32_deploy/run_stedgeai.sh --all            # Include FP32 ONNX baselines too
#   ./stm32_deploy/run_stedgeai.sh --dry-run        # Print exact commands without executing
#
# Target MCU: STM32H723ZG (ARM Cortex-M7 @ 550 MHz, 1024 KB Flash, 564 KB SRAM)
# After running this script, copy the generated C sources into STM32CubeIDE
# alongside stm32_deploy/src/stm32h723_bench_harness.c and record hardware
# results into results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXPORT_DIR="${PROJECT_ROOT}/exported_models"
OUT_ROOT="${SCRIPT_DIR}/stedgeai_out"
STEDGEAI_BIN="${STEDGEAI_BIN:-stedgeai}"

INCLUDE_FP32=0
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --all) INCLUDE_FP32=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

MODELS=(
  "ultratiny_1dcnn_int8_qdq.onnx"
  "ultratiny_1dcnn_qat_int8_qdq.onnx"
  "depthwisesep_tcn_int8_qdq.onnx"
  "depthwisesep_tcn_qat_int8_qdq.onnx"
  "compact_res_1dcnn_int8_qdq.onnx"
  "compact_res_1dcnn_qat_int8_qdq.onnx"
)

if [[ "$INCLUDE_FP32" -eq 1 ]]; then
  MODELS+=(
    "ultratiny_1dcnn_fp32.onnx"
    "depthwisesep_tcn_fp32.onnx"
    "compact_res_1dcnn_fp32.onnx"
  )
fi

if [[ "$DRY_RUN" -eq 0 ]] && ! command -v "$STEDGEAI_BIN" >/dev/null 2>&1; then
  cat <<'EOF'
[INFO] STEdgeAI Core CLI ('stedgeai') was not found in PATH.

To install STEdgeAI Core CLI v2.x for STM32H723:
  1. Download STEdgeAI Core (v2.0+) from STMicroelectronics:
       https://www.st.com/en/development-tools/stedgeai-core.html
     (or install via STM32CubeMX -> X-CUBE-AI v10.x, which bundles stedgeai).
  2. Add the binary directory to your PATH, e.g.:
       export PATH="$HOME/STEdgeAI/2.0/Utilities/mac:$PATH"
     (Linux: Utilities/linux, Windows: Utilities/windows)
  3. Re-run this script:
       ./stm32_deploy/run_stedgeai.sh
  4. Tip: run './stm32_deploy/run_stedgeai.sh --dry-run' to inspect the exact
     stedgeai analyze / generate commands that will be executed.
EOF
  exit 2
fi

mkdir -p "$OUT_ROOT"

echo "=============================================================================="
echo " STEdgeAI STM32H723 Analysis & Code Generation Pipeline"
echo " Models directory : ${EXPORT_DIR}"
echo " Output directory : ${OUT_ROOT}"
echo "=============================================================================="

for model_file in "${MODELS[@]}"; do
  model_path="${EXPORT_DIR}/${model_file}"
  if [[ ! -f "$model_path" ]]; then
    echo "[WARN] Missing model artifact: ${model_path} (run python -m src.run_quantization_benchmark first)"
    continue
  fi

  stem="${model_file%.onnx}"
  model_out="${OUT_ROOT}/${stem}"
  analyze_dir="${model_out}/analyze"
  gen_dir="${model_out}/generated"

  echo ""
  echo ">>> Processing: ${model_file}"
  cmd_analyze=(
    "$STEDGEAI_BIN" analyze
    -m "$model_path"
    --target stm32h7
    --compression none
    --optimization balanced
    --output "$analyze_dir"
    --workspace "${model_out}/ws_analyze"
  )
  cmd_generate=(
    "$STEDGEAI_BIN" generate
    -m "$model_path"
    --target stm32h7
    --name network
    --compression none
    --optimization balanced
    --output "$gen_dir"
    --workspace "${model_out}/ws_generate"
  )

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [DRY-RUN] ${cmd_analyze[*]}"
    echo "  [DRY-RUN] ${cmd_generate[*]}"
  else
    mkdir -p "$analyze_dir" "$gen_dir"
    "${cmd_analyze[@]}"
    "${cmd_generate[@]}"
    echo "  [OK] Analysis report -> ${analyze_dir}/network_analyze_report.txt"
    echo "  [OK] Generated C code -> ${gen_dir}/"
  fi
done

cat <<'EOF'

==============================================================================
Next Steps for Physical STM32H723ZG (Nucleo-H723ZG @ 550 MHz) Verification:
  1. Inspect each analyze/network_analyze_report.txt to record exact
     STEdgeAI_Measured_Flash_KB (weights + runtime ROM) and
     STEdgeAI_Measured_RAM_KB (activations + runtime SRAM).
  2. Drop generated/{network.c, network.h, network_data.c, network_data.h}
     plus stm32_deploy/inc/{norm_stats.h, sample_test_vectors.h} and
     stm32_deploy/src/stm32h723_bench_harness.c into your STM32CubeIDE project
     with I-Cache & D-Cache enabled at 550 MHz SYSCLK.
  3. Call edge_ai_benchmark_run() from main() and paste the UART DWT->CYCCNT
     measurements into results/STM32H723_HARDWARE_BENCHMARK_TEMPLATE.csv.
==============================================================================
EOF
