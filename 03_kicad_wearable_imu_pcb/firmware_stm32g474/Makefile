ifeq ($(origin HOST_CXX),undefined)
HOST_CXX := clang++
endif

# Auto-detect STMicroelectronics ARM GCC 14.3 toolchain (STM32CubeIDE macOS or PATH)
STM32CUBE_ARM_BIN := /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.macosaarch64_1.0.0.202602081740/tools/bin
ifeq ($(origin ARM_TOOLCHAIN_BIN),undefined)
  ifneq ($(wildcard $(STM32CUBE_ARM_BIN)/arm-none-eabi-g++),)
    ARM_TOOLCHAIN_BIN := $(STM32CUBE_ARM_BIN)
  else
    ARM_TOOLCHAIN_BIN := $(dir $(shell which arm-none-eabi-g++ 2>/dev/null))
  endif
endif

ARM_GXX  := $(ARM_TOOLCHAIN_BIN)/arm-none-eabi-g++
ARM_GCC  := $(ARM_TOOLCHAIN_BIN)/arm-none-eabi-gcc
ARM_SIZE := $(ARM_TOOLCHAIN_BIN)/arm-none-eabi-size
ARM_NM   := $(ARM_TOOLCHAIN_BIN)/arm-none-eabi-nm

BUILD_DIR := build
EDSP_INC  := ../../02_embedded_cpp17_dsp_imu/include
INC_FLAGS := -Iinclude -I$(EDSP_INC)

HOST_OPT_FLAGS  := -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti
HOST_ASAN_FLAGS := -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti \
                   -fsanitize=address,undefined -fno-omit-frame-pointer

ARM_CPU_FLAGS   := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
ARM_CXX_FLAGS   := $(ARM_CPU_FLAGS) -std=c++17 -O2 -Wall -Wextra -Werror \
                   -fno-exceptions -fno-rtti -fno-threadsafe-statics \
                   -ffunction-sections -fdata-sections
ARM_C_FLAGS     := $(ARM_CPU_FLAGS) -std=c11 -O2 -Wall -Wextra -Werror \
                   -ffunction-sections -fdata-sections
ARM_LD_FLAGS    := $(ARM_CPU_FLAGS) -nostartfiles --specs=nano.specs --specs=nosys.specs \
                   -Wl,--gc-sections -Tarm/stm32g474_rev2.ld \
                   -Wl,-Map=$(BUILD_DIR)/stm32g474_wearable_node.map

HEADERS := $(wildcard include/*.hpp) $(wildcard $(EDSP_INC)/edsp/*.hpp)

HIL_ASAN_BIN := $(BUILD_DIR)/test_hil_firmware_bridge_asan
HIL_OPT_BIN  := $(BUILD_DIR)/test_hil_firmware_bridge_opt
ARM_STARTUP_OBJ := $(BUILD_DIR)/startup_stm32g474.o
ARM_MAIN_OBJ    := $(BUILD_DIR)/main_stm32g474.o
ARM_ELF         := $(BUILD_DIR)/stm32g474_wearable_node.elf

.PHONY: all test arm-build clean

all: test arm-build

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(HIL_ASAN_BIN): tests/test_hil_firmware_bridge.cpp $(HEADERS) | $(BUILD_DIR)
	$(HOST_CXX) $(HOST_ASAN_FLAGS) $(INC_FLAGS) $< -o $@

$(HIL_OPT_BIN): tests/test_hil_firmware_bridge.cpp $(HEADERS) | $(BUILD_DIR)
	$(HOST_CXX) $(HOST_OPT_FLAGS) $(INC_FLAGS) $< -o $@

test: $(HIL_ASAN_BIN) $(HIL_OPT_BIN)
	@echo "=== Running Host HIL Suite (ASan + UBSan) ==="
	./$(HIL_ASAN_BIN)
	@echo ""
	@echo "=== Running Host HIL Suite (-O2 + Live Zero-Heap Audit) ==="
	./$(HIL_OPT_BIN)

$(ARM_STARTUP_OBJ): arm/startup_stm32g474.c | $(BUILD_DIR)
	$(ARM_GCC) $(ARM_C_FLAGS) -c $< -o $@

$(ARM_MAIN_OBJ): src/main_stm32g474.cpp $(HEADERS) | $(BUILD_DIR)
	$(ARM_GXX) $(ARM_CXX_FLAGS) $(INC_FLAGS) -c $< -o $@

$(ARM_ELF): $(ARM_STARTUP_OBJ) $(ARM_MAIN_OBJ) arm/stm32g474_rev2.ld
	$(ARM_GXX) $(ARM_LD_FLAGS) $(ARM_STARTUP_OBJ) $(ARM_MAIN_OBJ) -lm -lc -lgcc -o $@

arm-build: $(ARM_ELF)
	@echo ""
	@echo "=== Auditing Bare-Metal ARM Cortex-M4F ELF (arm-none-eabi-size + nm) ==="
	python3 arm/audit_g474_elf.py

clean:
	rm -rf $(BUILD_DIR)
