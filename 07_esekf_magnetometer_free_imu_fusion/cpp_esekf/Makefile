CXX ?= clang++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -Iinclude
ASAN_FLAGS := -fsanitize=address,undefined

BUILD_DIR := tests/build
HOST_BIN := $(BUILD_DIR)/test_esekf_host
UNIT_OBJ := $(BUILD_DIR)/esekf_host_unit.o

.PHONY: all host arm clean

all: host arm

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(HOST_BIN): tests/test_esekf_host.cpp include/esekf_6axis.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(ASAN_FLAGS) tests/test_esekf_host.cpp -o $(HOST_BIN)

$(UNIT_OBJ): arm_m4f/esekf_unit.cpp include/esekf_6axis.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c arm_m4f/esekf_unit.cpp -o $(UNIT_OBJ)

host: $(HOST_BIN) $(UNIT_OBJ)
	@echo "[HOST NM AUDIT] Checking esekf_host_unit.o for zero heap/exception/RTTI symbols..."
	nm -u $(UNIT_OBJ)
	$(HOST_BIN) $(BUILD_DIR)/parity_S1.bin $(BUILD_DIR)/parity_S3.bin

arm:
	python3 arm_m4f/build_and_audit_arm.py

clean:
	rm -rf $(BUILD_DIR) arm_m4f/build
