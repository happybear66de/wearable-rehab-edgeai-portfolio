ifeq ($(origin CXX),default)
CXX := clang++
endif

BUILD_DIR := build
INC_FLAGS := -Iinclude

EMBEDDED_FLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti
ASAN_FLAGS     := -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti \
                  -fsanitize=address,undefined -fno-omit-frame-pointer
LDFLAGS        := -pthread

HEADERS := $(wildcard include/edsp/*.hpp)

DEMO_BIN       := $(BUILD_DIR)/edsp_stream_demo
TEST_OPT_BIN   := $(BUILD_DIR)/test_edsp_suite_opt
TEST_ASAN_BIN  := $(BUILD_DIR)/test_edsp_suite_asan
AUDIT_OBJ      := $(BUILD_DIR)/static_zero_alloc_audit.o

.PHONY: all test audit arm-audit bench clean

all: $(DEMO_BIN) $(TEST_OPT_BIN) $(TEST_ASAN_BIN) $(AUDIT_OBJ)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(DEMO_BIN): src/realtime_stream_demo.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(EMBEDDED_FLAGS) $(INC_FLAGS) $< -o $@

$(TEST_OPT_BIN): tests/test_edsp_suite.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(EMBEDDED_FLAGS) $(INC_FLAGS) $< -o $@ $(LDFLAGS)

$(TEST_ASAN_BIN): tests/test_edsp_suite.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(ASAN_FLAGS) $(INC_FLAGS) $< -o $@ $(LDFLAGS)

$(AUDIT_OBJ): tests/static_zero_alloc_audit.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(EMBEDDED_FLAGS) $(INC_FLAGS) -c $< -o $@

audit: $(AUDIT_OBJ)
	@echo "=== Static Symbol Audit (nm -u $(AUDIT_OBJ)) ==="
	@nm -u $(AUDIT_OBJ)
	@if nm -u $(AUDIT_OBJ) | grep -E '(_Znw|_Zna|_Zdl|_Zda|malloc|calloc|realloc|free|__cxa_throw|__gxx_personality)'; then \
		echo "[FAIL] Forbidden heap/exception symbol found in library object!"; \
		exit 1; \
	else \
		echo "[PASS] 0 heap allocator symbols, 0 C++ exception/RTTI symbols in library object."; \
	fi

test: all audit
	@echo ""
	@echo "=== Running ASan + UBSan Suite ==="
	./$(TEST_ASAN_BIN)
	@echo ""
	@echo "=== Running -O2 Zero-Alloc & Benchmark Suite ==="
	./$(TEST_OPT_BIN)
	@echo ""
	@echo "=== Running Real-Time Stream Demo ==="
	./$(DEMO_BIN) --seconds 10

arm-audit:
	@echo "=== Running Real Bare-Metal ARM Cortex-M4F & Cortex-M7 Cross-Compilation Audit ==="
	python3 arm_cross_compile/run_arm_audit.py

bench: $(TEST_OPT_BIN) $(DEMO_BIN)
	./$(TEST_OPT_BIN)
	./$(DEMO_BIN) --seconds 10

clean:
	rm -rf $(BUILD_DIR)
