PY ?= python3

.PHONY: all export parity-and-arm clean

all: parity-and-arm

export:
	$(PY) export_c_weights.py

parity-and-arm:
	$(PY) run_m7_audit_and_parity.py

clean:
	rm -rf build
