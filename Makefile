CXX       ?= g++
NVCC      ?= nvcc
CUDA_ARCH ?= sm_87

UNAME_M := $(shell uname -m)
ARCH_FLAGS := $(if $(filter aarch64,$(UNAME_M)),-march=armv8.2-a+dotprod,)

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -Iinclude $(ARCH_FLAGS)
CPU_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Iinclude $(ARCH_FLAGS) $(EXTRA_CXXFLAGS)
NVCCFLAGS := -std=c++17 -O3 -arch=$(CUDA_ARCH) -Iinclude -Xcompiler "-Wall -Wextra"

BUILD_DIR := build
BIN_DIR   := bin

BENCH_BIN := $(BIN_DIR)/polygrid_quant_bench
TEST_BIN  := $(BIN_DIR)/test_determinism
TEST_CPU_BIN := $(BIN_DIR)/test_cpu
ATTN_CPU_BIN := $(BIN_DIR)/attention_bench_cpu

HDRS := include/quant_types.hpp include/quant_math.hpp include/calib_loader.hpp \
        include/kv_fixture.hpp include/quant_api.hpp include/quant_neon.hpp include/gpu_util.hpp
CPU_SRCS := src/cpu_ref.cpp src/cpu_poly.cpp src/cpu_poly_w32.cpp
OBJS := $(BUILD_DIR)/cpu_ref.o $(BUILD_DIR)/cpu_poly.o $(BUILD_DIR)/cpu_poly_w32.o \
        $(BUILD_DIR)/gpu_kernels_ref.o $(BUILD_DIR)/gpu_kernels_poly.o \
        $(BUILD_DIR)/gpu_kernels_w32.o $(BUILD_DIR)/gpu_runner.o

.PHONY: all test test-cpu bench linecount clean

all: linecount test $(BENCH_BIN)

$(BUILD_DIR) $(BIN_DIR):
	@mkdir -p $@

$(BUILD_DIR)/cpu_ref.o: src/cpu_ref.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/cpu_poly.o: src/cpu_poly.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/cpu_poly_w32.o: src/cpu_poly_w32.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/test_math.o: src/test_math.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/test_determinism.o: src/test_determinism.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_runner.o: src/bench_runner.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu_kernels_ref.o: src/gpu_kernels_ref.cu $(HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu_kernels_poly.o: src/gpu_kernels_poly.cu $(HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu_kernels_w32.o: src/gpu_kernels_w32.cu $(HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu_runner.o: src/gpu_runner.cu $(HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TEST_BIN): $(BUILD_DIR)/test_determinism.o $(BUILD_DIR)/test_math.o $(OBJS) | $(BIN_DIR)
	$(NVCC) -arch=$(CUDA_ARCH) $^ -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

$(BENCH_BIN): $(BUILD_DIR)/bench_runner.o $(OBJS) | $(BIN_DIR)
	$(NVCC) -arch=$(CUDA_ARCH) $^ -o $@

test-cpu: | $(BIN_DIR)
	$(CXX) $(CPU_CXXFLAGS) src/test_cpu.cpp src/test_math.cpp $(CPU_SRCS) -o $(TEST_CPU_BIN)
	$(CXX) $(CPU_CXXFLAGS) llama_kv_proto/attention_bench.cpp $(CPU_SRCS) -o $(ATTN_CPU_BIN)
	./$(TEST_CPU_BIN)
	./$(ATTN_CPU_BIN) --kv data/gemma4_kv_real.bin --check

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

linecount:
	@wc -l include/*.hpp src/*.cpp src/*.cu llama_kv_proto/*.cpp tools/*.py .github/workflows/verify.yml
	@err=0; for f in include/*.hpp src/*.cpp src/*.cu llama_kv_proto/*.cpp tools/*.py .github/workflows/verify.yml; do \
	  c=$$(wc -l < "$$f"); \
	  if [ "$$c" -gt 215 ]; then printf "FAIL: %s has %d lines (>215)\n" "$$f" "$$c"; err=1; fi; \
	done; \
	if [ "$$err" -eq 0 ]; then echo "[PASS] All source, proto, tool, and CI files <= 215 lines"; fi; exit $$err

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
