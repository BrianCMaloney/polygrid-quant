CXX      ?= g++
UNAME_M  := $(shell uname -m)
ARCH_F   := $(if $(filter aarch64,$(UNAME_M)),-march=armv8.2-a+dotprod,)
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -I../include $(ARCH_F)

BIN      := bin/attention_bench
SRCS     := attention_bench.cpp ../src/cpu_ref.cpp ../src/cpu_poly.cpp ../src/cpu_poly_w32.cpp

.PHONY: all run linecount clean

all: linecount $(BIN)

bin:
	@mkdir -p $@

$(BIN): $(SRCS) ../include/*.hpp | bin
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@

run: $(BIN)
	./$(BIN)

linecount:
	@wc -l attention_bench.cpp
	@c=$$(wc -l < attention_bench.cpp); \
	if [ "$$c" -gt 215 ]; then echo "FAIL: attention_bench.cpp > 215 lines ($$c)"; exit 1; fi; \
	echo "[PASS] llama_kv_proto sources <= 215 lines"

clean:
	rm -rf bin build
