# PolyGrid (`polygrid-quant`)

[![Verify CPU Determinism & Attention](https://github.com/BrianCMaloney/polygrid-quant/actions/workflows/verify.yml/badge.svg)](https://github.com/BrianCMaloney/polygrid-quant/actions/workflows/verify.yml)

Zero-dependency C++17 / CUDA benchmark comparing **codebook-free, pure-integer online KV-cache quantization** across both **64-element** (`poly_d4_int`, `poly_e8_int`) and **32-element** (`poly_d4_w32`, `poly_e8_w32`) pure-integer WHT blocks against `scalar_q4_0` (32-element baseline) and `iq2_xs_ref` (E8 codebook LUT reference) on NVIDIA Jetson Orin Nano Super (ARM64 Cortex-A78AE NEON + CUDA Ampere `sm_87`).

- **Zero lookup tables in hot loops:** `poly_d4_*` and `poly_e8_*` use pure-integer 64-pt (`WHT64 >> 3`) and 32-pt (`WHT32 >> 2` key, `WHT32 >> 3` query) butterflies followed by branchless $D_4$ even-sum parity snapping or Conway-Sloane dual-coset $E_8$ lattice snapping.
- **Exact dyadic WHT32 (zero `sqrt(2)` in hot loops):** Since $H_{32} H_{32}^T = 32 I$ and $4 \times 8 = 32$, key quantization shifts by `>> 2` (`/ 4`) and query pre-rotation shifts by `>> 3` (`/ 8`), giving $\langle \text{WHT}_{32}(q)/8, \text{WHT}_{32}(k)/4 \rangle = \langle q, k \rangle$ identically in pure integer arithmetic (`vdotq_s32` + `__dp4a`).
- **Bit-exact cross-device determinism:** All **24/24** `(dataset x contender)` 64-bit FNV-1a hashes of packed buffers and dot-product score vectors match bit-for-bit across ARM64 CPU and CUDA `sm_87`.
- **Zero bloat & self-contained builds:** Every `.hpp`, `.cpp`, `.cu`, helper script, and CI workflow file is strictly $\le 215$ lines (`make linecount`). Missing local GGUF fixtures fall back cleanly to deterministic synthetic vectors.

---

## Quick Start (< 60 Seconds)

Requires only `g++` (C++17) and the CUDA Toolkit (`nvcc`). Automatically enables `-march=armv8.2-a+dotprod` on `aarch64`; defaults to `CUDA_ARCH=sm_87`.

```bash
cd polygrid-quant
make clean && make linecount && make test-cpu && make test && make bench

# GPU-free x86_64 / ARM64 CI check (g++ C++17 only, no CUDA required)
make linecount && make test-cpu
```

Optional local model weights & fixture recapture:
```bash
POLYGRID_GGUF_PATH=/path/to/model.gguf ./bin/polygrid_quant_bench --n 2097152 --iters 20
LLAMA_CPP_DIR=/path/to/llama.cpp POLYGRID_GGUF_PATH=/path/to/model.gguf python3 tools/capture_gemma4_kv.py
make CUDA_ARCH=sm_86 test bench                         # Desktop Ampere/Ada GPUs
```
`data/gemma4_kv_real.bin` (2.0 MiB FP16 K/V tensor sample, zero PII/secrets) is included in the repository so `make test && make bench` reproduces Datasets C & D out of the box, while Dataset A falls back cleanly to deterministic synthetic vectors when `POLYGRID_GGUF_PATH` / `--gguf` is unset.

---

## Calibration Distribution Profile (Jetson Orin Nano Super)

Real Gemma-4 E4B KV activations were captured from a 166-token prompt pass (`n_predict = 16`, `cell_count = 181`, `--cache-type-k f16 --cache-type-v f16`). `data/gemma4_kv_real.bin` stores aligned 12-layer SWA activations (`dim = 256`, `524,288` FP16 K + `524,288` FP16 V elements).

| Dataset (`ch_dim = 256`) | RMS | Kurtosis | Max / RMS | Max Ch-RMS / Mean Ch-RMS |
| :--- | ---: | ---: | ---: | ---: |
| **A:** Real Gemma-4 E4B FP16 Weights (`per_layer_model_proj.weight`) | 0.00064 | 3.13 | 9.68 | 1.17x |
| **B:** Heavy-Tailed Synthetic KV-Cache Outliers (`10x`/`12x` channels) | 2.18082 | 60.28 | 20.33 | 9.17x |
| **C:** Real Gemma-4 E4B K-Cache FP16 (`data/gemma4_kv_real.bin`) | 0.12412 | 8.51 | 13.76 | 2.30x |
| **D:** Real Gemma-4 E4B V-Cache FP16 (`data/gemma4_kv_real.bin`) | 1.00000 | 13.16 | 15.93 | 2.49x |

---

## Live 6-Contender Benchmark (`N = 2,097,152` FP16 = `4.00 MiB`, `sm_87`, `iters = 20`)

Reference KV geometry: `65,536` elements/token (32 layers × 8 KV heads × 128d × K+V), `2.0 GiB` KV-cache budget inside 8 GB UMA (`16,384` FP16 baseline tokens).

### Dataset A: Real Gemma-4 E4B FP16 Weights (`per_layer_model_proj.weight`)

| Contender | Block | MSE vs FP16 | SNR (dB) | Eff BPW | 2 GiB Ctx (tok) | GPU Q ms | GPU D ms | Q+D GB/s (GPU / CPU) | KV-Append tok/s | FNV-1a (CPU == GPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scalar_q4_0` | 32 | **2.093e-09** | **22.92** | 4.5000 | 58,254 | **0.222** | 0.059 | **14.91** / 0.16 | **113,786** | `203da9a9915c5dc8` |
| `iq2_xs_ref` | 256 | 3.984e-08 | 10.12 | **2.3125** | **113,359** | 5.082 | 0.090 | 0.81 / 0.02 | 6,188 | `c533660a05b7cc0e` |
| `poly_d4_int` | 64 | 1.987e-08 | 13.14 | 3.0000 | 87,381 | 0.341 | 0.063 | 10.38 / 0.06 | 79,175 | `39ff1d1a7a874bde` |
| `poly_e8_int` | 64 | 1.239e-08 | 15.19 | 3.2500 | 80,659 | 0.420 | **0.057** | 8.78 / 0.04 | 66,978 | `9e3d37f8eb277d5d` |
| `poly_d4_w32` | 32 | 1.685e-08 | 13.86 | 3.2500 | 80,659 | 0.334 | 0.065 | 10.50 / 0.06 | 80,125 | `da0cf8e5f8a4be45` |
| `poly_e8_w32` | 32 | 1.102e-08 | 15.70 | 3.5000 | 74,898 | 0.417 | 0.058 | 8.83 / 0.04 | 67,346 | `44ae4a3493d20cdb` |

### Dataset B: Heavy-Tailed Synthetic KV-Cache Outlier Slice (`10x`/`12x` Channels)

| Contender | Block | MSE vs FP16 | SNR (dB) | Eff BPW | 2 GiB Ctx (tok) | GPU Q ms | GPU D ms | Q+D GB/s (GPU / CPU) | KV-Append tok/s | FNV-1a (CPU == GPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scalar_q4_0` | 32 | 1.803e-01 | 14.21 | 4.5000 | 58,254 | **0.221** | 0.059 | **14.98** / 0.16 | **114,297** | `d623a5471661c6c7` |
| `iq2_xs_ref` | 256 | 1.549e+00 | 4.87 | **2.3125** | **113,359** | 5.083 | 0.087 | 0.81 / 0.02 | 6,189 | `bde052c3993b4431` |
| `poly_d4_int` | 64 | 1.416e-01 | 15.26 | 3.0000 | 87,381 | 0.339 | 0.063 | 10.42 / 0.07 | 79,484 | `bb1407374d03ce91` |
| `poly_e8_int` | 64 | 9.068e-02 | 17.20 | 3.2500 | 80,659 | 0.419 | **0.057** | 8.82 / 0.04 | 67,259 | `b86a3494b83b284c` |
| `poly_d4_w32` | 32 | 1.072e-01 | 16.47 | 3.2500 | 80,659 | 0.332 | 0.065 | 10.56 / 0.07 | 80,533 | `155d1a60f19cc972` |
| `poly_e8_w32` | 32 | **7.319e-02** | **18.13** | 3.5000 | 74,898 | 0.414 | 0.058 | 8.87 / 0.04 | 67,710 | `a83bd8bc2ef3ece7` |

### Dataset C: Real Gemma-4 E4B K-Cache FP16 (`data/gemma4_kv_real.bin`)

| Contender | Block | MSE vs FP16 | SNR (dB) | Eff BPW | 2 GiB Ctx (tok) | GPU Q ms | GPU D ms | Q+D GB/s (GPU / CPU) | KV-Append tok/s | FNV-1a (CPU == GPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scalar_q4_0` | 32 | **2.222e-04** | **18.41** | 4.5000 | 58,254 | **0.221** | 0.059 | **14.99** / 0.16 | **114,356** | `bf0ecbf8b4a3b934` |
| `iq2_xs_ref` | 256 | 1.786e-03 | 9.36 | **2.3125** | **113,359** | 5.085 | 0.090 | 0.81 / 0.02 | 6,183 | `d10c33c8e093df77` |
| `poly_d4_int` | 64 | 7.109e-04 | 13.36 | 3.0000 | 87,381 | 0.339 | 0.063 | 10.42 / 0.06 | 79,508 | `12c786119d7b6763` |
| `poly_e8_int` | 64 | 4.422e-04 | 15.42 | 3.2500 | 80,659 | 0.418 | **0.057** | 8.83 / 0.04 | 67,339 | `3f836fdb2ec40507` |
| `poly_d4_w32` | 32 | 5.905e-04 | 14.16 | 3.2500 | 80,659 | 0.332 | 0.065 | 10.55 / 0.06 | 80,496 | `88fa7caa9edec876` |
| `poly_e8_w32` | 32 | 3.864e-04 | 16.01 | 3.5000 | 74,898 | 0.439 | 0.058 | 8.43 / 0.04 | 64,349 | `c1a5afbf3afb7103` |

### Dataset D: Real Gemma-4 E4B V-Cache FP16 (`data/gemma4_kv_real.bin`)

| Contender | Block | MSE vs FP16 | SNR (dB) | Eff BPW | 2 GiB Ctx (tok) | GPU Q ms | GPU D ms | Q+D GB/s (GPU / CPU) | KV-Append tok/s | FNV-1a (CPU == GPU) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scalar_q4_0` | 32 | **1.533e-02** | **18.14** | 4.5000 | 58,254 | **0.221** | 0.059 | **14.98** / 0.16 | **114,284** | `4ca6d5b8dee09bf8` |
| `iq2_xs_ref` | 256 | 1.227e-01 | 9.11 | **2.3125** | **113,359** | 5.106 | 0.090 | 0.81 / 0.02 | 6,158 | `e543bf8726b71212` |
| `poly_d4_int` | 64 | 4.523e-02 | 13.45 | 3.0000 | 87,381 | 0.341 | 0.063 | 10.38 / 0.06 | 79,187 | `64aee650162b6191` |
| `poly_e8_int` | 64 | 2.834e-02 | 15.48 | 3.2500 | 80,659 | 0.420 | **0.058** | 8.78 / 0.04 | 66,996 | `f1608248c3e7b69f` |
| `poly_d4_w32` | 32 | 3.790e-02 | 14.21 | 3.2500 | 80,659 | 0.334 | 0.065 | 10.50 / 0.06 | 80,124 | `e2f59ff49d800022` |
| `poly_e8_w32` | 32 | 2.490e-02 | 16.04 | 3.5000 | 74,898 | 0.416 | 0.059 | 8.83 / 0.04 | 67,392 | `003b392d431f33cf` |

### 32-Element vs 64-Element Block Size & Bitrate Trade-off on Gemma-4 K/V

1. **How much of `scalar_q4_0`'s SNR gap closes at matched 32-element blocks:**
   - **Real K-Cache:** `poly_d4_w32` (3.25 bpw) improves `+0.80 dB` over `poly_d4_int` (`13.36 -> 14.16 dB`), closing **15.8%** of `scalar_q4_0`'s `5.05 dB` gap; `poly_e8_w32` (3.50 bpw) improves `+0.59 dB` over `poly_e8_int` (`15.42 -> 16.01 dB`), closing **19.7%** of `scalar_q4_0`'s `2.99 dB` gap.
   - **Real V-Cache:** `poly_d4_w32` improves `+0.76 dB` (`13.45 -> 14.21 dB`, closing **16.2%** of the `4.69 dB` gap), and `poly_e8_w32` improves `+0.56 dB` (`15.48 -> 16.04 dB`, closing **21.1%** of the `2.66 dB` gap).
2. **Where the remaining ~2.1–2.4 dB gap lives (`3.50` vs `4.50` bpw):** Because WHT already flattens local outliers, shrinking WHT block size from 64 to 32 only closes ~16–21% of the gap; ~79–84% of the remaining difference between `poly_e8_w32` (`16.01 / 16.04 dB`) and `scalar_q4_0` (`18.41 / 18.14 dB`) is simply `scalar_q4_0`'s **+1.00 extra bit/weight** (`4.50` vs `3.50 bpw`, trading **+28.6%** KV context capacity: `58,254` vs `74,898` tokens).
3. **Iso-bitrate (`3.25 bpw`, `80,659` tokens) winner:** Comparing `poly_d4_w32` (32-elem + $D_4$) vs `poly_e8_int` (64-elem + $E_8$) at the exact same `3.2500 bpw` footprint, 64-elem $E_8$ delivers **+1.26 dB** higher SNR on K (`15.42` vs `14.16 dB`), **+1.27 dB** on V (`15.48` vs `14.21 dB`), and **+0.73 dB** on heavy outliers (`17.20` vs `16.47 dB`), whereas `poly_d4_w32` runs ~19% faster online Q+D (`10.50–10.56` vs `8.78–8.83 GB/s`).
4. **Severe outliers (`Dataset B`):** Under pre-RoPE `10x`/`12x` persistent channel outliers (`kurtosis = 60.28`), `poly_e8_w32` reaches **18.13 dB** (**+3.92 dB** over `scalar_q4_0`'s `14.21 dB`, **2.46× lower MSE**) while fitting **1.29×** more tokens in 8 GB UMA.

---

## Where Scalar/Codebooks Still Win

1. **Normalized KV caches & smooth weights at 4–4.5 bpw:** On smooth weights (`22.92 dB`) and Gemma-4's `attn_k_norm`/`v_norm` KV tensors (`18.41`/`18.14 dB`), `scalar_q4_0`'s extra +1.00–1.50 bit/weight budget beats 3.0–3.5 bpw lattice coding in raw SNR and online quantize speed (`0.22 ms` vs `0.33–0.42 ms`).
2. **Decode-only prefill weights below ~2.5 bpw:** Offline-quantized GGUF weights amortize `iq2_xs_ref`'s slow search (`5.08 ms`), achieving **2.31 bpw** (`113,359` tokens in 2 GiB).
3. **Unaligned head dims & legacy CPUs without dotprod:** `poly_*` kernels assume 32- or 64-element WHT blocks plus one query-side WHT transform per step and `vdotq_s32` / `__dp4a`.

---

## Repository Layout

```text
polygrid-quant/
├── .github/workflows/
│   └── verify.yml           # GPU-free CI: linecount, CPU golden hashes, attention check
├── data/gemma4_kv_real.bin  # Captured Gemma-4 E4B SWA FP16 K/V slice (524,288 K + 524,288 V)
├── llama_kv_proto/
│   └── attention_bench.cpp  # End-to-end Q*K^T -> softmax -> P*V KL/CosSim evaluator
├── include/
│   ├── quant_types.hpp      # Pure-integer FP16 unpack/pack, block structs (<= 3.5 bpw), FNV-1a
│   ├── quant_math.hpp       # Zero-LUT WHT64/WHT32, branchless D4/E8 lattice snapping
│   ├── quant_neon.hpp       # ARM64 NEON vdotq_s32 / vdot_s32 helpers + CPU internal signatures
│   ├── calib_loader.hpp     # Zero-dep GGUF v3 FP16 slice loader + deterministic synthetic + WHT32 queries
│   ├── kv_fixture.hpp       # Zero-dep real KV fixture loader + Newton RMS/kurtosis stats
│   ├── gpu_util.hpp         # CUDA dp4a_8 / int64 warp-shuffle helpers + kernel launch declarations
│   └── quant_api.hpp        # Clean 6-contender host/device benchmark API
├── src/
│   ├── cpu_ref.cpp          # ARM64 CPU reference: scalar_q4_0 & iq2_xs_ref (512-entry LUT)
│   ├── cpu_poly.cpp         # ARM64 CPU engine: poly_d4_int & poly_e8_int (WHT64)
│   ├── cpu_poly_w32.cpp     # ARM64 CPU engine: poly_d4_w32 & poly_e8_w32 (WHT32)
│   ├── gpu_kernels_ref.cu   # CUDA sm_87 kernels: scalar_q4_0 & iq2_xs_ref
│   ├── gpu_kernels_poly.cu  # CUDA sm_87 kernels: poly_d4_int & poly_e8_int (WHT64)
│   ├── gpu_kernels_w32.cu   # CUDA sm_87 kernels: poly_d4_w32 & poly_e8_w32 (WHT32)
│   ├── gpu_runner.cu        # CUDA device buffer lifecycle, event timing, and host readback
│   ├── test_math.cpp        # Unit tests: FP16, WHT64, WHT32 Parseval, D4 brute-force, E8 pack
│   ├── test_determinism.cpp # 24/24 CPU=GPU FNV-1a verification (6 contenders x 4 datasets)
│   ├── test_cpu.cpp         # GPU-free CPU math + 18/18 sm_87 golden-hash CI harness
│   └── bench_runner.cpp     # 4-dataset x 6-contender harness emitting live Markdown tables
├── tools/capture_gemma4_kv.py
├── Makefile
├── LICENSE                  # Apache-2.0
└── NOTICE
```

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
