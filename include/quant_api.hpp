#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "quant_types.hpp"

namespace pq {

enum class Contender : int {
  Q4_0 = 0,
  IQ2_XS = 1,
  POLY_D4 = 2,
  POLY_E8 = 3,
  POLY_D4_W32 = 4,
  POLY_E8_W32 = 5,
};

struct BenchResult {
  double quant_ms = 0.0;
  double dot_ms = 0.0;
  uint64_t fnv_hash = 0;
  std::vector<uint8_t> packed;
  std::vector<int64_t> scores;
};

inline const char* contender_name(Contender c) {
  switch (c) {
    case Contender::Q4_0:        return "scalar_q4_0";
    case Contender::IQ2_XS:      return "iq2_xs_ref";
    case Contender::POLY_D4:     return "poly_d4_int";
    case Contender::POLY_E8:     return "poly_e8_int";
    case Contender::POLY_D4_W32: return "poly_d4_w32";
    case Contender::POLY_E8_W32: return "poly_e8_w32";
  }
  return "unknown";
}

inline double contender_bpw(Contender c) {
  switch (c) {
    case Contender::Q4_0:        return 4.5000;
    case Contender::IQ2_XS:      return 2.3125;
    case Contender::POLY_D4:     return 3.0000;
    case Contender::POLY_E8:     return 3.2500;
    case Contender::POLY_D4_W32: return 3.2500;
    case Contender::POLY_E8_W32: return 3.5000;
  }
  return 16.0;
}

inline size_t contender_packed_bytes(Contender c, size_t n_elems) {
  switch (c) {
    case Contender::Q4_0:        return (n_elems / 32ULL) * sizeof(BlockQ4_0);
    case Contender::IQ2_XS:      return (n_elems / 256ULL) * sizeof(BlockIQ2XS);
    case Contender::POLY_D4:     return (n_elems / 64ULL) * sizeof(BlockPolyD4);
    case Contender::POLY_E8:     return (n_elems / 64ULL) * sizeof(BlockPolyE8);
    case Contender::POLY_D4_W32: return (n_elems / 32ULL) * sizeof(BlockPolyD4W32);
    case Contender::POLY_E8_W32: return (n_elems / 32ULL) * sizeof(BlockPolyE8W32);
  }
  return 0;
}

bool cpu_dotprod_enabled();

BenchResult cpu_run_contender(Contender c,
                              const uint16_t* x_fp16,
                              const int8_t* q_std,
                              const int8_t* q_wht,
                              const int8_t* q_wht32,
                              size_t n_elems,
                              const IQ2Table& tbl,
                              int iters);

void cpu_reconstruct_fp64(Contender c,
                          const uint8_t* packed,
                          size_t n_elems,
                          const IQ2Table& tbl,
                          std::vector<double>& out);

std::string gpu_device_name();

BenchResult gpu_run_contender(Contender c,
                              const uint16_t* x_fp16,
                              const int8_t* q_std,
                              const int8_t* q_wht,
                              const int8_t* q_wht32,
                              size_t n_elems,
                              const IQ2Table& tbl,
                              int warmup,
                              int iters);

}  // namespace pq
