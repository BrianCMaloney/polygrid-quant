#pragma once

#include "quant_math.hpp"

#include <cstdio>
#include <cstdlib>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace pq {

constexpr int BLOCK_THREADS = 128;

void launch_q4_0_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out);
void launch_q4_0_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores);
void launch_iq2_xs_quant(const uint16_t* dx, size_t n_elems, const IQ2Table* d_tbl, uint8_t* d_out);
void launch_iq2_xs_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok,
                       const IQ2Table* d_tbl, int64_t* d_scores);
void launch_poly_d4_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out);
void launch_poly_d4_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores);
void launch_poly_e8_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out);
void launch_poly_e8_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores);
void launch_poly_d4_w32_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out);
void launch_poly_d4_w32_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores);
void launch_poly_e8_w32_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out);
void launch_poly_e8_w32_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores);

#ifdef __CUDACC__

inline void cuda_check(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
    std::exit(1);
  }
}

__device__ inline int32_t pack4_i8(const int8_t x[4]) {
  return static_cast<int32_t>(
      static_cast<uint32_t>(static_cast<uint8_t>(x[0])) |
      (static_cast<uint32_t>(static_cast<uint8_t>(x[1])) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(x[2])) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(x[3])) << 24));
}

__device__ inline int32_t dp4a_8(const int8_t a[8], const int8_t b[8]) {
  const int32_t p0 = __dp4a(pack4_i8(a), pack4_i8(b), 0);
  return __dp4a(pack4_i8(a + 4), pack4_i8(b + 4), p0);
}

__device__ inline int64_t shfl_xor_i64(int64_t v, int mask) {
  uint32_t lo = static_cast<uint32_t>(static_cast<uint64_t>(v) & 0xFFFFFFFFULL);
  uint32_t hi = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32);
  lo = __shfl_xor_sync(0xFFFFFFFFU, lo, mask);
  hi = __shfl_xor_sync(0xFFFFFFFFU, hi, mask);
  return static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
}

#endif

}  // namespace pq
