#pragma once

#include "quant_math.hpp"

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(POLYGRID_FORCE_SCALAR)
#define PQ_USE_NEON_DOTPROD 1
#include <arm_neon.h>
#else
#define PQ_USE_NEON_DOTPROD 0
#endif

namespace pq {
namespace detail {

inline int32_t dot_i8_8(const int8_t* a, const int8_t* b) {
#if PQ_USE_NEON_DOTPROD
  return vaddv_s32(vdot_s32(vdup_n_s32(0), vld1_s8(a), vld1_s8(b)));
#else
  int32_t s = 0;
  for (int i = 0; i < 8; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
#endif
}

inline int32_t dot_i8_16(const int8_t* a, const int8_t* b) {
#if PQ_USE_NEON_DOTPROD
  return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b)));
#else
  int32_t s = 0;
  for (int i = 0; i < 16; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
#endif
}

inline int32_t dot_i8_32(const int8_t* a, const int8_t* b) {
#if PQ_USE_NEON_DOTPROD
  int32x4_t acc = vdupq_n_s32(0);
  acc = vdotq_s32(acc, vld1q_s8(a), vld1q_s8(b));
  acc = vdotq_s32(acc, vld1q_s8(a + 16), vld1q_s8(b + 16));
  return vaddvq_s32(acc);
#else
  int32_t s = 0;
  for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
#endif
}

inline int32_t dot_i8_64(const int8_t* a, const int8_t* b) {
#if PQ_USE_NEON_DOTPROD
  int32x4_t acc = vdupq_n_s32(0);
  for (int i = 0; i < 64; i += 16)
    acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
  return vaddvq_s32(acc);
#else
  int32_t s = 0;
  for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(a[i]) * b[i];
  return s;
#endif
}

void quant_q4_0_cpu(const uint16_t* x, size_t n, BlockQ4_0* out);
void dot_q4_0_cpu(const BlockQ4_0* blks, const int8_t* q, size_t n_tok, int64_t* scores);
void reconstruct_q4_0_fp64(const uint8_t* packed, size_t n_elems, double* out);

void quant_iq2_xs_cpu(const uint16_t* x, size_t n, const IQ2Table& tbl, BlockIQ2XS* out);
void dot_iq2_xs_cpu(const BlockIQ2XS* blks, const int8_t* q, size_t n_tok,
                    const IQ2Table& tbl, int64_t* scores);
void reconstruct_iq2_xs_fp64(const uint8_t* packed, size_t n_elems, const IQ2Table& tbl, double* out);

void quant_poly_d4_w32_cpu(const uint16_t* x, size_t n, BlockPolyD4W32* out);
void dot_poly_d4_w32_cpu(const BlockPolyD4W32* blks, const int8_t* qw32, size_t n_tok, int64_t* scores);
void reconstruct_poly_d4_w32_fp64(const uint8_t* packed, size_t n_elems, double* out);

void quant_poly_e8_w32_cpu(const uint16_t* x, size_t n, BlockPolyE8W32* out);
void dot_poly_e8_w32_cpu(const BlockPolyE8W32* blks, const int8_t* qw32, size_t n_tok, int64_t* scores);
void reconstruct_poly_e8_w32_fp64(const uint8_t* packed, size_t n_elems, double* out);

}  // namespace detail
}  // namespace pq
