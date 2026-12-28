#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define PQ_HD __host__ __device__ inline
#else
#define PQ_HD inline
#endif

namespace pq {

constexpr int GROUP_SIZE = 64;
constexpr int SUPER_SIZE = 256;
constexpr int TOKEN_DIM = 256;
constexpr size_t KV_ELEMS_PER_TOKEN = 65536ULL;  // 32 layers * 8 KV heads * 128d * 2
constexpr size_t UMA_KV_BUDGET_BYTES = 2ULL << 30;  // 2.0 GiB KV budget in 8 GB UMA

struct alignas(2) BlockQ4_0 { uint16_t d; uint8_t qs[16]; };
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes (4.50 bpw)");

struct alignas(2) BlockIQ2XS { uint16_t d; uint8_t scales[8]; uint16_t qs[32]; };
static_assert(sizeof(BlockIQ2XS) == 74, "BlockIQ2XS must be 74 bytes (2.3125 bpw)");

struct alignas(2) BlockPolyD4 { uint16_t d; uint8_t qs[22]; };
static_assert(sizeof(BlockPolyD4) == 24, "BlockPolyD4 must be 24 bytes (3.00 bpw)");

struct alignas(2) BlockPolyE8 { uint16_t d; uint8_t qs[24]; };
static_assert(sizeof(BlockPolyE8) == 26, "BlockPolyE8 must be 26 bytes (3.25 bpw)");

struct BlockPolyD4W32 { uint8_t d_bytes[2]; uint8_t qs[11]; };
static_assert(sizeof(BlockPolyD4W32) == 13, "BlockPolyD4W32 must be 13 bytes (3.25 bpw)");

struct alignas(2) BlockPolyE8W32 { uint16_t d; uint8_t qs[12]; };
static_assert(sizeof(BlockPolyE8W32) == 14, "BlockPolyE8W32 must be 14 bytes (3.50 bpw)");

PQ_HD uint16_t read_u16_le(const uint8_t p[2]) {
  return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}
PQ_HD void write_u16_le(uint8_t p[2], uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFU); p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

struct IQ2Table { int8_t grid[512][8]; int32_t norm2[512]; uint8_t signs[128]; };

PQ_HD int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  v = (v < lo) ? lo : v;
  return (v > hi) ? hi : v;
}

PQ_HD int64_t div_pow2_round(int64_t val, int shift) {
  const int64_t half = int64_t{1} << (shift - 1);
  const int64_t denom = int64_t{1} << shift;
  const int64_t bias = (val >= 0) ? half : -half;
  return (val + bias) / denom;
}

PQ_HD int32_t div_round_pos(int64_t val, int64_t denom) {
  const int64_t half = denom >> 1;
  const int64_t bias = (val >= 0) ? half : -half;
  return static_cast<int32_t>((val + bias) / denom);
}

PQ_HD int32_t msb32(uint32_t v) {
  int32_t r = 0;
  if (v >= (1U << 16)) { v >>= 16; r += 16; }
  if (v >= (1U << 8))  { v >>= 8;  r += 8;  }
  if (v >= (1U << 4))  { v >>= 4;  r += 4;  }
  if (v >= (1U << 2))  { v >>= 2;  r += 2;  }
  if (v >= (1U << 1))  { r += 1; }
  return r;
}

PQ_HD int32_t fp16_eff_exp(uint16_t h) {
  const uint32_t exp = (h >> 10) & 0x1FU;
  if (exp == 31U || (h & 0x7FFFU) == 0U) return 0;
  return (exp == 0U) ? 1 : static_cast<int32_t>(exp);
}

// Unpacks IEEE binary16 to exact integer scaled by 2^(28 - max_exp).
PQ_HD int32_t fp16_unpack_aligned(uint16_t h, int32_t max_exp) {
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x3FFU;
  if ((h & 0x7FFFU) == 0U || exp == 31U) return 0;
  const int32_t eff_exp = (exp == 0U) ? 1 : static_cast<int32_t>(exp);
  const uint32_t sig = (exp == 0U) ? mant : (0x400U | mant);
  int32_t val = static_cast<int32_t>(sig << 3);
  const int32_t diff = max_exp - eff_exp;
  if (diff >= 16) return 0;
  if (diff > 0) val = (val + (1 << (diff - 1))) >> diff;
  return (h & 0x8000U) ? -val : val;
}

// Encodes positive integer mag * 2^exp_offset into unsigned IEEE binary16.
PQ_HD uint16_t fp16_encode_u32(uint32_t mag, int32_t exp_offset) {
  if (mag == 0U) return 0U;
  const int32_t msb = msb32(mag);
  int32_t e = msb + exp_offset + 15;
  if (e >= 31) return 0x7BFFU;
  if (e <= 0) {
    const int32_t lshift = exp_offset + 24;
    if (lshift >= 0) return static_cast<uint16_t>(mag << lshift);
    const int32_t rshift = -lshift;
    if (rshift >= 31) return 0U;
    return static_cast<uint16_t>((static_cast<uint64_t>(mag) + (uint64_t{1} << (rshift - 1))) >> rshift);
  }
  uint32_t frac = 0U;
  if (msb <= 10) {
    frac = (mag << (10 - msb)) & 0x3FFU;
  } else {
    const int32_t sh = msb - 10;
    const uint64_t rounded = static_cast<uint64_t>(mag) + (uint64_t{1} << (sh - 1));
    if (rounded >= (uint64_t{1} << (msb + 1))) {
      ++e;
      if (e >= 31) return 0x7BFFU;
      frac = 0U;
    } else {
      frac = static_cast<uint32_t>((rounded >> sh) & 0x3FFU);
    }
  }
  return static_cast<uint16_t>((static_cast<uint32_t>(e) << 10) | frac);
}

// Exact pure-integer dot * real(scale_fp16) * 2^25 in int64_t.
PQ_HD int64_t fp16_scale_accum_i64(int32_t dot, uint16_t scale_fp16) {
  const uint32_t exp = (scale_fp16 >> 10) & 0x1FU;
  const uint32_t frac = scale_fp16 & 0x3FFU;
  if ((scale_fp16 & 0x7FFFU) == 0U || exp == 31U) return 0;
  const int64_t smant = (exp > 0U) ? static_cast<int64_t>(0x400U | frac)
                                   : static_cast<int64_t>(frac << 1);
  const int32_t shift = (exp > 0U) ? static_cast<int32_t>(exp) : 0;
  int64_t p = static_cast<int64_t>(dot) * smant;
  if (shift > 0) p *= (int64_t{1} << shift);
  return p;
}

inline double fp16_to_double(uint16_t h) {
  const uint32_t s = (h >> 15) & 1U, e = (h >> 10) & 0x1FU, m = h & 0x3FFU;
  double v = 0.0;
  if (e == 0U) v = std::ldexp(static_cast<double>(m), -24);
  else if (e == 31U) v = 0.0;
  else v = std::ldexp(static_cast<double>(0x400U | m), static_cast<int>(e) - 25);
  return s ? -v : v;
}

inline uint16_t double_to_fp16(double x) {
  if (x == 0.0) return 0U;
  const uint16_t sign = (x < 0.0) ? 0x8000U : 0U;
  const double ax = (x < 0.0) ? -x : x;
  int e = 0;
  const double m = std::frexp(ax, &e);  // ax = m * 2^e, m in [0.5, 1)
  const uint32_t q = static_cast<uint32_t>(std::llround(m * 2048.0));
  return static_cast<uint16_t>(sign | fp16_encode_u32(q, e - 11));
}

inline uint64_t fnv1a_bytes(const void* data, size_t nbytes,
                            uint64_t h = 14695981039346656037ULL) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

inline uint64_t fnv1a_i64(const int64_t* data, size_t count,
                          uint64_t h = 14695981039346656037ULL) {
  for (size_t i = 0; i < count; ++i) {
    const uint64_t v = static_cast<uint64_t>(data[i]);
    for (int b = 0; b < 8; ++b) {
      h ^= (v >> (b * 8)) & 0xFFULL;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

inline void init_iq2_table(IQ2Table& tbl) {
  struct Cand { int32_t n2; uint32_t code; int8_t v[8]; };
  std::vector<Cand> cands;
  cands.reserve(16384);
  for (uint32_t code = 0; code < 65536U; ++code) {
    Cand c{};
    int32_t sum = 0;
    for (int i = 0; i < 8; ++i) {
      const int8_t val = static_cast<int8_t>(1 + 2 * ((code >> (2 * i)) & 3U));
      c.v[i] = val;
      sum += val;
      c.n2 += static_cast<int32_t>(val) * val;
    }
    if ((sum & 3) == 0) { c.code = code; cands.push_back(c); }
  }
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    return (a.n2 != b.n2) ? (a.n2 < b.n2) : (a.code < b.code);
  });
  for (int i = 0; i < 512; ++i) {
    tbl.norm2[i] = cands[i].n2;
    for (int j = 0; j < 8; ++j) tbl.grid[i][j] = cands[i].v[j];
  }
  for (uint32_t s = 0; s < 128U; ++s) {
    uint32_t pop = 0;
    for (int b = 0; b < 7; ++b) pop += (s >> b) & 1U;
    tbl.signs[s] = static_cast<uint8_t>(s | ((pop & 1U) << 7));
  }
}

}  // namespace pq
