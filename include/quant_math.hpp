#pragma once

#include "quant_types.hpp"

namespace pq {

// Pure-integer 8-point unscaled Walsh-Hadamard transform (zero trig, zero LUT).
PQ_HD void wht8_inplace(int32_t x[8]) {
  for (int len = 1; len < 8; len <<= 1) {
    for (int i = 0; i < 8; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const int32_t a = x[i + j];
        const int32_t b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
}

// Orthonormal 64-point integer WHT (H64 = W64 / 8, symmetric round-to-nearest).
PQ_HD void wht64_ortho_inplace(int32_t x[64]) {
  for (int len = 1; len < 64; len <<= 1) {
    for (int i = 0; i < 64; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const int32_t a = x[i + j];
        const int32_t b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) {
    x[i] = static_cast<int32_t>(div_pow2_round(x[i], 3));
  }
}

// Pure-integer 32-point WHT with exact dyadic right-shift (zero sqrt(2)).
PQ_HD void wht32_inplace(int32_t x[32], int shift) {
  for (int len = 1; len < 32; len <<= 1) {
    for (int i = 0; i < 32; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const int32_t a = x[i + j];
        const int32_t b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 32; ++i) {
    x[i] = static_cast<int32_t>(div_pow2_round(x[i], shift));
  }
}

// Branchless integer D_N even-sum parity snap in [-4, 3] on Q4 fixed-point (16 = 1 step).
// Guarantees minimum bounded L2 distortion within c in [-4, 3]^N subject to sum(c) % 2 == 0.
template <int N>
PQ_HD void snap_dn_q4(const int32_t x_q4[N], int32_t c[N]) {
  int32_t parity = 0;
  int32_t best_idx = 0;
  int32_t best_score = -2147483647;
  int32_t best_dir = 1;

  for (int i = 0; i < N; ++i) {
    const int32_t xi = x_q4[i];
    const int32_t bias = (xi >= 0) ? 8 : -8;
    const int32_t ci = clamp_i32((xi + bias) / 16, -4, 3);
    c[i] = ci;
    parity ^= (ci & 1);
    const int32_t r = xi - (ci * 16);
    int32_t di = (r >= 0) ? 1 : -1;
    di = (ci == 3 && di > 0) ? -1 : di;
    di = (ci == -4 && di < 0) ? 1 : di;
    const int32_t sc = di * r;  // exact signed flip penalty surrogate: -(cost_after - cost_before) ~ 32*sc - 256
    if (sc > best_score) {
      best_score = sc;
      best_idx = i;
      best_dir = di;
    }
  }

  for (int i = 0; i < N; ++i) {
    const int32_t flip = (parity && (i == best_idx)) ? best_dir : 0;
    c[i] += flip;
  }
}

// Branchless Conway-Sloane dual-coset E8 = (D8 + 1/4) U (D8 + 3/4) snap (zero LUT).
// Centered integer representation: k_i8 = 4*c + (coset ? 3 : 1) in {-15,-13,...,+13,+15}.
PQ_HD void snap_e8_q4(const int32_t x_q4[8], int32_t c_out[8], int32_t& coset_out) {
  int32_t x0[8], x1[8], c0[8], c1[8];
  for (int i = 0; i < 8; ++i) {
    x0[i] = x_q4[i] - 4;
    x1[i] = x_q4[i] - 12;
  }
  snap_dn_q4<8>(x0, c0);
  snap_dn_q4<8>(x1, c1);

  int32_t e0 = 0, e1 = 0;
  for (int i = 0; i < 8; ++i) {
    const int32_t d0 = x_q4[i] - ((c0[i] * 16) + 4);
    const int32_t d1 = x_q4[i] - ((c1[i] * 16) + 12);
    e0 += d0 * d0;
    e1 += d1 * d1;
  }

  const int32_t use1 = (e1 < e0) ? 1 : 0;
  coset_out = use1;
  for (int i = 0; i < 8; ++i) {
    c_out[i] = use1 ? c1[i] : c0[i];
  }
}

// Packs 4 D4 coordinates c in [-4, 3] into 11 bits (LSB of c[3] omitted via even parity).
PQ_HD uint16_t pack_d4_quad(const int32_t c[4]) {
  const uint32_t u0 = static_cast<uint32_t>(c[0] + 4);
  const uint32_t u1 = static_cast<uint32_t>(c[1] + 4);
  const uint32_t u2 = static_cast<uint32_t>(c[2] + 4);
  const uint32_t u3 = static_cast<uint32_t>(c[3] + 4);
  return static_cast<uint16_t>(u0 | (u1 << 3) | (u2 << 6) | ((u3 >> 1) << 9));
}

// Unpacks 11-bit D4 quad into zero-bias int8 values {-7,-5,-3,-1,+1,+3,+5,+7}.
PQ_HD void unpack_d4_quad(uint16_t code, int8_t out[4]) {
  const uint32_t u0 = code & 7U;
  const uint32_t u1 = (code >> 3) & 7U;
  const uint32_t u2 = (code >> 6) & 7U;
  const uint32_t u3 = (((code >> 9) & 3U) << 1) | ((u0 ^ u1 ^ u2) & 1U);
  out[0] = static_cast<int8_t>(static_cast<int32_t>(u0 << 1) - 7);
  out[1] = static_cast<int8_t>(static_cast<int32_t>(u1 << 1) - 7);
  out[2] = static_cast<int8_t>(static_cast<int32_t>(u2 << 1) - 7);
  out[3] = static_cast<int8_t>(static_cast<int32_t>(u3 << 1) - 7);
}

// Packs 4 x 22-bit quad-pairs (88 bits = 32 weights) into 11 contiguous bytes.
PQ_HD void pack_d4_half32(const uint32_t pair22[4], uint8_t out[11]) {
  const uint64_t lo = static_cast<uint64_t>(pair22[0]) |
                      (static_cast<uint64_t>(pair22[1]) << 22) |
                      (static_cast<uint64_t>(pair22[2]) << 44);
  const uint32_t hi = (pair22[2] >> 20) | (pair22[3] << 2);
  for (int b = 0; b < 8; ++b) out[b] = static_cast<uint8_t>((lo >> (8 * b)) & 0xFFU);
  out[8]  = static_cast<uint8_t>(hi & 0xFFU);
  out[9]  = static_cast<uint8_t>((hi >> 8) & 0xFFU);
  out[10] = static_cast<uint8_t>((hi >> 16) & 0xFFU);
}

// Extracts 22-bit quad-pair for lane4 in [0..3] with zero OOB reads.
PQ_HD uint32_t extract_d4_pair22(const uint8_t half[11], int lane4) {
  const int bo = (lane4 * 22) >> 3;
  const int rem = (lane4 * 22) & 7;
  uint32_t word = static_cast<uint32_t>(half[bo]) |
                  (static_cast<uint32_t>(half[bo + 1]) << 8) |
                  (static_cast<uint32_t>(half[bo + 2]) << 16);
  if (bo + 3 < 11) word |= (static_cast<uint32_t>(half[bo + 3]) << 24);
  return (word >> rem) & 0x3FFFFFU;
}

// Packs 8 E8 coordinates c in [-4, 3] + coset bit into 24 bits (3 bytes).
PQ_HD void pack_e8_octet(const int32_t c[8], int32_t coset, uint8_t out[3]) {
  uint32_t code = 0U;
  for (int i = 0; i < 7; ++i) {
    code |= (static_cast<uint32_t>(c[i] + 4) << (3 * i));
  }
  const uint32_t u7 = static_cast<uint32_t>(c[7] + 4);
  code |= ((u7 >> 1) << 21) | (static_cast<uint32_t>(coset & 1) << 23);
  out[0] = static_cast<uint8_t>(code & 0xFFU);
  out[1] = static_cast<uint8_t>((code >> 8) & 0xFFU);
  out[2] = static_cast<uint8_t>((code >> 16) & 0xFFU);
}

// Unpacks 3-byte E8 octet into zero-bias int8 values {-15,-13,...,+13,+15}.
PQ_HD void unpack_e8_octet(const uint8_t in[3], int8_t out[8]) {
  const uint32_t code = static_cast<uint32_t>(in[0]) |
                        (static_cast<uint32_t>(in[1]) << 8) |
                        (static_cast<uint32_t>(in[2]) << 16);
  uint32_t xor_par = 0U;
  const int32_t bias = -15 + static_cast<int32_t>(((code >> 23) & 1U) << 1);
  for (int i = 0; i < 7; ++i) {
    const uint32_t ui = (code >> (3 * i)) & 7U;
    xor_par ^= ui;
    out[i] = static_cast<int8_t>(static_cast<int32_t>(ui << 2) + bias);
  }
  const uint32_t u7 = (((code >> 21) & 3U) << 1) | (xor_par & 1U);
  out[7] = static_cast<int8_t>(static_cast<int32_t>(u7 << 2) + bias);
}

// Unpacks 8 contiguous Q4_0 weights for lane4 in [0..3] (elements 0..15 low, 16..31 high).
PQ_HD void unpack_q4_0_8(const uint8_t qs[16], int lane4, int8_t out[8]) {
  const int base = (lane4 & 1) * 8;
  const int shift = (lane4 >> 1) * 4;
  for (int i = 0; i < 8; ++i) {
    const int32_t q = static_cast<int32_t>((qs[base + i] >> shift) & 0x0FU) - 8;
    out[i] = static_cast<int8_t>(q);
  }
}

}  // namespace pq
