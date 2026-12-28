#include "quant_neon.hpp"

#include <algorithm>

namespace pq {
namespace detail {
namespace {

inline void wht32_inv_fp64(double v[32]) {
  for (int len = 1; len < 32; len <<= 1) {
    for (int i = 0; i < 32; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const double a = v[i + j], b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 32; ++i) v[i] *= 0.125;  // W32 / 8 complements quant >> 2 (total /32)
}

}  // namespace

void quant_poly_d4_w32_cpu(const uint16_t* x, size_t n, BlockPolyD4W32* out) {
  const size_t nb = n / 32ULL;
  for (size_t b = 0; b < nb; ++b) {
    const uint16_t* xb = x + b * 32ULL;
    int32_t max_exp = 0;
    for (int i = 0; i < 32; ++i) max_exp = std::max(max_exp, fp16_eff_exp(xb[i]));
    BlockPolyD4W32 blk{};
    if (max_exp > 0) {
      int32_t v[32], amax = 0;
      for (int i = 0; i < 32; ++i) v[i] = fp16_unpack_aligned(xb[i], max_exp);
      wht32_inplace(v, 2);
      for (int i = 0; i < 32; ++i) amax = std::max(amax, (v[i] < 0) ? -v[i] : v[i]);
      if (amax > 0) {
        write_u16_le(blk.d_bytes, fp16_encode_u32(static_cast<uint32_t>(amax), max_exp - 31));
        const int64_t recip = static_cast<int64_t>((uint64_t{64} << 32) / static_cast<uint64_t>(amax));
        int32_t u[32];
        for (int i = 0; i < 32; ++i)
          u[i] = static_cast<int32_t>(div_pow2_round(v[i] * recip, 32)) - 8;
        uint32_t p22[4];
        for (int k = 0; k < 4; ++k) {
          int32_t c0[4], c1[4];
          snap_dn_q4<4>(&u[8 * k], c0);
          snap_dn_q4<4>(&u[8 * k + 4], c1);
          p22[k] = static_cast<uint32_t>(pack_d4_quad(c0)) |
                   (static_cast<uint32_t>(pack_d4_quad(c1)) << 11);
        }
        pack_d4_half32(p22, blk.qs);
      }
    }
    out[b] = blk;
  }
}

void dot_poly_d4_w32_cpu(const BlockPolyD4W32* blks, const int8_t* qw32, size_t n_tok, int64_t* scores) {
  for (size_t t = 0; t < n_tok; ++t) {
    int64_t acc = 0;
    for (int s = 0; s < 8; ++s) {
      const BlockPolyD4W32& blk = blks[t * 8ULL + static_cast<size_t>(s)];
      int8_t k[32];
      for (int l = 0; l < 4; ++l) {
        const uint32_t p22 = extract_d4_pair22(blk.qs, l);
        unpack_d4_quad(static_cast<uint16_t>(p22 & 0x7FFU), k + 8 * l);
        unpack_d4_quad(static_cast<uint16_t>((p22 >> 11) & 0x7FFU), k + 8 * l + 4);
      }
      acc += fp16_scale_accum_i64(dot_i8_32(k, qw32 + t * TOKEN_DIM + s * 32), read_u16_le(blk.d_bytes));
    }
    scores[t] = acc;
  }
}

void reconstruct_poly_d4_w32_fp64(const uint8_t* packed, size_t n_elems, double* out) {
  const auto* blks = reinterpret_cast<const BlockPolyD4W32*>(packed);
  for (size_t b = 0; b < n_elems / 32ULL; ++b) {
    const double d = fp16_to_double(read_u16_le(blks[b].d_bytes));
    int8_t k[32];
    for (int l = 0; l < 4; ++l) {
      const uint32_t p22 = extract_d4_pair22(blks[b].qs, l);
      unpack_d4_quad(static_cast<uint16_t>(p22 & 0x7FFU), k + 8 * l);
      unpack_d4_quad(static_cast<uint16_t>((p22 >> 11) & 0x7FFU), k + 8 * l + 4);
    }
    double w[32];
    for (int i = 0; i < 32; ++i) w[i] = static_cast<double>(k[i]) * d;
    wht32_inv_fp64(w);
    std::copy(w, w + 32, out + b * 32ULL);
  }
}

void quant_poly_e8_w32_cpu(const uint16_t* x, size_t n, BlockPolyE8W32* out) {
  const size_t nb = n / 32ULL;
  for (size_t b = 0; b < nb; ++b) {
    const uint16_t* xb = x + b * 32ULL;
    int32_t max_exp = 0;
    for (int i = 0; i < 32; ++i) max_exp = std::max(max_exp, fp16_eff_exp(xb[i]));
    BlockPolyE8W32 blk{};
    if (max_exp > 0) {
      int32_t v[32], amax = 0;
      for (int i = 0; i < 32; ++i) v[i] = fp16_unpack_aligned(xb[i], max_exp);
      wht32_inplace(v, 2);
      for (int i = 0; i < 32; ++i) amax = std::max(amax, (v[i] < 0) ? -v[i] : v[i]);
      if (amax > 0) {
        blk.d = fp16_encode_u32((static_cast<uint32_t>(amax) * 16U + 8U) / 17U, max_exp - 32);
        const int64_t recip = static_cast<int64_t>((uint64_t{68} << 32) / static_cast<uint64_t>(amax));
        int32_t u[32];
        for (int i = 0; i < 32; ++i)
          u[i] = static_cast<int32_t>(div_pow2_round(v[i] * recip, 32));
        for (int l = 0; l < 4; ++l) {
          int32_t c[8], coset = 0;
          snap_e8_q4(&u[8 * l], c, coset);
          pack_e8_octet(c, coset, blk.qs + 3 * l);
        }
      }
    }
    out[b] = blk;
  }
}

void dot_poly_e8_w32_cpu(const BlockPolyE8W32* blks, const int8_t* qw32, size_t n_tok, int64_t* scores) {
  for (size_t t = 0; t < n_tok; ++t) {
    int64_t acc = 0;
    for (int s = 0; s < 8; ++s) {
      const BlockPolyE8W32& blk = blks[t * 8ULL + static_cast<size_t>(s)];
      int8_t k[32];
      for (int l = 0; l < 4; ++l) unpack_e8_octet(blk.qs + 3 * l, k + 8 * l);
      acc += fp16_scale_accum_i64(dot_i8_32(k, qw32 + t * TOKEN_DIM + s * 32), blk.d);
    }
    scores[t] = acc;
  }
}

void reconstruct_poly_e8_w32_fp64(const uint8_t* packed, size_t n_elems, double* out) {
  const auto* blks = reinterpret_cast<const BlockPolyE8W32*>(packed);
  for (size_t b = 0; b < n_elems / 32ULL; ++b) {
    const double d = fp16_to_double(blks[b].d);
    int8_t k[32];
    for (int l = 0; l < 4; ++l) unpack_e8_octet(blks[b].qs + 3 * l, k + 8 * l);
    double w[32];
    for (int i = 0; i < 32; ++i) w[i] = static_cast<double>(k[i]) * d;
    wht32_inv_fp64(w);
    std::copy(w, w + 32, out + b * 32ULL);
  }
}

}  // namespace detail
}  // namespace pq
