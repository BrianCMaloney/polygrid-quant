#include "quant_neon.hpp"

#include <algorithm>

namespace pq {
namespace detail {

void quant_q4_0_cpu(const uint16_t* x, size_t n, BlockQ4_0* out) {
  const size_t nb = n / 32ULL;
  for (size_t b = 0; b < nb; ++b) {
    const uint16_t* xb = x + b * 32ULL;
    int32_t max_exp = 0;
    for (int i = 0; i < 32; ++i) max_exp = std::max(max_exp, fp16_eff_exp(xb[i]));
    BlockQ4_0 blk{};
    if (max_exp > 0) {
      int32_t v[32], amax = 0;
      for (int i = 0; i < 32; ++i) {
        v[i] = fp16_unpack_aligned(xb[i], max_exp);
        const int32_t av = (v[i] < 0) ? -v[i] : v[i];
        if (av > amax) amax = av;
      }
      if (amax > 0) {
        blk.d = fp16_encode_u32((static_cast<uint32_t>(amax) * 16U + 3U) / 7U, max_exp - 32);
        const int64_t recip = static_cast<int64_t>((uint64_t{7} << 32) / static_cast<uint64_t>(amax));
        int32_t q[32];
        for (int i = 0; i < 32; ++i) {
          q[i] = clamp_i32(static_cast<int32_t>(div_pow2_round(v[i] * recip, 32)), -8, 7);
        }
        for (int i = 0; i < 16; ++i) {
          blk.qs[i] = static_cast<uint8_t>((q[i] + 8) | ((q[i + 16] + 8) << 4));
        }
      }
    }
    out[b] = blk;
  }
}

void dot_q4_0_cpu(const BlockQ4_0* blks, const int8_t* q, size_t n_tok, int64_t* scores) {
  for (size_t t = 0; t < n_tok; ++t) {
    int64_t acc = 0;
    for (int s = 0; s < 8; ++s) {
      const BlockQ4_0& blk = blks[t * 8ULL + static_cast<size_t>(s)];
      int8_t k[32];
      for (int l = 0; l < 4; ++l) unpack_q4_0_8(blk.qs, l, k + 8 * l);
      acc += fp16_scale_accum_i64(dot_i8_32(k, q + t * TOKEN_DIM + s * 32), blk.d);
    }
    scores[t] = acc;
  }
}

void reconstruct_q4_0_fp64(const uint8_t* packed, size_t n_elems, double* out) {
  const auto* blks = reinterpret_cast<const BlockQ4_0*>(packed);
  for (size_t b = 0; b < n_elems / 32ULL; ++b) {
    const double d = fp16_to_double(blks[b].d);
    int8_t k[32];
    for (int l = 0; l < 4; ++l) unpack_q4_0_8(blks[b].qs, l, k + 8 * l);
    for (int i = 0; i < 32; ++i) out[b * 32ULL + i] = static_cast<double>(k[i]) * d;
  }
}

void quant_iq2_xs_cpu(const uint16_t* x, size_t n, const IQ2Table& tbl, BlockIQ2XS* out) {
  const size_t nsb = n / 256ULL;
  for (size_t sb = 0; sb < nsb; ++sb) {
    const uint16_t* xs = x + sb * 256ULL;
    int32_t max_exp = 0;
    for (int i = 0; i < 256; ++i) max_exp = std::max(max_exp, fp16_eff_exp(xs[i]));
    BlockIQ2XS blk{};
    if (max_exp > 0) {
      int32_t v[256], l1[16]{}, max_l1 = 0;
      for (int i = 0; i < 256; ++i) {
        v[i] = fp16_unpack_aligned(xs[i], max_exp);
        l1[i >> 4] += (v[i] < 0) ? -v[i] : v[i];
      }
      for (int s = 0; s < 16; ++s) max_l1 = std::max(max_l1, l1[s]);
      if (max_l1 > 0) {
        blk.d = fp16_encode_u32((static_cast<uint32_t>(max_l1) * 16U + 240U) / 480U, max_exp - 32);
        for (int s = 0; s < 16; ++s) {
          const int32_t ls = clamp_i32(static_cast<int32_t>(
              (static_cast<int64_t>(l1[s]) * 15 + (max_l1 >> 1)) / max_l1), 1, 15);
          blk.scales[s >> 1] |= static_cast<uint8_t>(ls << ((s & 1) * 4));
          int32_t step = static_cast<int32_t>((static_cast<int64_t>(ls) * max_l1) / 480);
          if (step < 1) step = 1;
          for (int h = 0; h < 2; ++h) {
            const int32_t* o = &v[16 * s + 8 * h];
            uint32_t neg[8], par = 0U;
            int min_i = 0, min_av = 0x7FFFFFFF;
            for (int i = 0; i < 8; ++i) {
              neg[i] = (o[i] < 0) ? 1U : 0U;
              const int32_t av = neg[i] ? -o[i] : o[i];
              if (av < min_av) { min_av = av; min_i = i; }
              par ^= neg[i];
            }
            neg[min_i] ^= par;
            int8_t av_q3[8];
            uint32_t sign7 = 0U;
            for (int i = 0; i < 8; ++i) {
              if (i < 7) sign7 |= (neg[i] << i);
              const int32_t sv = neg[i] ? -o[i] : o[i];
              av_q3[i] = static_cast<int8_t>(clamp_i32(
                  div_round_pos(static_cast<int64_t>(sv) * 8, step), -127, 127));
            }
            int32_t best_sc = -2147483647, best_g = 0;
            for (int g = 0; g < 512; ++g) {
              const int32_t sc = dot_i8_8(av_q3, tbl.grid[g]) - 4 * tbl.norm2[g];
              if (sc > best_sc) { best_sc = sc; best_g = g; }
            }
            blk.qs[2 * s + h] = static_cast<uint16_t>(static_cast<uint32_t>(best_g) | (sign7 << 9));
          }
        }
      }
    }
    out[sb] = blk;
  }
}

void dot_iq2_xs_cpu(const BlockIQ2XS* blks, const int8_t* q, size_t n_tok,
                    const IQ2Table& tbl, int64_t* scores) {
  for (size_t t = 0; t < n_tok; ++t) {
    const BlockIQ2XS& blk = blks[t];
    int32_t super_dot = 0;
    for (int s = 0; s < 16; ++s) {
      const int32_t ls = (blk.scales[s >> 1] >> ((s & 1) * 4)) & 0x0FU;
      int8_t k[16];
      for (int h = 0; h < 2; ++h) {
        const uint16_t code = blk.qs[2 * s + h];
        const int g = code & 0x1FFU;
        const uint8_t sb = tbl.signs[(code >> 9) & 0x7FU];
        for (int i = 0; i < 8; ++i)
          k[8 * h + i] = ((sb >> i) & 1U) ? -tbl.grid[g][i] : tbl.grid[g][i];
      }
      super_dot += dot_i8_16(k, q + t * TOKEN_DIM + s * 16) * ls;
    }
    scores[t] = fp16_scale_accum_i64(super_dot, blk.d);
  }
}

void reconstruct_iq2_xs_fp64(const uint8_t* packed, size_t n_elems,
                             const IQ2Table& tbl, double* out) {
  const auto* blks = reinterpret_cast<const BlockIQ2XS*>(packed);
  for (size_t sb = 0; sb < n_elems / 256ULL; ++sb) {
    const double d = fp16_to_double(blks[sb].d);
    for (int s = 0; s < 16; ++s) {
      const double sc = d * static_cast<double>((blks[sb].scales[s >> 1] >> ((s & 1) * 4)) & 0x0FU);
      for (int h = 0; h < 2; ++h) {
        const uint16_t code = blks[sb].qs[2 * s + h];
        const int g = code & 0x1FFU;
        const uint8_t sbits = tbl.signs[(code >> 9) & 0x7FU];
        for (int i = 0; i < 8; ++i)
          out[sb * 256ULL + s * 16 + h * 8 + i] =
              sc * (((sbits >> i) & 1U) ? -tbl.grid[g][i] : tbl.grid[g][i]);
      }
    }
  }
}

}  // namespace detail
}  // namespace pq
