#include "quant_api.hpp"
#include "quant_neon.hpp"

#include <algorithm>
#include <chrono>

namespace pq {
namespace {

void quant_poly_d4_cpu(const uint16_t* x, size_t n, BlockPolyD4* out) {
  const size_t nb = n / 64ULL;
  for (size_t b = 0; b < nb; ++b) {
    const uint16_t* xb = x + b * 64ULL;
    int32_t max_exp = 0;
    for (int i = 0; i < 64; ++i) max_exp = std::max(max_exp, fp16_eff_exp(xb[i]));
    BlockPolyD4 blk{};
    if (max_exp > 0) {
      int32_t v[64], amax = 0;
      for (int i = 0; i < 64; ++i) v[i] = fp16_unpack_aligned(xb[i], max_exp);
      wht64_ortho_inplace(v);
      for (int i = 0; i < 64; ++i) amax = std::max(amax, (v[i] < 0) ? -v[i] : v[i]);
      if (amax > 0) {
        blk.d = fp16_encode_u32(static_cast<uint32_t>(amax), max_exp - 31);
        const int64_t recip = static_cast<int64_t>((uint64_t{64} << 32) / static_cast<uint64_t>(amax));
        int32_t u[64];
        for (int i = 0; i < 64; ++i)
          u[i] = static_cast<int32_t>(div_pow2_round(v[i] * recip, 32)) - 8;
        for (int h = 0; h < 2; ++h) {
          uint32_t p22[4];
          for (int k = 0; k < 4; ++k) {
            int32_t c0[4], c1[4];
            snap_dn_q4<4>(&u[32 * h + 8 * k], c0);
            snap_dn_q4<4>(&u[32 * h + 8 * k + 4], c1);
            p22[k] = static_cast<uint32_t>(pack_d4_quad(c0)) |
                     (static_cast<uint32_t>(pack_d4_quad(c1)) << 11);
          }
          pack_d4_half32(p22, blk.qs + 11 * h);
        }
      }
    }
    out[b] = blk;
  }
}

void dot_poly_d4_cpu(const BlockPolyD4* blks, const int8_t* qw, size_t n_tok, int64_t* scores) {
  for (size_t t = 0; t < n_tok; ++t) {
    int64_t acc = 0;
    for (int g = 0; g < 4; ++g) {
      const BlockPolyD4& blk = blks[t * 4ULL + static_cast<size_t>(g)];
      int8_t k[64];
      for (int h = 0; h < 2; ++h) {
        for (int l = 0; l < 4; ++l) {
          const uint32_t p22 = extract_d4_pair22(blk.qs + 11 * h, l);
          unpack_d4_quad(static_cast<uint16_t>(p22 & 0x7FFU), k + 32 * h + 8 * l);
          unpack_d4_quad(static_cast<uint16_t>((p22 >> 11) & 0x7FFU), k + 32 * h + 8 * l + 4);
        }
      }
      acc += fp16_scale_accum_i64(detail::dot_i8_64(k, qw + t * TOKEN_DIM + g * 64), blk.d);
    }
    scores[t] = acc;
  }
}

void quant_poly_e8_cpu(const uint16_t* x, size_t n, BlockPolyE8* out) {
  const size_t nb = n / 64ULL;
  for (size_t b = 0; b < nb; ++b) {
    const uint16_t* xb = x + b * 64ULL;
    int32_t max_exp = 0;
    for (int i = 0; i < 64; ++i) max_exp = std::max(max_exp, fp16_eff_exp(xb[i]));
    BlockPolyE8 blk{};
    if (max_exp > 0) {
      int32_t v[64], amax = 0;
      for (int i = 0; i < 64; ++i) v[i] = fp16_unpack_aligned(xb[i], max_exp);
      wht64_ortho_inplace(v);
      for (int i = 0; i < 64; ++i) amax = std::max(amax, (v[i] < 0) ? -v[i] : v[i]);
      if (amax > 0) {
        blk.d = fp16_encode_u32((static_cast<uint32_t>(amax) * 16U + 8U) / 17U, max_exp - 32);
        const int64_t recip = static_cast<int64_t>((uint64_t{68} << 32) / static_cast<uint64_t>(amax));
        int32_t u[64];
        for (int i = 0; i < 64; ++i)
          u[i] = static_cast<int32_t>(div_pow2_round(v[i] * recip, 32));
        for (int l = 0; l < 8; ++l) {
          int32_t c[8], coset = 0;
          snap_e8_q4(&u[8 * l], c, coset);
          pack_e8_octet(c, coset, blk.qs + 3 * l);
        }
      }
    }
    out[b] = blk;
  }
}

void dot_poly_e8_cpu(const BlockPolyE8* blks, const int8_t* qw, size_t n_tok, int64_t* scores) {
  for (size_t t = 0; t < n_tok; ++t) {
    int64_t acc = 0;
    for (int g = 0; g < 4; ++g) {
      const BlockPolyE8& blk = blks[t * 4ULL + static_cast<size_t>(g)];
      int8_t k[64];
      for (int l = 0; l < 8; ++l) unpack_e8_octet(blk.qs + 3 * l, k + 8 * l);
      acc += fp16_scale_accum_i64(detail::dot_i8_64(k, qw + t * TOKEN_DIM + g * 64), blk.d);
    }
    scores[t] = acc;
  }
}

inline void wht64_inv_fp64(double v[64]) {
  for (int len = 1; len < 64; len <<= 1) {
    for (int i = 0; i < 64; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const double a = v[i + j], b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) v[i] *= 0.125;
}

}  // namespace

bool cpu_dotprod_enabled() {
#if defined(__ARM_FEATURE_DOTPROD)
  return true;
#else
  return false;
#endif
}

BenchResult cpu_run_contender(Contender c, const uint16_t* x_fp16, const int8_t* q_std,
                              const int8_t* q_wht, const int8_t* q_wht32, size_t n_elems,
                              const IQ2Table& tbl, int iters) {
  using clk = std::chrono::steady_clock;
  BenchResult res;
  res.packed.resize(contender_packed_bytes(c, n_elems));
  const size_t n_tok = n_elems / TOKEN_DIM;
  res.scores.resize(n_tok);
  auto run_q = [&]() {
    if (c == Contender::Q4_0) detail::quant_q4_0_cpu(x_fp16, n_elems, reinterpret_cast<BlockQ4_0*>(res.packed.data()));
    else if (c == Contender::IQ2_XS) detail::quant_iq2_xs_cpu(x_fp16, n_elems, tbl, reinterpret_cast<BlockIQ2XS*>(res.packed.data()));
    else if (c == Contender::POLY_D4) quant_poly_d4_cpu(x_fp16, n_elems, reinterpret_cast<BlockPolyD4*>(res.packed.data()));
    else if (c == Contender::POLY_E8) quant_poly_e8_cpu(x_fp16, n_elems, reinterpret_cast<BlockPolyE8*>(res.packed.data()));
    else if (c == Contender::POLY_D4_W32) detail::quant_poly_d4_w32_cpu(x_fp16, n_elems, reinterpret_cast<BlockPolyD4W32*>(res.packed.data()));
    else detail::quant_poly_e8_w32_cpu(x_fp16, n_elems, reinterpret_cast<BlockPolyE8W32*>(res.packed.data()));
  };
  auto run_d = [&]() {
    if (c == Contender::Q4_0) detail::dot_q4_0_cpu(reinterpret_cast<const BlockQ4_0*>(res.packed.data()), q_std, n_tok, res.scores.data());
    else if (c == Contender::IQ2_XS) detail::dot_iq2_xs_cpu(reinterpret_cast<const BlockIQ2XS*>(res.packed.data()), q_std, n_tok, tbl, res.scores.data());
    else if (c == Contender::POLY_D4) dot_poly_d4_cpu(reinterpret_cast<const BlockPolyD4*>(res.packed.data()), q_wht, n_tok, res.scores.data());
    else if (c == Contender::POLY_E8) dot_poly_e8_cpu(reinterpret_cast<const BlockPolyE8*>(res.packed.data()), q_wht, n_tok, res.scores.data());
    else if (c == Contender::POLY_D4_W32) detail::dot_poly_d4_w32_cpu(reinterpret_cast<const BlockPolyD4W32*>(res.packed.data()), q_wht32, n_tok, res.scores.data());
    else detail::dot_poly_e8_w32_cpu(reinterpret_cast<const BlockPolyE8W32*>(res.packed.data()), q_wht32, n_tok, res.scores.data());
  };
  const auto t0 = clk::now();
  for (int i = 0; i < iters; ++i) run_q();
  const auto t1 = clk::now();
  for (int i = 0; i < iters; ++i) run_d();
  const auto t2 = clk::now();
  res.quant_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
  res.dot_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
  uint64_t h = fnv1a_bytes(res.packed.data(), res.packed.size());
  res.fnv_hash = fnv1a_i64(res.scores.data(), res.scores.size(), h);
  return res;
}

void cpu_reconstruct_fp64(Contender c, const uint8_t* packed, size_t n_elems,
                          const IQ2Table& tbl, std::vector<double>& out) {
  out.resize(n_elems);
  if (c == Contender::Q4_0) { detail::reconstruct_q4_0_fp64(packed, n_elems, out.data()); return; }
  if (c == Contender::IQ2_XS) { detail::reconstruct_iq2_xs_fp64(packed, n_elems, tbl, out.data()); return; }
  if (c == Contender::POLY_D4_W32) { detail::reconstruct_poly_d4_w32_fp64(packed, n_elems, out.data()); return; }
  if (c == Contender::POLY_E8_W32) { detail::reconstruct_poly_e8_w32_fp64(packed, n_elems, out.data()); return; }
  if (c == Contender::POLY_D4) {
    const auto* blks = reinterpret_cast<const BlockPolyD4*>(packed);
    for (size_t b = 0; b < n_elems / 64ULL; ++b) {
      const double d = fp16_to_double(blks[b].d);
      int8_t k[64];
      for (int h = 0; h < 2; ++h)
        for (int l = 0; l < 4; ++l) {
          const uint32_t p22 = extract_d4_pair22(blks[b].qs + 11 * h, l);
          unpack_d4_quad(static_cast<uint16_t>(p22 & 0x7FFU), k + 32 * h + 8 * l);
          unpack_d4_quad(static_cast<uint16_t>((p22 >> 11) & 0x7FFU), k + 32 * h + 8 * l + 4);
        }
      double w[64];
      for (int i = 0; i < 64; ++i) w[i] = static_cast<double>(k[i]) * d;
      wht64_inv_fp64(w);
      std::copy(w, w + 64, out.data() + b * 64ULL);
    }
    return;
  }
  const auto* blks = reinterpret_cast<const BlockPolyE8*>(packed);
  for (size_t b = 0; b < n_elems / 64ULL; ++b) {
    const double d = fp16_to_double(blks[b].d);
    int8_t k[64];
    for (int l = 0; l < 8; ++l) unpack_e8_octet(blks[b].qs + 3 * l, k + 8 * l);
    double w[64];
    for (int i = 0; i < 64; ++i) w[i] = static_cast<double>(k[i]) * d;
    wht64_inv_fp64(w);
    std::copy(w, w + 64, out.data() + b * 64ULL);
  }
}

}  // namespace pq
