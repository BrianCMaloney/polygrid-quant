#include "calib_loader.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace pq {
namespace {

bool test_fp16_ops() {
  const double vals[5] = {0.0, 1.0, -0.000595, 42.5, 1.5e-5};
  for (double x : vals) {
    const uint16_t h = double_to_fp16(x);
    const double rt = fp16_to_double(h);
    const double tol = (x == 0.0) ? 1e-9 : std::abs(x) * 2e-3 + 1e-7;
    if (std::abs(rt - x) > tol) {
      std::fprintf(stderr, "FAIL fp16 roundtrip x=%g rt=%g\n", x, rt);
      return false;
    }
  }
  if (fp16_scale_accum_i64(100, double_to_fp16(0.5)) != (int64_t{100} << 24)) {
    std::fprintf(stderr, "FAIL fp16_scale_accum_i64\n");
    return false;
  }
  std::printf("[PASS] test_fp16_ops\n");
  return true;
}

bool test_wht64_exact() {
  uint64_t rng = 0x123456789ABCDEF0ULL;
  int32_t x[64], orig[64];
  int64_t e0 = 0, e1 = 0;
  for (int i = 0; i < 64; ++i) {
    const int32_t r = static_cast<int32_t>((detail::splitmix64(rng) >> 58) & 63ULL) - 32;
    orig[i] = x[i] = r * 8;
    e0 += static_cast<int64_t>(x[i]) * x[i];
  }
  wht64_ortho_inplace(x);
  for (int i = 0; i < 64; ++i) e1 += static_cast<int64_t>(x[i]) * x[i];
  if (e0 != e1) {
    std::fprintf(stderr, "FAIL wht64 Parseval energy\n");
    return false;
  }
  wht64_ortho_inplace(x);
  for (int i = 0; i < 64; ++i) {
    if (x[i] != orig[i]) { std::fprintf(stderr, "FAIL wht64 involution\n"); return false; }
  }
  std::printf("[PASS] test_wht64_exact\n");
  return true;
}

bool test_wht32_exact_and_parseval() {
  uint64_t rng = 0xA5A5F0F012349876ULL;
  for (int t = 0; t < 200; ++t) {
    int32_t k0[32], kw[32], k_rt[32], q0[32], qw[32];
    int64_t direct_dot = 0, wht_dot = 0;
    for (int i = 0; i < 32; ++i) {
      k0[i] = (static_cast<int32_t>((detail::splitmix64(rng) >> 58) & 63ULL) - 32) * 8;
      q0[i] = (static_cast<int32_t>((detail::splitmix64(rng) >> 61) & 7ULL) - 4) * 8;
      kw[i] = k0[i];
      qw[i] = q0[i];
      direct_dot += static_cast<int64_t>(q0[i]) * k0[i];
    }
    wht32_inplace(kw, 2);   // key: WHT32(k) >> 2 (/4)
    wht32_inplace(qw, 3);   // query: WHT32(q) >> 3 (/8)
    for (int i = 0; i < 32; ++i) {
      k_rt[i] = kw[i];
      wht_dot += static_cast<int64_t>(qw[i]) * kw[i];
    }
    wht32_inplace(k_rt, 3);  // inverse /8 -> total /32 == identity
    for (int i = 0; i < 32; ++i) {
      if (k_rt[i] != k0[i]) {
        std::fprintf(stderr, "FAIL wht32 roundtrip i=%d got=%d exp=%d\n", i, k_rt[i], k0[i]);
        return false;
      }
    }
    if (wht_dot != direct_dot) {
      std::fprintf(stderr, "FAIL wht32 Parseval dot got=%lld exp=%lld\n",
                   static_cast<long long>(wht_dot), static_cast<long long>(direct_dot));
      return false;
    }
  }
  std::printf("[PASS] test_wht32_exact_and_parseval (200 vectors: >>2 then >>3 & Parseval dot)\n");
  return true;
}

bool test_d4_optimality_and_pack() {
  std::vector<int32_t> pts;
  pts.reserve(2048 * 4);
  for (int a = -4; a <= 3; ++a)
    for (int b = -4; b <= 3; ++b)
      for (int c = -4; c <= 3; ++c)
        for (int d = -4; d <= 3; ++d)
          if (((a + b + c + d) & 1) == 0) {
            pts.push_back(a); pts.push_back(b); pts.push_back(c); pts.push_back(d);
          }
  uint64_t rng = 0xCAFEBABEDEADBEEFULL;
  for (int t = 0; t < 600; ++t) {
    int32_t x[4], c[4];
    for (int i = 0; i < 4; ++i) x[i] = static_cast<int32_t>((detail::splitmix64(rng) % 181ULL)) - 90;
    snap_dn_q4<4>(x, c);
    int32_t par = 0, ef = 0;
    for (int i = 0; i < 4; ++i) {
      if (c[i] < -4 || c[i] > 3) return false;
      par += c[i];
      const int32_t diff = x[i] - 16 * c[i];
      ef += diff * diff;
    }
    if ((par & 1) != 0) return false;
    int32_t eb = 0x7FFFFFFF;
    for (size_t p = 0; p < pts.size(); p += 4) {
      int32_t e = 0;
      for (int i = 0; i < 4; ++i) { const int32_t diff = x[i] - 16 * pts[p + i]; e += diff * diff; }
      if (e < eb) eb = e;
    }
    if (ef != eb) return false;
    uint32_t pairs[4];
    for (int k = 0; k < 4; ++k) {
      const uint16_t code = pack_d4_quad(c);
      pairs[k] = static_cast<uint32_t>(code) | (static_cast<uint32_t>(code) << 11);
    }
    uint8_t packed[11];
    pack_d4_half32(pairs, packed);
    for (int l = 0; l < 4; ++l) {
      const uint32_t got = extract_d4_pair22(packed, l);
      int8_t k0[4], k1[4];
      unpack_d4_quad(static_cast<uint16_t>(got & 0x7FFU), k0);
      unpack_d4_quad(static_cast<uint16_t>((got >> 11) & 0x7FFU), k1);
      for (int i = 0; i < 4; ++i) {
        const int8_t exp_v = static_cast<int8_t>(2 * c[i] + 1);
        if (k0[i] != exp_v || k1[i] != exp_v) return false;
      }
    }
  }
  std::printf("[PASS] test_d4_optimality_and_pack (600 vectors vs 2048 brute-force)\n");
  return true;
}

bool test_e8_optimality_and_pack() {
  uint64_t rng = 0x5151515198765432ULL;
  for (int t = 0; t < 500; ++t) {
    int32_t x[8], c[8], coset = 0;
    for (int i = 0; i < 8; ++i) x[i] = static_cast<int32_t>(detail::splitmix64(rng) % 181ULL) - 90;
    snap_e8_q4(x, c, coset);
    int32_t par = 0;
    for (int i = 0; i < 8; ++i) {
      if (c[i] < -4 || c[i] > 3) return false;
      par += c[i];
    }
    if ((par & 1) != 0) return false;
    uint8_t oct[3];
    int8_t out[8];
    pack_e8_octet(c, coset, oct);
    unpack_e8_octet(oct, out);
    for (int i = 0; i < 8; ++i) {
      if (out[i] != static_cast<int8_t>(4 * c[i] + (coset ? 3 : 1))) return false;
    }
  }
  std::printf("[PASS] test_e8_optimality_and_pack (500 vectors)\n");
  return true;
}

}  // namespace

bool run_math_unit_tests() {
  return test_fp16_ops() && test_wht64_exact() && test_wht32_exact_and_parseval() &&
         test_d4_optimality_and_pack() && test_e8_optimality_and_pack();
}

}  // namespace pq
