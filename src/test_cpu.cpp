#include "kv_fixture.hpp"
#include "quant_api.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace pq { bool run_math_unit_tests(); }

namespace {

using namespace pq;

bool test_cpu_golden_hashes(const IQ2Table& tbl) {
  constexpr size_t N = 2097152ULL;
  std::vector<uint16_t> synth_x, kv_k, kv_v;
  std::vector<int8_t> q_std, q_wht, q_wht32;
  generate_synth_outlier_fp16(N, 42ULL, synth_x);
  if (!load_kv_fixture_slice("data/gemma4_kv_real.bin", false, N, kv_k) ||
      !load_kv_fixture_slice("data/gemma4_kv_real.bin", true, N, kv_v)) {
    std::fprintf(stderr, "FAIL: missing or invalid data/gemma4_kv_real.bin\n");
    return false;
  }
  generate_queries_i8(N / TOKEN_DIM, 777ULL, q_std, q_wht, q_wht32);

  struct GoldenDS {
    const char* name;
    const std::vector<uint16_t>* vec;
    uint64_t expected[6];
  };
  const GoldenDS sets[3] = {
      {"synth_outlier", &synth_x, {
          0xd623a5471661c6c7ULL, 0xbde052c3993b4431ULL, 0xbb1407374d03ce91ULL,
          0xb86a3494b83b284cULL, 0x155d1a60f19cc972ULL, 0xa83bd8bc2ef3ece7ULL}},
      {"gemma4_k_real", &kv_k, {
          0xbf0ecbf8b4a3b934ULL, 0xd10c33c8e093df77ULL, 0x12c786119d7b6763ULL,
          0x3f836fdb2ec40507ULL, 0x88fa7caa9edec876ULL, 0xc1a5afbf3afb7103ULL}},
      {"gemma4_v_real", &kv_v, {
          0x4ca6d5b8dee09bf8ULL, 0xe543bf8726b71212ULL, 0x64aee650162b6191ULL,
          0xf1608248c3e7b69fULL, 0xe2f59ff49d800022ULL, 0x003b392d431f33cfULL}},
  };
  const Contender cs[6] = {
      Contender::Q4_0, Contender::IQ2_XS, Contender::POLY_D4,
      Contender::POLY_E8, Contender::POLY_D4_W32, Contender::POLY_E8_W32,
  };

  int checked = 0;
  for (const auto& ds : sets) {
    for (int i = 0; i < 6; ++i) {
      const auto res = cpu_run_contender(
          cs[i], ds.vec->data(), q_std.data(), q_wht.data(), q_wht32.data(), N, tbl, 1);
      if (res.fnv_hash != ds.expected[i]) {
        std::fprintf(stderr, "FAIL golden hash %s/%s: got=%016llx exp=%016llx\n",
                     ds.name, contender_name(cs[i]),
                     static_cast<unsigned long long>(res.fnv_hash),
                     static_cast<unsigned long long>(ds.expected[i]));
        return false;
      }
      ++checked;
      std::printf("[PASS %2d/18] %-14s %-12s CPU=%016llx (matches sm_87)\n",
                  checked, ds.name, contender_name(cs[i]),
                  static_cast<unsigned long long>(res.fnv_hash));
    }
  }
  return checked == 18;
}

}  // namespace

int main() {
  IQ2Table tbl{};
  init_iq2_table(tbl);
  std::printf("CPU dotprod: %s\n",
              cpu_dotprod_enabled() ? "ARM64 NEON vdotq_s32" : "scalar fallback");
  if (!run_math_unit_tests()) return 1;
  if (!test_cpu_golden_hashes(tbl)) return 1;
  return 0;
}
