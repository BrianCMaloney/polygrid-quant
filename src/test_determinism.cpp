#include "kv_fixture.hpp"
#include "quant_api.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace pq { bool run_math_unit_tests(); }

namespace {

using namespace pq;

bool test_cpu_gpu_bit_exact(const IQ2Table& tbl) {
  constexpr size_t N = 65536ULL;
  std::vector<uint16_t> gguf_x, synth_x, kv_k, kv_v;
  std::vector<int8_t> q_std, q_wht, q_wht32;
  const char* env_gguf = std::getenv("POLYGRID_GGUF_PATH");
  const std::string gguf_path = env_gguf ? env_gguf : "";
  const std::string kv_path = "data/gemma4_kv_real.bin";
  const bool has_gguf = load_gguf_fp16_slice(gguf_path, "per_layer_model_proj.weight", N, gguf_x);
  if (!has_gguf) generate_synth_outlier_fp16(N, 101ULL, gguf_x);
  generate_synth_outlier_fp16(N, 42ULL, synth_x);
  const bool has_k = load_kv_fixture_slice(kv_path, false, N, kv_k);
  if (!has_k) generate_synth_kv_fallback(N, false, 313ULL, kv_k);
  const bool has_v = load_kv_fixture_slice(kv_path, true, N, kv_v);
  if (!has_v) generate_synth_kv_fallback(N, true, 515ULL, kv_v);
  generate_queries_i8(N / TOKEN_DIM, 777ULL, q_std, q_wht, q_wht32);

  struct DS { const char* name; const std::vector<uint16_t>* vec; };
  const DS sets[4] = {
      {has_gguf ? "gemma4_fp16" : "synth_gauss", &gguf_x},
      {"synth_outlier", &synth_x},
      {has_k ? "gemma4_k_real" : "synth_k_fb", &kv_k},
      {has_v ? "gemma4_v_real" : "synth_v_fb", &kv_v},
  };
  const Contender cs[6] = {
      Contender::Q4_0, Contender::IQ2_XS, Contender::POLY_D4,
      Contender::POLY_E8, Contender::POLY_D4_W32, Contender::POLY_E8_W32,
  };

  int checked = 0;
  for (const auto& ds : sets) {
    for (Contender c : cs) {
      const auto cpu = cpu_run_contender(c, ds.vec->data(), q_std.data(), q_wht.data(), q_wht32.data(), N, tbl, 1);
      const auto gpu = gpu_run_contender(c, ds.vec->data(), q_std.data(), q_wht.data(), q_wht32.data(), N, tbl, 1, 1);
      if (cpu.fnv_hash != gpu.fnv_hash || cpu.packed != gpu.packed || cpu.scores != gpu.scores) {
        std::fprintf(stderr, "FAIL bit-exact %s/%s CPU=%016llx GPU=%016llx\n",
                     ds.name, contender_name(c),
                     static_cast<unsigned long long>(cpu.fnv_hash),
                     static_cast<unsigned long long>(gpu.fnv_hash));
        return false;
      }
      ++checked;
      std::printf("[PASS %2d/24] %-14s %-12s CPU=%016llx GPU=%016llx\n",
                  checked, ds.name, contender_name(c),
                  static_cast<unsigned long long>(cpu.fnv_hash),
                  static_cast<unsigned long long>(gpu.fnv_hash));
    }
  }
  return checked == 24;
}

}  // namespace

int main() {
  IQ2Table tbl{};
  init_iq2_table(tbl);
  std::printf("CPU dotprod: %s | GPU: %s\n",
              cpu_dotprod_enabled() ? "ARM64 NEON vdotq_s32" : "scalar fallback",
              gpu_device_name().c_str());
  if (!run_math_unit_tests()) return 1;
  if (!test_cpu_gpu_bit_exact(tbl)) return 1;
  return 0;
}
