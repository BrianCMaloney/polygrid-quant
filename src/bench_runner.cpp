#include "kv_fixture.hpp"
#include "quant_api.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace pq;

struct Metrics {
  const char* name;
  double mse, snr_db, bpw, gpu_q_ms, gpu_d_ms, gpu_qd_gbps, cpu_qd_gbps, kv_tok_s;
  size_t max_ctx_2g;
  uint64_t cpu_hash, gpu_hash;
};

void eval_mse_snr(const std::vector<uint16_t>& ref_fp16,
                  const std::vector<double>& rec, double& out_mse, double& out_snr_db) {
  double err_sum = 0.0, sig_sum = 0.0;
  for (size_t i = 0; i < ref_fp16.size(); ++i) {
    const double r = fp16_to_double(ref_fp16[i]), d = r - rec[i];
    err_sum += d * d;
    sig_sum += r * r;
  }
  out_mse = err_sum / static_cast<double>(ref_fp16.size());
  out_snr_db = 10.0 * std::log10(sig_sum / (err_sum > 1e-30 ? err_sum : 1e-30));
}

Metrics run_one(Contender c, const std::vector<uint16_t>& x_fp16,
                const std::vector<int8_t>& q_std, const std::vector<int8_t>& q_wht,
                const std::vector<int8_t>& q_wht32, const IQ2Table& tbl, int warmup, int iters) {
  const size_t n = x_fp16.size();
  const auto cpu = cpu_run_contender(c, x_fp16.data(), q_std.data(), q_wht.data(), q_wht32.data(), n, tbl, 1);
  const auto gpu = gpu_run_contender(c, x_fp16.data(), q_std.data(), q_wht.data(), q_wht32.data(), n, tbl, warmup, iters);
  if (cpu.fnv_hash != gpu.fnv_hash || cpu.packed != gpu.packed || cpu.scores != gpu.scores) {
    std::fprintf(stderr, "FATAL FNV-1a mismatch on %s: CPU=%016llx GPU=%016llx\n",
                 contender_name(c), static_cast<unsigned long long>(cpu.fnv_hash),
                 static_cast<unsigned long long>(gpu.fnv_hash));
    std::exit(2);
  }
  std::vector<double> rec;
  cpu_reconstruct_fp64(c, cpu.packed.data(), n, tbl, rec);

  Metrics m{};
  m.name = contender_name(c);
  eval_mse_snr(x_fp16, rec, m.mse, m.snr_db);
  m.bpw = contender_bpw(c);
  m.gpu_q_ms = gpu.quant_ms;
  m.gpu_d_ms = gpu.dot_ms;
  const double gpu_tot_s = (gpu.quant_ms + gpu.dot_ms) * 1e-3;
  const double cpu_tot_s = (cpu.quant_ms + cpu.dot_ms) * 1e-3;
  const double raw_gb = (static_cast<double>(n) * 2.0) / 1e9;
  m.gpu_qd_gbps = raw_gb / gpu_tot_s;
  m.cpu_qd_gbps = raw_gb / cpu_tot_s;
  m.kv_tok_s = (static_cast<double>(n) / static_cast<double>(KV_ELEMS_PER_TOKEN)) / gpu_tot_s;
  m.max_ctx_2g = static_cast<size_t>(
      static_cast<double>(UMA_KV_BUDGET_BYTES) / (static_cast<double>(KV_ELEMS_PER_TOKEN) * (m.bpw / 8.0)));
  m.cpu_hash = cpu.fnv_hash;
  m.gpu_hash = gpu.fnv_hash;
  return m;
}

void print_table(const char* title, const std::vector<Metrics>& rows) {
  std::printf("\n### %s\n\n", title);
  std::printf("| Contender | MSE vs FP16 | SNR (dB) | Eff BPW | 2 GiB Ctx (tok) | GPU Q ms | GPU D ms | Q+D GB/s (GPU / CPU) | KV-Append tok/s | FNV-1a (CPU == GPU) |\n");
  std::printf("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n");
  for (const auto& r : rows) {
    std::printf("| `%s` | %.3e | %6.2f | %6.4f | %15zu | %8.3f | %8.3f | %7.2f / %5.2f | %15.0f | `%016llx` |\n",
                r.name, r.mse, r.snr_db, r.bpw, r.max_ctx_2g,
                r.gpu_q_ms, r.gpu_d_ms, r.gpu_qd_gbps, r.cpu_qd_gbps,
                r.kv_tok_s, static_cast<unsigned long long>(r.gpu_hash));
  }
}

}  // namespace

int main(int argc, char** argv) {
  size_t n_elems = 2097152ULL;
  int warmup = 5, iters = 20;
  const char* env_gguf = std::getenv("POLYGRID_GGUF_PATH");
  std::string gguf_path = env_gguf ? env_gguf : "";
  std::string kv_path = "data/gemma4_kv_real.bin";

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--n" && i + 1 < argc) n_elems = std::strtoull(argv[++i], nullptr, 10);
    else if (arg == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (arg == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
    else if (arg == "--kv" && i + 1 < argc) kv_path = argv[++i];
  }
  if (n_elems == 0ULL || (n_elems % 256ULL) != 0ULL) {
    std::fprintf(stderr, "--n must be a positive multiple of 256\n");
    return 1;
  }

  IQ2Table tbl{};
  init_iq2_table(tbl);

  std::vector<uint16_t> gemma_x, synth_x, kv_k, kv_v;
  std::vector<int8_t> q_std, q_wht, q_wht32;
  const bool has_gguf = load_gguf_fp16_slice(gguf_path, "per_layer_model_proj.weight", n_elems, gemma_x);
  if (!has_gguf) generate_synth_outlier_fp16(n_elems, 101ULL, gemma_x);
  generate_synth_outlier_fp16(n_elems, 42ULL, synth_x);
  const bool has_k = load_kv_fixture_slice(kv_path, false, n_elems, kv_k);
  if (!has_k) generate_synth_kv_fallback(n_elems, false, 313ULL, kv_k);
  const bool has_v = load_kv_fixture_slice(kv_path, true, n_elems, kv_v);
  if (!has_v) generate_synth_kv_fallback(n_elems, true, 515ULL, kv_v);
  generate_queries_i8(n_elems / TOKEN_DIM, 777ULL, q_std, q_wht, q_wht32);

  std::printf("# PolyGrid-Quant Benchmark (`N=%zu` FP16 elems = `%.2f MiB`, `iters=%d`)\n",
              n_elems, (n_elems * 2.0) / (1024.0 * 1024.0), iters);
  std::printf("- Device: `%s` (`sm_87`), CPU SIMD: `%s`\n", gpu_device_name().c_str(),
              cpu_dotprod_enabled() ? "ARM64 NEON vdotq_s32" : "scalar fallback");
  std::printf("- Fixtures: GGUF=%s | KV=%s\n",
              has_gguf ? "`gemma4_e4b_io.gguf :: per_layer_model_proj.weight`" : "`synthetic fallback`",
              (has_k && has_v) ? ("`" + kv_path + "` (real SWA K/V)").c_str() : "`synthetic K/V fallback`");
  std::printf("- KV-Cache Geometry: `65,536` elems/tok (32L x 8 KV heads x 128d x K+V); 2.0 GiB KV budget in 8 GB UMA -> FP16 baseline `16,384` tok\n");

  struct DatasetSpec { const char* title; const std::vector<uint16_t>* data; };
  const DatasetSpec sets[4] = {
      {has_gguf ? "Dataset A: Real Gemma-4 E4B FP16 Weights (`per_layer_model_proj.weight`)"
                : "Dataset A: Fallback Synthetic Slice", &gemma_x},
      {"Dataset B: Heavy-Tailed Synthetic KV-Cache Outlier Slice (10x/12x channels)", &synth_x},
      {has_k ? "Dataset C: Real Gemma-4 E4B K-Cache FP16 (`data/gemma4_kv_real.bin`)"
             : "Dataset C: Fallback Synthetic K-Cache Slice", &kv_k},
      {has_v ? "Dataset D: Real Gemma-4 E4B V-Cache FP16 (`data/gemma4_kv_real.bin`)"
             : "Dataset D: Fallback Synthetic V-Cache Slice", &kv_v},
  };

  std::printf("\n### Distribution Profile (`ch_dim = 256`)\n\n");
  std::printf("| Dataset | RMS | Kurtosis | Max/RMS | Max Ch-RMS / Mean Ch-RMS |\n");
  std::printf("| :--- | ---: | ---: | ---: | ---: |\n");
  for (const auto& ds : sets) {
    const auto st = compute_dist_stats(*ds.data, 256);
    std::printf("| %s | %.5f | %8.2f | %7.2f | %23.2fx |\n",
                ds.title, st.rms, st.kurtosis, st.max_rms, st.ch_rms_ratio);
  }

  const Contender cs[6] = {
      Contender::Q4_0, Contender::IQ2_XS, Contender::POLY_D4,
      Contender::POLY_E8, Contender::POLY_D4_W32, Contender::POLY_E8_W32,
  };
  for (const auto& ds : sets) {
    std::vector<Metrics> rows;
    for (Contender c : cs) rows.push_back(run_one(c, *ds.data, q_std, q_wht, q_wht32, tbl, warmup, iters));
    print_table(ds.title, rows);
  }
  std::printf("\n[PASS] All 24 CPU vs. CUDA 64-bit FNV-1a hashes matched bit-for-bit.\n");
  return 0;
}
