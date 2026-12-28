#include "kv_fixture.hpp"
#include "quant_api.hpp"
#include "quant_math.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

using namespace pq;

struct AttnMetrics {
  const char* name;
  double bpw;
  double kl_div;
  double cos_sim;
  double out_snr_db;
  double mem_16k_mib;
  size_t max_ctx_2g;
  double lat_ms;
  uint64_t hash;
};

// Generates per-head normalized Q (quantizable without WHT saturation) and tiled per-token int8 buffers.
void build_attn_queries(size_t heads, size_t seq_len, uint64_t seed, std::vector<double>& q_fp64,
                        std::vector<double>& q_step, std::vector<int8_t>& q_std,
                        std::vector<int8_t>& q_wht, std::vector<int8_t>& q_wht32) {
  q_fp64.resize(heads * TOKEN_DIM);
  q_step.resize(heads);
  const size_t total = heads * seq_len * TOKEN_DIM;
  q_std.resize(total); q_wht.resize(total); q_wht32.resize(total);
  uint64_t st = seed;
  for (size_t h = 0; h < heads; ++h) {
    double raw[TOKEN_DIM], amax = 0.0;
    for (int i = 0; i < TOKEN_DIM; ++i) {
      double s = 0.0;
      for (int k = 0; k < 12; ++k) s += static_cast<double>(detail::splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
      raw[i] = (s - 6.0);
      amax = std::max(amax, std::abs(raw[i]));
    }
    const double step = amax > 0.0 ? (amax / 15.0) : 1.0;
    q_step[h] = step;
    int8_t s8[TOKEN_DIM], w8[TOKEN_DIM], w32_8[TOKEN_DIM];
    for (int g = 0; g < TOKEN_DIM; g += 64) {
      int32_t t64[64];
      for (int i = 0; i < 64; ++i) {
        const int32_t qi = clamp_i32(static_cast<int32_t>(std::llround(raw[g + i] / step)), -15, 15);
        s8[g + i] = static_cast<int8_t>(qi);
        t64[i] = qi;
        q_fp64[h * TOKEN_DIM + static_cast<size_t>(g + i)] = static_cast<double>(qi) * step;
      }
      wht64_ortho_inplace(t64);
      for (int i = 0; i < 64; ++i) w8[g + i] = static_cast<int8_t>(clamp_i32(t64[i], -127, 127));
      for (int sub = 0; sub < 2; ++sub) {
        int32_t t32[32];
        for (int i = 0; i < 32; ++i) t32[i] = s8[g + sub * 32 + i];
        wht32_inplace(t32, 3);
        for (int i = 0; i < 32; ++i) w32_8[g + sub * 32 + i] = static_cast<int8_t>(clamp_i32(t32[i], -127, 127));
      }
    }
    for (size_t t = 0; t < seq_len; ++t) {
      const size_t off = (h * seq_len + t) * TOKEN_DIM;
      std::copy(s8, s8 + TOKEN_DIM, q_std.data() + off);
      std::copy(w8, w8 + TOKEN_DIM, q_wht.data() + off);
      std::copy(w32_8, w32_8 + TOKEN_DIM, q_wht32.data() + off);
    }
  }
}

void softmax_pv_head(const double* logits, const double* v_mat, size_t seq_len,
                     double* out_p, double* out_o) {
  double mx = logits[0];
  for (size_t t = 1; t < seq_len; ++t) mx = std::max(mx, logits[t]);
  double sum = 0.0;
  for (size_t t = 0; t < seq_len; ++t) {
    out_p[t] = std::exp(logits[t] - mx);
    sum += out_p[t];
  }
  const double inv = 1.0 / sum;
  for (size_t t = 0; t < seq_len; ++t) out_p[t] *= inv;
  std::fill(out_o, out_o + TOKEN_DIM, 0.0);
  for (size_t t = 0; t < seq_len; ++t) {
    const double p = out_p[t];
    const double* vt = v_mat + t * TOKEN_DIM;
    for (int i = 0; i < TOKEN_DIM; ++i) out_o[i] += p * vt[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string kv_path = "../data/gemma4_kv_real.bin";
  bool check_thresholds = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--kv" && i + 1 < argc) kv_path = argv[++i];
    else if (arg == "--check") check_thresholds = true;
  }

  constexpr size_t HEADS = 8, SEQ = 1024, N = HEADS * SEQ * TOKEN_DIM;
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(TOKEN_DIM));
  std::vector<uint16_t> k_fp16, v_fp16;
  const bool real_k = load_kv_fixture_slice(kv_path, false, N, k_fp16);
  if (!real_k) generate_synth_kv_fallback(N, false, 313ULL, k_fp16);
  const bool real_v = load_kv_fixture_slice(kv_path, true, N, v_fp16);
  if (!real_v) generate_synth_kv_fallback(N, true, 515ULL, v_fp16);

  std::vector<double> q_fp64, q_step, k_ref(N), v_ref(N);
  std::vector<int8_t> q_std, q_wht, q_wht32;
  build_attn_queries(HEADS, SEQ, 2026ULL, q_fp64, q_step, q_std, q_wht, q_wht32);
  for (size_t i = 0; i < N; ++i) { k_ref[i] = fp16_to_double(k_fp16[i]); v_ref[i] = fp16_to_double(v_fp16[i]); }

  const auto t0_ref = std::chrono::steady_clock::now();
  std::vector<double> p_ref(HEADS * SEQ), o_ref(HEADS * TOKEN_DIM), logits(SEQ);
  for (size_t h = 0; h < HEADS; ++h) {
    for (size_t t = 0; t < SEQ; ++t) {
      double acc = 0.0;
      const double *qh = q_fp64.data() + h * TOKEN_DIM, *kt = k_ref.data() + (h * SEQ + t) * TOKEN_DIM;
      for (int i = 0; i < TOKEN_DIM; ++i) acc += qh[i] * kt[i];
      logits[t] = acc * inv_sqrt_d;
    }
    softmax_pv_head(logits.data(), v_ref.data() + h * SEQ * TOKEN_DIM, SEQ,
                    p_ref.data() + h * SEQ, o_ref.data() + h * TOKEN_DIM);
  }
  const double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_ref).count();

  IQ2Table tbl{};
  init_iq2_table(tbl);
  std::vector<AttnMetrics> rows;
  rows.push_back({"fp16_ref", 16.0, 0.0, 1.0, 99.99,
                  (16384.0 * KV_ELEMS_PER_TOKEN * 2.0) / (1024.0 * 1024.0),
                  UMA_KV_BUDGET_BYTES / (KV_ELEMS_PER_TOKEN * 2ULL), ref_ms, 0ULL});

  for (Contender c : {Contender::Q4_0, Contender::POLY_E8, Contender::POLY_E8_W32}) {
    const auto t_a = std::chrono::steady_clock::now();
    const auto rk = cpu_run_contender(c, k_fp16.data(), q_std.data(), q_wht.data(), q_wht32.data(), N, tbl, 1);
    const auto rv = cpu_run_contender(c, v_fp16.data(), q_std.data(), q_wht.data(), q_wht32.data(), N, tbl, 1);
    std::vector<double> v_rec, p_q(HEADS * SEQ), o_q(HEADS * TOKEN_DIM);
    cpu_reconstruct_fp64(c, rv.packed.data(), N, tbl, v_rec);
    for (size_t h = 0; h < HEADS; ++h) {
      const double scale = std::ldexp(q_step[h], -25) * inv_sqrt_d;
      for (size_t t = 0; t < SEQ; ++t) logits[t] = static_cast<double>(rk.scores[h * SEQ + t]) * scale;
      softmax_pv_head(logits.data(), v_rec.data() + h * SEQ * TOKEN_DIM, SEQ,
                      p_q.data() + h * SEQ, o_q.data() + h * TOKEN_DIM);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a).count();
    double kl = 0.0, dot = 0.0, nr = 0.0, nq = 0.0, err = 0.0;
    for (size_t i = 0; i < HEADS * SEQ; ++i) {
      const double pr = std::max(p_ref[i], 1e-12), pqv = std::max(p_q[i], 1e-12);
      kl += pr * std::log(pr / pqv);
    }
    for (size_t i = 0; i < HEADS * TOKEN_DIM; ++i) {
      const double r = o_ref[i], qv = o_q[i], d = r - qv;
      dot += r * qv; nr += r * r; nq += qv * qv; err += d * d;
    }
    const double bpw = contender_bpw(c);
    rows.push_back({contender_name(c), bpw, kl / HEADS, dot / std::sqrt(nr * nq),
                    10.0 * std::log10(nr / std::max(err, 1e-30)),
                    (16384.0 * KV_ELEMS_PER_TOKEN * (bpw / 8.0)) / (1024.0 * 1024.0),
                    static_cast<size_t>(static_cast<double>(UMA_KV_BUDGET_BYTES) / (KV_ELEMS_PER_TOKEN * (bpw / 8.0))),
                    ms, rk.fnv_hash});
  }

  std::printf("# End-to-End Attention Prototype (`Q*K^T -> softmax -> P*V`)\n");
  std::printf("- Config: %zu heads x %zu tokens x %d head_dim (real Gemma-4 SWA K=%s, V=%s)\n\n",
              HEADS, SEQ, TOKEN_DIM, real_k ? "yes" : "synth", real_v ? "yes" : "synth");
  std::printf("| Contender | Eff BPW | Avg KL(P_ref\\|\\|P_q) | Output CosSim | Output SNR (dB) | 16k KV Mem (MiB) | 2 GiB Ctx (tok) | CPU Latency (ms) |\n");
  std::printf("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
  for (const auto& r : rows) {
    std::printf("| `%s` | %6.4f | %17.6f | %13.6f | %15.2f | %16.1f | %15zu | %16.2f |\n",
                r.name, r.bpw, r.kl_div, r.cos_sim, r.out_snr_db, r.mem_16k_mib, r.max_ctx_2g, r.lat_ms);
  }
  if (check_thresholds) {
    if (!real_k || !real_v) {
      std::fprintf(stderr, "FAIL: --check requires real K/V fixture at %s\n", kv_path.c_str());
      return 1;
    }
    int matched = 0;
    for (const auto& r : rows) {
      const std::string nm(r.name);
      if (nm == "poly_e8_int" || nm == "poly_e8_w32") {
        if (r.cos_sim < 0.999 || r.kl_div > 0.0005) {
          std::fprintf(stderr, "FAIL attention check on %s: cos_sim=%.6f kl=%.6f\n",
                       r.name, r.cos_sim, r.kl_div);
          return 1;
        }
        ++matched;
      }
    }
    if (matched != 2) {
      std::fprintf(stderr, "FAIL: missing poly_e8_int or poly_e8_w32 row\n");
      return 1;
    }
    std::printf("[PASS] Attention check: poly_e8_int & poly_e8_w32 CosSim >= 0.999 and Avg KL <= 0.0005\n");
  }
  return 0;
}
