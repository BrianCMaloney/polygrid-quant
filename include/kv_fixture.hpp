#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "calib_loader.hpp"

namespace pq {

struct DistStats {
  double rms;
  double kurtosis;
  double max_rms;
  double ch_rms_ratio;
};

inline double fast_newton_root(double x) {
  if (x <= 0.0) return 0.0;
  double g = (x >= 1.0) ? x * 0.5 : 0.5;
  for (int i = 0; i < 12; ++i) g = 0.5 * (g + x / g);
  return g;
}

inline DistStats compute_dist_stats(const std::vector<uint16_t>& vals, int ch_dim = 256) {
  const size_t n = vals.size();
  DistStats st{};
  if (n == 0ULL) return st;
  double sum = 0.0, sq_sum = 0.0, peak = 0.0;
  std::vector<double> ch_sq(static_cast<size_t>(ch_dim), 0.0);
  for (size_t i = 0; i < n; ++i) {
    const double v = fp16_to_double(vals[i]);
    const double av = (v < 0.0) ? -v : v;
    if (av > peak) peak = av;
    sum += v;
    sq_sum += v * v;
    ch_sq[i % static_cast<size_t>(ch_dim)] += v * v;
  }
  const double mean = sum / static_cast<double>(n);
  double m2 = 0.0, m4 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = fp16_to_double(vals[i]) - mean;
    const double d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  const double var = m2 / static_cast<double>(n);
  st.rms = fast_newton_root(sq_sum / static_cast<double>(n));
  st.kurtosis = (var > 0.0) ? ((m4 / static_cast<double>(n)) / (var * var)) : 0.0;
  st.max_rms = (st.rms > 0.0) ? (peak / st.rms) : 0.0;
  const double rows = static_cast<double>(n / static_cast<size_t>(ch_dim));
  double max_c = 0.0, sum_c = 0.0;
  for (int c = 0; c < ch_dim; ++c) {
    const double cr = fast_newton_root(ch_sq[static_cast<size_t>(c)] / (rows > 0.0 ? rows : 1.0));
    if (cr > max_c) max_c = cr;
    sum_c += cr;
  }
  const double mean_c = sum_c / static_cast<double>(ch_dim);
  st.ch_rms_ratio = (mean_c > 0.0) ? (max_c / mean_c) : 0.0;
  return st;
}

inline bool load_kv_fixture_slice(const std::string& path, bool load_v,
                                  size_t count, std::vector<uint16_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char magic[8] = {};
  uint32_t ver = 0, unit_dim = 0;
  uint64_t kc = 0, vc = 0;
  if (!f.read(magic, 8) || std::memcmp(magic, "PGKVF16\0", 8) != 0) return false;
  if (!detail::read_u32(f, ver) || !detail::read_u32(f, unit_dim)) return false;
  if (!detail::read_u64(f, kc) || !detail::read_u64(f, vc)) return false;
  const uint64_t avail = load_v ? vc : kc;
  if (ver != 1U || unit_dim != 256U || avail == 0ULL || (avail % 256ULL) != 0ULL) return false;

  const uint64_t byte_off = 32ULL + (load_v ? (kc * 2ULL) : 0ULL);
  out.resize(count);
  size_t filled = 0;
  while (filled < count) {
    const size_t chunk = (count - filled < static_cast<size_t>(avail))
                             ? (count - filled) : static_cast<size_t>(avail);
    f.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.data() + filled),
                static_cast<std::streamsize>(chunk * 2ULL))) {
      return false;
    }
    filled += chunk;
  }
  return true;
}

inline void generate_synth_kv_fallback(size_t count, bool is_v, uint64_t seed,
                                       std::vector<uint16_t>& out) {
  out.resize(count);
  uint64_t st = seed;
  for (size_t i = 0; i < count; ++i) {
    double sum = 0.0;
    for (int k = 0; k < 12; ++k) {
      sum += static_cast<double>(detail::splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
    }
    double val = (sum - 6.0) * (is_v ? 0.90 : 0.12);
    const size_t ch = i & 255ULL;
    if (!is_v && (ch == 11ULL || ch == 141ULL)) val *= 6.0;
    if (is_v && (ch == 29ULL)) val *= 4.0;
    out[i] = double_to_fp16(val);
  }
}

}  // namespace pq
