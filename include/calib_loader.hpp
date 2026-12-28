#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "quant_math.hpp"

namespace pq {
namespace detail {

inline bool read_u32(std::ifstream& f, uint32_t& out) {
  return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), 4));
}

inline bool read_u64(std::ifstream& f, uint64_t& out) {
  return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), 8));
}

inline bool read_gguf_str(std::ifstream& f, std::string& out) {
  uint64_t len = 0;
  if (!read_u64(f, len) || len > (1ULL << 24)) return false;
  out.resize(static_cast<size_t>(len));
  return len == 0 ? true : static_cast<bool>(f.read(&out[0], static_cast<std::streamsize>(len)));
}

inline size_t gguf_scalar_bytes(uint32_t vt) {
  switch (vt) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
  }
}

inline bool skip_gguf_val(std::ifstream& f, uint32_t vt, uint32_t* out_u32 = nullptr) {
  if (size_t sz = gguf_scalar_bytes(vt)) {
    uint64_t tmp = 0;
    if (!f.read(reinterpret_cast<char*>(&tmp), static_cast<std::streamsize>(sz))) return false;
    if (out_u32 && sz == 4) *out_u32 = static_cast<uint32_t>(tmp & 0xFFFFFFFFULL);
    return true;
  }
  if (vt == 8) {
    std::string s;
    return read_gguf_str(f, s);
  }
  if (vt == 9) {
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!read_u32(f, et) || !read_u64(f, cnt)) return false;
    if (size_t sz = gguf_scalar_bytes(et)) {
      return static_cast<bool>(f.seekg(static_cast<std::streamoff>(cnt * sz), std::ios::cur));
    }
    for (uint64_t i = 0; i < cnt; ++i) {
      if (!skip_gguf_val(f, et)) return false;
    }
    return true;
  }
  return false;
}

inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

}  // namespace detail

// Zero-dependency GGUF v2/v3 FP16 tensor-slice loader.
inline bool load_gguf_fp16_slice(const std::string& path,
                                 const std::string& tensor_name,
                                 size_t count,
                                 std::vector<uint16_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char magic[4] = {};
  uint32_t ver = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return false;
  if (!detail::read_u32(f, ver) || ver < 2U) return false;
  if (!detail::read_u64(f, n_tensors) || !detail::read_u64(f, n_kv)) return false;

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vt = 0;
    if (!detail::read_gguf_str(f, key) || !detail::read_u32(f, vt)) return false;
    uint32_t val32 = 0;
    if (!detail::skip_gguf_val(f, vt, &val32)) return false;
    if (key == "general.alignment" && vt == 4 && val32 >= 1U) alignment = val32;
  }

  bool found = false;
  uint64_t target_elems = 0, target_off = 0;
  uint32_t target_type = 0;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    std::string name;
    uint32_t nd = 0, ttype = 0;
    uint64_t off = 0, elems = 1;
    if (!detail::read_gguf_str(f, name) || !detail::read_u32(f, nd)) return false;
    for (uint32_t d = 0; d < nd; ++d) {
      uint64_t dim = 0;
      if (!detail::read_u64(f, dim)) return false;
      elems *= dim;
    }
    if (!detail::read_u32(f, ttype) || !detail::read_u64(f, off)) return false;
    if (name == tensor_name) {
      found = true;
      target_elems = elems;
      target_type = ttype;
      target_off = off;
    }
  }
  if (!found || target_type != 1U || target_elems == 0U) return false;

  const uint64_t pos = static_cast<uint64_t>(f.tellg());
  const uint64_t data_start = ((pos + alignment - 1ULL) / alignment) * alignment;
  out.resize(count);
  size_t filled = 0;
  while (filled < count) {
    const size_t avail = static_cast<size_t>(target_elems);
    const size_t chunk = (count - filled < avail) ? (count - filled) : avail;
    f.seekg(static_cast<std::streamoff>(data_start + target_off), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.data() + filled),
                static_cast<std::streamsize>(chunk * 2ULL))) {
      return false;
    }
    filled += chunk;
  }
  return true;
}

// Deterministic heavy-tailed synthetic KV-cache outlier vectors (pure integer PRNG).
inline void generate_synth_outlier_fp16(size_t count, uint64_t seed,
                                        std::vector<uint16_t>& out) {
  out.resize(count);
  uint64_t st = seed;
  for (size_t i = 0; i < count; ++i) {
    double sum = 0.0;
    for (int k = 0; k < 12; ++k) {
      const uint64_t r = detail::splitmix64(st) >> 11;
      sum += static_cast<double>(r) * (1.0 / 9007199254740992.0);
    }
    double val = sum - 6.0;
    const size_t col = i & 63ULL;
    if (col == 3ULL) val *= 10.0;
    else if (col == 37ULL) val *= 12.0;
    out[i] = double_to_fp16(val);
  }
}

// Deterministic integer queries + exact WHT64 (>>3) and WHT32 (>>3) images.
inline void generate_queries_i8(size_t num_tokens, uint64_t seed,
                                std::vector<int8_t>& q_std,
                                std::vector<int8_t>& q_wht,
                                std::vector<int8_t>& q_wht32) {
  const size_t total = num_tokens * static_cast<size_t>(TOKEN_DIM);
  q_std.resize(total);
  q_wht.resize(total);
  q_wht32.resize(total);
  uint64_t st = seed;
  for (size_t g = 0; g < total; g += GROUP_SIZE) {
    int32_t tmp[GROUP_SIZE];
    for (int i = 0; i < GROUP_SIZE; ++i) {
      const int32_t r = static_cast<int32_t>((detail::splitmix64(st) >> 59) & 31ULL) - 16;
      q_std[g + i] = static_cast<int8_t>(r);
      tmp[i] = r;
    }
    wht64_ortho_inplace(tmp);
    for (int i = 0; i < GROUP_SIZE; ++i) {
      q_wht[g + i] = static_cast<int8_t>(clamp_i32(tmp[i], -127, 127));
    }
    for (int h = 0; h < 2; ++h) {
      int32_t t32[32];
      for (int i = 0; i < 32; ++i) t32[i] = q_std[g + static_cast<size_t>(h * 32 + i)];
      wht32_inplace(t32, 3);
      for (int i = 0; i < 32; ++i) {
        q_wht32[g + static_cast<size_t>(h * 32 + i)] =
            static_cast<int8_t>(clamp_i32(t32[i], -127, 127));
      }
    }
  }
}

}  // namespace pq
