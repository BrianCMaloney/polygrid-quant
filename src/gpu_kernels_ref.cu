#include "gpu_util.hpp"

namespace pq {
namespace {

__global__ void q4_0_quant_kernel(const uint16_t* __restrict__ x, size_t n_blks,
                                  BlockQ4_0* __restrict__ out) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t blk_id = tid >> 2;
  if (blk_id >= n_blks) return;
  const int lane4 = static_cast<int>(tid & 3ULL);
  const uint16_t* xl = x + blk_id * 32ULL + static_cast<size_t>(lane4) * 8ULL;

  int32_t max_exp = 0;
  uint16_t hx[8];
  for (int i = 0; i < 8; ++i) {
    hx[i] = xl[i];
    const int32_t e = fp16_eff_exp(hx[i]);
    if (e > max_exp) max_exp = e;
  }
  max_exp = max(max_exp, __shfl_xor_sync(0xFFFFFFFFU, max_exp, 1));
  max_exp = max(max_exp, __shfl_xor_sync(0xFFFFFFFFU, max_exp, 2));

  int32_t v[8], amax = 0;
  if (max_exp > 0) {
    for (int i = 0; i < 8; ++i) {
      v[i] = fp16_unpack_aligned(hx[i], max_exp);
      const int32_t av = (v[i] < 0) ? -v[i] : v[i];
      if (av > amax) amax = av;
    }
  }
  amax = max(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
  amax = max(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

  uint16_t d = 0;
  uint32_t nibs = 0U;
  if (max_exp > 0 && amax > 0) {
    d = fp16_encode_u32((static_cast<uint32_t>(amax) * 16U + 3U) / 7U, max_exp - 32);
    const int64_t recip = static_cast<int64_t>((uint64_t{7} << 32) / static_cast<uint64_t>(amax));
    for (int i = 0; i < 8; ++i) {
      const int32_t q = clamp_i32(static_cast<int32_t>(div_pow2_round(v[i] * recip, 32)), -8, 7);
      nibs |= (static_cast<uint32_t>(q + 8) << (4 * i));
    }
  }
  const uint32_t peer_nibs = __shfl_xor_sync(0xFFFFFFFFU, nibs, 2);
  if (lane4 < 2) {
    uint8_t* dst = out[blk_id].qs + 8 * lane4;
    for (int i = 0; i < 8; ++i) {
      dst[i] = static_cast<uint8_t>(((nibs >> (4 * i)) & 0x0FU) |
                                    (((peer_nibs >> (4 * i)) & 0x0FU) << 4));
    }
  }
  if (lane4 == 0) out[blk_id].d = d;
}

__global__ void q4_0_dot_kernel(const BlockQ4_0* __restrict__ blks, const int8_t* __restrict__ q,
                                size_t n_tok, int64_t* __restrict__ scores) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t tok = tid >> 5;
  if (tok >= n_tok) return;
  const int lane = static_cast<int>(tid & 31ULL);
  const int sub = lane >> 2;
  const int lane4 = lane & 3;
  const BlockQ4_0& blk = blks[tok * 8ULL + static_cast<size_t>(sub)];

  int8_t k[8], q8[8];
  unpack_q4_0_8(blk.qs, lane4, k);
  const int8_t* qp = q + tok * TOKEN_DIM + static_cast<size_t>(lane) * 8ULL;
  for (int i = 0; i < 8; ++i) q8[i] = qp[i];

  int32_t sub_dot = dp4a_8(k, q8);
  sub_dot += __shfl_xor_sync(0xFFFFFFFFU, sub_dot, 1);
  sub_dot += __shfl_xor_sync(0xFFFFFFFFU, sub_dot, 2);

  int64_t acc = (lane4 == 0) ? fp16_scale_accum_i64(sub_dot, blk.d) : 0;
  acc += shfl_xor_i64(acc, 4);
  acc += shfl_xor_i64(acc, 8);
  acc += shfl_xor_i64(acc, 16);
  if (lane == 0) scores[tok] = acc;
}

__global__ void iq2_xs_quant_kernel(const uint16_t* __restrict__ x, size_t n_sb,
                                    const IQ2Table* __restrict__ tbl, BlockIQ2XS* __restrict__ out) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t sb = tid >> 5;
  if (sb >= n_sb) return;
  const int lane = static_cast<int>(tid & 31ULL);
  const uint16_t* xl = x + sb * 256ULL + static_cast<size_t>(lane) * 8ULL;

  int32_t max_exp = 0;
  uint16_t hx[8];
  for (int i = 0; i < 8; ++i) {
    hx[i] = xl[i];
    const int32_t e = fp16_eff_exp(hx[i]);
    if (e > max_exp) max_exp = e;
  }
  for (int m = 16; m >= 1; m >>= 1) max_exp = max(max_exp, __shfl_xor_sync(0xFFFFFFFFU, max_exp, m));

  int32_t v[8]{}, l1_s = 0;
  if (max_exp > 0) {
    for (int i = 0; i < 8; ++i) {
      v[i] = fp16_unpack_aligned(hx[i], max_exp);
      l1_s += (v[i] < 0) ? -v[i] : v[i];
    }
  }
  l1_s += __shfl_xor_sync(0xFFFFFFFFU, l1_s, 1);
  int32_t max_l1 = l1_s;
  for (int m = 16; m >= 1; m >>= 1) max_l1 = max(max_l1, __shfl_xor_sync(0xFFFFFFFFU, max_l1, m));

  uint16_t d = 0, qs_val = 0;
  int32_t ls = 0;
  if (max_exp > 0 && max_l1 > 0) {
    d = fp16_encode_u32((static_cast<uint32_t>(max_l1) * 16U + 240U) / 480U, max_exp - 32);
    ls = clamp_i32(static_cast<int32_t>(
        (static_cast<int64_t>(l1_s) * 15 + (max_l1 >> 1)) / max_l1), 1, 15);
    int32_t step = static_cast<int32_t>((static_cast<int64_t>(ls) * max_l1) / 480);
    if (step < 1) step = 1;

    uint32_t neg[8], par = 0U;
    int min_i = 0, min_av = 0x7FFFFFFF;
    for (int i = 0; i < 8; ++i) {
      neg[i] = (v[i] < 0) ? 1U : 0U;
      const int32_t av = neg[i] ? -v[i] : v[i];
      if (av < min_av) { min_av = av; min_i = i; }
      par ^= neg[i];
    }
    neg[min_i] ^= par;
    int8_t av_q3[8];
    uint32_t sign7 = 0U;
    for (int i = 0; i < 8; ++i) {
      if (i < 7) sign7 |= (neg[i] << i);
      const int32_t sv = neg[i] ? -v[i] : v[i];
      av_q3[i] = static_cast<int8_t>(clamp_i32(
          div_round_pos(static_cast<int64_t>(sv) * 8, step), -127, 127));
    }
    int32_t best_sc = -2147483647, best_g = 0;
    for (int g = 0; g < 512; ++g) {
      const int32_t sc = dp4a_8(av_q3, tbl->grid[g]) - 4 * tbl->norm2[g];
      if (sc > best_sc) { best_sc = sc; best_g = g; }
    }
    qs_val = static_cast<uint16_t>(static_cast<uint32_t>(best_g) | (sign7 << 9));
  }

  out[sb].qs[lane] = qs_val;
  const int32_t ls_peer = __shfl_xor_sync(0xFFFFFFFFU, ls, 2);
  if ((lane & 3) == 0) {
    out[sb].scales[lane >> 2] = static_cast<uint8_t>((ls & 0x0F) | ((ls_peer & 0x0F) << 4));
  }
  if (lane == 0) out[sb].d = d;
}

__global__ void iq2_xs_dot_kernel(const BlockIQ2XS* __restrict__ blks, const int8_t* __restrict__ q,
                                  size_t n_tok, const IQ2Table* __restrict__ tbl, int64_t* __restrict__ scores) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t tok = tid >> 5;
  if (tok >= n_tok) return;
  const int lane = static_cast<int>(tid & 31ULL);
  const int sub = lane >> 1;
  const BlockIQ2XS& blk = blks[tok];
  const int32_t ls = (blk.scales[sub >> 1] >> ((sub & 1) * 4)) & 0x0FU;
  const uint16_t code = blk.qs[lane];
  const int g = code & 0x1FFU;
  const uint8_t sbits = tbl->signs[(code >> 9) & 0x7FU];
  int8_t k[8], q8[8];
  const int8_t* qp = q + tok * TOKEN_DIM + static_cast<size_t>(lane) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    k[i] = ((sbits >> i) & 1U) ? -tbl->grid[g][i] : tbl->grid[g][i];
    q8[i] = qp[i];
  }
  int32_t sum = dp4a_8(k, q8) * ls;
  for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFU, sum, m);
  if (lane == 0) scores[tok] = fp16_scale_accum_i64(sum, blk.d);
}

}  // namespace

void launch_q4_0_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out) {
  const size_t n_blks = n_elems / 32ULL;
  const int grid = static_cast<int>((n_blks * 4ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  q4_0_quant_kernel<<<grid, BLOCK_THREADS>>>(dx, n_blks, reinterpret_cast<BlockQ4_0*>(d_out));
}

void launch_q4_0_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores) {
  const int grid = static_cast<int>((n_tok * 32ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  q4_0_dot_kernel<<<grid, BLOCK_THREADS>>>(reinterpret_cast<const BlockQ4_0*>(d_in), dq, n_tok, d_scores);
}

void launch_iq2_xs_quant(const uint16_t* dx, size_t n_elems, const IQ2Table* d_tbl, uint8_t* d_out) {
  const size_t n_sb = n_elems / 256ULL;
  const int grid = static_cast<int>((n_sb * 32ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  iq2_xs_quant_kernel<<<grid, BLOCK_THREADS>>>(dx, n_sb, d_tbl, reinterpret_cast<BlockIQ2XS*>(d_out));
}

void launch_iq2_xs_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok,
                       const IQ2Table* d_tbl, int64_t* d_scores) {
  const int grid = static_cast<int>((n_tok * 32ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  iq2_xs_dot_kernel<<<grid, BLOCK_THREADS>>>(reinterpret_cast<const BlockIQ2XS*>(d_in), dq, n_tok, d_tbl, d_scores);
}

}  // namespace pq
