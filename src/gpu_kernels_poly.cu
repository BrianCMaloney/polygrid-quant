#include "gpu_util.hpp"

namespace pq {
namespace {

__device__ inline void warp8_wht64_ortho(int32_t x[8], int lane8) {
  wht8_inplace(x);
  for (int bit = 0; bit < 3; ++bit) {
    const int mask = 1 << bit;
    const bool hi = ((lane8 & mask) != 0);
    for (int k = 0; k < 8; ++k) {
      const int32_t peer = __shfl_xor_sync(0xFFFFFFFFU, x[k], mask);
      x[k] = hi ? (peer - x[k]) : (x[k] + peer);
    }
  }
  for (int k = 0; k < 8; ++k) x[k] = static_cast<int32_t>(div_pow2_round(x[k], 3));
}

__global__ void poly_d4_quant_kernel(const uint16_t* __restrict__ x, size_t n_blks,
                                     BlockPolyD4* __restrict__ out) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t blk_id = tid >> 3;
  if (blk_id >= n_blks) return;
  const int lane8 = static_cast<int>(tid & 7ULL);
  const uint16_t* xl = x + blk_id * 64ULL + static_cast<size_t>(lane8) * 8ULL;

  int32_t max_exp = 0;
  uint16_t hx[8];
  for (int i = 0; i < 8; ++i) {
    hx[i] = xl[i];
    const int32_t e = fp16_eff_exp(hx[i]);
    if (e > max_exp) max_exp = e;
  }
  for (int m = 4; m >= 1; m >>= 1) max_exp = max(max_exp, __shfl_xor_sync(0xFFFFFFFFU, max_exp, m));

  int32_t v[8]{}, amax = 0;
  if (max_exp > 0) {
    for (int i = 0; i < 8; ++i) v[i] = fp16_unpack_aligned(hx[i], max_exp);
    warp8_wht64_ortho(v, lane8);
    for (int i = 0; i < 8; ++i) {
      const int32_t av = (v[i] < 0) ? -v[i] : v[i];
      if (av > amax) amax = av;
    }
  }
  for (int m = 4; m >= 1; m >>= 1) amax = max(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, m));

  uint16_t d = 0;
  uint32_t p22 = 0U;
  const bool nz = (max_exp > 0 && amax > 0);
  if (nz) {
    d = fp16_encode_u32(static_cast<uint32_t>(amax), max_exp - 31);
    const int64_t recip = static_cast<int64_t>((uint64_t{64} << 32) / static_cast<uint64_t>(amax));
    int32_t u[8], c0[4], c1[4];
    for (int i = 0; i < 8; ++i) u[i] = static_cast<int32_t>(div_pow2_round(v[i] * recip, 32)) - 8;
    snap_dn_q4<4>(u, c0);
    snap_dn_q4<4>(u + 4, c1);
    p22 = static_cast<uint32_t>(pack_d4_quad(c0)) | (static_cast<uint32_t>(pack_d4_quad(c1)) << 11);
  }
  const uint32_t p0 = p22;
  const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFU, p22, 1);
  const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFU, p22, 2);
  const uint32_t p3 = __shfl_xor_sync(0xFFFFFFFFU, p22, 3);
  if ((lane8 & 3) == 0) {
    uint8_t* dst = out[blk_id].qs + ((lane8 >> 2) * 11);
    if (nz) { uint32_t arr[4] = {p0, p1, p2, p3}; pack_d4_half32(arr, dst); }
    else { for (int b = 0; b < 11; ++b) dst[b] = 0U; }
  }
  if (lane8 == 0) out[blk_id].d = d;
}

__global__ void poly_d4_dot_kernel(const BlockPolyD4* __restrict__ blks, const int8_t* __restrict__ qw,
                                   size_t n_tok, int64_t* __restrict__ scores) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t tok = tid >> 5;
  if (tok >= n_tok) return;
  const int lane = static_cast<int>(tid & 31ULL);
  const int lane8 = lane & 7;
  const BlockPolyD4& blk = blks[tok * 4ULL + static_cast<size_t>(lane >> 3)];

  const uint32_t p22 = extract_d4_pair22(blk.qs + ((lane8 >> 2) * 11), lane8 & 3);
  int8_t k[8], q8[8];
  unpack_d4_quad(static_cast<uint16_t>(p22 & 0x7FFU), k);
  unpack_d4_quad(static_cast<uint16_t>((p22 >> 11) & 0x7FFU), k + 4);
  const int8_t* qp = qw + tok * TOKEN_DIM + static_cast<size_t>(lane) * 8ULL;
  for (int i = 0; i < 8; ++i) q8[i] = qp[i];

  int32_t dot64 = dp4a_8(k, q8);
  dot64 += __shfl_xor_sync(0xFFFFFFFFU, dot64, 1);
  dot64 += __shfl_xor_sync(0xFFFFFFFFU, dot64, 2);
  dot64 += __shfl_xor_sync(0xFFFFFFFFU, dot64, 4);

  int64_t acc = (lane8 == 0) ? fp16_scale_accum_i64(dot64, blk.d) : 0;
  acc += shfl_xor_i64(acc, 8);
  acc += shfl_xor_i64(acc, 16);
  if (lane == 0) scores[tok] = acc;
}

__global__ void poly_e8_quant_kernel(const uint16_t* __restrict__ x, size_t n_blks,
                                     BlockPolyE8* __restrict__ out) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t blk_id = tid >> 3;
  if (blk_id >= n_blks) return;
  const int lane8 = static_cast<int>(tid & 7ULL);
  const uint16_t* xl = x + blk_id * 64ULL + static_cast<size_t>(lane8) * 8ULL;

  int32_t max_exp = 0;
  uint16_t hx[8];
  for (int i = 0; i < 8; ++i) {
    hx[i] = xl[i];
    const int32_t e = fp16_eff_exp(hx[i]);
    if (e > max_exp) max_exp = e;
  }
  for (int m = 4; m >= 1; m >>= 1) max_exp = max(max_exp, __shfl_xor_sync(0xFFFFFFFFU, max_exp, m));

  int32_t v[8]{}, amax = 0;
  if (max_exp > 0) {
    for (int i = 0; i < 8; ++i) v[i] = fp16_unpack_aligned(hx[i], max_exp);
    warp8_wht64_ortho(v, lane8);
    for (int i = 0; i < 8; ++i) {
      const int32_t av = (v[i] < 0) ? -v[i] : v[i];
      if (av > amax) amax = av;
    }
  }
  for (int m = 4; m >= 1; m >>= 1) amax = max(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, m));

  uint16_t d = 0;
  uint8_t* dst = out[blk_id].qs + 3 * lane8;
  if (max_exp > 0 && amax > 0) {
    d = fp16_encode_u32((static_cast<uint32_t>(amax) * 16U + 8U) / 17U, max_exp - 32);
    const int64_t recip = static_cast<int64_t>((uint64_t{68} << 32) / static_cast<uint64_t>(amax));
    int32_t u[8], c[8], coset = 0;
    for (int i = 0; i < 8; ++i) u[i] = static_cast<int32_t>(div_pow2_round(v[i] * recip, 32));
    snap_e8_q4(u, c, coset);
    pack_e8_octet(c, coset, dst);
  } else {
    dst[0] = 0U; dst[1] = 0U; dst[2] = 0U;
  }
  if (lane8 == 0) out[blk_id].d = d;
}

__global__ void poly_e8_dot_kernel(const BlockPolyE8* __restrict__ blks, const int8_t* __restrict__ qw,
                                   size_t n_tok, int64_t* __restrict__ scores) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t tok = tid >> 5;
  if (tok >= n_tok) return;
  const int lane = static_cast<int>(tid & 31ULL);
  const int lane8 = lane & 7;
  const BlockPolyE8& blk = blks[tok * 4ULL + static_cast<size_t>(lane >> 3)];

  int8_t k[8], q8[8];
  unpack_e8_octet(blk.qs + 3 * lane8, k);
  const int8_t* qp = qw + tok * TOKEN_DIM + static_cast<size_t>(lane) * 8ULL;
  for (int i = 0; i < 8; ++i) q8[i] = qp[i];

  int32_t dot64 = dp4a_8(k, q8);
  dot64 += __shfl_xor_sync(0xFFFFFFFFU, dot64, 1);
  dot64 += __shfl_xor_sync(0xFFFFFFFFU, dot64, 2);
  dot64 += __shfl_xor_sync(0xFFFFFFFFU, dot64, 4);

  int64_t acc = (lane8 == 0) ? fp16_scale_accum_i64(dot64, blk.d) : 0;
  acc += shfl_xor_i64(acc, 8);
  acc += shfl_xor_i64(acc, 16);
  if (lane == 0) scores[tok] = acc;
}

}  // namespace

void launch_poly_d4_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out) {
  const size_t nb = n_elems / 64ULL;
  const int grid = static_cast<int>((nb * 8ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  poly_d4_quant_kernel<<<grid, BLOCK_THREADS>>>(dx, nb, reinterpret_cast<BlockPolyD4*>(d_out));
}

void launch_poly_d4_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores) {
  const int grid = static_cast<int>((n_tok * 32ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  poly_d4_dot_kernel<<<grid, BLOCK_THREADS>>>(reinterpret_cast<const BlockPolyD4*>(d_in), dq, n_tok, d_scores);
}

void launch_poly_e8_quant(const uint16_t* dx, size_t n_elems, uint8_t* d_out) {
  const size_t nb = n_elems / 64ULL;
  const int grid = static_cast<int>((nb * 8ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  poly_e8_quant_kernel<<<grid, BLOCK_THREADS>>>(dx, nb, reinterpret_cast<BlockPolyE8*>(d_out));
}

void launch_poly_e8_dot(const uint8_t* d_in, const int8_t* dq, size_t n_tok, int64_t* d_scores) {
  const int grid = static_cast<int>((n_tok * 32ULL + BLOCK_THREADS - 1ULL) / BLOCK_THREADS);
  poly_e8_dot_kernel<<<grid, BLOCK_THREADS>>>(reinterpret_cast<const BlockPolyE8*>(d_in), dq, n_tok, d_scores);
}

}  // namespace pq
