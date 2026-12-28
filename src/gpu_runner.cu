#include "gpu_util.hpp"
#include "quant_api.hpp"

namespace pq {

std::string gpu_device_name() {
  cudaDeviceProp prop{};
  cuda_check(cudaGetDeviceProperties(&prop, 0), "GetDeviceProperties");
  return std::string(prop.name);
}

BenchResult gpu_run_contender(Contender c, const uint16_t* x_fp16, const int8_t* q_std,
                              const int8_t* q_wht, const int8_t* q_wht32, size_t n_elems,
                              const IQ2Table& tbl, int warmup, int iters) {
  BenchResult res;
  const size_t packed_bytes = contender_packed_bytes(c, n_elems);
  const size_t n_tok = n_elems / TOKEN_DIM;
  res.packed.resize(packed_bytes);
  res.scores.resize(n_tok);

  uint16_t* dx = nullptr;
  int8_t* dq = nullptr;
  uint8_t* d_pack = nullptr;
  int64_t* d_scores = nullptr;
  IQ2Table* d_tbl = nullptr;
  cuda_check(cudaMalloc(&dx, n_elems * 2ULL), "malloc dx");
  cuda_check(cudaMalloc(&dq, n_elems), "malloc dq");
  cuda_check(cudaMalloc(&d_pack, packed_bytes), "malloc d_pack");
  cuda_check(cudaMalloc(&d_scores, n_tok * sizeof(int64_t)), "malloc d_scores");
  cuda_check(cudaMemcpy(dx, x_fp16, n_elems * 2ULL, cudaMemcpyHostToDevice), "H2D x");
  const int8_t* q_src = q_std;
  if (c == Contender::POLY_D4 || c == Contender::POLY_E8) q_src = q_wht;
  else if (c == Contender::POLY_D4_W32 || c == Contender::POLY_E8_W32) q_src = q_wht32;
  cuda_check(cudaMemcpy(dq, q_src, n_elems, cudaMemcpyHostToDevice), "H2D q");
  if (c == Contender::IQ2_XS) {
    cuda_check(cudaMalloc(&d_tbl, sizeof(IQ2Table)), "malloc d_tbl");
    cuda_check(cudaMemcpy(d_tbl, &tbl, sizeof(IQ2Table), cudaMemcpyHostToDevice), "H2D tbl");
  }

  auto launch_q = [&]() {
    if (c == Contender::Q4_0) launch_q4_0_quant(dx, n_elems, d_pack);
    else if (c == Contender::IQ2_XS) launch_iq2_xs_quant(dx, n_elems, d_tbl, d_pack);
    else if (c == Contender::POLY_D4) launch_poly_d4_quant(dx, n_elems, d_pack);
    else if (c == Contender::POLY_E8) launch_poly_e8_quant(dx, n_elems, d_pack);
    else if (c == Contender::POLY_D4_W32) launch_poly_d4_w32_quant(dx, n_elems, d_pack);
    else launch_poly_e8_w32_quant(dx, n_elems, d_pack);
  };
  auto launch_d = [&]() {
    if (c == Contender::Q4_0) launch_q4_0_dot(d_pack, dq, n_tok, d_scores);
    else if (c == Contender::IQ2_XS) launch_iq2_xs_dot(d_pack, dq, n_tok, d_tbl, d_scores);
    else if (c == Contender::POLY_D4) launch_poly_d4_dot(d_pack, dq, n_tok, d_scores);
    else if (c == Contender::POLY_E8) launch_poly_e8_dot(d_pack, dq, n_tok, d_scores);
    else if (c == Contender::POLY_D4_W32) launch_poly_d4_w32_dot(d_pack, dq, n_tok, d_scores);
    else launch_poly_e8_w32_dot(d_pack, dq, n_tok, d_scores);
  };

  for (int i = 0; i < warmup; ++i) { launch_q(); launch_d(); }
  cuda_check(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t e0, e1, e2;
  cuda_check(cudaEventCreate(&e0), "e0");
  cuda_check(cudaEventCreate(&e1), "e1");
  cuda_check(cudaEventCreate(&e2), "e2");
  cuda_check(cudaEventRecord(e0), "rec e0");
  for (int i = 0; i < iters; ++i) launch_q();
  cuda_check(cudaEventRecord(e1), "rec e1");
  for (int i = 0; i < iters; ++i) launch_d();
  cuda_check(cudaEventRecord(e2), "rec e2");
  cuda_check(cudaEventSynchronize(e2), "sync e2");

  float qms = 0.0f, dms = 0.0f;
  cuda_check(cudaEventElapsedTime(&qms, e0, e1), "elapsed q");
  cuda_check(cudaEventElapsedTime(&dms, e1, e2), "elapsed d");
  res.quant_ms = static_cast<double>(qms) / iters;
  res.dot_ms = static_cast<double>(dms) / iters;

  cuda_check(cudaMemcpy(res.packed.data(), d_pack, packed_bytes, cudaMemcpyDeviceToHost), "D2H pack");
  cuda_check(cudaMemcpy(res.scores.data(), d_scores, n_tok * sizeof(int64_t), cudaMemcpyDeviceToHost), "D2H scores");
  uint64_t h = fnv1a_bytes(res.packed.data(), res.packed.size());
  res.fnv_hash = fnv1a_i64(res.scores.data(), res.scores.size(), h);

  cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
  if (d_tbl) cudaFree(d_tbl);
  cudaFree(d_scores); cudaFree(d_pack); cudaFree(dq); cudaFree(dx);
  return res;
}

}  // namespace pq
