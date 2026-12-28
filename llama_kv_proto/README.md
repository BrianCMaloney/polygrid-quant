# PolyGrid-Quant Attention Layer Prototype (`llama_kv_proto`)

End-to-end attention layer (`Q * K^T / sqrt(d) -> softmax -> P * V`) plugged directly into `polygrid-quant`'s ARM64 NEON (`vdotq_s32`) online quantization and inner-product kernels against `fp16_ref` and `scalar_q4_0` on real captured Gemma-4 E4B K/V activations (`../data/gemma4_kv_real.bin`).

```bash
cd llama_kv_proto
make clean && make linecount && make run
```
