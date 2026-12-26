# Assignment 1 Prep: LLM Inference

- **Schedule:** Released Sep 24 (Thu) · Due Oct 1 (Thu), 11:59 PM
- **Course Info:** <https://cs349e.github.io/course_info.html>
- **Relevant Lectures:**
  - [Lecture 01: Introduction (Rooflines & Hardware)](../../lectures/lecture_01_introduction/)
  - [Lecture 02: Transformers](../../lectures/lecture_02_transformers/)
  - [Lecture 03: Accuracy, Quantization, and Sparsity](../../lectures/lecture_03_accuracy_quantization_sparsity/)

## Core Concepts to Master Before Starting
1. **Prefill vs. Decode regimes:**
   - **Prefill:** compute-bound (large GEMMs over prompt tokens), determines **TTFT** (Time to First Token).
   - **Decode:** memory-bandwidth-bound at small batch sizes (reading full model weights + KV cache per generated token), determines **TPOT / ITL** (Time Per Output Token / Inter-Token Latency).
2. **Roofline Modeling:**
   - Arithmetic intensity $I = \text{FLOPs} / \text{Bytes}$ vs. hardware ridge point $\text{Peak FLOP/s} / \text{HBM Bandwidth}$.
   - Critical batch size $B^*$ where decode transitions from memory-bound to compute-bound.
3. **KV Cache Math:**
   - Per-token KV cache size: $2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot \text{bytes\_per\_elem}$.
   - How GQA/MQA, quantization (FP8/INT8/INT4), and context length constrain max batch size.

## Key Readings
- [How to Scale Your Model: Ch. 0 & Ch. 1 (Rooflines)](https://jax-ml.github.io/scaling-book/roofline/)
- [Attention Is All You Need](../../lectures/lecture_02_transformers/papers/attention_is_all_you_need_1706.03762.pdf)
- [LLM.int8()](../../lectures/lecture_03_accuracy_quantization_sparsity/papers/llm_int8_2208.07339.pdf)

## Prep Checklist
- [ ] Review roofline equations for dense GEMM and autoregressive attention
- [ ] Verify PyTorch + CUDA + `torch.cuda.Event` timing setup
- [ ] Practice measuring TTFT, TPOT, and total throughput (tok/s) across batch sizes and sequence lengths
- [ ] Place official starter code from Ed in this directory once released
