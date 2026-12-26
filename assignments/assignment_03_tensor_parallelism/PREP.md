# Assignment 3 Prep: Tensor Parallelism

- **Schedule:** Released Oct 12 (Mon) · Due Oct 19 (Mon), 11:59 PM
- **Course Info:** <https://cs349e.github.io/course_info.html>
- **Relevant Lectures:**
  - [Lecture 04: Distributed Serving](../../lectures/lecture_04_distributed_serving/)
  - [Lecture 07: Modelling Hardware Performance](../../lectures/lecture_07_modelling_hardware_performance/)
  - [Lecture 08: Hardware Engines](../../lectures/lecture_08_hardware_engines/)

## Core Concepts to Master Before Starting
1. **Megatron-style Tensor Parallelism (TP):**
   - **MLP Block:** Column-parallel first projection ($W_1, W_{\text{gate}}$) → local nonlinearity (SwiGLU/GeLU) → Row-parallel second projection ($W_2$) → single `AllReduce`.
   - **Attention Block:** Shard heads across TP ranks (Column-parallel $W_Q, W_K, W_V$) → local attention & KV cache → Row-parallel $W_O$ → single `AllReduce`.
   - Total communication per Transformer layer: **2 `AllReduce`s** (each of size $B \cdot S \cdot d_{\text{model}}$).
2. **Communication Cost Modeling:**
   - Latency ($\alpha$) vs. bandwidth ($\beta$) regimes: at small decode batch sizes, `AllReduce` is latency-bound; at large batch / prefill, it is bandwidth-bound.
   - Ring vs. Tree vs. NVSwitch `AllReduce` and overlapping compute with communication.
3. **Sharding & Parallelism Trade-offs:**
   - TP vs. Pipeline Parallelism (PP) vs. Data Parallelism (DP) vs. Expert Parallelism (EP) for inference latency vs. throughput.

## Key Readings
- [How to Scale Your Model: Ch. 2 (TPUs), Ch. 3 (Sharding), Ch. 7 (Inference)](https://jax-ml.github.io/scaling-book/inference)
- [Efficiently Scaling Transformer Inference (Pope et al., MLSys 2023)](../../lectures/lecture_04_distributed_serving/papers/efficiently_scaling_transformer_inference_mlsys2023.pdf)
- [In-Datacenter Performance Analysis of a TPU](../../lectures/lecture_08_hardware_engines/papers/tpu_in_datacenter_1704.04760.pdf)

## Prep Checklist
- [ ] Derive exact weight shard shapes for GQA + SwiGLU under TP degree $P$
- [ ] Verify multi-GPU `torch.distributed.all_reduce` correctness and measure latency/bandwidth with `nccl`
- [ ] Check numerical equivalence between single-GPU and TP-sharded forward pass
- [ ] Place official starter code from Ed in this directory once released
