# Assignment 2 Prep: Disaggregated Inference

- **Schedule:** Released Oct 5 (Mon) · Due Oct 12 (Mon), 11:59 PM
- **Course Info:** <https://cs349e.github.io/course_info.html>
- **Relevant Lectures:**
  - [Lecture 04: Distributed Serving](../../lectures/lecture_04_distributed_serving/)
  - [Lecture 05: Disaggregated Serving](../../lectures/lecture_05_disaggregated_serving/)
  - [Lecture 06: Optimizing Autoregressive Decode](../../lectures/lecture_06_optimizing_autoregressive_decode/)

## Core Concepts to Master Before Starting
1. **Why Disaggregate Prefill and Decode?**
   - Colocating prefill and decode causes **prefill-decode interference**: long prefills stall decode iterations (violating TPOT SLOs), while small decode batches underutilize prefill compute.
   - Separating prefill and decode pools allows independent parallelism strategies, batch sizes, and even heterogeneous hardware per phase.
2. **KV Cache Transfer:**
   - Moving KV cache from prefill workers to decode workers over NVLink / InfiniBand / RDMA (`torch.distributed` / NCCL / NIXL / Mooncake Transfer Engine).
   - Layer-wise pipelined KV transfer to overlap compute and communication.
3. **Goodput & SLO Attainment:**
   - Measuring goodput (requests/sec meeting both TTFT and TPOT SLOs) rather than raw throughput.
   - Continuous / iteration-level batching (Orca) and speculative decoding basics.

## Key Readings
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](../../lectures/lecture_05_disaggregated_serving/papers/distserve_2401.09670.pdf)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](../../lectures/lecture_06_optimizing_autoregressive_decode/papers/orca_osdi22.pdf)
- [Speculative Decoding](../../lectures/lecture_06_optimizing_autoregressive_decode/papers/speculative_decoding_2211.17192.pdf)
- [Gimlet Labs: Low-Latency Inference w/ Speculative Decoding](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair)

## Prep Checklist
- [ ] Understand DistServe's goodput optimization and prefill-to-decode ratio sizing
- [ ] Verify multi-GPU / multi-process communication (`torch.distributed` with NCCL `send`/`recv`)
- [ ] Compute KV cache transfer latency for target model sizes over PCIe vs. NVLink vs. IB
- [ ] Place official starter code from Ed in this directory once released
