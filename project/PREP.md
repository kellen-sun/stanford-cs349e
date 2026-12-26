# CS349E Course Project Prep (40% of Grade)

## Key Milestones (Autumn 2026)

| Milestone | Date | Session |
|-----------|------|---------|
| **Project Pitches** | Oct 20 (Tue) | [Lecture 09](../lectures/lecture_09_project_pitches/) |
| **Project Updates** | Nov 5 (Thu) | [Lecture 13](../lectures/lecture_13_project_updates/) |
| **Project Presentations (Day 1)** | Dec 1 (Tue) | [Lecture 18](../lectures/lecture_18_project_presentations_1/) |
| **Project Presentations (Day 2)** | Dec 3 (Thu) | [Lecture 19](../lectures/lecture_19_project_presentations_2/) |

## Potential Project Directions Aligned with Course Topics
1. **Disaggregated Serving & Scheduling:** Heterogenous prefill/decode routing, KV cache tiering/offloading (Mooncake-style), or SLO-aware autoscaling.
2. **Low-Latency Decode & Speculative Decoding:** Tree-based / draft-model / EAGLE speculative decoding, custom verification kernels, or quantized KV cache decode.
3. **Custom GPU Kernels & Megakernels:** FlashAttention/FlashInfer variants in CuTe/Triton, persistent megakernels for small/medium LMs, or FP8/FP4 quantized GEMM+activation fusion.
4. **ML Compilers & Agentic Kernel Generation:** Automated kernel search/optimization (KernelBench / AlphaEvolve-style loops) with formal equivalence checking (Volta-style) or MLIR/TorchInductor lowering passes.

## Project Workspace Checklist
- [ ] Brainstorm 2–3 pitch ideas with clear roofline/bottleneck hypotheses
- [ ] Define baseline system (e.g., vLLM, SGLang, PyTorch eager/`torch.compile`, FlashInfer) and target metrics (TTFT, TPOT, goodput, % of hardware roofline)
- [ ] Prepare Oct 20 pitch slides
- [ ] Prepare Nov 5 milestone update with initial profiling numbers
- [ ] Finalize benchmarks, ablations, and Dec 1/3 presentation
