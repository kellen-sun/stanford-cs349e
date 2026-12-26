# Assignment 4 Prep: Kernel Writing

- **Schedule:** Released Oct 23 (Fri) · Due Oct 30 (Fri), 11:59 PM
- **Course Info:** <https://cs349e.github.io/course_info.html>
- **Relevant Lectures:**
  - [Lecture 07: Modelling Hardware Performance](../../lectures/lecture_07_modelling_hardware_performance/)
  - [Lecture 08: Hardware Engines](../../lectures/lecture_08_hardware_engines/)
  - [Lecture 10: KV Cache Management](../../lectures/lecture_10_kv_cache_management/)
  - [Lecture 11: Kernel Languages](../../lectures/lecture_11_kernel_languages/)
  - [Lecture 12: Kernel Optimization Techniques](../../lectures/lecture_12_kernel_optimization_techniques/)

## Core Concepts to Master Before Starting
1. **GPU Execution & Memory Hierarchy:**
   - SMs, warps (32 threads), warp schedulers, Tensor Cores (MMA / WGMMA), registers, shared memory (SMEM) bank conflicts, L2 cache, HBM coalesced loads/stores.
   - Asynchronous copies (`cp.async` / TMA), software pipelining, and double/multi-buffering.
2. **Kernel Languages:**
   - **Triton:** Block-level programming (`tl.load`, `tl.store`, `tl.dot`), auto-tuning tile sizes (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`, `num_warps`, `num_stages`).
   - **CuTe / CUTLASS:** Layouts (shape, stride), Layout Algebra (coalesce, composition, complement, logical divide/product), and Thread-Value partitioning.
3. **IO-Aware & Inference Kernels:**
   - **FlashAttention:** Tiling $Q, K, V$ in SRAM with online softmax to avoid materializing the $N \times N$ attention matrix in HBM.
   - **PagedAttention / FlashInfer / Megakernels:** Handling non-contiguous KV cache blocks and fusing decode ops to eliminate kernel launch / HBM round-trip overhead.

## Key Readings
- [CUDA C++ Programming Guide, Sec. 7](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#hardware-implementation) & [NVIDIA Hopper In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [Triton (MAPL '19)](../../lectures/lecture_11_kernel_languages/papers/triton_mapl19.pdf)
- [CuTe Layout Algebra Technical Report](../../lectures/lecture_11_kernel_languages/papers/cute_layout_algebra_2603.02298.pdf) & [CUTLASS CuTe Docs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)
- [FlashAttention](../../lectures/lecture_12_kernel_optimization_techniques/papers/flashattention_2205.14135.pdf)
- [Designing a Low-Latency Megakernel for Llama-1B (Hazy Research)](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)

## Prep Checklist
- [ ] Verify Triton and `nvcc` / CUTLASS work on your GPU environment
- [ ] Benchmark a simple fused kernel (e.g., RMSNorm or Softmax) in Triton and compare against PyTorch eager + `torch.compile`
- [ ] Practice inspecting achieved HBM bandwidth & Tensor Core utilization in `ncu` (Nsight Compute)
- [ ] Place official starter code from Ed in this directory once released
