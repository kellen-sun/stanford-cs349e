# CS349E / EE 339 Complete Reading List

All required and optional papers, technical reports, and web readings across all 19 lectures of **Stanford CS349E: Efficient ML Inference at Scale (Autumn 2026)**. Every paper PDF has been downloaded locally into its corresponding lecture folder.

## Lecture 01: Introduction (Sept 22 (Tue))

- **How to Scale Your Model: Ch. 0** — [Online Reading](https://jax-ml.github.io/scaling-book/)
- **How to Scale Your Model: Ch. 1 (Rooflines)** — [Online Reading](https://jax-ml.github.io/scaling-book/roofline/)
- **Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era** — [Online Reading](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)

## Lecture 02: Transformers (Sept 24 (Thu))

- **Efficient Estimation of Word Representations in Vector Space (Word2Vec)** — [Local PDF](../lectures/lecture_02_transformers/papers/word2vec_1301.3781.pdf) | [Online Link](https://arxiv.org/pdf/1301.3781)
- **Attention Is All You Need** — [Local PDF](../lectures/lecture_02_transformers/papers/attention_is_all_you_need_1706.03762.pdf) | [Online Link](https://arxiv.org/pdf/1706.03762)

## Lecture 03: Accuracy, Quantization, and Sparsity (Sept 29 (Tue))

- **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale** — [Local PDF](../lectures/lecture_03_accuracy_quantization_sparsity/papers/llm_int8_2208.07339.pdf) | [Online Link](https://arxiv.org/pdf/2208.07339)
- **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** — [Local PDF](../lectures/lecture_03_accuracy_quantization_sparsity/papers/switch_transformers_2101.03961.pdf) | [Online Link](https://arxiv.org/pdf/2101.03961)

## Lecture 04: Distributed Serving (Oct 1 (Thu))

- **How to Scale Your Model: Ch. 2 (TPUs)** — [Online Reading](https://jax-ml.github.io/scaling-book/tpus/)
- **How to Scale Your Model: Ch. 3 (Sharding)** — [Online Reading](https://jax-ml.github.io/scaling-book/sharding/)
- **How to Scale Your Model: Ch. 7 (Inference)** — [Online Reading](https://jax-ml.github.io/scaling-book/inference)
- **Efficiently Scaling Transformer Inference (MLSys 2023)** — [Local PDF](../lectures/lecture_04_distributed_serving/papers/efficiently_scaling_transformer_inference_mlsys2023.pdf) | [Online Link](https://proceedings.mlsys.org/paper_files/paper/2023/file/c4be71ab8d24cdfb45e3d06dbfca2780-Paper-mlsys2023.pdf)

## Lecture 05: Disaggregated Serving (Oct 6 (Tue))

- **DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving** — [Local PDF](../lectures/lecture_05_disaggregated_serving/papers/distserve_2401.09670.pdf) | [Online Link](https://arxiv.org/pdf/2401.09670)
- **Low-Latency Inference w/ Speculative Decoding on d-Matrix Corsair (Gimlet Labs)** — [Online Reading](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair)

## Lecture 06: Optimizing Autoregressive Decode (Oct 8 (Thu))

- **Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI '22)** — [Local PDF](../lectures/lecture_06_optimizing_autoregressive_decode/papers/orca_osdi22.pdf) | [Online Link](https://www.usenix.org/system/files/osdi22-yu.pdf)
- **Fast Inference from Transformers via Speculative Decoding** — [Local PDF](../lectures/lecture_06_optimizing_autoregressive_decode/papers/speculative_decoding_2211.17192.pdf) | [Online Link](https://arxiv.org/pdf/2211.17192)

## Lecture 07: Modelling Hardware Performance (Oct 13 (Tue))

- **Interstellar: Using Halide's Scheduling Language to Analyze DNN Accelerators (ASPLOS '20)** — [Local PDF](../lectures/lecture_07_modelling_hardware_performance/papers/interstellar_asplos20.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1145/3373376.3378514)
- **AWS Neuron NKI Performance Guide** — [Online Reading](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.26.0/general/nki/nki_perf_guide.html)

## Lecture 08: Hardware Engines (Oct 15 (Thu))

- **CUDA C++ Programming Guide, Section 7 (Hardware Implementation)** — [Online Reading](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#hardware-implementation)
- **NVIDIA Hopper Architecture In-Depth** — [Online Reading](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- **In-Datacenter Performance Analysis of a Tensor Processing Unit (TPU)** — [Local PDF](../lectures/lecture_08_hardware_engines/papers/tpu_in_datacenter_1704.04760.pdf) | [Online Link](https://arxiv.org/pdf/1704.04760)

## Lecture 10: KV Cache Management (Oct 22 (Thu))

- **Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM, SOSP '23)** — [Local PDF](../lectures/lecture_10_kv_cache_management/papers/pagedattention_vllm_sosp23.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1145/3600006.3613165)
- **Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving** — [Local PDF](../lectures/lecture_10_kv_cache_management/papers/mooncake_kvcache.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1145/3773772)

## Lecture 11: Kernel Languages (Oct 27 (Tue))

- **Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (MAPL '19)** — [Local PDF](../lectures/lecture_11_kernel_languages/papers/triton_mapl19.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1145/3315508.3329973)
- **CuTe Layout Algebra Technical Report (Introduction only)** — [Local PDF](../lectures/lecture_11_kernel_languages/papers/cute_layout_algebra_2603.02298.pdf) | [Online Link](https://arxiv.org/pdf/2603.02298)
- **NVIDIA CUTLASS CuTe: Layouts** — [Online Reading](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)
- **NVIDIA CUTLASS CuTe: Layout Algebra (through Composition Tilers only)** — [Online Reading](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)
- **NVIDIA CUTLASS CuTe: Tensors (Thread-Value Partitioning only)** — [Online Reading](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/03_tensor.html#thread-value-partitioning)

## Lecture 12: Kernel Optimization Techniques (Oct 29 (Thu))

- **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** — [Local PDF](../lectures/lecture_12_kernel_optimization_techniques/papers/flashattention_2205.14135.pdf) | [Online Link](https://arxiv.org/pdf/2205.14135)
- **Designing a Low-Latency Megakernel for Llama-1B (Hazy Research)** — [Online Reading](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)

## Lecture 14: ML Compilers - Frontends (Nov 10 (Tue))

- **PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation (ASPLOS '24)** — [Local PDF](../lectures/lecture_14_ml_compilers_frontends/papers/pytorch2_asplos24.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1145/3620665.3640366)
- **GSPMD: General and Scalable Parallelization for ML Computation Graphs** — [Local PDF](../lectures/lecture_14_ml_compilers_frontends/papers/gspmd_2105.04663.pdf) | [Online Link](https://arxiv.org/pdf/2105.04663)
- *(Optional)* **PyTorch: An Imperative Style, High-Performance Deep Learning Library** — [Local PDF](../lectures/lecture_14_ml_compilers_frontends/papers/optional_pytorch_imperative_1912.01703.pdf) | [Online Link](https://arxiv.org/pdf/1912.01703)

## Lecture 15: ML Compilers - Kernel Generation (Nov 12 (Thu))

- **MLIR: Scaling Compiler Infrastructure for Domain Specific Computation (CGO '21)** — [Local PDF](../lectures/lecture_15_ml_compilers_kernel_generation/papers/mlir_cgo21.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1109/CGO51591.2021.9370308)
- **FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving** — [Local PDF](../lectures/lecture_15_ml_compilers_kernel_generation/papers/flashinfer_2501.01005.pdf) | [Online Link](https://arxiv.org/pdf/2501.01005)
- *(Optional)* **MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs (OSDI '26)** — [Local PDF](../lectures/lecture_15_ml_compilers_kernel_generation/papers/optional_mpk_osdi26.pdf) | [Online Link](https://www.usenix.org/system/files/osdi26-cheng.pdf)

## Lecture 16: Agentic Kernel Generation (Nov 17 (Tue))

- **KernelBench: Can LLMs Write Efficient GPU Kernels?** — [Local PDF](../lectures/lecture_16_agentic_kernel_generation/papers/kernelbench_2502.10517.pdf) | [Online Link](https://arxiv.org/pdf/2502.10517)
- **AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery** — [Local PDF](../lectures/lecture_16_agentic_kernel_generation/papers/alphaevolve_2506.13131.pdf) | [Online Link](https://arxiv.org/pdf/2506.13131)
- *(Optional)* **Equivalence Checking of ML GPU Kernels (Volta)** — [Local PDF](../lectures/lecture_16_agentic_kernel_generation/papers/optional_equivalence_checking_gpu_kernels.pdf) | [Online Link](https://dl.acm.org/doi/pdf/10.1145/3839470)

## Lecture 17: Agentic Tool Use and Agentic Systems (Nov 19 (Thu))

- **Recursive Language Models** — [Local PDF](../lectures/lecture_17_agentic_tool_use_and_systems/papers/recursive_language_models_2512.24601.pdf) | [Online Link](https://arxiv.org/pdf/2512.24601)
- **DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines** — [Local PDF](../lectures/lecture_17_agentic_tool_use_and_systems/papers/dspy_2310.03714.pdf) | [Online Link](https://arxiv.org/pdf/2310.03714)
