# CS349E Development & GPU Environment Setup

CS349E covers the full inference stack: Transformer serving, disaggregated prefill/decode, tensor parallelism, KV cache management, and custom GPU kernel programming (Triton / CUDA / CuTe).

## 1. Python Environment (`uv`)

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
# or: brew install uv

# Create a course virtual environment
uv venv --python 3.12
source .venv/bin/activate
```

## 2. Core Libraries (on Linux + NVIDIA GPU)

```bash
# PyTorch (CUDA 12.x) + Triton + benchmarking utilities
uv pip install torch triton transformers accelerate einops matplotlib pandas pytest

# Serving & inference engines (useful for reference / benchmarking)
uv pip install vllm sglang flashinfer-python
```

## 3. CUDA, CUTLASS / CuTe, and Profiling Tools

For **Assignment 4 (Kernel Writing)** and **Lectures 7–12**:

- **CUDA Toolkit (12.6+):** `nvcc --version`
- **NVIDIA CUTLASS / CuTe:**
  ```bash
  git clone https://github.com/NVIDIA/cutlass.git
  ```
- **NVIDIA Nsight Systems (`nsys`)** — timeline & multi-GPU NCCL / disaggregated serving traces:
  ```bash
  nsys profile --trace=cuda,nvtx,osrt -o trace_out python your_script.py
  ```
- **NVIDIA Nsight Compute (`ncu`)** — kernel-level roofline, SM occupancy, HBM/SRAM throughput:
  ```bash
  ncu --set full -o kernel_report python your_kernel.py
  ```

## 4. Compute Access

- Enrolled Stanford students receive cluster/compute access via **Gimlet Labs** (announced on Ed).
- For self-study, a single H100/B200 (for A1 & A4) and 2–8x H100/B200 with NVLink (for A2 & A3) on Modal, RunPod, Lambda Labs, or Nebius works well.
