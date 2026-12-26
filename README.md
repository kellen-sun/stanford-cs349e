# Stanford CS349E / EE 339: Efficient ML Inference at Scale (Autumn 2026)

Personal study repository organizing all lecture folders, downloaded reading PDFs, web reading links, setup guides, assignment prep docs, and project workspace for **Stanford CS349E / EE 339: Efficient ML Inference at Scale (Autumn 2026)**.

- **Course Website:** <https://cs349e.github.io/>
- **Course Info:** <https://cs349e.github.io/course_info.html>
- **Instructors:** Zain Asgar, Mark Horowitz, Fredrik Kjolstad, Priyanka Raina
- **CA:** Usman Tariq
- **Schedule:** Tue & Thu, 10:30–11:50am · Lathrop 299 · 3 Units
- **Compute Sponsor:** [Gimlet Labs](https://gimletlabs.ai/)
- **Grading:** 20% Class participation · 40% Assignments · 40% Project

---

## Repository Structure

```text
stanford-cs349e/
├── README.md                    # This file: course overview, 10-week schedule, assignments & project
├── docs/
│   ├── SETUP.md                 # Dev environment setup (PyTorch, vLLM/SGLang, Triton, CuTe, Nsight)
│   └── READINGS.md              # Complete reading list across all 19 lectures (26 local PDFs + web links)
├── lectures/
│   ├── lecture_01_introduction/
│   ├── lecture_02_transformers/
│   │   ├── README.md
│   │   └── papers/              # Downloaded PDFs for each lecture
│   ├── ...
│   └── lecture_19_project_presentations_2/
├── assignments/
│   ├── assignment_01_llm_inference/           # PREP.md + workspace (released Sep 24, due Oct 1)
│   ├── assignment_02_disaggregated_inference/ # PREP.md + workspace (released Oct 5, due Oct 12)
│   ├── assignment_03_tensor_parallelism/      # PREP.md + workspace (released Oct 12, due Oct 19)
│   └── assignment_04_kernel_writing/          # PREP.md + workspace (released Oct 23, due Oct 30)
└── project/
    └── PREP.md                  # Course project timeline, idea areas, benchmarking & deliverables
```

---

## Lecture Schedule & Readings

All **26 PDF papers** linked from the course website are gitignored to avoid redistributing third-party PDFs in a public repo. Run `python3 scripts/download_papers.py` to fetch all 26 open-access PDFs locally into `lectures/lecture_XX_*/papers/`. Online-only readings (JAX Scaling Book, NVIDIA blogs, CUDA/CuTe docs, Gimlet Labs, Hazy Research, AWS NKI) are linked inside each lecture's `README.md` and in [`docs/READINGS.md`](./docs/READINGS.md).

| Week | Lec | Date | Topic | Instructor | Local Folder | Key Readings |
|------|-----|------|-------|------------|--------------|--------------|
| 1 | 01 | Sep 22 (Tue) | Introduction | Mark Horowitz | [`lecture_01_introduction`](./lectures/lecture_01_introduction/) | Scaling Book Ch. 0–1 (Rooflines), Blackwell Ultra |
| 1 | 02 | Sep 24 (Thu) | Transformers | Fredrik Kjolstad | [`lecture_02_transformers`](./lectures/lecture_02_transformers/) | Word2Vec, Attention Is All You Need *(2 PDFs)* |
| 2 | 03 | Sep 29 (Tue) | Accuracy, Quantization, and Sparsity | Priyanka Raina | [`lecture_03_accuracy_quantization_sparsity`](./lectures/lecture_03_accuracy_quantization_sparsity/) | LLM.int8(), Switch Transformers *(2 PDFs)* |
| 2 | 04 | Oct 1 (Thu) | Distributed Serving | Mark Horowitz | [`lecture_04_distributed_serving`](./lectures/lecture_04_distributed_serving/) | Scaling Book Ch. 2, 3, 7; Pope et al. MLSys '23 *(1 PDF)* |
| 3 | 05 | Oct 6 (Tue) | Disaggregated Serving | Zain Asgar | [`lecture_05_disaggregated_serving`](./lectures/lecture_05_disaggregated_serving/) | DistServe, Gimlet Labs Spec Decode *(1 PDF)* |
| 3 | 06 | Oct 8 (Thu) | Optimizing Autoregressive Decode | Zain Asgar | [`lecture_06_optimizing_autoregressive_decode`](./lectures/lecture_06_optimizing_autoregressive_decode/) | Orca (OSDI '22), Speculative Decoding *(2 PDFs)* |
| 4 | 07 | Oct 13 (Tue) | Modelling Hardware Performance | Priyanka Raina | [`lecture_07_modelling_hardware_performance`](./lectures/lecture_07_modelling_hardware_performance/) | Interstellar (ASPLOS '20), AWS NKI Perf Guide *(1 PDF)* |
| 4 | 08 | Oct 15 (Thu) | Hardware Engines | Priyanka Raina | [`lecture_08_hardware_engines`](./lectures/lecture_08_hardware_engines/) | CUDA Guide Sec 7, Hopper In-Depth, TPU v1 *(1 PDF)* |
| 5 | 09 | Oct 20 (Tue) | Project Pitches | All | [`lecture_09_project_pitches`](./lectures/lecture_09_project_pitches/) | — |
| 5 | 10 | Oct 22 (Thu) | KV Cache Management | Fredrik Kjolstad | [`lecture_10_kv_cache_management`](./lectures/lecture_10_kv_cache_management/) | PagedAttention / vLLM, Mooncake *(2 PDFs)* |
| 6 | 11 | Oct 27 (Tue) | Kernel Languages | Fredrik Kjolstad | [`lecture_11_kernel_languages`](./lectures/lecture_11_kernel_languages/) | Triton (MAPL '19), CuTe Layout Algebra & Docs *(2 PDFs)* |
| 6 | 12 | Oct 29 (Thu) | Kernel Optimization Techniques | Priyanka Raina | [`lecture_12_kernel_optimization_techniques`](./lectures/lecture_12_kernel_optimization_techniques/) | FlashAttention, Hazy Research Megakernel *(1 PDF)* |
| 7 | — | Nov 3 (Tue) | *Election Day (no class)* | — | — | — |
| 7 | 13 | Nov 5 (Thu) | Project Updates | All | [`lecture_13_project_updates`](./lectures/lecture_13_project_updates/) | — |
| 8 | 14 | Nov 10 (Tue) | ML Compilers - Frontends | Fredrik Kjolstad | [`lecture_14_ml_compilers_frontends`](./lectures/lecture_14_ml_compilers_frontends/) | PyTorch 2, GSPMD, *(opt)* PyTorch *(3 PDFs)* |
| 8 | 15 | Nov 12 (Thu) | ML Compilers - Kernel Generation | Fredrik Kjolstad | [`lecture_15_ml_compilers_kernel_generation`](./lectures/lecture_15_ml_compilers_kernel_generation/) | MLIR, FlashInfer, *(opt)* MPK *(3 PDFs)* |
| 9 | 16 | Nov 17 (Tue) | Agentic Kernel Generation | Fredrik Kjolstad | [`lecture_16_agentic_kernel_generation`](./lectures/lecture_16_agentic_kernel_generation/) | KernelBench, AlphaEvolve, *(opt)* Volta *(3 PDFs)* |
| 9 | 17 | Nov 19 (Thu) | Agentic Tool Use and Agentic Systems | Natalie Serrino | [`lecture_17_agentic_tool_use_and_systems`](./lectures/lecture_17_agentic_tool_use_and_systems/) | Recursive Language Models, DSPy *(2 PDFs)* |
| — | — | Nov 23–27 | *Thanksgiving Recess (no class)* | — | — | — |
| 10 | 18 | Dec 1 (Tue) | Project Presentations | All | [`lecture_18_project_presentations_1`](./lectures/lecture_18_project_presentations_1/) | — |
| 10 | 19 | Dec 3 (Thu) | Project Presentations | All | [`lecture_19_project_presentations_2`](./lectures/lecture_19_project_presentations_2/) | — |

---

## Assignments & Course Project

> **Note:** Official assignment starter code is released via Ed for enrolled students. Each folder below contains a detailed `PREP.md` covering prerequisite lectures, papers, math/roofline concepts, tooling setup, and a ready-to-use workspace.

| Item | Topic | Released | Due | Prep Doc |
|------|-------|----------|-----|----------|
| **Assignment 1** | LLM Inference | Sep 24 (Thu) | Oct 1 (Thu) | [`assignments/assignment_01_llm_inference/PREP.md`](./assignments/assignment_01_llm_inference/PREP.md) |
| **Assignment 2** | Disaggregated Inference | Oct 5 (Mon) | Oct 12 (Mon) | [`assignments/assignment_02_disaggregated_inference/PREP.md`](./assignments/assignment_02_disaggregated_inference/PREP.md) |
| **Assignment 3** | Tensor Parallelism | Oct 12 (Mon) | Oct 19 (Mon) | [`assignments/assignment_03_tensor_parallelism/PREP.md`](./assignments/assignment_03_tensor_parallelism/PREP.md) |
| **Assignment 4** | Kernel Writing | Oct 23 (Fri) | Oct 30 (Fri) | [`assignments/assignment_04_kernel_writing/PREP.md`](./assignments/assignment_04_kernel_writing/PREP.md) |
| **Course Project** | Efficient ML Inference Research/Systems Project | Pitches Oct 20 | Presentations Dec 1 & 3 | [`project/PREP.md`](./project/PREP.md) |

---

## Setup & Reading Guide

- Environment & GPU tooling setup: [`docs/SETUP.md`](./docs/SETUP.md)
- Complete reading list (all 26 local PDFs + online chapters/blogs): [`docs/READINGS.md`](./docs/READINGS.md)
