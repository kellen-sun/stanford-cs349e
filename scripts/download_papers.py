#!/usr/bin/env python3
"""Download all 26 open-access reading PDFs for Stanford CS349E (Autumn 2026)
into their respective lectures/lecture_XX_*/papers/ directories.
"""

import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAPERS = [
    ("lectures/lecture_02_transformers/papers", "word2vec_1301.3781.pdf", "https://arxiv.org/pdf/1301.3781"),
    ("lectures/lecture_02_transformers/papers", "attention_is_all_you_need_1706.03762.pdf", "https://arxiv.org/pdf/1706.03762"),
    ("lectures/lecture_03_accuracy_quantization_sparsity/papers", "llm_int8_2208.07339.pdf", "https://arxiv.org/pdf/2208.07339"),
    ("lectures/lecture_03_accuracy_quantization_sparsity/papers", "switch_transformers_2101.03961.pdf", "https://arxiv.org/pdf/2101.03961"),
    ("lectures/lecture_04_distributed_serving/papers", "efficiently_scaling_transformer_inference_mlsys2023.pdf", "https://proceedings.mlsys.org/paper_files/paper/2023/file/c4be71ab8d24cdfb45e3d06dbfca2780-Paper-mlsys2023.pdf"),
    ("lectures/lecture_05_disaggregated_serving/papers", "distserve_2401.09670.pdf", "https://arxiv.org/pdf/2401.09670"),
    ("lectures/lecture_06_optimizing_autoregressive_decode/papers", "orca_osdi22.pdf", "https://www.usenix.org/system/files/osdi22-yu.pdf"),
    ("lectures/lecture_06_optimizing_autoregressive_decode/papers", "speculative_decoding_2211.17192.pdf", "https://arxiv.org/pdf/2211.17192"),
    ("lectures/lecture_07_modelling_hardware_performance/papers", "interstellar_asplos20.pdf", "https://arxiv.org/pdf/1809.04070.pdf"),
    ("lectures/lecture_08_hardware_engines/papers", "tpu_in_datacenter_1704.04760.pdf", "https://arxiv.org/pdf/1704.04760"),
    ("lectures/lecture_10_kv_cache_management/papers", "pagedattention_vllm_sosp23.pdf", "https://arxiv.org/pdf/2309.06180"),
    ("lectures/lecture_10_kv_cache_management/papers", "mooncake_kvcache.pdf", "https://arxiv.org/pdf/2407.00079"),
    ("lectures/lecture_11_kernel_languages/papers", "triton_mapl19.pdf", "https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf"),
    ("lectures/lecture_11_kernel_languages/papers", "cute_layout_algebra_2603.02298.pdf", "https://arxiv.org/pdf/2603.02298"),
    ("lectures/lecture_12_kernel_optimization_techniques/papers", "flashattention_2205.14135.pdf", "https://arxiv.org/pdf/2205.14135"),
    ("lectures/lecture_14_ml_compilers_frontends/papers", "pytorch2_asplos24.pdf", "https://docs.pytorch.org/assets/pytorch2-2.pdf"),
    ("lectures/lecture_14_ml_compilers_frontends/papers", "gspmd_2105.04663.pdf", "https://arxiv.org/pdf/2105.04663"),
    ("lectures/lecture_14_ml_compilers_frontends/papers", "optional_pytorch_imperative_1912.01703.pdf", "https://arxiv.org/pdf/1912.01703"),
    ("lectures/lecture_15_ml_compilers_kernel_generation/papers", "mlir_cgo21.pdf", "https://arxiv.org/pdf/2002.11054"),
    ("lectures/lecture_15_ml_compilers_kernel_generation/papers", "flashinfer_2501.01005.pdf", "https://arxiv.org/pdf/2501.01005"),
    ("lectures/lecture_15_ml_compilers_kernel_generation/papers", "optional_mpk_osdi26.pdf", "https://www.usenix.org/system/files/osdi26-cheng.pdf"),
    ("lectures/lecture_16_agentic_kernel_generation/papers", "kernelbench_2502.10517.pdf", "https://arxiv.org/pdf/2502.10517"),
    ("lectures/lecture_16_agentic_kernel_generation/papers", "alphaevolve_2506.13131.pdf", "https://arxiv.org/pdf/2506.13131"),
    ("lectures/lecture_16_agentic_kernel_generation/papers", "optional_equivalence_checking_gpu_kernels.pdf", "https://arxiv.org/pdf/2511.12638"),
    ("lectures/lecture_17_agentic_tool_use_and_systems/papers", "recursive_language_models_2512.24601.pdf", "https://arxiv.org/pdf/2512.24601"),
    ("lectures/lecture_17_agentic_tool_use_and_systems/papers", "dspy_2310.03714.pdf", "https://arxiv.org/pdf/2310.03714"),
]


def main():
    downloaded, skipped, failed = 0, 0, 0
    for rel_dir, fname, url in PAPERS:
        out_dir = os.path.join(ROOT, rel_dir)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, fname)
        if os.path.exists(out_path):
            skipped += 1
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if data[:4] != b"%PDF":
                raise ValueError("Response did not start with %PDF")
            with open(out_path, "wb") as f:
                f.write(data)
            downloaded += 1
            print(f"OK: {fname} ({len(data) // 1024} KB)")
        except Exception as e:
            failed += 1
            print(f"FAIL: {fname} ({url}) -> {e}")
    print(f"Done: {downloaded} downloaded, {skipped} already present, {failed} failed.")


if __name__ == "__main__":
    main()
