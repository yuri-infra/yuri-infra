Hi, I'm Hongwei Zhu, an M.Eng. student at Fudan University working on LLM inference systems, GPU kernels (CUDA/Triton), and training efficiency.

### Projects

- **[fused-cuda-triton-inductor](https://github.com/yuri-infra/fused-cuda-triton-inductor)** — Native CUDA C++ (`.cu`) and Triton kernels (FusedAddRMSNorm, GQA RoPE, 128K chunked cross-entropy) integrated via TorchInductor `post_grad` passes and `c10::Dispatcher`. `FusedAddRMSNorm` reaches 311.0 GB/s (99.5% of D2D bandwidth on RTX 5060 `sm_120`). ([benchmark report](https://github.com/yuri-infra/fused-cuda-triton-inductor/blob/main/benchmarks/local_gpu_benchmark_report.md))
- **[qwen-paged-serving](https://github.com/yuri-infra/qwen-paged-serving)** — Lightweight LLM serving engine for Qwen2.5-0.5B with Triton GQA PagedAttention, Radix-Tree prefix caching, chunked prefill, and pinned-memory KV swapping. Cuts P99 inter-token latency by 90.5% under mixed decode/prefill bursts and TTFT by 72.0% on prefix hits. ([benchmark report](https://github.com/yuri-infra/qwen-paged-serving/blob/main/benchmarks/local_serving_benchmark_report.md))
- **[qwen-32k-longctx-train](https://github.com/yuri-infra/qwen-32k-longctx-train)** — Single-8GB-GPU 32K-context training for Qwen2.5-0.5B using zero-atomic Triton FlashAttention-2, ZigZag Ring Attention, intra-layer SAC, 152K chunked CE, and dual-stream pinned DMA offload (fully overlapping PCIe transfer with compute). ([benchmark report](https://github.com/yuri-infra/qwen-32k-longctx-train/blob/main/benchmarks/local_training_benchmark_report.md))

### Currently working on

- Rejected-state extraction in vLLM V1 (`AuxOutputConnector`) and on-policy distillation pipelines for parallel speculative decoding (DFlash / DFlow / DNeo) with `vllm-project/speculators`.

Contact: [zhuhw26@m.fudan.edu.cn](mailto:zhuhw26@m.fudan.edu.cn)
