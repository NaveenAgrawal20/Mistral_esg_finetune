| Variant | Size (MiB) | pp512 tok/s | tg128 tok/s | p50 ms | p95 ms | Val PPL | Test EM | ROUGE-L | Judge (1-5) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-F16 | 948 | 7797.9 | 129.7 | 602 | 628 | 6.782 | 24.2% | 0.044 | 1.80 | 1310 |
| ft-F16 | 948 | 9856.5 | 97.7 | 621 | 651 | 6.833 | 56.4% | 0.651 | 3.67 | 1310 |
| ft-Q8_0 | 506 | 12976.8 | 244.9 | 383 | 507 | 6.844 | 57.0% | 0.654 | 3.67 | 868 |
| ft-Q4_K_M | 379 | 12441.9 | 280.0 | 379 | 430 | 6.985 | 57.0% | 0.653 | 3.50 | 877 |

- Hardware: AMD Ryzen 7 4800H with Radeon Graphics (16 logical CPUs), GPU: NVIDIA GeForce RTX 3050 Laptop GPU; backend CUDA, 4 threads.
- llama.cpp `d264076740`; generated 2026-12-12T19:13:42+00:00 from repo commit `1179fff`.
- Latency: 30 test prompts, 64 forced output tokens each, one request at a time via llama-server `/v1/chat/completions`.
- Quality: 165 held-out test questions, temperature 0. Judge: 60 answers per variant scored by `Phi-4-mini-instruct Q4_K_M (bartowski GGUF @7ff82c2)`.
- Perplexity: llama-perplexity on the val split text, ctx 512.
