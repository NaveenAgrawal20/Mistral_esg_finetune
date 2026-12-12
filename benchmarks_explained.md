

You compare 4 files from step 4: `base-F16`, `ft-F16`, `ft-Q8_0` and `ft-Q4_K_M`.

| Metric | Tool | Question it answers |
|---|---|---|
| **pp512 tok/s** | `llama-bench` | How fast does it read a 512-token prompt? |
| **tg128 tok/s** | `llama-bench` | How fast does it write 128 tokens? |
| **p50 / p95 ms** | `llama-server`, 30 requests | How long does a real request take, typically (p50) and worst-ish (p95)? |
| **Val PPL** | `llama-perplexity` | How surprised is the model by the val text? Lower is better; it shows quantization damage. |
| **Test EM** | `llama-server`, 165 questions | Did it pick the right letter? This is the main quality number. |
| **ROUGE-L** | the `rouge-score` library | How close is the answer text to the reference text? |
| **Judge (1–5)** | Phi-4-mini running in `llama-server` | A second model grades 60 answers per variant. |
| **Size** | file size | Disk space. |
| **Peak RSS** | `psutil` on the server process | Peak CPU RAM used by the server. |

---

## Part A: Rebuild llama.cpp with CUDA (one time)

So far llama.cpp is CPU-only. To use your GPU, install the CUDA compiler and rebuild:
```bash
sudo apt install -y nvidia-cuda-toolkit
```
```bash
nvcc --version
```
```bash
scripts/build_llamacpp.sh --cuda
```
The flag sets `-DGGML_CUDA=ON`. On Windows, use WSL with NVIDIA's WSL CUDA toolkit instead of the apt package.

---

## Part B: Try each tool by hand first

**1. Speed:**
```bash
third_party/llama.cpp/build/bin/llama-bench -m models/gguf/ft-Q8_0.gguf -p 512 -n 128 -r 3 -ngl 99
```
- `-ngl 99` means "put up to 99 layers on the GPU". Qwen 0.5B has 24 layers, so all of them go on the GPU.
- `-r 3` repeats each test 3 times and reports the average.
- Check that the `backend` column says **CUDA**. If it says CPU, the CUDA build didn't work.

**2. Perplexity:**
```bash
third_party/llama.cpp/build/bin/llama-perplexity -m models/gguf/ft-Q8_0.gguf -f data/processed/val_perplexity.txt -c 512 -ngl 99
```
The last line prints `Final estimate: PPL = … +/- …`.

**3. Server and one request.** In terminal 1:
```bash
third_party/llama.cpp/build/bin/llama-server -m models/gguf/ft-Q8_0.gguf -c 2048 -ngl 99 --alias esg --port 8080
```
In terminal 2:
```bash
curl -s localhost:8080/health
```
```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"esg","messages":[{"role":"user","content":"Which framework gave climate-related financial disclosure recommendations? A. TCFD B. GRI C. SASB D. CDP"}],"max_tokens":16,"temperature":0}'
```
Stop the server with Ctrl+C. The benchmark code starts and stops servers by itself.

**4. Download the judge model.** It's 2.49 GB, under the 5 GB limit. In the browser: huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF → **Files and versions** → `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`. Then:
```bash
uv run --extra gpu python -c "from huggingface_hub import hf_hub_download as d; print(d('bartowski/microsoft_Phi-4-mini-instruct-GGUF','microsoft_Phi-4-mini-instruct-Q4_K_M.gguf',revision='7ff82c2aaa4dde30121698a973765f39be5288c0',local_dir='models/judge'))"
```
While preparing this answer I noticed the README doesn't show this download command. That's a gap in my docs.

---

## Part C: The benchmark config for your GPU

**5. Copy the config instead of editing it,** so your GPU results don't overwrite my CPU results:
```bash
cp configs/bench_smoke.yaml configs/bench_smoke_gpu.yaml
```
In `configs/bench_smoke_gpu.yaml`, change or add these lines:
```yaml
threads: 4               # CPU threads; matters less with the GPU
n_gpu_layers: 99         # put all layers on the GPU
results_dir: results/gpu_smoke
```
Everything else stays the same:
- `latency_prompts: 30` and `latency_max_tokens: 64`: 30 timed requests, each forced to write exactly 64 tokens (`ignore_eos`), so every variant does the same amount of work.
- `quality_max_tokens: 96`: room for "B. option text".
- `ppl_ctx: 512`: perplexity is measured in 512-token windows.
- `judge_limit: 60`: the judge grades the first 60 answers of each variant.
- `variants`: the 4 GGUF files.

---

## Part D: The code (typed in from the repo)

**`src/esg_llm/bench/llamacpp.py`** wraps the tools:
- `run_llama_bench()` runs `llama-bench … -o json` and `parse_llama_bench()` reads the speeds and the backend.
- `run_perplexity()` and `parse_perplexity()` do the same for perplexity.
- `llama_server()` starts the server on a free port and waits until `/health` returns 200. While the server runs, `RssMonitor` checks its RAM every 0.05 s and keeps the peak. When done, it stops the server.
- `chat()` sends one `/v1/chat/completions` request and times it.

**`src/esg_llm/bench/quality.py`** does the scoring:
- `extract_letter()` finds A/B/C/D/Z in the answer.
- `rouge_l()` computes text similarity.
- `judge_messages()` builds the judge's prompt. The candidate's answer is marked **untrusted** and cut to 1,500 characters, so an answer can't give the judge instructions.
- `parse_judge()` reads `{"score": n}` from the judge's reply.
- `percentile()` and `summarize()` produce p50/p95, EM and the averages.

**`src/esg_llm/bench/run.py`** runs everything. For each variant, `bench_variant()` does these stages:
1. `llama-bench`
2. perplexity
3. server: 1 untimed warm-up request, 30 timed latency requests, then all 165 test questions at temperature 0, saving every answer to `results/gpu_smoke/raw/<variant>-predictions.jsonl`

Each stage's result is cached in `raw/<variant>.json`, so if something crashes you can rerun without redoing finished stages (`--force` redoes them). After all variants, `judge_all()` starts **one** judge server and grades 60 answers per variant. `write_outputs()` writes `benchmarks.csv` and `bench_meta.json` (CPU and GPU name, llama.cpp commit, date).

**`src/esg_llm/bench/report.py`** reads only those files and writes:
- `benchmarks.md` (the table) and `charts/*.png`
- `claims.md`, which includes exact McNemar tests for whether an EM difference is real or could be chance

No number is ever typed in by hand.

---

## Part E: Run it

```bash
uv run --extra gpu python -m esg_llm.bench.run --config configs/bench_smoke_gpu.yaml
```
```bash
uv run --extra gpu python -m esg_llm.bench.report --results results/gpu_smoke
```
```bash
cat results/gpu_smoke/benchmarks.md
```
Don't add `--readme` here. That would put your GPU table into the README in place of my CPU table. If you want the README to show the GPU numbers, add `--readme README.md` deliberately.

---

## Dtypes at run time in llama.cpp

This is how llama.cpp works by design; I haven't measured it on a GPU.

| Piece | dtype |
|---|---|
| Weights | Stay exactly as stored in the file (step 4): F16, Q8_0, or the Q4_K_M mix (mostly Q5_0 here). They are never converted back to bf16 or fp32 in memory. |
| Norm weights and biases | F32 |
| KV cache (saved attention keys and values for earlier tokens) | **F16** by default (`-ctk` / `-ctv` default to `f16`) |
| Matrix math on CUDA | Quantized weights are either used directly by int8-based kernels, with the activations quantized to 8 bits on the fly, or expanded to F16 for cuBLAS. Sums are kept in F32. Norms and softmax run in F32. |

**bf16 doesn't matter at this stage.** bf16 was the training dtype. llama.cpp runs these files in F16 and the quant types, so your bf16 = True result changes nothing here.

---

## What fits in your 4 GB VRAM

| Model on the GPU | Approx. VRAM | Fits? |
|---|---|---|
| ft-Q4_K_M (379 MiB) + KV cache at ctx 2048 | ~0.5–0.7 GB | Yes |
| ft-Q8_0 (506 MiB) | ~0.7 GB | Yes |
| base-F16 / ft-F16 (948 MiB) | ~1.2 GB | Yes |
| **Judge** Phi-4-mini Q4_K_M (2.49 GB) + KV cache at ctx 4096 | ~3–3.5 GB | **Tight** |

These are estimates from file sizes; `nvidia-smi` shows the real numbers.

**If the judge runs out of memory:** the config has a single `n_gpu_layers` value that applies to the judge too. Close other programs that use the GPU and try again. If it still fails, set `n_gpu_layers: 20` so the judge is only partly on the GPU. That also slows down the 4 variants a little. A cleaner fix is a separate `judge_n_gpu_layers` setting, which I can add.

---

## How to read your results compared with mine

- **Speed (pp, tg, p50, p95):** yours will be very different. Mine come from a 4-core Xeon CPU and yours from a GPU. Don't compare them; compare the variants within your own table.
- **Peak RSS:** with `-ngl 99` the weights live in VRAM, so the RAM number will be much lower than mine. It doesn't measure GPU memory. Check `nvidia-smi` for that.
- **EM, ROUGE and PPL:** these should come out close to mine (my ft-F16 had 59.4% EM and PPL 7.100), since they're the same files at temperature 0. Small differences are normal, because GPU and CPU do the math in a slightly different order. Your own run is still the number to report.
- Your `benchmarks.csv` will say `backend = CUDA` and `n_gpu_layers = 99`, so it's always clear which machine produced which table.

**Commit** the config and the results:
```bash
git add configs/bench_smoke_gpu.yaml results/gpu_smoke/benchmarks.csv results/gpu_smoke/benchmarks.md results/gpu_smoke/claims.md results/gpu_smoke/bench_meta.json results/gpu_smoke/charts
```
```bash
git commit -m "Smoke benchmarks on 4 GB GPU"
```