```sh
sudo apt update
sudo apt install -y git build-essential cmake curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Close and check UV
```uv --version```


Step 2:
Create the project folder. This one command creates pyproject.toml, .python-version, README.md and src/esg_llm/__init__.py:

```sh
uv init --package --build-backend hatchling --name esg-llm --python 3.13 mistral-esg-llamacpp
# enter in cwd
cd mistral-esg-llamacpp
```

Step 3: If you want to add libraries heres how you can do it
Add the libraries. Each uv add writes a line into pyproject.toml and updates uv.lock, so this is how uv.lock gets created. You never write it by hand.

```
uv add --no-sync "peft>=0.17,<0.19" "trl>=0.24,<0.27" accelerate datasets mlflow-skinny sqlalchemy alembic pyyaml pydantic huggingface-hub pandas rouge-score matplotlib psutil httpx    
```

```
uv add --no-sync langgraph langchain-core langchain-openai langchain-huggingface rank-bm25 sentence-transformers fastapi uvicorn langfuse ragas
```
```
uv add --no-sync --dev pytest ruff
```

Step 4:
Add the cpu/gpu extras. These need hand editing because uv add can't write the torch download sites. Open pyproject.toml in an editor (for example code pyproject.toml) and paste this at the end:
```
[project.optional-dependencies]
cpu = ["torch==2.11.0"]
gpu = ["torch==2.11.0", "bitsandbytes>=0.46"]

[tool.uv]
conflicts = [[{ extra = "cpu" }, { extra = "gpu" }]]

[tool.uv.sources]
torch = [
    { index = "pytorch-cpu", extra = "cpu" },
    { index = "pytorch-cu128", extra = "gpu" },
]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

Save the file then regenerate the lock and install
```uv lock && uv sync --extra gpu```


Step 4: Gitignore
```sh
printf '%s\n' data/ models/ third_party/ mlruns/ mlflow.db outputs/ .venv/ __pycache__/ '*.gguf' results/raw/ .env > .gitignore
```

---
## Write and run the llama.cpp build script
Step 5:
Find the exact llama.cpp version (browser). Go to github.com/ggml-org/llama.cpp → Releases and pick a release, for example b13119. A tag name can be moved, but a commit hash can't, so get the commit hash for the tag:

```
git ls-remote https://github.com/ggml-org/llama.cpp refs/tags/b13119
```
It prints d2640767401fd480bd939b18209b460b57a648a4  refs/tags/b13119. Copy that hash.

Step 6: Create the script
```mkdir -p scripts && code scripts/build_llamacpp.sh```

    scripts/build_llamacpp.sh
    ls third_party/llama.cpp/build/bin/

Step 6:
Data setup:
```
uv run python -c "from huggingface_hub import hf_hub_download as d; print(d('cy0307/ESGenius','data/ESGenius_w_ref_1136q.csv',repo_type='dataset',revision='5fefe34feb69bf7fa5a9ad2cf1195c9cef7e0654',cache_dir='data/raw'))"
```
Write Dataprogram:
```code src/esg_llm/data.py```

Run it:
```
uv run --frozen --extra gpu python -m esg_llm.data
```



















---
Leave `smoke.yaml` as it is. It already says `precision: bf16` and `quantization: null`, which means plain LoRA with no 4-bit. The trainer moves the model to the GPU by itself.

### The dtype of every piece

| Component | dtype | Trainable? | Size | Why |
|---|---|---|---|---|
| **Base model weights** (all 290 tensors: embeddings, attention, MLP, norms, lm_head) | **bf16** | No, frozen | 494,032,768 params ≈ 0.99 GB | `precision: bf16` → loaded with `dtype=torch.bfloat16`. With `quantization: null`, no 4-bit happens. |
| **LoRA A and B matrices** (`lora_A`, `lora_B` on every linear layer) | **fp32** | **Yes** | 8,798,208 params ≈ 35 MB | See the note below. |
| LoRA gradients | fp32 | — | ≈ 35 MB | A gradient always has the same dtype as its parameter. |
| AdamW optimizer states (2 per LoRA param) | fp32 | — | ≈ 70 MB | They follow the parameter dtype. |
| Base model gradients | none | — | 0 | The base is frozen, so no gradients are stored. That's where LoRA saves memory. |
| Matrix multiplies and activations during forward/backward | bf16 (autocast) | — | depends on batch | `bf16: True` in `SFTConfig` turns on bf16 autocast. |
| Saved adapter (`adapter_model.safetensors`) | **fp32** | — | ≈ 35 MB | I checked the saved file directly. |

**About the LoRA dtype.** You might expect LoRA to be bf16 like the base model, but it isn't. When PEFT creates the adapters, it first gives them the base layer's dtype (bf16). Then PEFT's default `autocast_adapter_dtype=True` **upcasts them to fp32**. I confirmed the result by printing it:
```
('base', torch.bfloat16, requires_grad=False) 494032768
('lora', torch.float32,  requires_grad=True)    8798208
lora_A example: ...layers.0.self_attn.q_proj.lora_A.default.weight  torch.float32
after training: {torch.float32}     saved file: torch.float32
```

**Why this mix is used:**
- The small trainable weights stay in fp32, so tiny updates (learning rate 2e-4) aren't lost to bf16 rounding. bf16 keeps only about 3 significant digits.
- The big frozen base stays in bf16, which halves its memory.
- Autocast runs the heavy matrix multiplies in bf16, which is fast on GPUs with bf16 support.

Your trainable share is 8.8M / 502.8M ≈ **1.75%** of all parameters.

**Will it fit in 4 GB?** The weights, LoRA, gradients and optimizer only take about 1.1 GB. The big cost is activations. With batch 4 × 512 tokens and Qwen's large vocabulary (151,936 words), the output scores alone are several hundred MB. Watch `nvidia-smi` while it runs. If you get out of memory, change one of these in `smoke.yaml`; the effective batch stays 8:
- `per_device_batch_size: 2` and `grad_accum: 4`, or
- `gradient_checkpointing: true`

---

## Merge, convert, quantize, with the dtype at each step

### The commands
```bash
uv run --extra gpu python -m esg_llm.merge --smoke
```
```bash
uv run --extra gpu python -m esg_llm.convert --hf-dir outputs/qwen05b-esg-lora-smoke/merged --name ft
```
```bash
uv run --extra gpu python -m esg_llm.convert --hf-repo Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --name base --quants
```

### What happens to the dtypes

**1. Merge** (`merge.py`, runs on the CPU):
- Loads the base in **bf16**, then loads the **fp32** LoRA.
- `merge_and_unload()` computes `W_new = W + (alpha/r) · B·A` = W + 2 · B·A, and writes the result back into the **bf16** weight.
- So the fp32 LoRA is rounded once to bf16 here. The saved model is **bf16**; I checked that `merged/config.json` says `"dtype": "bfloat16"`.

**2. Convert** (`convert_hf_to_gguf.py --outtype f16`): **bf16 → F16.**
- bf16 and f16 are both 16-bit, but split their bits differently: bf16 has more range, f16 has more precision. Model weights fit within f16's range, so this step is nearly lossless.
- The converter keeps small 1-D tensors (norms, biases) in **F32**.
- Real count in `ft-F16.gguf`: **169 tensors F16** (the weight matrices, including `token_embd`) and **121 tensors F32** (the norm weights, plus the q/k/v biases that Qwen has).

**3. Quantize** (`llama-quantize`):

| File | What's inside (counted from my real files) | Size |
|---|---|---|
| `ft-Q8_0.gguf` | 169 tensors **Q8_0**: blocks of 32 weights, each stored as 8-bit integers plus one f16 scale. The 121 norms and biases stay **F32**. | 506 MiB |
| `ft-Q4_K_M.gguf` | Mixed: **132 Q5_0**, 12 **Q4_K**, 12 **Q6_K**, 13 **Q8_0**, 121 **F32** | 379 MiB |

The Q4_K_M result was a surprise. On this model, Q4_K_M is mostly **Q5_0**, not 4-bit. The "K" quant types work on blocks of 256 numbers, and most of Qwen 0.5B's matrices have rows of 896 numbers, which isn't a multiple of 256. For those, llama.cpp falls back to Q5_0. Only the tensors whose rows fit get Q4_K, or Q6_K for the important ones like some `ffn_down` layers. That's why the file is 379 MiB, not about 4/16 of 948. A bigger model like Mistral-7B, whose sizes are multiples of 256, would really be mostly Q4_K.

---

## The full dtype journey

```
Training:  base bf16 (frozen) + LoRA fp32 (trained), compute bf16 autocast
Adapter:   fp32 safetensors (~35 MB)
Merge:     bf16 + fp32 delta → bf16 merged model (~0.99 GB)
GGUF F16:  matrices F16, norms/biases F32 (948 MiB)
Q8_0:      matrices Q8_0, norms/biases F32 (506 MiB)
Q4_K_M:    mostly Q5_0 (+ Q4_K/Q6_K/Q8_0), norms/biases F32 (379 MiB)
```

On the evidence: I ran the dtype check on the CPU here, because I have no GPU. The dtype choices are made by PEFT and the Trainer in code that doesn't depend on the device, so you'll get the same result on your GPU. The only GPU-specific part is that the bf16 autocast matrix multiplies run on its tensor cores. Your run's time and memory use will be your own numbers.

Next is step 5, benchmarks, in this same smoke-on-your-GPU setup. That includes how to put the model on the GPU with `-ngl`, and what fits in 4 GB.
2. 