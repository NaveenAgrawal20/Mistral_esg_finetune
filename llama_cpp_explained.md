
# Llama.cpp (GGUF)

## Merge > Convert > Quantize

### 1. Merge (Load (in): Base (bf16) + LORA (fp32))
```
uv run --extra gpu python -m esg_llm.merge --smoke
```

### 2. Convert & Quantize

**Write the convert and quantize code**
This uses the llama.cpp you built in step 1. The tools involved:

- third_party/llama.cpp/convert_hf_to_gguf.py: a Python script that converts a Hugging Face folder to GGUF. It's the reason the versions were pinned in step 1.
- third_party/llama.cpp/build/bin/llama-quantize: the C++ tool that shrinks the GGUF.

---
**First, try it by hand once, so you can see what the code automates:**

    mkdir -p models/gguf

    # base (optional: Benchmark)
    /home/naveen/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775

    uv run --extra gpu python third_party/llama.cpp/convert_hf_to_gguf.py outputs/qwen05b-esg-lora-smoke/merged --outtype f16 --outfile models/gguf/ft-F16.gguf

    third_party/llama.cpp/build/bin/llama-quantize models/gguf/ft-F16.gguf models/gguf/ft-Q8_0.gguf Q8_0

    third_party/llama.cpp/build/bin/llama-quantize models/gguf/ft-F16.gguf models/gguf/ft-Q4_K_M.gguf Q4_K_M


Write src/esg_llm/convert.py (in the repo). It wraps those commands and adds checks plus a record 

Test out:
```
Option 1: run llama-cli as a chat
third_party/llama.cpp/build/bin/llama-cli -m models/gguf/ft-Q8_0.gguf -p "Which framework recommends climate-related financial disclosures? Options: A. TCFD B. GHG Protocol C. SASB D. CDP" -n 32

# or
<!-- Option 2: use llama-server, which you already built. This is also how step 5 and the RAG agent talk to the model. Start the server in one terminal: -->


third_party/llama.cpp/build/bin/llama-server -m models/gguf/ft-Q8_0.gguf --port 8080
```
