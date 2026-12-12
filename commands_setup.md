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
## Train

After wrting train; run any one
```
uv run --extra gpu python -m esg_llm.train --smoke --max-steps 5 # 5 steps
uv run --extra gpu python -m esg_llm.train --smoke # complete
```
to check experiment run:

    uvx --from "mlflow==3.18.1" mlflow ui --backend-store-uri sqlite:///mlflow.db