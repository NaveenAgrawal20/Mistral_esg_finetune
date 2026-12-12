Why split by group_key (ref_doc::ref_page) instead of randomly per question?

Multiple benchmark questions often come from the same report page. A naive random split puts Question 1 from Page 14 in train and Question 2 from Page 14 in test, causing data leakage (the model memorizes page facts during fine-tuning).

How the hash trick works:
1. It hashes "esg-v1:IFRS_S2.pdf::22" with SHA-256 and takes the first 8 hex characters (32 bits, max value 0xFFFFFFFF = 4,294,967,295).
2. Dividing by 0xFFFFFFFF maps every passage deterministically to a float $h \in$ [0.0, 1.0].
3. With defaults (test_frac=0.15, val_frac=0.10):
    
    - $h < 0.15 \rightarrow$ test (~15%)
    - $0.15 \le h < 0.25 \rightarrow$ val (~10%)
    - $h \ge 0.25 \rightarrow$ train (~75%)
4. Because it depends only on seed and group_key, adding or reordering rows elsewhere in the CSV never shifts existing items across splits.

---
Model:
This is the line-by-line explanation of `configs/smoke.yaml`. "Required" means the program refuses to start without it, as defined in `src/esg_llm/config.py`. Every other key has a default there, which I list. Any unknown or misspelled key makes the program stop, because the config classes use `extra="forbid"`.

---

### Top level

**`run_name: qwen05b-esg-lora-smoke`**
- **Required.**
- **What:** the name of this training run.
- **Why:** it is how you tell runs apart in MLflow and in `train_summary.json`.
- **How:** it is passed to MLflow `start_run(run_name=…)` and to `SFTConfig(run_name=…)`. Choose any readable name: model, task, method.

---

### `model:` (which model to train and how to load it)

**`name: Qwen/Qwen2.5-0.5B-Instruct`**
- **Required.**
- **What:** the Hugging Face repo ID of the base model.
- **Why:** 0.5B is small enough to train on CPU or a 4 GB GPU. "Instruct" means it already follows chat instructions.
- **How:** used by `AutoTokenizer.from_pretrained(name)` and `AutoModelForCausalLM.from_pretrained(name)`, which download the model on first use.

**`revision: 7ae5576…`**
- **Optional.** The default is `null`, meaning the latest version.
- **What:** the exact commit of the model repo.
- **Why:** reproducibility. The owner can change the repo later, but this hash always gives the same weights.
- **How:** passed as `revision=` when loading. Get it from HF → **Files and versions** → **History**.

**`merge_system_into_user: false`**
- **Optional.** The default is `false`.
- **What:** whether to glue the system message onto the front of the user message.
- **Why:** some chat templates, like Mistral's, have no "system" role and fail if you send one. Qwen supports a system role, so here it is `false`.
- **How:** used in `to_prompt_completion()` when building the prompt.

**`quantization: null`**
- **Optional.** The default is `null`.
- **What:** whether to load the model in 4-bit. `null` means a normal load, which gives plain LoRA. A block like `{load_in_4bit: true, quant_type: nf4, double_quant: true, compute_dtype: bfloat16}` means QLoRA.
- **Why:** 4-bit saves GPU memory but needs CUDA and bitsandbytes. The smoke run must work on CPU too, so it is off here.
- **How:** if set, `build_model()` creates a `BitsAndBytesConfig` and calls `prepare_model_for_kbit_training`.

**`precision: bf16`**
- **Optional.** The default is `bf16`. Allowed values: `bf16`, `fp16`, `fp32`.
- **What:** the number format used for the weights and for training math.
- **Why:** bf16 uses half the memory of fp32 and is stable. Use `fp16` if your GPU reports `is_bf16_supported()` as False (GTX 16xx), and `fp32` only if neither works.
- **How:** sets `dtype=` when loading the model, and `bf16=`/`fp16=` in `SFTConfig`.

---

### `lora:` (the small trainable add-on)

**`r: 16`**
- **Optional.** The default is 16 and it must be greater than 0.
- **What:** the rank, meaning how big the LoRA matrices are.
- **Why:** bigger means more capacity but more memory. 16 is a common middle value; 8 saves memory.
- **How:** passed to `LoraConfig(r=…)`.

**`alpha: 32`**
- **Optional.** The default is 32.
- **What:** the scaling factor. The LoRA update is multiplied by alpha divided by r, here 32/16 = 2.
- **Why:** it controls how strongly LoRA changes the model. alpha = 2×r is the usual rule of thumb.
- **How:** passed as `lora_alpha`.

**`dropout: 0.05`**
- **Optional.** The default is 0.05, and it must be between 0 (included) and 1 (not included).
- **What:** randomly turns off 5% of the LoRA inputs during training.
- **Why:** it helps stop the model from memorising the training set.
- **How:** passed as `lora_dropout`.

**`target_modules: all-linear`**
- **Optional.** The default is `all-linear`. You can also give a list, such as `[q_proj, v_proj]`.
- **What:** which layers get LoRA attached.
- **Why:** attaching to all linear layers (attention and MLP) usually learns best for a small extra cost.
- **How:** passed to `LoraConfig(target_modules=…)`.

---

### `data:` (where the examples come from)

**`dir: data/processed`**
- **Optional.** This is also the default.
- **What:** the folder holding `train.jsonl` and `val.jsonl` from step 2.
- **How:** `load_split()` reads `<dir>/train.jsonl` and `<dir>/val.jsonl`.

**`max_train_examples: null`**
- **Optional.** The default is `null`, which means use all 869.
- **What:** a cap on the number of training examples.
- **Why:** useful for very quick experiments.
- **How:** it applies `ds.select(range(N))`.

**`max_eval_examples: 48`**
- **Optional.** The default is `null`, which means use all 101.
- **What:** how many val questions to evaluate on.
- **Why:** evaluation on CPU is slow, so 48 keeps the smoke run fast. On GPU you can set `null`.

---

### `train:` (how training runs)

**`max_seq_length: 512`**
- **Optional.** The default is 768.
- **What:** the maximum tokens per example. Longer examples are cut.
- **Why:** this is the biggest single factor in memory use. 512 fits the ESG questions and saves memory.
- **How:** passed as `SFTConfig(max_length=…)`.

**`epochs: 1`**
- **Optional.** The default is 1.
- **What:** how many full passes over the training data.
- **How:** passed as `num_train_epochs`. It is ignored when `max_steps` is above 0.

**`max_steps: 60`**
- **Optional.** The default is -1, which means use epochs instead.
- **What:** stop after exactly this many updates.
- **Why:** it caps smoke runtime. 60 steps × 8 examples = 480 examples, about half an epoch.
- **How:** passed as `max_steps`. The command-line `--max-steps 3` overrides it.

**`per_device_batch_size: 4`**
- **Optional.** The default is 4.
- **What:** how many examples go through the model at once.
- **Why:** bigger is faster but uses more memory. On a 4 GB GPU with a larger model, use 1.
- **How:** used for both the train and eval batch sizes.

**`grad_accum: 2`**
- **Optional.** The default is 1.
- **What:** how many batches to add up before one weight update.
- **Why:** it gives an effective batch of 4 × 2 = 8 without needing the memory for 8 at once.
- **How:** passed as `gradient_accumulation_steps`.

**`learning_rate: 2.0e-4`**
- **Optional.** The default is 2e-4.
- **What:** how big each update step is.
- **Why:** 2e-4 is the standard starting value for LoRA. Full fine-tuning uses much smaller rates.

**`lr_scheduler: cosine`**
- **Optional.** The default is `cosine`.
- **What:** how the learning rate changes over time. Cosine decays it smoothly toward 0.
- **Why:** it gives large steps early and fine steps at the end.
- **How:** passed as `lr_scheduler_type`.

**`warmup_ratio: 0.05`**
- **Optional.** The default is 0.03.
- **What:** the first 5% of steps ramp the learning rate up from 0.
- **Why:** it avoids big unstable updates at the start.

**`weight_decay: 0.0`**
- **Optional.** The default is 0.0.
- **What:** a penalty on large weights.
- **Why:** usually left at 0 for LoRA, because dropout already regularises.

**`eval_steps: 30`**
- **Optional.** The default is 25.
- **What:** evaluate on the val set every 30 steps.
- **Why:** you can watch `eval_loss` during training. With 60 steps you get evaluations at steps 30 and 60.
- **How:** used with `eval_strategy="steps"`.

**`logging_steps: 5`**
- **Optional.** The default is 5.
- **What:** record the training loss every 5 steps, in MLflow and in the `loss_history` of the summary file.

**`seed: 42`**
- **Optional.** The default is 42.
- **What:** the random seed for shuffling, dropout and LoRA initialisation.
- **Why:** with the same seed, a rerun gives (nearly) the same result.

**`gradient_checkpointing: false`**
- **Optional.** The default is `false`.
- **What:** recompute activations instead of storing them.
- **Why:** it saves a lot of memory but runs about 30% slower. It isn't needed for 0.5B; turn it on (`true`) for 1.5B on 4 GB.
- **How:** passed to `SFTConfig`, and to `prepare_model_for_kbit_training` when using QLoRA.

---

### Output and tracking

**`output_dir: outputs/qwen05b-esg-lora-smoke`**
- **Required.**
- **What:** where results are written: `adapter/` (the LoRA weights and tokenizer), `train_summary.json`, and `checkpoints/`.
- **Why:** each run gets its own folder, so runs don't overwrite each other. The folder is in `.gitignore`.
- **How:** the command-line `--output-dir` overrides it.

**`mlflow: {tracking_uri: sqlite:///mlflow.db, experiment: esg-llamacpp}`**
- **Optional.** These are also the defaults.
- **What:**
  - `tracking_uri` is where MLflow stores runs: a local SQLite file, `mlflow.db`.
  - `experiment` is the folder name runs are grouped under in the MLflow UI.
- **Why SQLite:** the newer MLflow rejected the old plain-folder store, and a single file is simple.
- **How:** set as the `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME` environment variables before training. View the runs with:
  ```bash
  uvx --from "mlflow==3.18.1" mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```

---

### Minimum valid file

Only three keys are truly required, so this is a valid config. Everything else falls back to the defaults above:
```yaml
run_name: my-run
model: {name: Qwen/Qwen2.5-0.5B-Instruct}
output_dir: outputs/my-run
```