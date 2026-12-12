**Fine-tuning a 7-billion-parameter model needs a GPU**, so I made one training program that reads a YAML settings file. On my laptop I run it with a small settings file (smoke.yaml) on a tiny model, Qwen2.5-0.5B, to prove every step works. On a GPU machine, the same code runs with mistral7b.yaml. Only the settings file changes. LoRA means the base model stays frozen and you train small add-on matrices called an "adapter". QLoRA is LoRA on a base model squeezed to 4 bits so it fits in GPU memory. 4-bit loading needs CUDA, so the CPU smoke run uses plain LoRA.

## PEFT vs LoRA vs QLoRA, is this a correct comparison? Ans:No

These are three levels of the same idea, not three competing options.

| Term | What it is | In this project |
|---|---|---|
| **PEFT** | *Parameter-Efficient Fine-Tuning.* It is both the general idea (train a small number of extra parameters instead of the whole model) and the name of the Hugging Face library, `peft`, that implements it. | The `peft` library supplies `LoraConfig` and `prepare_model_for_kbit_training`. |
| **LoRA** | One PEFT method. It freezes the base model and adds small trainable matrices (rank `r`) next to the linear layers. | Used in **both** configs. |
| **QLoRA** | LoRA where the **frozen base model is stored in 4-bit**, to save GPU memory. The LoRA matrices themselves stay in bf16/fp16 and are trained normally. | Used when `quantization:` is set. |

So: **QLoRA = LoRA + a 4-bit base**, and **LoRA is one kind of PEFT**.

```yaml
quantization: null          # plain LoRA, no 4-bit
# quantization: {load_in_4bit: true, quant_type: nf4, double_quant: true, compute_dtype: bfloat16}  # means QLoRA
```

Both comments are right. Two small things to add:
- QLoRA needs a CUDA GPU and `bitsandbytes`. That means `--extra gpu`; it won't work on CPU.
- If your GPU reports `is_bf16_supported()` as False, use `compute_dtype: float16` and `precision: fp16`.

## The two calls do different jobs, so you need both

**1. `BitsAndBytesConfig(...)`: how to load the weights.**
It tells `from_pretrained` to convert the linear-layer weights to 4-bit NF4 while it reads them. Afterwards you have a smaller model in memory, but it isn't yet set up to be trained safely.
- `quant_type=nf4` is a 4-bit format designed for the way neural-network weights are distributed.
- `double_quant` also compresses the small scaling numbers that the 4-bit format needs, saving a bit more memory.
- `compute_dtype` is the format the 4-bit weights are temporarily expanded to when the model does its math (bf16 or fp16).

**2. `prepare_model_for_kbit_training(model, ...)`: get the loaded model ready to train.**
It runs after loading and fixes things that quantization alone leaves unsafe:
- **Freezes all base weights**, so only the LoRA matrices added later get trained.
- **Converts the remaining non-quantized parts to fp32**, such as the layer-norm weights. This keeps training numerically stable; in low precision those parts can produce NaN or exploding losses.
- **Makes gradients flow from the input embeddings.** Without this, gradient checkpointing on a frozen model can silently produce no gradients, so the LoRA layers wouldn't learn.
- **Turns on gradient checkpointing** when `use_gradient_checkpointing=True`. This comes from `train.gradient_checkpointing` in your YAML.

Think of it like this: `BitsAndBytesConfig` shrinks the model, and `prepare_model_for_kbit_training` makes the shrunk model safe to train. That's also why the code calls `prepare_model_for_kbit_training` only inside `if q and q.load_in_4bit:`. With plain LoRA, the model is already in normal precision and doesn't need this preparation.