## Why there are so many parameters

The training code logs only **5 parameters itself**: `config_file`, `base_model`, `base_revision`, `train_examples` and `eval_examples`. Everything else is logged automatically because of this line in `SFTConfig`:

```python
report_to=["mlflow"],
```

This turns on Hugging Face's built-in `MLflowCallback`. At the start of training it logs:
- the full **model config**: `vocab_size`, `hidden_size`, `num_hidden_layers`, `layer_types`, `rope_theta` and so on, read from the Qwen model's `config.json`;
- **every TrainingArguments/SFTConfig setting**, including all the ones you didn't set (`adam_beta1`, `fsdp`, `hub_strategy`, …), with their default values.

That's noisy, but useful: the run records exactly what settings were in effect. Tokens are masked as `<HUB_TOKEN>`, so no secret leaked. If you want only your own parameters, set `report_to=[]` and log the metrics yourself, though you'd lose the automatic loss curves.

## Metrics: who logs what

**Training metrics**, logged by the callback every `logging_steps` (5). You see the latest value; the chart has all the points.

| Metric | Your value | Meaning |
|---|---|---|
| `loss` | 0.181 | Average training loss over the last logging window (steps 1–5), counted on **answer tokens only** (completion-only loss). Lower is better. |
| `grad_norm` | 0.87 | Size of the gradient, meaning how strongly the weights were pushed. Values that suddenly jump high or show NaN mean training is unstable. Training clips it at 1.0 (`max_grad_norm`). |
| `learning_rate` | 2.93e-5 | The learning rate at that step. It starts at 2e-4 and the cosine schedule has already decayed it, because the run is only 5 steps long. |
| `entropy` | 2.02 | How uncertain the model's next-token predictions are, averaged. Lower means more confident. |
| `num_tokens` | 10,339 | Total tokens processed so far: 5 steps × 8 examples = 40 examples. |
| `mean_token_accuracy` | 0.952 | The share of answer tokens where the model's top guess was the correct token. |
| `epoch` | 0.0459 | How far through the dataset training got: 40 of 869 examples. |

**Evaluation metrics**, logged at each `eval_steps` on the 48 val questions:

| Metric | Value | Meaning |
|---|---|---|
| `eval_loss` | 0.0437 | Loss on the val answers. **This is the key quality number during training**: if it goes up while `loss` goes down, the model is overfitting. |
| `eval_runtime` | 17.9 s | How long the evaluation took. |
| `eval_samples_per_second` | 2.68 | 48 ÷ 17.9 |
| `eval_steps_per_second` | 0.67 | 12 batches ÷ 17.9 |
| `eval_entropy`, `eval_mean_token_accuracy` | 2.09, 0.983 | Same as the training versions, but on val. |
| `eval_num_tokens` | 10,339 | The *training* token counter copied in, not val tokens. You can ignore it. |

**End-of-training summary**, logged once by the callback:

| Metric | Value | Meaning |
|---|---|---|
| `train_runtime` | 89.5 s | Trainer's own timer for the whole training, including the evaluation at step 5. |
| `train_samples_per_second` | 0.447 | 40 examples ÷ 89.5 s |
| `train_steps_per_second` | 0.056 | 5 steps ÷ 89.5 s |
| `total_flos` | 2.5e13 | Estimated total computation (floating-point operations). Useful for comparing runs' compute cost. |
| `train_loss` | 0.181 | Average loss over **all** training steps. |

**Logged by the project's own code** at the end, in `mlflow.log_metrics(...)`:

| Metric | Value | Meaning |
|---|---|---|
| `final_eval_loss` | 0.0437 | From the extra `trainer.evaluate()` after training. It matches `eval_loss` here because the last eval was already at step 5 and the model didn't change after it. |
| `train_seconds` | 88.9 s | Wall-clock time around `trainer.train()`, measured with `time.perf_counter()`. |

## Why eval loss is lower than train loss

- `loss` is averaged over steps 1–5, including the first steps when the model hadn't learned the answer format yet. `eval_loss` was measured *after* step 5.
- Dropout (5%) is active in training and switched off during evaluation.

So with very short runs, lower eval loss than train loss is normal, not a bug.
