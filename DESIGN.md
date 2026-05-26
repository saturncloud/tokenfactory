# Token Factory Fine-Tuning Script — Design

> Scope: the platform-owned training script that runs inside a Token Factory
> fine-tune Job pod. This document covers the script (modules, control flow,
> behavior) and its contracts (env in, files out, Atlas callback). It does
> **not** cover repo layout, image build, CI, or serving. Those are downstream.

---

## 1. What this script is

A single Python entrypoint, invoked by the Job container at pod start, that:

1. Reads hyperparameters from environment variables.
2. Loads a base model (Llama 3 / Mistral / Qwen family) and applies LoRA adapters.
3. Loads a dataset from an NFS-mounted directory.
4. Runs SFT with `trl.SFTTrainer`.
5. Writes config, checkpoints, and a manifest to an NFS-mounted output directory.
6. Posts an artifact-registration callback to Atlas on success (and, best-effort, on failure).
7. Optionally logs to MLflow if `MLFLOW_TRACKING_URI` is set.

LoRA SFT only. No full fine-tunes, no RLHF, no DPO, no multi-GPU (yet).

The script is **the entire product surface** for fine-tuning at runtime —
users never touch it; Atlas never imports it. The only contracts that matter
are env in, files out, callback out.

---

## 2. Inputs: environment variables (the source of truth)

### 2.1 Saturn-injected (read, do not require)

| Var | Use |
|---|---|
| `SATURN_RESOURCE_ID` | The Job's deployment id. Sent as `producer_id` in the callback. |
| `SATURN_TOKEN` | Short-lived JWT. `Authorization: Bearer $SATURN_TOKEN` on Atlas calls. |
| `SATURN_BASE_URL` | Atlas API base, e.g. `https://app.internal.saturnenterprise.io`. |

If `SATURN_RESOURCE_ID` or `SATURN_TOKEN` is missing, the script logs a warning
and continues training; the callback step is skipped. Training itself does not
depend on Atlas being reachable.

### 2.2 Token Factory hyperparameters (required)

| Var | Type | Notes |
|---|---|---|
| `TF_BASE_MODEL` | str | HuggingFace model id, e.g. `meta-llama/Llama-3.1-8B`. |
| `TF_DATASET_PATH` | path | Absolute path in the container for the RO-mounted dataset directory. |
| `TF_OUTPUT_PATH` | path | Absolute path in the container for the RW-mounted output directory. |
| `TF_OUTPUT_SF_ID` | str | SharedFolder row id for the output mount. Used only to compose the `sf:<id>/<path>` location in the callback (see §7). Never used to derive a filesystem path. |
| `TF_OUTPUT_SF_RELPATH` | str | Path within the SharedFolder where this job's output lives (e.g. `jobs/dpl_xyz`). Used only for the callback. Not derived from `TF_OUTPUT_PATH` because attachment paths can be overridden. |
| `TF_LEARNING_RATE` | float | |
| `TF_EPOCHS` | int | |
| `TF_BATCH_SIZE` | int | Per-device train batch size. |
| `TF_LORA_RANK` | int | |
| `TF_LORA_ALPHA` | int | |

### 2.3 Optional / advanced (with defaults)

| Var | Default | Notes |
|---|---|---|
| `TF_LORA_DROPOUT` | `0.05` | |
| `TF_LORA_TARGET_MODULES` | family-default | Comma-separated; if unset, the family handler chooses (see §11). |
| `TF_MAX_SEQ_LENGTH` | `2048` | Truncation length for SFTTrainer. |
| `TF_GRAD_ACCUM_STEPS` | `1` | |
| `TF_WARMUP_RATIO` | `0.03` | |
| `TF_WEIGHT_DECAY` | `0.0` | |
| `TF_LR_SCHEDULER` | `cosine` | |
| `TF_SAVE_STRATEGY` | `epoch` | `epoch` or `steps`. |
| `TF_SAVE_STEPS` | `500` | Only used when `TF_SAVE_STRATEGY=steps`. |
| `TF_EVAL_SPLIT` | `0.0` | If > 0, hold out a fraction for eval. |
| `TF_SEED` | `42` | See §10 on determinism. |
| `TF_DTYPE` | family-default | `bfloat16` on Ampere+, `float16` otherwise. |
| `TF_QUANTIZATION` | `none` | `none` or `4bit` (NF4 via bitsandbytes). |
| `TF_ATTN_IMPLEMENTATION` | `sdpa` | `sdpa`, `flash_attention_2`, or `eager`. |
| `TF_DATASET_FORMAT` | `auto` | `auto`, `conversational`, `instruction`, `text`. |
| `TF_HF_TOKEN` | unset | Forwarded as `HF_TOKEN` for gated models. |
| `MLFLOW_TRACKING_URI` | unset | If set, MLflow logging is enabled. |
| `MLFLOW_EXPERIMENT_NAME` | `token-factory` | |

**Validation:** the script validates env on startup, before loading anything
heavy. Missing required vars → exit 2 with a clear message and no callback.
Type-coercion errors are the same. The validation step writes `config.json`
before it fails, so the operator can see what was attempted.

### 2.4 Hyperparameters are the source of truth

`config.json` on the output mount is a **rendered copy** of the env, written
on startup, for recovery and portability. The script does **not** read it
back as input. Atlas never writes to NFS.

---

## 3. Outputs: NFS layout

```
$TF_OUTPUT_PATH/
  config.json          # rendered hyperparameters + base_model + script version
  checkpoints/
    <step-or-epoch>/   # LoRA adapter files (adapter_config.json, adapter_model.safetensors, tokenizer files)
    ...
  manifest.json        # final artifacts index — written on completion
  training.log         # tee'd stdout/stderr — best-effort, see §3.4
```

### 3.1 `config.json` schema (written at startup)

```json
{
  "schema_version": 1,
  "base_model": "meta-llama/Llama-3.1-8B",
  "model_family": "llama3",
  "training_type": "lora-sft",
  "hyperparameters": {
    "learning_rate": 0.0002,
    "epochs": 3,
    "batch_size": 4,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "max_seq_length": 2048,
    "grad_accum_steps": 1,
    "warmup_ratio": 0.03,
    "weight_decay": 0.0,
    "lr_scheduler": "cosine",
    "save_strategy": "epoch",
    "seed": 42,
    "dtype": "bfloat16",
    "quantization": "none",
    "attn_implementation": "sdpa"
  },
  "dataset": {
    "path": "/mnt/tf-datasets/datasets/abc123",
    "format": "conversational"
  },
  "saturn": {
    "resource_id": "dpl_xyz",
    "image": "ghcr.io/saturncloud/tf-trainer:0.3.1"
  },
  "started_at": "2026-05-26T18:11:04Z"
}
```

This is written **before** any model/dataset loading. If training crashes,
`config.json` still tells the operator exactly what was attempted.

### 3.2 `checkpoints/<step-or-epoch>/` contents

LoRA adapter only (not full merged weights). PEFT's standard layout:

```
adapter_config.json
adapter_model.safetensors
tokenizer.json (or tokenizer.model)
tokenizer_config.json
special_tokens_map.json
training_args.bin
trainer_state.json     # SFTTrainer writes this — needed for resume
```

The subdirectory name follows HF Trainer convention: `checkpoint-<global_step>`.
For epoch-strategy saves, that's still a step number; the manifest carries the
epoch mapping.

We deliberately do **not** merge LoRA into the base weights here. Serving
loads the base + adapter; merging is a downstream decision.

### 3.3 `manifest.json` schema (written on completion)

```json
{
  "schema_version": 1,
  "status": "ready",
  "base_model": "meta-llama/Llama-3.1-8B",
  "model_family": "llama3",
  "training_type": "lora-sft",
  "checkpoints": [
    {
      "name": "checkpoint-1875",
      "path": "checkpoints/checkpoint-1875",
      "global_step": 1875,
      "epoch": 3.0,
      "is_final": true,
      "metrics": {"train_loss": 0.812, "eval_loss": 0.94}
    }
  ],
  "final_checkpoint": "checkpoints/checkpoint-1875",
  "metrics": {
    "train_loss": 0.812,
    "eval_loss": 0.94,
    "total_train_runtime_sec": 5421.3,
    "total_steps": 1875,
    "samples_per_second": 12.4
  },
  "mlflow": {
    "tracking_uri": "https://mlflow.example.com",
    "experiment_id": "5",
    "experiment_name": "token-factory",
    "run_id": "abc123"
  },
  "started_at": "2026-05-26T18:11:04Z",
  "finished_at": "2026-05-26T19:41:25Z"
}
```

The `mlflow` block is omitted if MLflow was disabled.

### 3.4 `training.log`

Best-effort tee of stdout/stderr to a file alongside the other outputs.
Useful for post-mortem when the pod is gone. If teeing fails (e.g. permissions),
the script logs a warning and continues — log capture is not load-bearing.

---

## 4. Control flow

The entrypoint is a thin orchestrator. Each phase has a clear pre/post-condition
and a defined failure behavior (§10).

```
1. parse_and_validate_env()      → typed Config object
2. write_config_json()           → output dir exists, config.json on disk
3. setup_logging()               → stdout + training.log tee
4. setup_mlflow()                → no-op if MLFLOW_TRACKING_URI unset
5. detect_resume_checkpoint()    → returns latest checkpoint dir or None (§9)
6. load_dataset()                → trl-ready Dataset, format detected/declared (§5)
7. load_model_and_tokenizer()    → base model + tokenizer, family handler applied (§11)
8. apply_lora()                  → PEFT-wrapped model
9. build_trainer()               → SFTTrainer with TrainingArguments
10. trainer.train(resume_from)   → the actual training loop
11. trainer.save_model(final_dir) → final adapter saved
12. write_manifest_json()        → manifest.json on disk
13. register_artifact()          → POST to Atlas (best-effort retry, §7)
14. mlflow_end()                 → end run if active
15. exit 0
```

If any step from 1–4 fails, exit 2 (config error). 5–11 → exit 1 with a
best-effort failure callback (§10). 12–13 failures still exit 0 — bytes are
on disk; Atlas's fallback reconciliation can find them.

---

## 5. Module breakdown

Single unified script with per-family handlers in a small registry. Justification:

- The 95% of the code (env parsing, dataset loading, SFTTrainer setup, output
  writing, callback) is identical across families.
- The family-specific bits (chat template, default LoRA target modules,
  tokenizer quirks) are small enough to live as data + a thin handler class.
- One image, one entrypoint, one set of tests. Family-specific scripts would
  triple the surface for no gain.

### 5.1 Modules

| Module | Responsibility |
|---|---|
| `tf_train/__main__.py` | Entrypoint. Orchestrates the steps in §4. |
| `tf_train/config.py` | Env parsing, type coercion, validation. Renders `config.json`. |
| `tf_train/logging_setup.py` | Stdout + `training.log` tee, log levels. |
| `tf_train/datasets.py` | Format detection + loaders for `conversational`, `instruction`, `text`. |
| `tf_train/families/__init__.py` | Registry: `resolve_family(base_model_id) -> FamilyHandler`. |
| `tf_train/families/llama3.py` | Llama 3 handler. |
| `tf_train/families/mistral.py` | Mistral handler. |
| `tf_train/families/qwen.py` | Qwen handler. |
| `tf_train/model_loader.py` | `load_model_and_tokenizer(config, family)` — dtype, quantization, attn impl. |
| `tf_train/lora.py` | `apply_lora(model, family, config) -> PeftModel`. |
| `tf_train/trainer.py` | Builds `SFTTrainer` + `TrainingArguments`. Save strategy, eval, callbacks. |
| `tf_train/resume.py` | Detects latest checkpoint under `$TF_OUTPUT_PATH/checkpoints/`. |
| `tf_train/manifest.py` | Writes `manifest.json` from final trainer state. |
| `tf_train/atlas_client.py` | HTTP client for the callback. Retry/backoff. |
| `tf_train/mlflow_setup.py` | Conditional MLflow init/finish; safe no-op when unset. |
| `tf_train/errors.py` | Typed exceptions: `ConfigError`, `DatasetError`, `ModelLoadError`, `TrainingError`, `RegistrationError`. |

### 5.2 Family handler interface

```python
class FamilyHandler(Protocol):
    name: str                                # "llama3" | "mistral" | "qwen"

    def matches(self, base_model_id: str) -> bool: ...
    def default_lora_target_modules(self) -> list[str]: ...
    def default_attn_implementation(self) -> str: ...
    def default_dtype(self) -> str: ...
    def configure_tokenizer(self, tokenizer) -> None: ...
    def configure_chat_template(self, tokenizer) -> None: ...
```

Family resolution is by model-id prefix/substring, with the user able to override
defaults via env. Unknown families fall back to a generic handler that uses
`attn_implementation=sdpa`, default PEFT target-module inference, and trusts the
tokenizer's own `chat_template` if present.

---

## 6. Dataset format handling

### 6.1 Supported formats (MVP)

| Format | Detection signal | Schema |
|---|---|---|
| `conversational` | First non-empty row has `messages` key | `{"messages": [{"role": "system\|user\|assistant", "content": str}, ...]}` |
| `instruction` | First row has `prompt`+`completion`, or `instruction`(+`input`)+`output` | Both Alpaca and prompt/completion variants. |
| `text` | First row has `text` key only | Raw text, no template applied. |

Pretokenized is **not** supported in MVP — call it out as out-of-scope (§14).

### 6.2 Discovery and loading

`$TF_DATASET_PATH` is a directory. The script:

1. Globs `*.jsonl` (recursively). Ignores `manifest.json` and hidden files.
2. If no `.jsonl` files found → `DatasetError`, exit 1.
3. Reads the first non-empty line of the first file to detect format
   (unless `TF_DATASET_FORMAT` is explicitly set).
4. Loads all `.jsonl` files into a single HuggingFace `Dataset` via
   `datasets.load_dataset("json", data_files=[...])`.
5. Applies the appropriate formatter for SFTTrainer:
   - `conversational` → `tokenizer.apply_chat_template(messages, tokenize=False)`.
   - `instruction` → a family-aware template that wraps prompt/completion
     (the family handler can override; default is the chat template applied to
     a synthesized two-turn message list).
   - `text` → passed through.
6. If `TF_EVAL_SPLIT > 0`, deterministic split using `TF_SEED`.

### 6.3 Validation strategy

- **Fail fast on structural errors**: format detection failure, missing required
  keys on the first row, empty dataset.
- **Skip-with-warning on per-row errors**: a row that fails template application
  is logged and dropped, up to a configurable threshold (default: 1% of rows).
  Exceeding the threshold → `DatasetError`.
- **No deep schema validation**: we don't validate every row's keys. SFTTrainer
  and the tokenizer surface row-level errors naturally.

This matches the platform principle that dataset format is opaque to Atlas —
the script is the only place that knows what `.jsonl` shape means, and it
should be permissive about row-level quirks while strict about file-level structure.

### 6.4 Error behavior on malformed input

| Failure | Behavior |
|---|---|
| `$TF_DATASET_PATH` missing | `DatasetError`, exit 1, best-effort failure callback. |
| No `.jsonl` files | Same. |
| Unparseable JSON on first read | Same. |
| `TF_DATASET_FORMAT` set but inconsistent with rows | Same. |
| > 1% rows fail template application | Same. |
| Empty dataset after filtering | Same. |

---

## 7. Atlas callback contract

This is the proposed wire format. The Atlas-side `checkpoint-registration` PR
implements against this. Where this proposal is debatable, it's flagged.

### 7.1 Endpoint

`POST {SATURN_BASE_URL}/api/artifacts`

**Headers:**

```
Authorization: Bearer <SATURN_TOKEN>
Content-Type: application/json
Idempotency-Key: <SATURN_RESOURCE_ID>:<global_step>
```

The `Idempotency-Key` makes retries safe: Atlas dedupes by this key.
The producer_id+step pair is a natural unique key per checkpoint.

### 7.2 Request body — success

```json
{
  "name": "ft-<SATURN_RESOURCE_ID>",
  "kind": "checkpoint",
  "location": "sf:<shared_folder_id>/jobs/<job-id>/checkpoints/checkpoint-1875",
  "producer_id": "dpl_xyz",
  "status": "ready",
  "metadata": {
    "base_model": "meta-llama/Llama-3.1-8B",
    "model_family": "llama3",
    "training_type": "lora-sft",
    "global_step": 1875,
    "epoch": 3.0,
    "is_final": true,
    "metrics": {
      "train_loss": 0.812,
      "eval_loss": 0.94,
      "total_train_runtime_sec": 5421.3
    },
    "hyperparameters": { ... echoes config.json.hyperparameters ... },
    "mlflow": {
      "tracking_uri": "https://mlflow.example.com",
      "experiment_id": "5",
      "run_id": "abc123"
    },
    "script_version": "0.3.1"
  }
}
```

Notes on field choices:

- **`location` is sent as a string, not assembled by Atlas.** The script knows
  its output path; Atlas knows the shared-folder id (it created the attachment).
  The script needs Atlas to tell it the `sf:<id>` prefix somehow — see §7.5.
- **`name`** is a default; Atlas may override or rename. The script doesn't care.
- **`metadata.mlflow`** is omitted when MLflow is disabled.
- **`metadata.hyperparameters`** is included verbatim so the artifact record is
  self-describing without needing to fetch `config.json` from NFS.

### 7.3 Request body — failure (best-effort)

On unrecoverable training failure, the script attempts a single callback:

```json
{
  "name": "ft-<SATURN_RESOURCE_ID>",
  "kind": "checkpoint",
  "location": null,
  "producer_id": "dpl_xyz",
  "status": "error",
  "metadata": {
    "base_model": "meta-llama/Llama-3.1-8B",
    "error": {
      "type": "DatasetError",
      "message": "No .jsonl files found under $TF_DATASET_PATH"
    },
    "script_version": "0.3.1"
  }
}
```

**Recommendation to Atlas:** accept `status=error` with `location=null` as a
valid creation payload, so the UI can surface a useful error message instead
of just "the pod exited." Atlas's existing fallback (mark artifact as `error`
on pod exit without callback) remains the safety net.

### 7.4 Retry policy

- Connection/5xx errors: retry with exponential backoff, base 1s, factor 2,
  jitter, max 5 attempts, total cap ~60s.
- 4xx errors: do not retry. Log the response body and exit 1.
- Final failure to register on the success path: **exit 0 anyway**. Bytes are
  on disk, the manifest is on disk, Atlas's reconciliation can pick it up.
  Failing the job because the callback didn't land would be the wrong UX.
- Failure callback on the error path: 2 attempts, ~5s total. Best-effort.
  We don't want to compound a training failure with a 60-second retry storm.

### 7.5 How the script composes the `location` string

The filesystem path and the wire-format `location` are deliberately decoupled.
The script gets *both* from Atlas at job creation:

- `TF_OUTPUT_PATH` — absolute path in the container, e.g.
  `/home/jovyan/shared/__token-factory__/tf-jobs-<org-id>/jobs/dpl_xyz/`.
  The script writes here. Saturn's normal mount convention is
  `/home/jovyan/shared/<owner>/<name>`, but attachment paths are overrideable
  on the deployment, so the script must not assume any convention.
- `TF_OUTPUT_SF_ID` — the SharedFolder row id (immutable, the primary key of
  the `SharedFolder` table in Atlas's DB).
- `TF_OUTPUT_SF_RELPATH` — the relative path within that SharedFolder where
  this job's output lives, e.g. `jobs/dpl_xyz`.

The script composes the callback `location` as:

```python
location = f"sf:{TF_OUTPUT_SF_ID}/{TF_OUTPUT_SF_RELPATH}/checkpoints/checkpoint-{step}"
```

The script never derives `TF_OUTPUT_SF_RELPATH` by stripping a prefix from
`TF_OUTPUT_PATH` — that would silently break the day someone overrides the
attachment path on a job. Atlas owns both strings at job-creation time and
hands them to the script as separate env vars.

We use ids (not human-readable `<owner>/<name>` pairs) in the wire format
because names are mutable and ids are not. Every other internal Saturn API
uses ids; the artifact `location` is no exception. Human-readable identifiers
belong in the UI presentation layer, never in stored pointer strings.

### 7.6 Per-checkpoint vs end-of-run

MVP: **one callback at the end of training**, registering the final checkpoint.
Intermediate checkpoints are written to disk but not registered.

Rationale: registering every intermediate checkpoint multiplies artifact-table
rows for outputs the user almost never wants. The final adapter is what gets
served. If a user wants to roll back to an earlier epoch, the bytes are still
on disk and the manifest indexes them — Atlas can lazily register them later.

The `Idempotency-Key` design and the body schema both already support multi-
callback per-checkpoint registration if we change our mind. Note this as a
future flag.

---

## 8. MLflow integration

### 8.1 Behavior

- If `MLFLOW_TRACKING_URI` is unset → MLflow is fully disabled. No imports
  fail. (`mlflow` is in the image regardless; the conditional is on the env var,
  not on whether the package is installed.)
- If set:
  - `mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)`.
  - `mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)`.
  - Start a run with `run_name = SATURN_RESOURCE_ID` for traceability.
  - Tag the run with `saturn.resource_id`, `tf.base_model`, `tf.model_family`,
    `tf.training_type=lora-sft`.
  - Use `mlflow.transformers.autolog()` for params + metrics + final model info.
    Capture `run_id` and `experiment_id` immediately so they're available for
    the manifest/callback even if `autolog` partly fails later.

### 8.2 What gets logged

- **Params**: all hyperparameters from §2 (everything in `config.json.hyperparameters`),
  plus `base_model`, `model_family`, `dataset_format`.
- **Metrics**: per-step train loss, per-epoch eval loss (if eval split), final
  metrics from `trainer_state`.
- **Artifacts**: deliberately **not** the model weights — NFS already holds them
  and we don't want a second copy on MLflow's artifact store. We do log
  `config.json` and `manifest.json` as small text artifacts on the run.

### 8.3 Failure modes

If MLflow init or any logging call raises, the script catches it, logs a
warning, disables further MLflow calls for the rest of the run, and continues
training. MLflow is never load-bearing.

`run_id`/`experiment_id` end up in both `manifest.json` and the artifact
metadata so the UI can deep-link without re-querying MLflow.

---

## 9. Resumability

Saturn retries intermittent jobs. The script must be safe to re-invoke.

### 9.1 Detection

On startup, after writing `config.json` (which is overwritten — see §9.4):

```
candidates = sorted(glob("$TF_OUTPUT_PATH/checkpoints/checkpoint-*"),
                    key=lambda p: int(p.name.split("-")[-1]))
if candidates and (candidates[-1] / "trainer_state.json").exists():
    resume_from = candidates[-1]
```

If a valid checkpoint exists, pass `resume_from_checkpoint=resume_from` to
`trainer.train()`. SFTTrainer/Trainer handles dataloader state, optimizer state,
and step counter from there.

### 9.2 Safety checks before resuming

- Read `trainer_state.json` from the candidate checkpoint. If `global_step >=
  expected_total_steps` (computed from epochs × dataset size / batch), the
  prior run actually finished — proceed straight to `save_model` + manifest +
  callback as if we'd just trained. This handles the case where training
  succeeded but the manifest/callback didn't land.
- If the candidate checkpoint exists but is corrupt (missing files, JSON
  errors), log a warning, move it aside to `checkpoints/_failed_<name>/`, and
  fall back to the next-most-recent. If none remain, start from scratch.

### 9.3 Hyperparameter drift on resume

If `config.json` already exists from a prior attempt and the current env
differs in a way that would invalidate the resume (different base model,
different LoRA rank, different max_seq_length), the script:

- Logs the diff.
- Refuses to resume; exits 1 with `ConfigError`.

This is intentional: silently resuming with mismatched hyperparameters
produces broken adapters. The operator's fix is to clear `$TF_OUTPUT_PATH`
or create a new job.

### 9.4 `config.json` on resume

Overwrite `config.json` with the current attempt's data, but add a
`previous_attempts` array preserving prior `started_at` timestamps and the
detected resume checkpoint. Keeps the file self-describing without growing
unboundedly.

---

## 10. Failure modes

| Failure | Exit | Failure callback | Notes |
|---|---|---|---|
| Missing required env var | 2 | No (SATURN_TOKEN may be missing) | Config file may or may not have been written. |
| `TF_DATASET_PATH` invalid / empty | 1 | Yes | `error.type = "DatasetError"` |
| Malformed dataset rows over threshold | 1 | Yes | Same. |
| Base model download fails (network / 401 / 404) | 1 | Yes | `error.type = "ModelLoadError"`. Surface HF error message. |
| OOM during model load | 1 | Yes | Distinguish from training OOM via traceback. Recommend lower batch / quantization in the error message. |
| OOM during training | 1 | Yes | Same; partial checkpoint may exist. |
| MLflow unreachable | 0 | N/A | Logged, training continues. |
| Atlas callback fails (success path) | 0 | N/A | Fallback reconciliation on Atlas side. |
| Atlas callback fails (error path) | 1 | N/A | Pod exits; Atlas's "pod exited without callback" fallback marks artifact as error. |
| Pod killed (SIGTERM, preemption) | 137/143 | No (no time) | On restart, resumes from latest checkpoint (§9). |

### 10.1 Recommended Atlas fallback contract

Two things from Atlas to make this robust:

1. **On pod exit without a callback**: Atlas marks the artifact (if it created
   a `pending` row at job creation) as `status=error` with a generic
   "training did not complete" message. This is the safety net.
2. **`status=error` callbacks are accepted**: as proposed in §7.3, so we can
   carry a useful error message into the UI when the script does have a chance
   to call back.

These two together give the best UX: most failures get a specific error
message via callback; the rest get a generic error via fallback.

---

## 11. Per-family quirks

### 11.1 Llama 3 (`meta-llama/Llama-3.*`)

- **Chat template**: ships in the tokenizer; use as-is. Don't override.
- **Special tokens**: `<|begin_of_text|>`, `<|eot_id|>`. SFTTrainer + chat
  template handle these correctly.
- **Pad token**: not set by default. Set `tokenizer.pad_token = tokenizer.eos_token`
  and `model.config.pad_token_id = tokenizer.eos_token_id`. Use right-padding
  for training.
- **LoRA target modules (default)**: `["q_proj", "k_proj", "v_proj", "o_proj",
  "gate_proj", "up_proj", "down_proj"]`. (All linear projections.)
- **Attention impl**: `flash_attention_2` if available (it is, see image deps),
  else `sdpa`.
- **Dtype**: `bfloat16` (Llama 3 is bf16-native).

### 11.2 Mistral (`mistralai/Mistral-*`, `mistralai/Mixtral-*` — note Mixtral is out of MVP scope)

- **Chat template**: ships in newer Mistral tokenizers (`Mistral-7B-Instruct-v0.2+`).
  For base `Mistral-7B-v0.1` (no template), the family handler sets a default
  chat template explicitly — Mistral's `[INST]...[/INST]` format.
- **Special tokens**: `<s>`, `</s>`, `[INST]`, `[/INST]`.
- **Pad token**: same fix as Llama (set to EOS).
- **LoRA target modules (default)**: same set as Llama 3 — Mistral uses the
  same projection naming.
- **Attention impl**: `flash_attention_2` preferred. Mistral supports SWA;
  leave that to model config defaults, do not override.
- **Dtype**: `bfloat16`.

### 11.3 Qwen (`Qwen/Qwen2-*`, `Qwen/Qwen2.5-*`)

- **Chat template**: ships in tokenizer (ChatML-style). Use as-is.
- **Special tokens**: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`.
- **Pad token**: Qwen ships with `<|endoftext|>` as pad. Verify in handler;
  fall back to setting pad=eos if missing.
- **LoRA target modules (default)**: `["q_proj", "k_proj", "v_proj", "o_proj",
  "gate_proj", "up_proj", "down_proj"]`. Same naming as Llama/Mistral.
- **Attention impl**: `flash_attention_2` preferred.
- **Dtype**: `bfloat16`.
- **`trust_remote_code`**: Qwen2/2.5 no longer requires this — do not enable.
  If a user passes a Qwen1 model, fail with a clear error: Qwen1 needs
  `trust_remote_code=True` and we're not enabling that by default.

### 11.4 Unknown family (fallback)

If `resolve_family()` doesn't match, use a generic handler:

- Trust the tokenizer's `chat_template` if present.
- If absent and dataset is `conversational`, fail with `ConfigError` —
  we can't pick a template blindly.
- Default LoRA targets: PEFT's auto-detection (`target_modules="all-linear"`).
- `attn_implementation=sdpa`, `dtype=bfloat16` if GPU is Ampere+ else `float16`.

---

## 12. Determinism / seeding

- Default seed `42`, override via `TF_SEED`.
- `transformers.set_seed(seed)` covers Python `random`, NumPy, PyTorch CPU+CUDA.
- We do **not** force `torch.use_deterministic_algorithms(True)`. The
  throughput cost is large and bit-exact determinism isn't a Token Factory
  promise. Seeding gives "approximately reproducible" which is what users
  actually expect.
- `trainer_state.json` captures the RNG state on resume, so resumed runs
  pick up where they left off.

---

## 13. Testing strategy

Three tiers. This doc doesn't write the tests — it describes the shape.

### 13.1 Unit tests

- `config.py`: env parsing — every required var, every optional var, every
  type-coercion error path. Includes the resume hyperparameter-drift check.
- `datasets.py`: format detection on small fixtures; template application;
  per-row-failure threshold behavior.
- `families/*`: family resolution by model id; default-target-modules for each
  family; tokenizer configuration produces the expected special tokens.
- `manifest.py`: schema serialization, round-trip with `config.json`.
- `atlas_client.py`: retry logic with a mocked HTTP transport; idempotency
  header is set; 4xx vs 5xx handling.
- `resume.py`: detection across a synthetic checkpoint tree, including the
  corrupt-checkpoint quarantine.

### 13.2 Smoke test (CPU, tiny model)

A single end-to-end run using a tiny model (e.g. `sshleifer/tiny-gpt2` or a
purpose-built 1-layer model) on a 50-row conversational dataset. CPU-only,
runs in a CI job in under a minute. Verifies:

- `config.json` is written.
- A checkpoint dir appears under `checkpoints/`.
- `manifest.json` is written.
- Atlas client is exercised against a mock server (asserts payload shape).
- MLflow client is exercised against `file:///tmp/mlruns` (asserts run id
  capture).

This isn't a real model — it's a contract test against the script's pipeline.
Family handlers are exercised via stubs.

### 13.3 Integration test (GPU, real small model)

Manually-triggered (or scheduled) job that runs the actual script in the
actual image against `meta-llama/Llama-3.2-1B` (or smallest available per
family) on a 1k-row dataset, single GPU. Verifies real training proceeds,
real LoRA weights are saved, real Atlas callback lands. Once per family per
image-rev.

Not in CI by default — needs a GPU runner and HF token. Document the command.

---

## 14. Explicitly out of scope

- **Full fine-tunes.** LoRA only.
- **DPO, RLHF, ORPO, or any non-SFT training regime.**
- **Multi-GPU / multi-node.** Single-GPU only. Code is written so that
  switching to `accelerate launch` later is feasible but not delivered.
- **Pretokenized datasets.** `.jsonl` text/conversational/instruction only.
- **Datasets not in `.jsonl`.** No parquet, no CSV, no arrow.
- **Custom chat templates from user input.** Family handlers' defaults plus
  the tokenizer's own template are the entire surface.
- **Merging LoRA into base weights.** Output is the adapter; serving merges
  on load if needed.
- **Per-checkpoint artifact registration.** End-of-run only for MVP.
- **Quantization other than 4-bit NF4.** No GPTQ/AWQ/int8.
- **Model families other than Llama 3 / Mistral / Qwen.** Generic fallback
  exists for robustness, but unsupported families are unsupported.
- **Direct upload to object storage / HF Hub.** Output is NFS only.
- **Inference / serving.** Different image, different repo.
- **Dataset ingestion / validation at upload time.** Atlas-side, already shipped.

---

## 15. Open questions for a human

1. **Pending-artifact creation at job start.** Does Atlas create a
   `status=pending` artifact row at job creation (so the failure-fallback
   has a row to update), or only on successful callback? Affects the
   semantics of `status=error` callbacks in §7.3.

2. **HF token forwarding.** `TF_HF_TOKEN` → `HF_TOKEN` is the proposal.
   Confirm this is how gated models (Llama) are intended to be authenticated
   end-to-end (Atlas pulls a secret from somewhere and injects it as an env).

3. **Image identity in `config.json` and callback.** Where does the script
   read its own image tag from? Two options: a build-time-baked
   `tf_train/_version.py`, or an env var `TF_IMAGE_TAG` set by Atlas. The
   former is more honest (it's actually the image), the latter is simpler.
   Leaning toward the former.

4. **MLflow `mlflow.transformers.autolog()` vs explicit logging.** Autolog
   is convenient but its behavior shifts across MLflow versions. The
   alternative is explicit `log_param` / `log_metric` calls from a Trainer
   callback. Defer to implementation; either is fine.

5. **Eval split source.** §2.3 has `TF_EVAL_SPLIT` as a fraction of the
   training dataset. Alternative: a separate `eval.jsonl` file in the
   dataset directory. We could support both — eval file wins if present,
   else fall back to fractional split. Worth confirming with the product
   shape of the dataset UI.

6. **Dataset-side SF id injection (symmetry).** The script doesn't *need*
   `TF_DATASET_SF_ID` / `TF_DATASET_SF_RELPATH` — it only consumes the dataset
   via `TF_DATASET_PATH` and never emits a dataset `location`. Should Atlas
   inject them anyway for debuggability (echoed into `config.json`), or skip
   for cleanliness? Leaning skip.
