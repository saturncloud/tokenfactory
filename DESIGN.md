# Token Factory in-pod shim — design

This document specifies the pod-side runner only. Atlas-side concerns —
which axolotl features are exposed in the UI, what the renderer emits, how
the AI Studio resource is provisioned — live in `saturn-architecture-docs`
and the saturn backend.

## 1. Scope

A ~300-line Python entrypoint that wraps `axolotl train` and reports the
result to Atlas as an `Artifact` (`kind=checkpoint`).

Out of scope (delegated to axolotl + Atlas's renderer):

- Model family detection, LoRA target modules, attention impl, dtype choice.
- Dataset format detection / chat-template application.
- LoRA / QLoRA / full fine-tune dispatch.
- Multi-GPU / multi-node launching (the pod's *launch command* does this;
  the shim runs once axolotl is already invoked).
- Experiment tracker integration (axolotl handles MLflow / W&B / Comet
  natively from the YAML).
- Resume-from-checkpoint UX (Atlas's renderer sets `lora_model_dir:` to a
  previous run's output; each submission is a fresh resource).

## 2. Inputs

### 2.1 Rendered axolotl YAML

Atlas writes the rendered axolotl config into the container before the pod
starts. The path is `~/axolotl-config.yaml` by default; override via
`TF_AXOLOTL_CONFIG_PATH`.

The shim parses two keys from the YAML at startup:

- `output_dir:` — where axolotl will write its outputs. Required, must be a
  string. The shim mkdir's it if missing and reads its contents after the
  run.
- `base_model:` — echoed into the artifact metadata for downstream consumers.
  Required.

Every other key is opaque to the shim; axolotl validates and consumes them.

### 2.2 Environment variables

Atlas injects these. The Atlas-callback ones are optional from the shim's
perspective — if any are missing the shim runs axolotl normally and skips
the callback (this is for local dev).

| Var | Used for |
|---|---|
| `SATURN_RESOURCE_ID` | `producer.id` on the artifact; idempotency key |
| `SATURN_TOKEN` | Bearer auth for the Atlas API |
| `SATURN_BASE_URL` | Atlas base URL |
| `TF_OUTPUT_SF_ID` | SharedFolder id for the artifact's `location` string |
| `TF_OUTPUT_SF_RELPATH` | Relative path within that SharedFolder |
| `TF_AXOLOTL_CONFIG_PATH` | Config path override |
| `TF_IMAGE_TAG` | Echoed into artifact metadata |

## 3. Outputs

Whatever axolotl writes to `output_dir`. The shim doesn't move, rename, or
post-process any of axolotl's outputs.

The shim additionally writes `<output_dir>/training.log` — a tee of
axolotl's stdout/stderr — for users who want to inspect logs without going
through the k8s logs UI.

On failure, the last ~4KB of `training.log` is captured into the artifact's
`metadata.error.message` so the UI can surface the tail of axolotl's output
inline.

## 4. Atlas callback contract

The shim talks to Atlas via the `saturn_api` SDK. One artifact per Saturn
resource.

### 4.1 Wire flow

Two-call create-then-PATCH (matching `saturn`'s artifact CRUD shape):

1. `POST /api/artifacts` with the typed `ArtifactCreate` body. Server stamps
   `status=pending`.
2. `PATCH /api/artifacts/{id}` with `status=ready` or `status=error`.

Both calls carry an `Idempotency-Key` header:

- Create: `SATURN_RESOURCE_ID`.
- PATCH: `SATURN_RESOURCE_ID:ready` or `SATURN_RESOURCE_ID:error`.

The single resource-id idempotency key means pod restarts (k8s reschedule
mid-training) collide on the create call and the server returns the existing
row id, which the second attempt's PATCH converges to the final terminal
state. Distinct user-initiated re-runs are new AI Studio resources, so they
get distinct keys naturally.

### 4.2 Success body

```python
ArtifactCreate(
    name=f"ft-{SATURN_RESOURCE_ID}",
    kind=ArtifactKind.CHECKPOINT,
    location=f"sf:{TF_OUTPUT_SF_ID}/{TF_OUTPUT_SF_RELPATH}",
    producer={"id": SATURN_RESOURCE_ID, "kind": "deployment"},
    metadata={
        "base_model": <from YAML>,
        "training_type": "lora-sft",
        "global_step": <from trainer_state.json>,
        "epoch": <from trainer_state.json>,
        "is_final": True,
        "metrics": {<latest train + eval entries from log_history>},
        "script_version": <TF_IMAGE_TAG>,
    },
)
```

### 4.3 Failure body

Structurally identical but with `metadata.error = {type, message}` and a
sentinel location (`ArtifactCreate.location` is required by saturn-api's
schema). The PATCH flips status to `error`.

### 4.4 Retry policy

- Create on the success path: 5 attempts, jittered exponential backoff
  (base 1s, factor 2, cap 30s). 4xx is non-retriable.
- Create on the error path: best-effort, 2 attempts.
- PATCH: always best-effort, 2 attempts. If the PATCH fails the row stays
  `pending` and Atlas's job reconciler converges it from pod state.
- Final failure to register a success: exit 0 anyway. The bytes are on disk
  and Atlas reconciles. Failing the job over a callback hiccup is the wrong
  UX.

### 4.5 Hard failures

Pod killed / OOM / evicted / `kubectl delete pod` → no callback fires.
Atlas's existing job/pod reconciler observes the terminal pod state and
converges the artifact row to `error`. The shim does nothing special.

## 5. Success criteria

The shim treats a run as successful iff:

1. `axolotl train` exits 0.
2. `<output_dir>/trainer_state.json` exists and parses as JSON.
3. At least one of `adapter_model.safetensors`, `model.safetensors`, or
   `adapter_model.bin` exists in `output_dir`.

Any of those failing → error path, exit 1.

## 6. Exit codes

| Code | Meaning |
|---|---|
| 0 | Success — artifact registered (or callback skipped due to missing env). |
| 1 | Training error — axolotl failed, or outputs were incomplete. Best-effort error artifact registered. |
| 2 | Config error — missing env var, missing/invalid YAML. |

## 7. Module layout

```
saturn_tokenfactory/
  __init__.py          # version
  __main__.py          # the shim — argument parsing, axolotl launch, artifact callback
  atlas_client.py      # async saturn_api wrapper, sync-friendly
  errors.py            # ConfigError / TrainingError / RegistrationError
  logging_setup.py     # stdout logger for the shim itself
```

Tests live in `tests/`:

- `test_shim.py` — end-to-end coverage with `subprocess.Popen` and the
  callback functions mocked.
- `test_atlas_client.py` — `ArtifactsApi` mocked; covers the create-then-PATCH
  flow, retry policy, and best-effort error semantics.
