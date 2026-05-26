"""Token Factory fine-tuning entrypoint.

Invoked as `python -m tf_train`. All inputs come from environment variables
(see DESIGN.md §2). All outputs are written to $TF_OUTPUT_PATH; a callback is
posted to Atlas on completion.

Exit codes:
  0 — success (training completed; callback may or may not have landed)
  1 — training error (dataset, model load, OOM, training step)
  2 — config error (bad/missing env vars, hyperparameter drift on resume)
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import asdict
from typing import Any, Optional

from . import __version__
from .atlas_client import (
    CallbackConfig,
    build_error_payload,
    build_location,
    build_success_payload,
    post_artifact,
)
from .config import (
    Config,
    check_resume_drift,
    load_config,
    read_existing_config_json,
    render_config_json,
    write_config_json,
)
from .errors import (
    ConfigError,
    DatasetError,
    ModelLoadError,
    RegistrationError,
    TrainingError,
)
from .families import resolve_family
from .logging_setup import setup_logging
from .manifest import build_manifest, write_manifest
from .mlflow_setup import MLflowSession
from .resume import find_resume_checkpoint, read_trainer_state

log = logging.getLogger("tf_train")

EXIT_OK = 0
EXIT_TRAINING = 1
EXIT_CONFIG = 2


def _image_tag() -> str:
    return os.environ.get("TF_IMAGE_TAG", f"tf_train@{__version__}")


def _try_failure_callback(
    cfg: Optional[Config],
    err: BaseException,
) -> None:
    """Best-effort error callback. Never raises."""
    if cfg is None or not cfg.saturn.has_token or not cfg.saturn.base_url:
        return
    token = os.environ.get("SATURN_TOKEN", "")
    if not token:
        return
    try:
        payload = build_error_payload(
            saturn_resource_id=cfg.saturn.resource_id,
            base_model=cfg.base_model,
            error_type=type(err).__name__,
            error_message=str(err)[:2000],
            script_version=_image_tag(),
        )
        cb_cfg = CallbackConfig(
            base_url=cfg.saturn.base_url,
            token=token,
            idempotency_key=f"{cfg.saturn.resource_id or 'unknown'}:error",
            max_attempts=2,
            base_backoff_sec=1.0,
        )
        post_artifact(payload, cb_cfg, best_effort=True)
    except Exception as e:
        log.warning("Failure-callback itself failed: %s", e)


def _set_seed(seed: int) -> None:
    try:
        from transformers import set_seed  # type: ignore

        set_seed(seed)
    except Exception:
        # Fall back to stdlib + numpy if available.
        import random as _r

        _r.seed(seed)
        try:
            import numpy as _np  # type: ignore

            _np.random.seed(seed)
        except Exception:
            pass


def _enumerate_saved_checkpoints(output_path) -> list[dict[str, Any]]:
    from .resume import list_checkpoints

    out: list[dict[str, Any]] = []
    for p in list_checkpoints(output_path / "checkpoints"):
        try:
            state = read_trainer_state(p)
        except Exception:
            continue
        out.append(
            {
                "name": p.name,
                "path": f"checkpoints/{p.name}",
                "global_step": state.get("global_step"),
                "epoch": state.get("epoch"),
            }
        )
    return out


def run() -> int:
    # 1. parse + validate
    try:
        cfg = load_config()
    except ConfigError as e:
        # No output dir yet; can't write config.json. Log to stderr only.
        print(f"ConfigError: {e}", file=sys.stderr)
        return EXIT_CONFIG

    # 2. set up logging now that we know the output path
    setup_logging(cfg.output_path)
    log.info("tf_train starting (image=%s)", _image_tag())
    log.info("base_model=%s output=%s", cfg.base_model, cfg.output_path)

    # 3. resolve family early so config.json captures it
    family = resolve_family(cfg.base_model)
    log.info("resolved family: %s", family.name)

    # 4. detect prior attempt + drift
    prior_config = read_existing_config_json(cfg.output_path)
    previous_attempts: list[dict[str, Any]] = []
    if prior_config is not None:
        previous_attempts = list(prior_config.get("previous_attempts", []))
        previous_attempts.append(
            {
                "started_at": prior_config.get("started_at"),
                "image": prior_config.get("saturn", {}).get("image"),
            }
        )

    current_doc = render_config_json(
        cfg,
        model_family=family.name,
        image_tag=_image_tag(),
        previous_attempts=previous_attempts,
    )

    if prior_config is not None:
        diffs = check_resume_drift(prior_config, current_doc)
        if diffs:
            msg = "Hyperparameter drift detected vs. prior attempt: " + "; ".join(diffs)
            log.error(msg)
            try:
                write_config_json(cfg, current_doc)
            except Exception:
                pass
            _try_failure_callback(cfg, ConfigError(msg))
            return EXIT_CONFIG

    # 5. write config.json so it exists even if later steps crash
    write_config_json(cfg, current_doc)
    started_at: str = current_doc["started_at"]

    # 6. seed
    _set_seed(cfg.hyperparameters.seed)

    # 7. detect resume checkpoint
    resume_from = find_resume_checkpoint(cfg.output_path)
    if resume_from is not None:
        log.info("Resuming from checkpoint: %s", resume_from)

    # 8. set up MLflow (no-op if not configured)
    mlflow_session = MLflowSession()
    mlflow_session.start(cfg)

    # 9-12. load dataset, model, lora; train
    try:
        from .datasets import (
            apply_formatter_safely,
            build_formatter,
            discover_jsonl,
            load_hf_dataset,
            resolve_format,
        )
        from .lora import apply_lora
        from .model_loader import load_model_and_tokenizer
        from .trainer import build_sft_trainer, build_training_arguments

        files = discover_jsonl(cfg.dataset_path)
        fmt = resolve_format(cfg.dataset_format, files)
        log.info("Dataset format: %s (from %d files)", fmt, len(files))

        model, tokenizer = load_model_and_tokenizer(cfg, family)
        model = apply_lora(model, cfg, family)
        log.info("Model + LoRA ready")

        # Build dataset *after* tokenizer is loaded so chat template can be applied.
        ds = load_hf_dataset(files, cfg.hyperparameters.eval_split, cfg.hyperparameters.seed)
        formatter = build_formatter(fmt, tokenizer)

        if cfg.hyperparameters.eval_split > 0.0:
            train_ds = apply_formatter_safely(ds["train"], formatter)
            eval_ds = apply_formatter_safely(ds["test"], formatter)
        else:
            train_ds = apply_formatter_safely(ds, formatter)
            eval_ds = None
        log.info(
            "Dataset prepared: train=%d eval=%s",
            len(train_ds),
            (len(eval_ds) if eval_ds is not None else "n/a"),
        )

        training_args = build_training_arguments(cfg, cfg.output_path / "checkpoints")
        trainer = build_sft_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            training_args=training_args,
            max_seq_length=cfg.hyperparameters.max_seq_length,
        )

        train_result = trainer.train(
            resume_from_checkpoint=str(resume_from) if resume_from else None
        )

        # Save the final adapter to checkpoints/checkpoint-<final_step>/.
        final_step = int(trainer.state.global_step)
        final_dir = cfg.output_path / "checkpoints" / f"checkpoint-{final_step}"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

    except (DatasetError, ModelLoadError) as e:
        log.exception("Pre-training failure")
        _try_failure_callback(cfg, e)
        mlflow_session.end(status="FAILED")
        return EXIT_TRAINING
    except (ConfigError,) as e:
        # ConfigError can be raised mid-load too (e.g. Qwen1 rejection).
        log.exception("Config error during load")
        _try_failure_callback(cfg, e)
        mlflow_session.end(status="FAILED")
        return EXIT_CONFIG
    except Exception as e:  # noqa: BLE001 — last-resort failure callback
        wrapped = TrainingError(str(e))
        log.exception("Training failure")
        _try_failure_callback(cfg, wrapped)
        mlflow_session.end(status="FAILED")
        return EXIT_TRAINING

    # 13. collect metrics + build manifest
    metrics: dict[str, float] = {}
    try:
        # train_result.metrics may include train_loss, train_runtime, etc.
        for k, v in getattr(train_result, "metrics", {}).items():
            try:
                metrics[k] = float(v)
            except (TypeError, ValueError):
                continue
    except Exception:
        pass

    if eval_ds is not None:
        try:
            eval_metrics = trainer.evaluate()
            for k, v in eval_metrics.items():
                try:
                    metrics[k] = float(v)
                except (TypeError, ValueError):
                    continue
        except Exception as e:
            log.warning("Final eval failed: %s", e)

    checkpoints_list = _enumerate_saved_checkpoints(cfg.output_path)
    final_path = f"checkpoints/checkpoint-{int(trainer.state.global_step)}"
    for entry in checkpoints_list:
        entry["is_final"] = entry["path"] == final_path

    manifest = build_manifest(
        cfg=cfg,
        model_family=family.name,
        checkpoints=checkpoints_list,
        final_checkpoint=final_path,
        metrics=metrics,
        mlflow_run=mlflow_session.coordinates(),
        started_at=started_at,
        status="ready",
    )
    manifest_path = write_manifest(cfg.output_path, manifest)
    log.info("Wrote manifest: %s", manifest_path)

    # Optional MLflow artifact upload of small text files.
    mlflow_session.log_artifact(str(cfg.output_path / "config.json"))
    mlflow_session.log_artifact(str(manifest_path))
    mlflow_session.log_metrics(metrics)

    # 14. register artifact with Atlas
    if cfg.saturn.has_token and cfg.saturn.base_url and cfg.saturn.resource_id:
        token = os.environ.get("SATURN_TOKEN", "")
        location = build_location(cfg.saturn.output_sf_id, cfg.saturn.output_sf_relpath, final_path)
        payload = build_success_payload(
            saturn_resource_id=cfg.saturn.resource_id,
            location=location,
            base_model=cfg.base_model,
            model_family=family.name,
            global_step=int(trainer.state.global_step),
            epoch=float(trainer.state.epoch or 0.0),
            metrics=metrics,
            hyperparameters=asdict(cfg.hyperparameters),
            mlflow_run=mlflow_session.coordinates(),
            script_version=_image_tag(),
        )
        cb_cfg = CallbackConfig(
            base_url=cfg.saturn.base_url,
            token=token,
            idempotency_key=f"{cfg.saturn.resource_id}:{int(trainer.state.global_step)}",
        )
        try:
            post_artifact(payload, cb_cfg)
        except RegistrationError as e:
            log.warning(
                "Atlas callback failed; bytes are on disk, Atlas will reconcile: %s",
                e,
            )
    else:
        log.info(
            "Atlas callback skipped (missing SATURN_TOKEN / SATURN_BASE_URL / SATURN_RESOURCE_ID)"
        )

    mlflow_session.end(status="FINISHED")
    log.info("tf_train completed successfully")
    return EXIT_OK


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
