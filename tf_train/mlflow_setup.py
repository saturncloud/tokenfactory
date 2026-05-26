"""Conditional MLflow integration. No-op when MLFLOW_TRACKING_URI is unset.

Never raises out — MLflow failures are caught, logged, and silenced. The
training script must continue regardless.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Optional

from .config import Config

log = logging.getLogger(__name__)


class MLflowSession:
    """A small wrapper around an MLflow run. Safe to use whether or not MLflow
    is actually enabled — call methods freely; they no-op if disabled."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.run_id: Optional[str] = None
        self.experiment_id: Optional[str] = None
        self.experiment_name: Optional[str] = None
        self.tracking_uri: Optional[str] = None
        self._mlflow = None  # type: ignore[assignment]

    def start(self, cfg: Config) -> None:
        if not cfg.mlflow.tracking_uri:
            return
        try:
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
            exp = mlflow.set_experiment(cfg.mlflow.experiment_name)
            run_name = cfg.saturn.resource_id or "tf-anonymous"
            mlflow.start_run(run_name=run_name)
            run = mlflow.active_run()
            self._mlflow = mlflow
            self.enabled = True
            self.run_id = run.info.run_id if run else None
            self.experiment_id = getattr(exp, "experiment_id", None)
            self.experiment_name = cfg.mlflow.experiment_name
            self.tracking_uri = cfg.mlflow.tracking_uri

            mlflow.set_tags(
                {
                    "saturn.resource_id": cfg.saturn.resource_id or "",
                    "tf.base_model": cfg.base_model,
                    "tf.training_type": "lora-sft",
                }
            )
            params = asdict(cfg.hyperparameters)
            # MLflow only accepts scalar params; flatten the target-modules list.
            if isinstance(params.get("lora_target_modules"), list):
                params["lora_target_modules"] = ",".join(params["lora_target_modules"])
            elif params.get("lora_target_modules") is None:
                params["lora_target_modules"] = "<family-default>"
            mlflow.log_params(params)
            mlflow.log_param("base_model", cfg.base_model)
        except Exception as e:
            log.warning("MLflow init failed; continuing without MLflow: %s", e)
            self.enabled = False

    def log_artifact(self, path: str) -> None:
        if not self.enabled:
            return
        try:
            self._mlflow.log_artifact(path)  # type: ignore[union-attr]
        except Exception as e:
            log.warning("MLflow log_artifact(%s) failed: %s", path, e)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        if not self.enabled:
            return
        try:
            for k, v in metrics.items():
                try:
                    self._mlflow.log_metric(k, float(v))  # type: ignore[union-attr]
                except (TypeError, ValueError):
                    continue
        except Exception as e:
            log.warning("MLflow log_metrics failed: %s", e)

    def end(self, status: str = "FINISHED") -> None:
        if not self.enabled:
            return
        try:
            self._mlflow.end_run(status=status)  # type: ignore[union-attr]
        except Exception as e:
            log.warning("MLflow end_run failed: %s", e)

    def coordinates(self) -> Optional[dict[str, str]]:
        if not self.enabled or self.run_id is None:
            return None
        out: dict[str, str] = {
            "tracking_uri": self.tracking_uri or "",
            "run_id": self.run_id,
        }
        if self.experiment_id:
            out["experiment_id"] = str(self.experiment_id)
        if self.experiment_name:
            out["experiment_name"] = self.experiment_name
        return out
