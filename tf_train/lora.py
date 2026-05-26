"""LoRA adapter application via PEFT."""

from __future__ import annotations

from typing import Any

from .config import Config
from .families import FamilyHandler


def apply_lora(model: Any, cfg: Config, family: FamilyHandler) -> Any:
    from peft import (  # type: ignore
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )

    if cfg.hyperparameters.quantization == "4bit":
        model = prepare_model_for_kbit_training(model)

    targets = cfg.hyperparameters.lora_target_modules or family.default_lora_target_modules()
    # PEFT accepts the string "all-linear" as a sentinel; if our list is just
    # that single sentinel, pass it through unwrapped.
    target_modules: Any
    if targets == ["all-linear"]:
        target_modules = "all-linear"
    else:
        target_modules = targets

    lora_config = LoraConfig(
        r=cfg.hyperparameters.lora_rank,
        lora_alpha=cfg.hyperparameters.lora_alpha,
        lora_dropout=cfg.hyperparameters.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    return get_peft_model(model, lora_config)
