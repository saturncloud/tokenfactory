"""SFTTrainer assembly and TrainingArguments builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .config import Config


def build_training_arguments(cfg: Config, output_dir: Path):
    from transformers import TrainingArguments  # type: ignore

    hp = cfg.hyperparameters
    args: dict[str, Any] = dict(
        output_dir=str(output_dir),
        num_train_epochs=hp.epochs,
        per_device_train_batch_size=hp.batch_size,
        gradient_accumulation_steps=hp.grad_accum_steps,
        learning_rate=hp.learning_rate,
        warmup_ratio=hp.warmup_ratio,
        weight_decay=hp.weight_decay,
        lr_scheduler_type=hp.lr_scheduler,
        save_strategy=hp.save_strategy,
        save_steps=hp.save_steps if hp.save_strategy == "steps" else None,
        save_total_limit=3,
        logging_steps=10,
        seed=hp.seed,
        bf16=(hp.dtype or "bfloat16") == "bfloat16",
        fp16=(hp.dtype == "float16"),
        report_to=[],  # MLflow is set up separately via env, not via report_to
        gradient_checkpointing=True,
    )

    if hp.eval_split > 0.0:
        args["eval_strategy"] = hp.save_strategy
        if hp.save_strategy == "steps":
            args["eval_steps"] = hp.save_steps

    # TrainingArguments rejects None for some keys depending on save_strategy.
    args = {k: v for k, v in args.items() if v is not None}
    return TrainingArguments(**args)


def build_sft_trainer(
    *,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Optional[Any],
    training_args: Any,
    max_seq_length: int,
):
    """Construct an SFTTrainer over a pre-formatted dataset.

    The dataset is expected to have a 'text' column produced by
    `datasets.apply_formatter_safely`.
    """
    from trl import SFTConfig, SFTTrainer  # type: ignore

    # SFTConfig wraps TrainingArguments with SFT-specific knobs; copy the args.
    sft_config = SFTConfig(
        **{k: v for k, v in training_args.to_dict().items() if not k.startswith("_")},
        max_seq_length=max_seq_length,
        dataset_text_field="text",
        packing=False,
    )

    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
    )
