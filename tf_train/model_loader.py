"""Base model + tokenizer loading. Family-aware defaults for dtype, attention,
and quantization."""

from __future__ import annotations

from typing import Any

from .config import Config
from .errors import ModelLoadError
from .families import FamilyHandler
from .families.qwen import QwenHandler


def _torch_dtype(name: str):
    import torch  # type: ignore

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _quant_config(quantization: str):
    if quantization == "none":
        return None
    if quantization == "4bit":
        import torch  # type: ignore
        from transformers import BitsAndBytesConfig  # type: ignore

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    raise ModelLoadError(f"Unknown quantization: {quantization}")


def load_model_and_tokenizer(cfg: Config, family: FamilyHandler) -> tuple[Any, Any]:
    """Load the base model and tokenizer, applying family-aware configuration."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    # Qwen1 → reject early with a clear error rather than failing on trust_remote_code.
    if isinstance(family, QwenHandler):
        QwenHandler.reject_qwen1(cfg.base_model)

    dtype_name = cfg.hyperparameters.dtype or family.default_dtype()
    attn_impl = cfg.hyperparameters.attn_implementation or family.default_attn_implementation()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.base_model,
            token=cfg.hf_token,
            use_fast=True,
        )
    except Exception as e:
        raise ModelLoadError(f"Failed to load tokenizer for {cfg.base_model}: {e}") from e

    family.configure_tokenizer(tokenizer)
    family.configure_chat_template(tokenizer)

    quant_config = _quant_config(cfg.hyperparameters.quantization)

    model_kwargs: dict[str, Any] = {
        "torch_dtype": _torch_dtype(dtype_name),
        "attn_implementation": attn_impl,
        "token": cfg.hf_token,
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config
    else:
        model_kwargs["device_map"] = "auto"

    try:
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
    except Exception as e:
        raise ModelLoadError(f"Failed to load base model {cfg.base_model}: {e}") from e

    if tokenizer.pad_token_id is not None and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer
