from __future__ import annotations


class GenericHandler:
    """Fallback for unknown families. Permissive defaults; relies on the
    tokenizer's own chat_template if present."""

    name = "generic"

    def matches(self, base_model_id: str) -> bool:
        return False  # never selected by resolve_family; returned as fallback

    def default_lora_target_modules(self) -> list[str]:
        # PEFT supports "all-linear" as a target string; the trainer translates this.
        return ["all-linear"]

    def default_attn_implementation(self) -> str:
        return "sdpa"

    def default_dtype(self) -> str:
        return "bfloat16"

    def configure_tokenizer(self, tokenizer) -> None:
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    def configure_chat_template(self, tokenizer) -> None:
        # Trust whatever the tokenizer ships with. If it ships with nothing
        # and the dataset is conversational, datasets.py raises a clear error.
        return
