from __future__ import annotations

from ..errors import ConfigError


class QwenHandler:
    name = "qwen"

    def matches(self, base_model_id: str) -> bool:
        lower = base_model_id.lower()
        return "qwen/" in lower or lower.startswith("qwen")

    def default_lora_target_modules(self) -> list[str]:
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    def default_attn_implementation(self) -> str:
        return "flash_attention_2"

    def default_dtype(self) -> str:
        return "bfloat16"

    def configure_tokenizer(self, tokenizer) -> None:
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    def configure_chat_template(self, tokenizer) -> None:
        # Qwen2 / Qwen2.5 tokenizers ship a ChatML template; do not override.
        return

    @staticmethod
    def reject_qwen1(base_model_id: str) -> None:
        """Raise if the model id looks like Qwen1 (needs trust_remote_code)."""
        lower = base_model_id.lower()
        if lower.startswith("qwen/qwen-") and "qwen2" not in lower and "qwen2.5" not in lower:
            raise ConfigError(
                f"{base_model_id} appears to be Qwen1, which requires trust_remote_code. "
                "Token Factory supports Qwen2 / Qwen2.5 only."
            )
