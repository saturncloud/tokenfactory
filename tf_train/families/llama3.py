from __future__ import annotations


class Llama3Handler:
    name = "llama3"

    def matches(self, base_model_id: str) -> bool:
        lower = base_model_id.lower()
        return "llama-3" in lower or "llama3" in lower

    def default_lora_target_modules(self) -> list[str]:
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    def default_attn_implementation(self) -> str:
        return "flash_attention_2"

    def default_dtype(self) -> str:
        return "bfloat16"

    def configure_tokenizer(self, tokenizer) -> None:
        # Llama 3 ships without a pad token; right-pad with EOS for training.
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    def configure_chat_template(self, tokenizer) -> None:
        # Llama 3 ships its own chat_template; do not override.
        return
