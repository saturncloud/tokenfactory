from __future__ import annotations

# Default Mistral [INST] template, used only when the tokenizer ships without one
# (older Mistral-7B-v0.1). Newer Mistral tokenizers include their own template.
_MISTRAL_INST_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + message['content'] + eos_token }}"
    "{% elif message['role'] == 'system' %}"
    "{{ '<<SYS>>\\n' + message['content'] + '\\n<</SYS>>\\n\\n' }}"
    "{% endif %}"
    "{% endfor %}"
)


class MistralHandler:
    name = "mistral"

    def matches(self, base_model_id: str) -> bool:
        lower = base_model_id.lower()
        return "mistralai/" in lower or lower.startswith("mistral")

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
        # Mistral-7B-v0.1 has no chat_template; supply [INST] format.
        if getattr(tokenizer, "chat_template", None) is None:
            tokenizer.chat_template = _MISTRAL_INST_TEMPLATE
