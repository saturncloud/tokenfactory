import pytest

from tf_train.errors import ConfigError
from tf_train.families import (
    GenericHandler,
    Llama3Handler,
    MistralHandler,
    QwenHandler,
    resolve_family,
)


class _FakeTokenizer:
    def __init__(self, *, pad_token_id=None, eos_token_id=2, eos_token="</s>", chat_template=None):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.eos_token = eos_token
        self.pad_token = None
        self.padding_side = None
        self.chat_template = chat_template


@pytest.mark.parametrize(
    "model_id, expected",
    [
        ("meta-llama/Llama-3.1-8B", "llama3"),
        ("meta-llama/llama3.1-8b-instruct", "llama3"),
        ("mistralai/Mistral-7B-Instruct-v0.2", "mistral"),
        ("mistralai/Mistral-7B-v0.1", "mistral"),
        ("Qwen/Qwen2.5-7B", "qwen"),
        ("Qwen/Qwen2-7B-Instruct", "qwen"),
        ("google/gemma-2-9b", "generic"),
        ("unknown-publisher/some-model", "generic"),
    ],
)
def test_resolve_family(model_id, expected):
    assert resolve_family(model_id).name == expected


def test_llama3_defaults():
    h = Llama3Handler()
    assert h.default_dtype() == "bfloat16"
    assert h.default_attn_implementation() == "flash_attention_2"
    assert "q_proj" in h.default_lora_target_modules()
    assert "down_proj" in h.default_lora_target_modules()


def test_llama3_sets_pad_token_when_missing():
    h = Llama3Handler()
    tok = _FakeTokenizer(pad_token_id=None, eos_token="<|eot_id|>")
    h.configure_tokenizer(tok)
    assert tok.pad_token == "<|eot_id|>"
    assert tok.padding_side == "right"


def test_llama3_leaves_chat_template_alone():
    h = Llama3Handler()
    tok = _FakeTokenizer(chat_template="ship-template")
    h.configure_chat_template(tok)
    assert tok.chat_template == "ship-template"


def test_mistral_supplies_template_when_missing():
    h = MistralHandler()
    tok = _FakeTokenizer(chat_template=None)
    h.configure_chat_template(tok)
    assert tok.chat_template is not None
    assert "[INST]" in tok.chat_template


def test_mistral_does_not_overwrite_existing_template():
    h = MistralHandler()
    tok = _FakeTokenizer(chat_template="existing-template")
    h.configure_chat_template(tok)
    assert tok.chat_template == "existing-template"


def test_qwen_rejects_qwen1():
    with pytest.raises(ConfigError):
        QwenHandler.reject_qwen1("Qwen/Qwen-7B")


def test_qwen_accepts_qwen2():
    QwenHandler.reject_qwen1("Qwen/Qwen2-7B")  # no raise
    QwenHandler.reject_qwen1("Qwen/Qwen2.5-7B")  # no raise


def test_generic_has_all_linear_targets():
    h = GenericHandler()
    assert h.default_lora_target_modules() == ["all-linear"]
    assert h.default_attn_implementation() == "sdpa"
