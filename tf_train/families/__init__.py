"""Model family handlers. One handler per supported family + a generic fallback."""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable


@runtime_checkable
class FamilyHandler(Protocol):
    name: str

    def matches(self, base_model_id: str) -> bool: ...
    def default_lora_target_modules(self) -> list[str]: ...
    def default_attn_implementation(self) -> str: ...
    def default_dtype(self) -> str: ...
    def configure_tokenizer(self, tokenizer) -> None: ...
    def configure_chat_template(self, tokenizer) -> None: ...


from .generic import GenericHandler
from .llama3 import Llama3Handler
from .mistral import MistralHandler
from .qwen import QwenHandler

_HANDLERS: list[FamilyHandler] = [Llama3Handler(), MistralHandler(), QwenHandler()]
_GENERIC = GenericHandler()


def resolve_family(base_model_id: str) -> FamilyHandler:
    for h in _HANDLERS:
        if h.matches(base_model_id):
            return h
    return _GENERIC


__all__ = [
    "FamilyHandler",
    "Llama3Handler",
    "MistralHandler",
    "QwenHandler",
    "GenericHandler",
    "resolve_family",
]
