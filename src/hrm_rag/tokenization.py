from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import tiktoken
from transformers import AutoTokenizer

from hrm_rag.hf_utils import resolve_hf_revision
from hrm_rag.model_io import build_chat_messages


class TokenCounter(ABC):
    """模型token计数器的统一接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def count(self, text: str) -> int:
        return len(self.encode(text))


class TikTokenCounter(TokenCounter):
    """基于tiktoken的确定性token计数器。"""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    @property
    def name(self) -> str:
        return self.encoding_name

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(
            text,
            disallowed_special=(),
        )


class HuggingFaceChatTokenCounter(TokenCounter):
    """
    使用 Hugging Face tokenizer 与模型 chat template
    计算实际推理输入 token 数。

    计数范围包括：
    - system/user role control tokens；
    - prompt 正文；
    - assistant generation header。

    当前首先用于 pipeline sample model，不表示正式实验模型
    已经确定。
    """

    def __init__(
        self,
        tokenizer_name_or_path: str,
        *,
        revision: str | None = None,
        system_prompt: str | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        if not tokenizer_name_or_path:
            raise ValueError(
                "tokenizer_name_or_path must not be empty."
            )

        self.tokenizer_name_or_path = (
            tokenizer_name_or_path
        )
        self.requested_revision = revision
        self.system_prompt = system_prompt
        self.trust_remote_code = trust_remote_code

        self.resolved_revision = resolve_hf_revision(
            tokenizer_name_or_path,
            requested_revision=revision,
            allow_patterns=[
                "tokenizer_config.json",
                "tokenizer.json",
                "config.json",
                "*.model",
                "*.jinja",
            ],
        )

        kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
        }

        if self.resolved_revision is not None:
            kwargs["revision"] = self.resolved_revision
        elif revision is not None:
            kwargs["revision"] = revision

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            **kwargs,
        )

        if not getattr(
            self.tokenizer,
            "chat_template",
            None,
        ):
            raise RuntimeError(
                "The selected tokenizer does not define "
                "a chat template."
            )


    @property
    def name(self) -> str:
        return (
            f"hf_chat::{self.tokenizer_name_or_path}"
        )

    @staticmethod
    def _to_flat_token_list(
        encoded: Any,
    ) -> list[int]:
        if isinstance(encoded, Mapping):
            if "input_ids" not in encoded:
                raise RuntimeError(
                    "Tokenizer output does not contain "
                    "input_ids."
                )
            encoded = encoded["input_ids"]

        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()

        if not isinstance(encoded, list):
            raise TypeError(
                "Unsupported tokenizer output type: "
                f"{type(encoded)!r}"
            )

        if encoded and isinstance(encoded[0], list):
            if len(encoded) != 1:
                raise RuntimeError(
                    "Expected a single encoded sequence."
                )
            encoded = encoded[0]

        return [int(token_id) for token_id in encoded]

    def encode(self, text: str) -> list[int]:
        messages = build_chat_messages(
            prompt=text,
            system_prompt=self.system_prompt,
        )

        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors=None,
        )

        return self._to_flat_token_list(encoded)

    def render(self, text: str) -> str:
        """
        返回带 chat control tokens 的可读序列化输入。

        该文本仅用于调试和 artifact 检查；
        真正推理仍直接使用 tokenize=True 的输出。
        """
        messages = build_chat_messages(
            prompt=text,
            system_prompt=self.system_prompt,
        )

        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if not isinstance(rendered, str):
            raise TypeError(
                "Rendered chat template must be str, "
                f"got {type(rendered)!r}"
            )

        return rendered.replace(
            "\r\n",
            "\n",
        ).replace(
            "\r",
            "\n",
        )

