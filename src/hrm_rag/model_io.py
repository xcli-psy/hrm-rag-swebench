from __future__ import annotations

from typing import Any


def build_chat_messages(
    prompt: str,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """
    将项目内部的普通 prompt 转换成 chat-model messages。

    ContextBuilder 负责生成 prompt 正文；
    本模块只负责添加模型 chat template 所需要的角色结构。
    """
    if not isinstance(prompt, str):
        raise TypeError(
            f"prompt must be str, got {type(prompt)!r}"
        )

    if not prompt.strip():
        raise ValueError("prompt must not be empty.")

    messages: list[dict[str, str]] = []

    if system_prompt is not None:
        if not isinstance(system_prompt, str):
            raise TypeError(
                "system_prompt must be str or None."
            )

        if system_prompt.strip():
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

    messages.append({
        "role": "user",
        "content": prompt,
    })

    return messages


def encode_chat_prompt(
    tokenizer: Any,
    prompt: str,
    system_prompt: str | None = None,
    return_tensors: str | None = None,
) -> Any:
    """
    使用模型 tokenizer 自己的 chat template 编码 prompt。

    add_generation_prompt=True 会在输入结尾加入 assistant
    generation header，使 token 计数与真正推理保持一致。
    """
    messages = build_chat_messages(
        prompt=prompt,
        system_prompt=system_prompt,
    )

    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors=return_tensors,
    )
