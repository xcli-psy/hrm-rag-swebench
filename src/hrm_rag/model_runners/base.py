from __future__ import annotations

from abc import ABC, abstractmethod

from hrm_rag.schemas import ModelRunResult


class ModelRunner(ABC):
    """
    所有生成模型必须实现的统一接口。

    ModelRunner 只负责：
    - 接收已经构造好的 prompt；
    - 执行模型推理；
    - 保存原始生成结果与运行元数据。

    ModelRunner 不负责：
    - 提取 unified diff；
    - 应用 patch；
    - 执行测试；
    - 访问 gold patch 或测试答案。
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        instance_id: str,
    ) -> ModelRunResult:
        """对一个 SWE-bench instance 执行一次生成。"""
        raise NotImplementedError
