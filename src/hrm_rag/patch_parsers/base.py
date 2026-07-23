from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from hrm_rag.schemas import PatchParseResult


class PatchParser(ABC):
    """
    模型原始输出到 patch artifact 的统一接口。

    PatchParser 只负责提取和结构分析，不负责：
    - 修改 repository；
    - 执行 git apply；
    - 运行测试；
    - 访问 gold patch。
    """

    @abstractmethod
    def parse(
        self,
        raw_output: str,
        *,
        instance_id: str,
        source_model_run: Mapping[str, Any],
    ) -> PatchParseResult:
        raise NotImplementedError
