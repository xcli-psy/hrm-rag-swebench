from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping

from hrm_rag.schemas import RetrievalResult


class Retriever(ABC):
    """所有文件级Retriever的统一抽象接口。"""

    @abstractmethod
    def retrieve(
        self,
        instance: Mapping[str, Any],
        repo_dir: Path,
    ) -> RetrievalResult:
        """根据SWE-bench instance检索相关代码文件。"""
        raise NotImplementedError
