from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hrm_rag.schemas import PatchValidationResult


class PatchValidator(ABC):
    """Patch 应用检查的统一接口。"""

    @abstractmethod
    def validate(
        self,
        *,
        context: Mapping[str, Any],
        patch_parse: Mapping[str, Any],
        patch_file: Path,
    ) -> PatchValidationResult:
        raise NotImplementedError
