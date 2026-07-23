from __future__ import annotations

import hashlib
import time
import traceback
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hrm_rag.model_io import encode_chat_prompt
from hrm_rag.model_runners.base import ModelRunner
from hrm_rag.schemas import ModelRunResult


class TransformersCausalLMRunner(ModelRunner):
    """
    Hugging Face causal language model 的通用单卡推理实现。

    当前首先用于 Qwen2.5-Coder-1.5B-Instruct 的 pipeline
    smoke test，但该类本身不与 Qwen 绑定。
    """

    SUPPORTED_DTYPES = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    def __init__(
        self,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        tokenizer_name_or_path: str | None = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_input_tokens: int = 3072,
        max_new_tokens: int = 1024,
        system_prompt: str | None = None,
        trust_remote_code: bool = False,
        run_stage: str = "pipeline_smoke_test",
        artifact_status: str = "non_final",
        model_role: str = "pipeline_sample_model",
        eligible_for_final_experiment: bool = False,
        formal_cot_baseline_selected: bool = False,
    ) -> None:
        if not model_name_or_path:
            raise ValueError(
                "model_name_or_path must not be empty."
            )

        if dtype not in self.SUPPORTED_DTYPES:
            raise ValueError(
                f"Unsupported dtype={dtype!r}. "
                f"Supported values: "
                f"{sorted(self.SUPPORTED_DTYPES)}"
            )

        if max_input_tokens <= 0:
            raise ValueError(
                "max_input_tokens must be positive."
            )

        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive."
            )

        if not device.startswith("cuda"):
            raise ValueError(
                "The first implementation currently expects "
                "a CUDA device."
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available in the current "
                "PyTorch environment."
            )

        self.model_name_or_path = model_name_or_path
        self.revision = revision
        self.tokenizer_name_or_path = (
            tokenizer_name_or_path
            or model_name_or_path
        )

        self.device = device
        self.dtype_name = dtype
        self.torch_dtype = self.SUPPORTED_DTYPES[dtype]

        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt
        self.trust_remote_code = trust_remote_code

        self.run_stage = run_stage
        self.artifact_status = artifact_status
        self.model_role = model_role
        self.eligible_for_final_experiment = (
            eligible_for_final_experiment
        )
        self.formal_cot_baseline_selected = (
            formal_cot_baseline_selected
        )

        # 延迟加载，便于先完成接口和单元检查，
        # 也避免仅 import 模块时立即下载模型。
        self._tokenizer: Any | None = None
        self._model: Any | None = None

        self._resolved_model_revision: str | None = None
        self._resolved_tokenizer_revision: str | None = None

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _package_version(package: str) -> str | None:
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    def _load(self) -> None:
        if (
            self._tokenizer is not None
            and self._model is not None
        ):
            return

        tokenizer_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
        }

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            "dtype": self.torch_dtype,
        }

        if self.revision is not None:
            tokenizer_kwargs["revision"] = self.revision
            model_kwargs["revision"] = self.revision

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name_or_path,
            **tokenizer_kwargs,
        )

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            **model_kwargs,
        )

        self._model.to(self.device)
        self._model.eval()

        tokenizer_init_kwargs = getattr(
            self._tokenizer,
            "init_kwargs",
            {},
        )

        if self.revision is not None:
            # run script 应传入已经解析的不可变 commit SHA。
            self._resolved_tokenizer_revision = self.revision
            self._resolved_model_revision = self.revision
        else:
            self._resolved_tokenizer_revision = (
                tokenizer_init_kwargs.get("_commit_hash")
            )

            model_config = getattr(
                self._model,
                "config",
                None,
            )

            self._resolved_model_revision = getattr(
                model_config,
                "_commit_hash",
                None,
            )

            if self._resolved_model_revision is None:
                self._resolved_model_revision = (
                    self._resolved_tokenizer_revision
                )

    def _prepare_inputs(
        self,
        prompt: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._tokenizer is None:
            raise RuntimeError(
                "Tokenizer has not been loaded."
            )

        encoded = encode_chat_prompt(
            tokenizer=self._tokenizer,
            prompt=prompt,
            system_prompt=self.system_prompt,
            return_tensors="pt",
        )

        if isinstance(encoded, torch.Tensor):
            input_ids = encoded
            attention_mask = torch.ones_like(input_ids)

        elif isinstance(encoded, Mapping):
            if "input_ids" not in encoded:
                raise RuntimeError(
                    "Tokenizer output does not contain "
                    "input_ids."
                )

            input_ids = encoded["input_ids"]

            attention_mask = encoded.get(
                "attention_mask",
                torch.ones_like(input_ids),
            )

        else:
            input_ids = torch.tensor(
                [encoded],
                dtype=torch.long,
            )
            attention_mask = torch.ones_like(input_ids)

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        if attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)

        return (
            input_ids.to(self.device),
            attention_mask.to(self.device),
        )

    def _metadata(self) -> dict[str, Any]:
        device_index = torch.device(self.device).index

        if device_index is None:
            device_index = 0

        metadata: dict[str, Any] = {
            "run_stage": self.run_stage,
            "artifact_status": self.artifact_status,
            "model_role": self.model_role,
            "eligible_for_final_experiment": (
                self.eligible_for_final_experiment
            ),
            "formal_cot_baseline_selected": (
                self.formal_cot_baseline_selected
            ),
            "sample_model_only": (
                not self.eligible_for_final_experiment
            ),
            "device": self.device,
            "device_name": torch.cuda.get_device_name(
                device_index
            ),
            "dtype": self.dtype_name,
            "system_prompt": self.system_prompt,
            "chat_template_applied": True,
            "trust_remote_code": self.trust_remote_code,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": (
                self._package_version("transformers")
            ),
            "tokenizers_version": (
                self._package_version("tokenizers")
            ),
            "safetensors_version": (
                self._package_version("safetensors")
            ),
            "huggingface_hub_version": (
                self._package_version("huggingface-hub")
            ),
        }

        if torch.cuda.is_available():
            metadata["peak_gpu_memory_bytes"] = (
                torch.cuda.max_memory_allocated(
                    device_index
                )
            )

        return metadata

    def generate(
        self,
        prompt: str,
        *,
        instance_id: str,
    ) -> ModelRunResult:
        prompt_sha256 = self._sha256(prompt)

        prompt_token_count: int | None = None
        generated_token_count: int | None = None
        latency_seconds: float | None = None

        raw_output = ""
        raw_output_sha256: str | None = None

        generation_config: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
        }

        try:
            self._load()

            if (
                self._tokenizer is None
                or self._model is None
            ):
                raise RuntimeError(
                    "Model or tokenizer failed to load."
                )

            input_ids, attention_mask = (
                self._prepare_inputs(prompt)
            )

            prompt_token_count = int(
                input_ids.shape[-1]
            )

            if (
                prompt_token_count
                > self.max_input_tokens
            ):
                raise ValueError(
                    "Serialized model input exceeds the "
                    "configured input budget: "
                    f"{prompt_token_count} > "
                    f"{self.max_input_tokens}"
                )

            generate_kwargs = dict(
                generation_config
            )

            if self._tokenizer.eos_token_id is not None:
                generate_kwargs["eos_token_id"] = (
                    self._tokenizer.eos_token_id
                )

            pad_token_id = (
                self._tokenizer.pad_token_id
            )

            if pad_token_id is None:
                pad_token_id = (
                    self._tokenizer.eos_token_id
                )

            if pad_token_id is not None:
                generate_kwargs["pad_token_id"] = (
                    pad_token_id
                )

            device_index = torch.device(
                self.device
            ).index

            if device_index is None:
                device_index = 0

            torch.cuda.reset_peak_memory_stats(
                device_index
            )
            torch.cuda.synchronize(device_index)

            started = time.perf_counter()

            with torch.inference_mode():
                output_ids = self._model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **generate_kwargs,
                )

            torch.cuda.synchronize(device_index)
            latency_seconds = (
                time.perf_counter() - started
            )

            new_token_ids = output_ids[
                0,
                prompt_token_count:,
            ]

            generated_token_count = int(
                new_token_ids.shape[-1]
            )

            raw_output = self._tokenizer.decode(
                new_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            # 所有文本 artifact 统一采用 LF。
            raw_output = raw_output.replace(
                "\r\n",
                "\n",
            ).replace(
                "\r",
                "\n",
            )

            raw_output_sha256 = self._sha256(
                raw_output
            )

            return ModelRunResult(
                schema_version="model_run.v1",
                instance_id=instance_id,
                status="success",
                runner_name=(
                    "transformers_causal_lm"
                ),
                model_name_or_path=(
                    self.model_name_or_path
                ),
                requested_revision=self.revision,
                resolved_revision=(
                    self._resolved_model_revision
                ),
                tokenizer_name_or_path=(
                    self.tokenizer_name_or_path
                ),
                tokenizer_revision=(
                    self._resolved_tokenizer_revision
                ),
                prompt_sha256=prompt_sha256,
                prompt_token_count=(
                    prompt_token_count
                ),
                max_input_tokens=(
                    self.max_input_tokens
                ),
                max_new_tokens=self.max_new_tokens,
                generated_token_count=(
                    generated_token_count
                ),
                generation_config=(
                    generation_config
                ),
                raw_output=raw_output,
                raw_output_sha256=(
                    raw_output_sha256
                ),
                latency_seconds=latency_seconds,
                metadata=self._metadata(),
                error=None,
            )

        except Exception as error:
            error_metadata = self._metadata()

            return ModelRunResult(
                schema_version="model_run.v1",
                instance_id=instance_id,
                status="error",
                runner_name=(
                    "transformers_causal_lm"
                ),
                model_name_or_path=(
                    self.model_name_or_path
                ),
                requested_revision=self.revision,
                resolved_revision=(
                    self._resolved_model_revision
                ),
                tokenizer_name_or_path=(
                    self.tokenizer_name_or_path
                ),
                tokenizer_revision=(
                    self._resolved_tokenizer_revision
                ),
                prompt_sha256=prompt_sha256,
                prompt_token_count=(
                    prompt_token_count
                ),
                max_input_tokens=(
                    self.max_input_tokens
                ),
                max_new_tokens=self.max_new_tokens,
                generated_token_count=(
                    generated_token_count
                ),
                generation_config=(
                    generation_config
                ),
                raw_output=raw_output,
                raw_output_sha256=(
                    raw_output_sha256
                ),
                latency_seconds=latency_seconds,
                metadata=error_metadata,
                error={
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
