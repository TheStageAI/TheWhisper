"""macOS ASR pipeline backed by ``thestage_sdk`` (TheStage Apple SDK).

Provides a synchronous HuggingFace-compatible ``ASRPipeline`` interface matching
``thestage_speechkit.nvidia.ASRPipeline`` while executing natively on Apple
Silicon via ``thestage-host`` and ``TheStageCore.xcframework``.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ._sdk_runtime import (
    DEFAULT_VAD_MODEL,
    DEFAULT_WHISPER_MODEL,
    format_word_text,
    get_sdk_runtime,
    normalize_language,
    normalize_sdk_device,
)


class ASRPipeline:
    """Whole-recording speech-to-text pipeline on Apple Silicon via ``thestage_sdk``."""

    def __init__(
        self,
        model: str = DEFAULT_WHISPER_MODEL,
        feature_extractor: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        model_size: Optional[str] = "S",
        chunk_length_s: int = 10,
        device: str = "npu",
        torch_dtype: Optional[Any] = None,
        vad: Optional[str] = DEFAULT_VAD_MODEL,
        api_token: Optional[str] = None,
        hf_token: Optional[str] = None,
        model_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("`model` must be a non-empty Hugging Face repo id string.")

        self.model = model
        self.model_size = model_size
        self.chunk_length_s = chunk_length_s
        self.device = normalize_sdk_device(device)
        self.vad = vad
        self.sdk_model_name = model_name or f"{model}#{uuid.uuid4().hex[:8]}"
        self._runtime = get_sdk_runtime()
        self._closed = False

        async def _load() -> Any:
            ts = await self._runtime.ensure_initialized_async(
                api_token=api_token, hf_token=hf_token
            )
            return await ts.ASRPipeline.load(
                self.model,
                model_name=self.sdk_model_name,
                device=self.device,
                vad=self.vad,
            )

        self._sdk_pipeline = self._runtime.run(_load())
        self.sample_rate: int = int(getattr(self._sdk_pipeline, "sample_rate", 16_000))

    def __call__(
        self,
        inputs: Union[str, Path, bytes, np.ndarray, Dict[str, Any], List[Any]],
        return_timestamps: Union[bool, str, None] = False,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        chunk_length_s: Optional[int] = None,
        batch_size: Optional[int] = None,
        language: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        if self._closed:
            raise RuntimeError("ASRPipeline has been closed.")

        gen_kwargs = dict(generate_kwargs or {})
        raw_lang = language if language is not None else gen_kwargs.get("language")
        resolved_lang = normalize_language(raw_lang)
        timestamps_mode = "WORD" if return_timestamps else "NONE"

        if isinstance(inputs, list):
            return [
                self._transcribe_single(
                    item,
                    language=resolved_lang,
                    timestamps_mode=timestamps_mode,
                    include_chunks=bool(return_timestamps),
                )
                for item in inputs
            ]

        return self._transcribe_single(
            inputs,
            language=resolved_lang,
            timestamps_mode=timestamps_mode,
            include_chunks=bool(return_timestamps),
        )

    def _transcribe_single(
        self,
        audio_input: Any,
        language: str,
        timestamps_mode: str,
        include_chunks: bool,
    ) -> Dict[str, Any]:
        async def _infer() -> Any:
            samples = await self._runtime.prepare_audio_16k_async(
                audio_input, target_sr=self.sample_rate
            )
            if len(samples) == 0:
                return None
            return await self._sdk_pipeline.infer(
                samples,
                language=language,
                timestamps=timestamps_mode,
            )

        result = self._runtime.run(_infer())
        if result is None:
            out: Dict[str, Any] = {"text": ""}
            if include_chunks:
                out["chunks"] = []
            return out

        out = {"text": result.text}
        if include_chunks:
            out["chunks"] = [
                {
                    "text": format_word_text(w.text),
                    "timestamp": (float(w.t0), float(w.t1)),
                }
                for w in (result.words or [])
            ]
        return out

    def close(self) -> None:
        """Unload the model from ``thestage-host``."""
        if self._closed:
            return
        self._closed = True

        async def _stop() -> None:
            ts = await self._runtime.ensure_initialized_async()
            await ts.stop_model(self.sdk_model_name)

        try:
            self._runtime.run(_stop())
        except Exception:
            pass
