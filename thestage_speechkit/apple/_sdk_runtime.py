"""Shared runtime helpers for driving ``thestage_sdk`` from synchronous Python.

``thestage_sdk`` communicates with the native ``thestage-host`` helper over an
``asyncio`` Unix socket bound to the event loop that started it. Calling SDK
coroutines from multiple temporary ``asyncio.run()`` loops would tear down and
respawn ``thestage-host`` (invalidating loaded model handles), and calling
``asyncio.run()`` inside an active event loop (such as FastAPI/Uvicorn) raises
``RuntimeError``.

``SDKRuntime`` owns one persistent background daemon thread with a dedicated
``asyncio`` event loop for the process lifetime, handles one-time
``thestage_sdk.initialize(...)`` authentication, and normalizes audio inputs.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import os
import threading
from pathlib import Path
from typing import Any, Coroutine, Optional, TypeVar

import numpy as np

T = TypeVar("T")

DEFAULT_WHISPER_MODEL = "TheStageAI/thewhisper-large-v3-turbo"
DEFAULT_VAD_MODEL = "TheStageAI/silero-vad"
DEFAULT_TURN_DETECTOR_MODEL = "TheStageAI/smart-turn-v3"
DEFAULT_STREAMING_ALGORITHM = "THESTAGE_V5_5"

# Map common full language names (accepted by HF Whisper) to ISO 639-1 codes
# expected by TheStage Apple SDK Whisper packs.
_LANGUAGE_NAME_TO_CODE = {
    "arabic": "ar",
    "bulgarian": "bg",
    "bengali": "bn",
    "czech": "cs",
    "danish": "da",
    "german": "de",
    "greek": "el",
    "english": "en",
    "spanish": "es",
    "estonian": "et",
    "finnish": "fi",
    "french": "fr",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "lithuanian": "lt",
    "latvian": "lv",
    "dutch": "nl",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "slovak": "sk",
    "slovenian": "sl",
    "swedish": "sv",
    "ukrainian": "uk",
    "vietnamese": "vi",
}


def import_thestage_sdk() -> Any:
    """Import ``thestage_sdk`` with an actionable installation message."""
    try:
        import thestage_sdk as ts

        return ts
    except ImportError as exc:
        raise ImportError(
            "thestage_sdk is required on macOS (Apple Silicon). "
            "Build and install the wheel from TheStageAI/AppleSDK "
            "(cd AppleSDK/bindings/python && ./scripts/build_wheel.sh && "
            "pip install dist/thestage_sdk-*.whl), then install `.[apple]`."
        ) from exc


def normalize_language(language: Optional[str]) -> str:
    """Normalize a Whisper/HF language argument for ``thestage_sdk``."""
    if language is None:
        return "auto"
    cleaned = str(language).strip().lower()
    if not cleaned or cleaned == "auto":
        return "auto"
    if cleaned.startswith("<|") and cleaned.endswith("|>"):
        cleaned = cleaned[2:-2].strip()
    return _LANGUAGE_NAME_TO_CODE.get(cleaned, cleaned)


def normalize_sdk_device(device: Optional[str]) -> str:
    """Map PyTorch/HF device strings onto ``thestage_sdk`` device names."""
    if not device:
        return "npu"
    cleaned = str(device).strip().lower()
    if cleaned in ("npu", "ane", "neural_engine"):
        return "npu"
    if cleaned in ("gpu", "mps", "metal"):
        return "gpu"
    if cleaned == "cpu":
        return "cpu"
    return "npu"


_STREAMING_ALGO_ALIASES = {
    "v6": "THESTAGE_V6",
    "thestage_v6": "THESTAGE_V6",
    "v5_5": "THESTAGE_V5_5",
    "v5.5": "THESTAGE_V5_5",
    "thestage_v5_5": "THESTAGE_V5_5",
    "thestage_v5.5": "THESTAGE_V5_5",
    "v5": "THESTAGE_V5",
    "thestage_v5": "THESTAGE_V5",
    "naive": "NAIVE",
}


def normalize_streaming_algorithm(algorithm: Optional[str]) -> Optional[str]:
    """Normalize shorthand algorithm names (e.g. 'v6', 'v5.5') to SDK wire names."""
    if algorithm is None:
        return None
    cleaned = str(algorithm).strip()
    if not cleaned or cleaned.lower() in ("none", "default", "pack"):
        return None
    return _STREAMING_ALGO_ALIASES.get(cleaned.lower(), cleaned.upper())


def format_word_text(text: str) -> str:
    """Format an SDK word token to match TheWhisper's leading-space convention."""
    if not text:
        return ""
    if text.startswith((" ", "-")):
        return text
    return " " + text


def resolve_api_token(
    api_token: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> str:
    """Resolve TheStage API token from explicit arg, environment, or CLI config."""
    if api_token and api_token.strip():
        return api_token.strip()

    for env_key in ("THESTAGE_API_TOKEN", "TS_API_TOKEN", "THESTAGE_AUTH_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()

    cfg_file = config_path or (Path.home() / ".thestage" / "config.json")
    if cfg_file.exists():
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                main_section = data.get("main")
                if isinstance(main_section, dict):
                    tok = main_section.get("thestage_auth_token") or main_section.get(
                        "access_token"
                    )
                    if isinstance(tok, str) and tok.strip():
                        return tok.strip()
                for key in ("thestage_auth_token", "access_token", "api_token"):
                    tok = data.get(key)
                    if isinstance(tok, str) and tok.strip():
                        return tok.strip()
        except (OSError, ValueError, TypeError):
            pass

    raise ValueError(
        "TheStage API token not found. Provide `api_token=...`, set the "
        "`THESTAGE_API_TOKEN` environment variable, or configure the CLI via "
        "`thestage config set -t <YOUR_API_TOKEN>`."
    )


def resolve_hf_token(hf_token: Optional[str] = None) -> Optional[str]:
    """Resolve an optional Hugging Face token for gated repositories."""
    if hf_token and hf_token.strip():
        return hf_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    return None


def resample_linear_1d(
    audio: np.ndarray, orig_sr: int, target_sr: int = 16_000
) -> np.ndarray:
    """Resample 1-D float32 audio to ``target_sr``."""
    if orig_sr == target_sr or len(audio) == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    try:
        from librosa import resample as librosa_resample

        out = librosa_resample(
            audio.astype(np.float32, copy=False),
            orig_sr=orig_sr,
            target_sr=target_sr,
        )
        return np.ascontiguousarray(out, dtype=np.float32)
    except ImportError:
        n_out = int(round(len(audio) * float(target_sr) / float(orig_sr)))
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        src_x = np.arange(len(audio), dtype=np.float64)
        dst_x = np.linspace(0.0, max(0, len(audio) - 1), n_out, dtype=np.float64)
        return np.interp(dst_x, src_x, audio).astype(np.float32)


def array_to_mono_float32(array: Any) -> np.ndarray:
    """Convert a 1-D or 2-D waveform (NumPy array or tensor-like) to mono float32."""
    if hasattr(array, "detach") and hasattr(array, "cpu"):
        arr = array.detach().cpu().numpy()
    else:
        arr = np.asarray(array)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        arr = arr.astype(np.float32) / (scale if scale > 0 else 32768.0)
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim == 2:
        # Handle both (channels, samples) and (samples, channels).
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


class SDKRuntime:
    """Process-wide persistent asyncio loop and initializer for ``thestage_sdk``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._pid: Optional[int] = None
        self._init_lock: Optional[asyncio.Lock] = None
        self._initialized: bool = False
        self._atexit_registered: bool = False

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        pid = os.getpid()
        with self._lock:
            if (
                self._loop is not None
                and not self._loop.is_closed()
                and self._thread is not None
                and self._thread.is_alive()
                and self._pid == pid
            ):
                return self._loop

            ready = threading.Event()
            holder: dict[str, asyncio.AbstractEventLoop] = {}

            def _loop_worker() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                holder["loop"] = loop
                ready.set()
                loop.run_forever()
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.close()

            thread = threading.Thread(
                target=_loop_worker,
                name="thestage-sdk-loop",
                daemon=True,
            )
            thread.start()
            ready.wait()

            self._loop = holder["loop"]
            self._thread = thread
            self._pid = pid
            self._init_lock = None
            self._initialized = False

            if not self._atexit_registered:
                atexit.register(self.shutdown)
                self._atexit_registered = True

            return self._loop

    def submit(self, coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
        """Schedule ``coro`` on the persistent SDK event loop."""
        loop = self._ensure_loop()
        return asyncio.run_coroutine_threadsafe(coro, loop)

    def run(
        self, coro: Coroutine[Any, Any, T], timeout: Optional[float] = None
    ) -> T:
        """Run ``coro`` on the persistent SDK event loop and block for its result."""
        if threading.current_thread() is self._thread:
            raise RuntimeError(
                "SDKRuntime.run() cannot be called from inside the SDK loop thread"
            )
        future = self.submit(coro)
        return future.result(timeout=timeout)

    async def ensure_initialized_async(
        self,
        api_token: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> Any:
        """Ensure ``thestage_sdk.initialize`` has succeeded on this loop."""
        ts = import_thestage_sdk()
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if not self._initialized:
                resolved_token = resolve_api_token(api_token)
                resolved_hf = resolve_hf_token(hf_token)
                await ts.initialize(api_token=resolved_token, hf_token=resolved_hf)
                self._initialized = True
        return ts

    def ensure_initialized(
        self,
        api_token: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> Any:
        """Synchronously ensure ``thestage_sdk`` is initialized."""
        return self.run(
            self.ensure_initialized_async(api_token=api_token, hf_token=hf_token)
        )

    async def prepare_audio_16k_async(
        self,
        inputs: Any,
        target_sr: int = 16_000,
    ) -> np.ndarray:
        """Decode or convert arbitrary audio inputs into 16 kHz mono float32."""
        ts = import_thestage_sdk()

        if isinstance(inputs, (str, Path)):
            path = Path(inputs)
            ext = path.suffix.lstrip(".").lower() or None
            data = path.read_bytes()
            samples = await ts.decode_audio(data, sample_rate=target_sr, format=ext)
            return np.ascontiguousarray(samples, dtype=np.float32)

        if isinstance(inputs, (bytes, bytearray, memoryview)):
            samples = await ts.decode_audio(bytes(inputs), sample_rate=target_sr)
            return np.ascontiguousarray(samples, dtype=np.float32)

        if isinstance(inputs, dict):
            if "array" in inputs or "raw" in inputs:
                raw = inputs.get("array") if "array" in inputs else inputs.get("raw")
                sr = int(inputs.get("sampling_rate", target_sr))
                mono = array_to_mono_float32(raw)
                return resample_linear_1d(mono, orig_sr=sr, target_sr=target_sr)
            if "path" in inputs and inputs["path"] is not None:
                return await self.prepare_audio_16k_async(
                    inputs["path"], target_sr=target_sr
                )
            raise ValueError(
                "Unsupported audio dict input: expected 'array', 'raw', or 'path'."
            )

        return array_to_mono_float32(inputs)

    def shutdown(self) -> None:
        """Stop the background SDK event loop and host process on exit."""
        with self._lock:
            loop, self._loop = self._loop, None
            thread, self._thread = self._thread, None
            self._initialized = False
            self._init_lock = None

        try:
            import thestage_sdk as ts

            ts._host.close()
        except Exception:
            pass

        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if (
            thread is not None
            and thread.is_alive()
            and threading.current_thread() is not thread
        ):
            thread.join(timeout=2.0)


_RUNTIME: Optional[SDKRuntime] = None
_RUNTIME_LOCK = threading.Lock()


def get_sdk_runtime() -> SDKRuntime:
    """Return the process-wide ``SDKRuntime`` singleton."""
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = SDKRuntime()
    return _RUNTIME
