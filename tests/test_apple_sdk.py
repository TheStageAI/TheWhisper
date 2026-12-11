"""Unit and E2E tests for the Apple SDK (`thestage_sdk`) integration."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest

from thestage_speechkit.apple import _sdk_runtime
from thestage_speechkit.apple.apple_streaming import AppleSDKStreamingSession
from thestage_speechkit.apple.asr_pipeline import ASRPipeline
from thestage_speechkit.streaming import StreamingPipeline


# ---------------------------------------------------------------------------
# Fake `thestage_sdk` module for fast deterministic unit tests
# ---------------------------------------------------------------------------
@dataclass
class _FakeWord:
    text: str
    t0: float
    t1: float
    is_final: bool = True
    speaker_id: Optional[str] = None
    confidence: Optional[float] = None


@dataclass
class _FakeASRResult:
    text: str
    words: List[_FakeWord]
    language: Optional[str] = "en"


@dataclass
class _FakeTurn:
    turn_order: int
    committed: str
    hypothesis: str
    end_of_turn: bool
    words: List[_FakeWord]
    transcript: str = ""
    utterance: str = ""
    turn_is_formatted: bool = True
    language: Optional[str] = "en"
    speakers: List[Any] = field(default_factory=list)


@dataclass
class _FakeTSAudioConfig:
    source: str = "microphone"
    aec: Optional[str] = None


@dataclass
class _FakeASRStreamingConfig:
    algorithm: Optional[str] = None


@dataclass
class _FakeTSAgentConfig:
    stt: str = "TheStageAI/thewhisper-large-v3-turbo"
    vad: str = "TheStageAI/silero-vad"
    turn_detector: Optional[str] = None
    language: str = "auto"
    timestamps: str = "WORD"
    turn_end_mode: Optional[str] = None
    turn_eot_threshold: Optional[float] = None
    turn_pause_trigger_ms: Optional[int] = None
    asr_streaming_config: _FakeASRStreamingConfig = field(
        default_factory=_FakeASRStreamingConfig
    )
    speakers: Optional[Any] = None
    audio: _FakeTSAudioConfig = field(default_factory=_FakeTSAudioConfig)


class _FakeSDKASRPipeline:
    sample_rate = 16_000

    def __init__(self, engines_path: str, model_name: str, device: str, vad: Any):
        self.engines_path = engines_path
        self.model_name = model_name
        self.device = device
        self.vad = vad
        self.calls: List[dict] = []

    @classmethod
    async def load(
        cls,
        engines_path: str,
        model_name: Optional[str] = None,
        device: str = "npu",
        vad: Optional[str] = "TheStageAI/silero-vad",
    ) -> "_FakeSDKASRPipeline":
        pipe = cls(engines_path, model_name or engines_path, device, vad)
        _FAKE_STATE["loaded_pipelines"][pipe.model_name] = pipe
        _FAKE_STATE["loop_ids"].add(id(asyncio.get_running_loop()))
        return pipe

    async def infer(
        self, audio: np.ndarray, language: str = "auto", timestamps: str = "WORD"
    ) -> _FakeASRResult:
        _FAKE_STATE["loop_ids"].add(id(asyncio.get_running_loop()))
        self.calls.append(
            {
                "samples": len(audio),
                "dtype": str(audio.dtype),
                "language": language,
                "timestamps": timestamps,
            }
        )
        words = (
            [
                _FakeWord("Hello,", 0.10, 0.45),
                _FakeWord("world!", 0.50, 0.90),
            ]
            if timestamps == "WORD"
            else []
        )
        return _FakeASRResult(text="Hello, world!", words=words, language=language)


class _FakeSDKASREngine:
    def __init__(self, config: _FakeTSAgentConfig):
        self.config = config
        self.started = False
        self.stopped = False
        self.closed = False
        self.pushed_samples = 0
        self._queue: asyncio.Queue = asyncio.Queue()
        self._step = 0
        _FAKE_STATE["engines"].append(self)

    @classmethod
    async def create(cls, config: _FakeTSAgentConfig) -> "_FakeSDKASREngine":
        _FAKE_STATE["loop_ids"].add(id(asyncio.get_running_loop()))
        return cls(config)

    async def turns(self):
        q = self._queue

        async def _gen():
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item

        return _gen()

    async def start(self) -> None:
        self.started = True

    async def push(self, audio: np.ndarray, sample_rate: int = 16_000) -> None:
        self.pushed_samples += len(audio)
        self._step += 1
        if self._step == 1:
            # Step 1: hypothesis only
            await self._queue.put(
                _FakeTurn(
                    turn_order=0,
                    committed="",
                    hypothesis="The weather",
                    end_of_turn=False,
                    words=[
                        _FakeWord("The", 0.10, 0.25, is_final=False),
                        _FakeWord("weather", 0.26, 0.55, is_final=False),
                    ],
                )
            )
        elif self._step == 2:
            # Step 2: first two words lock, third is live hypothesis
            await self._queue.put(
                _FakeTurn(
                    turn_order=0,
                    committed="The weather",
                    hypothesis="is sunny.",
                    end_of_turn=False,
                    words=[
                        _FakeWord("The", 0.10, 0.25, is_final=True),
                        _FakeWord("weather", 0.26, 0.55, is_final=True),
                        _FakeWord("is", 0.60, 0.75, is_final=False),
                        _FakeWord("sunny.", 0.76, 1.10, is_final=False),
                    ],
                )
            )
        elif self._step == 3:
            # Step 3: Turn 0 ends, then Turn 1 starts carrying Turn 0's finals at head
            await self._queue.put(
                _FakeTurn(
                    turn_order=0,
                    committed="The weather is sunny.",
                    hypothesis="",
                    end_of_turn=True,
                    transcript="The weather is sunny.",
                    words=[
                        _FakeWord("The", 0.10, 0.25, is_final=True),
                        _FakeWord("weather", 0.26, 0.55, is_final=True),
                        _FakeWord("is", 0.60, 0.75, is_final=True),
                        _FakeWord("sunny.", 0.76, 1.10, is_final=True),
                    ],
                )
            )
            await self._queue.put(
                _FakeTurn(
                    turn_order=1,
                    committed="The weather is sunny. Nice",
                    hypothesis="day",
                    end_of_turn=False,
                    words=[
                        _FakeWord("The", 0.10, 0.25, is_final=True),
                        _FakeWord("weather", 0.26, 0.55, is_final=True),
                        _FakeWord("is", 0.60, 0.75, is_final=True),
                        _FakeWord("sunny.", 0.76, 1.10, is_final=True),
                        _FakeWord("Nice", 2.00, 2.30, is_final=True),
                        _FakeWord("day", 2.35, 2.65, is_final=False),
                    ],
                )
            )
        await asyncio.sleep(0.01)

    async def stop(self) -> None:
        if not self.stopped:
            self.stopped = True
            if self._step >= 3:
                await self._queue.put(
                    _FakeTurn(
                        turn_order=1,
                        committed="The weather is sunny. Nice day.",
                        hypothesis="",
                        end_of_turn=True,
                        transcript="The weather is sunny. Nice day.",
                        words=[
                            _FakeWord("The", 0.10, 0.25, is_final=True),
                            _FakeWord("weather", 0.26, 0.55, is_final=True),
                            _FakeWord("is", 0.60, 0.75, is_final=True),
                            _FakeWord("sunny.", 0.76, 1.10, is_final=True),
                            _FakeWord("Nice", 2.00, 2.30, is_final=True),
                            _FakeWord("day.", 2.35, 2.65, is_final=True),
                        ],
                    )
                )
            await self._queue.put(None)

    async def close(self) -> None:
        self.closed = True


_FAKE_STATE: dict[str, Any] = {}


@pytest.fixture()
def fake_sdk(monkeypatch):
    _FAKE_STATE.clear()
    _FAKE_STATE.update(
        {
            "init_calls": [],
            "loaded_pipelines": {},
            "stopped_models": [],
            "engines": [],
            "loop_ids": set(),
        }
    )

    mod = types.ModuleType("thestage_sdk")

    async def _initialize(api_token: str, hf_token: Optional[str] = None) -> None:
        _FAKE_STATE["loop_ids"].add(id(asyncio.get_running_loop()))
        _FAKE_STATE["init_calls"].append((api_token, hf_token))

    async def _stop_model(model_name: str) -> None:
        _FAKE_STATE["stopped_models"].append(model_name)

    async def _decode_audio(
        data: bytes, sample_rate: int = 16_000, format: Optional[str] = None
    ) -> np.ndarray:
        return np.ones(sample_rate, dtype=np.float32) * 0.1

    mod.initialize = _initialize  # type: ignore[attr-defined]
    mod.stop_model = _stop_model  # type: ignore[attr-defined]
    mod.decode_audio = _decode_audio  # type: ignore[attr-defined]
    mod.ASRPipeline = _FakeSDKASRPipeline  # type: ignore[attr-defined]
    mod.ASREngine = _FakeSDKASREngine  # type: ignore[attr-defined]
    mod.TSAgentConfig = _FakeTSAgentConfig  # type: ignore[attr-defined]
    mod.TSAudioConfig = _FakeTSAudioConfig  # type: ignore[attr-defined]
    mod.ASRStreamingConfig = _FakeASRStreamingConfig  # type: ignore[attr-defined]
    mod._host = types.SimpleNamespace(close=lambda: None)  # type: ignore[attr-defined]

    rt = _sdk_runtime.SDKRuntime()
    monkeypatch.setitem(sys.modules, "thestage_sdk", mod)
    monkeypatch.setattr(_sdk_runtime, "_RUNTIME", rt)
    monkeypatch.setenv("THESTAGE_API_TOKEN", "ts_fake_unit_token")
    yield _FAKE_STATE
    rt.shutdown()


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
def test_token_resolution_priority(monkeypatch, tmp_path):
    for key in ("THESTAGE_API_TOKEN", "TS_API_TOKEN", "THESTAGE_AUTH_TOKEN"):
        monkeypatch.delenv(key, raising=False)

    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"main": {"thestage_auth_token": "from_cli_config"}}),
        encoding="utf-8",
    )

    assert _sdk_runtime.resolve_api_token(config_path=cfg) == "from_cli_config"

    monkeypatch.setenv("TS_API_TOKEN", "from_env")
    assert _sdk_runtime.resolve_api_token(config_path=cfg) == "from_env"

    assert (
        _sdk_runtime.resolve_api_token("explicit_arg", config_path=cfg)
        == "explicit_arg"
    )


def test_batch_asr_pipeline_single_loop_and_formats(fake_sdk, tmp_path):
    pipe = ASRPipeline(
        model="TheStageAI/thewhisper-large-v3-turbo",
        chunk_length_s=10,
        model_size="S",
    )

    # 1) NumPy array without timestamps
    out_plain = pipe(
        np.zeros(16_000, dtype=np.float32),
        generate_kwargs={"language": "english"},
    )
    assert out_plain == {"text": "Hello, world!"}

    # 2) File path with word timestamps
    audio_file = tmp_path / "clip.mp3"
    audio_file.write_bytes(b"fake-mp3-bytes")
    out_words = pipe(str(audio_file), return_timestamps="word")
    assert out_words["text"] == "Hello, world!"
    assert out_words["chunks"] == [
        {"text": " Hello,", "timestamp": (0.10, 0.45)},
        {"text": " world!", "timestamp": (0.50, 0.90)},
    ]

    # 3) Batch list + HF dataset dict input
    out_batch = pipe(
        [
            {"array": np.zeros((2, 8_000), dtype=np.float32), "sampling_rate": 8_000},
            np.zeros(16_000, dtype=np.float32),
        ],
        return_timestamps=True,
    )
    assert isinstance(out_batch, list) and len(out_batch) == 2
    assert out_batch[0]["chunks"][0]["text"] == " Hello,"

    # 4) Safe inside a running asyncio loop (simulating FastAPI/Uvicorn endpoint)
    async def _inside_fastapi():
        return pipe(np.zeros(16_000, dtype=np.float32))

    assert asyncio.run(_inside_fastapi()) == {"text": "Hello, world!"}

    # Initialized once, and every SDK coroutine ran on the single persistent loop
    assert len(fake_sdk["init_calls"]) == 1
    assert len(fake_sdk["loop_ids"]) == 1

    pipe.close()
    assert pipe.sdk_model_name in fake_sdk["stopped_models"]


def test_streaming_pipeline_apple_v5_5_deltas_flush_and_clear(fake_sdk):
    stream_pipe = StreamingPipeline(
        model="TheStageAI/thewhisper-large-v3-turbo",
        chunk_length_s=10,
        platform="apple",
        language="en",
    )

    assert len(fake_sdk["engines"]) == 1
    eng = fake_sdk["engines"][0]
    assert eng.config.asr_streaming_config.algorithm == "THESTAGE_V5_5"
    assert eng.config.turn_detector == "TheStageAI/smart-turn-v3"
    assert eng.config.audio.source == "push"

    chunk = np.zeros(1_600, dtype=np.float32)

    # Step 1: uncommitted hypothesis only
    c1, u1 = stream_pipe(chunk)
    assert c1 == []
    assert [w["text"] for w in u1] == [" The", " weather"]
    # Polling without a new turn update returns ([], []) (matches NVIDIA behavior)
    assert stream_pipe.process_new_chunk() == ([], [])

    # Step 2: 2 committed words + 2 hypothesis words
    c2, u2 = stream_pipe(chunk)
    assert [w["text"] for w in c2] == [" The", " weather"]
    assert [w["text"] for w in u2] == [" is", " sunny."]

    # Step 3: Turn 0 finishes ("is", "sunny.") AND Turn 1 commits "Nice" with hypothesis "day"
    # Must NOT re-emit "The", "weather", "is", "sunny." on Turn 1!
    c3, u3 = stream_pipe(chunk)
    assert [w["text"] for w in c3] == [" is", " sunny.", " Nice"]
    assert [w["text"] for w in u3] == [" day"]

    # Flush at EOF commits the remaining "day." and clears hypothesis
    c_end, u_end = stream_pipe.flush()
    assert [w["text"] for w in c_end] == [" day."]
    assert u_end == []

    all_committed = "".join(w["text"] for w in (c1 + c2 + c3 + c_end)).strip()
    assert all_committed == "The weather is sunny. Nice day."

    # Clear starts a fresh ASREngine session
    stream_pipe.clear()
    assert len(fake_sdk["engines"]) == 2
    stream_pipe.close()

    # Shorthand "v6" normalizes to "THESTAGE_V6" without loading SmartTurn
    v6_pipe = StreamingPipeline(
        model="TheStageAI/thewhisper-large-v3-turbo",
        platform="apple",
        language="en",
        streaming_algorithm="v6",
    )
    v6_eng = fake_sdk["engines"][-1]
    assert v6_eng.config.asr_streaming_config.algorithm == "THESTAGE_V6"
    assert v6_eng.config.turn_detector is None
    v6_pipe.close()


def test_per_turn_reset_word_tracking(fake_sdk):
    """Ensure speaker-windowed turns (which emit per-turn words instead of cumulative)
    never drop or duplicate words either."""
    session = AppleSDKStreamingSession()
    session._on_turn(
        _FakeTurn(
            turn_order=0,
            committed="First turn.",
            hypothesis="",
            end_of_turn=True,
            words=[
                _FakeWord("First", 0.10, 0.40, is_final=True, speaker_id="speaker-0"),
                _FakeWord("turn.", 0.41, 0.80, is_final=True, speaker_id="speaker-0"),
            ],
        )
    )
    session._on_turn(
        _FakeTurn(
            turn_order=1,
            committed="First turn. Second turn.",
            hypothesis="",
            end_of_turn=True,
            words=[
                _FakeWord("Second", 2.10, 2.50, is_final=True, speaker_id="speaker-1"),
                _FakeWord("turn.", 2.51, 2.90, is_final=True, speaker_id="speaker-1"),
            ],
        )
    )
    committed, hyp = session.process_new_chunk()
    assert [w["text"] for w in committed] == [" First", " turn.", " Second", " turn."]
    assert [w["speaker_id"] for w in committed] == [
        "speaker-0",
        "speaker-0",
        "speaker-1",
        "speaker-1",
    ]
    assert hyp == []
    session.close()


def test_non_apple_streaming_flush_commits_remaining_buffer():
    """Verify NVIDIA/custom-backend StreamingPipeline path and its flush() method."""
    from thestage_speechkit.streaming.streaming_pipeline import TranscriptionBackend

    class _DummyBackend(TranscriptionBackend):
        def transcribe(self, audio, buffer_start_time, sample_rate):
            return [
                {"text": "short", "start": buffer_start_time + 0.1, "end": buffer_start_time + 0.5},
                {"text": "clip.", "start": buffer_start_time + 0.5, "end": buffer_start_time + 0.9},
            ]

    pipe = StreamingPipeline(
        platform="nvidia",
        backend=_DummyBackend(),
        use_vad=False,
        min_process_chunk_s=0.5,
    )
    # 1.0 s is shorter than the 2.0 s mid-stream threshold, so step returns ([], [])
    c_mid, u_mid = pipe(np.zeros(16_000, dtype=np.float32))
    assert c_mid == [] and u_mid == []

    # flush() at EOF transcribes and commits the short clip
    c_end, u_end = pipe.flush()
    assert [w["text"] for w in c_end] == [" short", " clip."]
    assert u_end == []


def test_imports_succeed_without_torch_transformers_mlx_or_coremltools():
    """Verify macOS imports require zero torch, transformers, mlx, or coremltools."""
    import subprocess

    code = (
        "import sys\n"
        "for blocked in ('torch', 'torchaudio', 'transformers', 'mlx', 'coremltools'):\n"
        "    sys.modules[blocked] = None\n"
        "import thestage_speechkit\n"
        "import thestage_speechkit.apple\n"
        "import thestage_speechkit.streaming\n"
        "print('CLEAN_IMPORT_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN_IMPORT_OK" in proc.stdout


@pytest.mark.skipif(
    os.environ.get("THESTAGE_RUN_E2E") != "1",
    reason="Set THESTAGE_RUN_E2E=1 to run real Apple SDK E2E tests on macOS",
)
def test_real_apple_sdk_batch_and_fastapi_server_e2e(monkeypatch):
    """End-to-end check against real thestage-host for ASRPipeline and server.py."""
    repo_root = Path(__file__).resolve().parent.parent
    sample_audio = repo_root / "sample_1.mp3"
    if not sample_audio.exists():
        pytest.skip("sample_1.mp3 not present in workspace")

    # 1) Batch ASRPipeline
    pipe = ASRPipeline("TheStageAI/thewhisper-large-v3-turbo")
    batch_res = pipe(
        str(sample_audio),
        return_timestamps="word",
        generate_kwargs={"language": "en"},
    )
    assert "warfare" in batch_res["text"].lower()
    assert len(batch_res["chunks"]) > 5
    pipe.close()

    # 2) FastAPI StreamingManager inside a running asyncio event loop
    sys.path.insert(0, str(repo_root / "examples"))
    import server as server_mod
    from thestage_speechkit.streaming import FileStream

    monkeypatch.setenv("ASR_BACKEND_TYPE", "apple")

    async def _exercise_server() -> str:
        mgr = server_mod.StreamingManager()
        await mgr.create_session("sess-1")
        assert mgr.model_status == "ready"

        fs = FileStream(str(sample_audio), step_size_s=0.2, real_time=True)
        committed_words: List[str] = []
        try:
            while True:
                chunk = fs.next_chunk()
                if chunk is None:
                    break
                await mgr.add_audio_chunk("sess-1", chunk)
                words, _ = await mgr.process_chunk("sess-1")
                committed_words.extend(w["text"] for w in words)
            tail, _ = mgr.streaming_pipe.flush()
            committed_words.extend(w["text"] for w in tail)
            await mgr.clear_session("sess-1")
            await mgr.end_session("sess-1")
        finally:
            fs.close()
            mgr.cleanup()
        return "".join(committed_words)

    transcript = asyncio.run(_exercise_server())
    assert "warfare" in transcript.lower()


