"""Streaming ASR session on macOS backed by ``thestage_sdk.ASREngine``.

Adapts the Apple SDK's native ``ASREngine`` (``THESTAGE_V5_5`` + Silero VAD +
SmartTurn by default) to ``StreamingPipeline``'s synchronous chunk-in /
``(committed_words, uncommitted_words)``-out interface.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._sdk_runtime import (
    DEFAULT_STREAMING_ALGORITHM,
    DEFAULT_TURN_DETECTOR_MODEL,
    DEFAULT_VAD_MODEL,
    DEFAULT_WHISPER_MODEL,
    array_to_mono_float32,
    format_word_text,
    get_sdk_runtime,
    normalize_language,
    normalize_streaming_algorithm,
)

logger = logging.getLogger(__name__)


def _word_to_token_dict(word: Any) -> Dict[str, Any]:
    token: Dict[str, Any] = {
        "text": format_word_text(word.text),
        "start": float(word.t0),
        "end": float(word.t1),
    }
    speaker_id = getattr(word, "speaker_id", None)
    if speaker_id is not None:
        token["speaker_id"] = speaker_id
    return token


class AppleSDKStreamingSession:
    """Synchronous streaming adapter over ``thestage_sdk.ASREngine``."""

    def __init__(
        self,
        model: str = DEFAULT_WHISPER_MODEL,
        language: Optional[str] = "en",
        sample_rate: int = 16_000,
        use_vad: bool = True,
        vad_model: str = DEFAULT_VAD_MODEL,
        streaming_algorithm: Optional[str] = DEFAULT_STREAMING_ALGORITHM,
        turn_detector: Optional[str] = None,
        turn_end_mode: Optional[str] = None,
        turn_eot_threshold: Optional[float] = None,
        turn_pause_trigger_ms: Optional[int] = None,
        speakers: Optional[Any] = None,
        audio_source: str = "push",
        aec: Optional[str] = None,
        api_token: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> None:
        self.model = model or DEFAULT_WHISPER_MODEL
        self.language = normalize_language(language)
        self.sample_rate = int(sample_rate)
        self.use_vad = bool(use_vad)
        self.vad_model = vad_model or DEFAULT_VAD_MODEL
        self.streaming_algorithm = normalize_streaming_algorithm(streaming_algorithm)
        if turn_detector is None and self.streaming_algorithm == "THESTAGE_V5_5":
            self.turn_detector: Optional[str] = DEFAULT_TURN_DETECTOR_MODEL
        else:
            self.turn_detector = turn_detector
        self.turn_end_mode = turn_end_mode
        self.turn_eot_threshold = turn_eot_threshold
        self.turn_pause_trigger_ms = turn_pause_trigger_ms
        self.speakers = speakers
        self.audio_source = audio_source
        self.aec = aec
        self._api_token = api_token
        self._hf_token = hf_token

        self._runtime = get_sdk_runtime()
        self._state_lock = threading.Lock()
        self._pending_committed: List[Dict[str, Any]] = []
        self._latest_hypothesis: List[Dict[str, Any]] = []
        # Tracks emitted final words across session-cumulative turns and per-turn resets.
        self._session_final_t0s: List[float] = []
        self._per_turn_counts: Dict[int, int] = {}
        self._last_turn_order: int = -1
        self._dirty: bool = False
        self._stream_error: Optional[BaseException] = None

        self._engine: Optional[Any] = None
        self._reader_future: Optional[concurrent.futures.Future[None]] = None
        self._started = False
        self._closed = False

        self._start_engine()

    def _reset_turn_tracking_locked(self) -> None:
        self._pending_committed = []
        self._latest_hypothesis = []
        self._session_final_t0s = []
        self._per_turn_counts = {}
        self._last_turn_order = -1
        self._dirty = False
        self._stream_error = None

    def _on_turn(self, turn: Any) -> None:
        """Process one ``ASRTurn`` from ``engine.turns()``."""
        words = list(getattr(turn, "words", None) or [])
        final_words = [w for w in words if getattr(w, "is_final", False)]
        hyp_words = (
            []
            if getattr(turn, "end_of_turn", False)
            else [w for w in words if not getattr(w, "is_final", False)]
        )
        turn_order = int(getattr(turn, "turn_order", 0))

        with self._state_lock:
            new_final_words: List[Any] = []

            if final_words:
                # Standard ASREngine carries cumulative final words across turns
                # (earlier turns' final words stay at the head of `turn.words`).
                # Speaker-windowed turns instead emit only that window's words.
                is_per_turn_reset = (
                    turn_order > self._last_turn_order
                    and bool(self._session_final_t0s)
                    and (
                        len(final_words) < len(self._session_final_t0s)
                        or float(final_words[0].t0) > self._session_final_t0s[0] + 0.5
                    )
                )
                if is_per_turn_reset or turn_order in self._per_turn_counts:
                    prev_n = self._per_turn_counts.get(turn_order, 0)
                    if len(final_words) > prev_n:
                        new_final_words = final_words[prev_n:]
                        self._per_turn_counts[turn_order] = len(final_words)
                else:
                    prev_n = len(self._session_final_t0s)
                    if len(final_words) > prev_n:
                        new_final_words = final_words[prev_n:]
                        self._session_final_t0s.extend(
                            float(w.t0) for w in new_final_words
                        )

            if new_final_words:
                self._pending_committed.extend(
                    _word_to_token_dict(w) for w in new_final_words
                )
                self._dirty = True

            new_hypothesis = [_word_to_token_dict(w) for w in hyp_words]
            if new_hypothesis != self._latest_hypothesis:
                self._latest_hypothesis = new_hypothesis
                self._dirty = True
            if turn_order > self._last_turn_order:
                self._last_turn_order = turn_order

    def _start_engine(self) -> None:
        subscribed = asyncio.Event()

        async def _setup_and_start() -> Tuple[Any, Any]:
            ts = await self._runtime.ensure_initialized_async(
                api_token=self._api_token,
                hf_token=self._hf_token,
            )
            config = ts.TSAgentConfig(
                stt=self.model,
                vad=self.vad_model,
                turn_detector=self.turn_detector,
                language=self.language,
                timestamps="WORD",
                turn_end_mode=self.turn_end_mode,
                turn_eot_threshold=self.turn_eot_threshold,
                turn_pause_trigger_ms=self.turn_pause_trigger_ms,
                asr_streaming_config=ts.ASRStreamingConfig(
                    algorithm=self.streaming_algorithm
                ),
                speakers=self.speakers,
                audio=ts.TSAudioConfig(source=self.audio_source, aec=self.aec),
            )
            engine = await ts.ASREngine.create(config)
            # Subscribe BEFORE start() so no initial turns are missed.
            turns_iter = await engine.turns()
            return engine, turns_iter

        engine, turns_iter = self._runtime.run(_setup_and_start())
        self._engine = engine

        async def _consume_turns() -> None:
            subscribed.set()
            try:
                async for turn in turns_iter:
                    self._on_turn(turn)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001
                with self._state_lock:
                    self._stream_error = exc
                logger.debug("ASREngine turn stream ended with error: %s", exc)

        self._reader_future = self._runtime.submit(_consume_turns())

        async def _await_start() -> None:
            await subscribed.wait()
            await engine.start()

        self._runtime.run(_await_start())
        self._started = True
        self._closed = False

    def _raise_if_stream_failed(self) -> None:
        with self._state_lock:
            err = self._stream_error
            self._stream_error = None
        if err is not None:
            raise RuntimeError(f"Apple SDK streaming error: {err}") from err

    def add_new_chunk(self, chunk: Optional[np.ndarray]) -> None:
        """Push an audio chunk into ``ASREngine`` (when ``audio_source == 'push'``)."""
        if chunk is None:
            return
        mono = array_to_mono_float32(chunk)
        if len(mono) == 0:
            return
        if self._closed or not self._started or self._engine is None:
            self._start_engine()
        self._raise_if_stream_failed()

        if self.audio_source != "push":
            return

        engine = self._engine

        async def _push() -> None:
            await engine.push(mono, sample_rate=self.sample_rate)

        self._runtime.run(_push())

    def process_new_chunk(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return ``(newly_committed_words, current_hypothesis_words)`` when updated."""
        self._raise_if_stream_failed()
        with self._state_lock:
            if not self._dirty and not self._pending_committed:
                return [], []
            self._dirty = False
            committed = self._pending_committed
            self._pending_committed = []
            hypothesis = list(self._latest_hypothesis)
        return committed, hypothesis

    def __call__(
        self, chunk: np.ndarray
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        self.add_new_chunk(chunk)
        return self.process_new_chunk()

    def _stop_and_release_engine(self, release_handle: bool) -> None:
        engine, self._engine = self._engine, None
        reader, self._reader_future = self._reader_future, None
        was_started = self._started
        self._started = False

        if engine is not None and was_started:
            try:
                self._runtime.run(engine.stop(), timeout=30.0)
            except Exception as exc:
                logger.debug("Ignoring error stopping ASREngine: %s", exc)

        if reader is not None:
            try:
                reader.result(timeout=30.0)
            except Exception:
                reader.cancel()

        if release_handle and engine is not None:
            try:
                self._runtime.run(engine.close(), timeout=10.0)
            except Exception as exc:
                logger.debug("Ignoring error releasing ASREngine: %s", exc)

    def flush(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Finalize the active streaming session and drain all remaining words."""
        if self._started and self._engine is not None:
            self._stop_and_release_engine(release_handle=True)
            self._closed = True
        with self._state_lock:
            committed = self._pending_committed
            self._pending_committed = []
            self._latest_hypothesis = []
        return committed, []

    def clear(self) -> None:
        """Reset streaming state and start a fresh ``ASREngine`` session."""
        self._stop_and_release_engine(release_handle=True)
        with self._state_lock:
            self._reset_turn_tracking_locked()
        self._start_engine()

    def close(self) -> None:
        """Stop and release the underlying native ``ASREngine``."""
        if self._closed and self._engine is None:
            return
        self._stop_and_release_engine(release_handle=True)
        self._closed = True
        with self._state_lock:
            self._latest_hypothesis = []
