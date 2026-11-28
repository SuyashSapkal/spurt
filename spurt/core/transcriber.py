"""Whisper transcription wrapper."""

import math
import os

import numpy as np

from spurt.core.config import Config
from spurt.core.models import resolve_model

WHISPER_SAMPLE_RATE = 16000

# Whisper's encoder always runs over a 30 s window (1500 frames, 50 per second)
# unless audio_ctx says otherwise. Push-to-talk clips are usually a few
# seconds, so shrinking the window to fit the clip is the biggest single
# speed-up (~5x on a 5 s clip, no measured accuracy loss). The margin keeps
# headroom: too small an audio_ctx makes whisper truncate or hallucinate.
_FULL_AUDIO_CTX = 1500
_AUDIO_CTX_FRAMES_PER_SEC = 50
_AUDIO_CTX_MARGIN = 64

# whisper.cpp refuses input shorter than 1 s; pad short taps with silence.
_MIN_SAMPLES = int(WHISPER_SAMPLE_RATE * 1.05)


def default_thread_count() -> int:
    """Threads for whisper: all logical CPUs, capped at 8 (gains flatten beyond)."""
    return max(1, min(os.cpu_count() or 4, 8))


def audio_ctx_for(num_samples: int, sample_rate: int = WHISPER_SAMPLE_RATE) -> int:
    """Encoder window (in frames) sized to the clip, plus a safety margin."""
    seconds = num_samples / sample_rate
    frames = math.ceil(seconds * _AUDIO_CTX_FRAMES_PER_SEC) + _AUDIO_CTX_MARGIN
    return min(_FULL_AUDIO_CTX, frames)


class Transcriber:
    """Loads a Whisper model lazily and transcribes audio buffers to text.

    The model is not loaded until the first call to transcribe(). This keeps
    config commands and startup fast — the multi-GB model only loads when
    the user actually dictates.
    """

    def __init__(self, config: Config) -> None:
        if not isinstance(config, Config):
            raise TypeError(f"Expected Config instance, got {type(config).__name__}")
        self._config = config
        self._model = None  # Lazy-loaded on first transcribe()

    def ensure_model(self) -> None:
        """Load the whisper model if not already loaded. Downloads on first use."""
        if self._model is not None:
            return
        from pywhispercpp.model import Model

        model_info = resolve_model(self._config.model)
        # Don't pass redirect_whispercpp_logs_to: pywhispercpp then calls
        # os.dup(sys.stderr.fileno()), and inside the Textual TUI sys.stderr is
        # Textual's capture object whose fileno() is -1 -> "Bad file descriptor"
        # and the model never loads. The TUI already silences fd 2 itself.
        self._model = Model(
            model_info.name,
            n_threads=default_thread_count(),
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = WHISPER_SAMPLE_RATE) -> str:
        """Transcribe a numpy float32 audio array to text.

        Args:
            audio: 1-D float32 numpy array, mono, 16kHz.
            sample_rate: Sample rate in Hz (must be 16000 for Whisper).

        Returns:
            Transcribed text string, stripped and joined.

        Raises:
            ValueError: If audio array is not 1-D.
            TypeError: If audio is not a float32 numpy array.
        """
        if not isinstance(audio, np.ndarray):
            raise TypeError(f"Expected numpy array, got {type(audio).__name__}")
        if audio.ndim != 1:
            raise ValueError(f"Expected 1-D audio array, got {audio.ndim}-D")
        if audio.dtype != np.float32:
            raise TypeError(f"Expected float32 audio, got {audio.dtype}")
        if audio.size == 0:
            return ""

        self.ensure_model()

        # pywhispercpp takes the float32 array directly — no temp WAV round-trip.
        audio = np.clip(audio, -1.0, 1.0)
        if audio.size < _MIN_SAMPLES:
            audio = np.pad(audio, (0, _MIN_SAMPLES - audio.size))
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        segments = self._model.transcribe(
            audio, audio_ctx=audio_ctx_for(audio.size, sample_rate)
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        return text.strip()

    def unload(self) -> None:
        """Release the model from memory."""
        self._model = None

    @property
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded in memory."""
        return self._model is not None
