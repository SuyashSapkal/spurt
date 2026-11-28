"""Tests for spurt.core.engine — orchestrator."""

import threading
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from spurt.core.config import Config
from spurt.core.engine import Engine


@pytest.fixture
def config():
    return Config(trigger_key="Key.ctrl_r", key_mode="hold", model="base.en")


@pytest.fixture
def engine_with_mocks(config):
    """Create an Engine with all components mocked."""
    with patch("spurt.core.engine.Transcriber") as MockTranscriber, patch(
        "spurt.core.engine.Recorder"
    ) as MockRecorder, patch("spurt.core.engine.TextOutput") as MockOutput, patch(
        "spurt.core.engine.HotkeyListener"
    ) as MockListener, patch(
        "spurt.core.engine.deserialize_key"
    ) as mock_deser, patch(
        "spurt.core.engine.get_key_mode"
    ) as mock_get_mode:

        mock_deser.return_value = MagicMock()
        mock_get_mode.return_value = MagicMock()

        engine = Engine(config)

        yield {
            "engine": engine,
            "transcriber": MockTranscriber.return_value,
            "recorder": MockRecorder.return_value,
            "output": MockOutput.return_value,
            "listener": MockListener.return_value,
        }


class TestEngineInit:
    """Tests for Engine initialization."""

    def test_rejects_non_config(self):
        with pytest.raises(TypeError, match="Expected Config"):
            Engine("not a config")


def _drain(engine):
    """Run queued events synchronously on the test thread (no worker)."""
    while not engine._events.empty():
        kind, arg = engine._events.get_nowait()
        engine._handle(kind, arg)


class TestEngineActivate:
    """Tests for _on_activate() → START."""

    def test_activate_starts_recorder(self, engine_with_mocks):
        mocks = engine_with_mocks
        mocks["engine"]._on_activate()
        _drain(mocks["engine"])
        mocks["recorder"].start.assert_called_once()

    def _record_then_stop(self, mocks):
        mocks["engine"]._on_activate()
        mocks["engine"]._on_deactivate()
        _drain(mocks["engine"])

    def test_full_flow(self, engine_with_mocks):
        """Deactivate: stop recorder → transcribe → type text."""
        mocks = engine_with_mocks
        mocks["recorder"].stop.return_value = np.ones(16000, dtype=np.float32)
        mocks["transcriber"].transcribe.return_value = "hello world"

        self._record_then_stop(mocks)

        mocks["recorder"].stop.assert_called_once()
        mocks["transcriber"].transcribe.assert_called_once()
        mocks["output"].type_text.assert_called_once_with("hello world")

    def test_empty_audio_skips_transcribe(self, engine_with_mocks):
        """If recorder returns empty audio, don't call transcriber."""
        mocks = engine_with_mocks
        mocks["recorder"].stop.return_value = np.array([], dtype=np.float32)

        self._record_then_stop(mocks)

        mocks["recorder"].stop.assert_called_once()
        mocks["transcriber"].transcribe.assert_not_called()
        mocks["output"].type_text.assert_not_called()

    def test_empty_text_skips_output(self, engine_with_mocks):
        """If transcriber returns empty text, don't call output."""
        mocks = engine_with_mocks
        mocks["recorder"].stop.return_value = np.ones(16000, dtype=np.float32)
        mocks["transcriber"].transcribe.return_value = ""

        self._record_then_stop(mocks)

        mocks["recorder"].stop.assert_called_once()
        mocks["transcriber"].transcribe.assert_called_once()
        mocks["output"].type_text.assert_not_called()


class TestEngineTimeout:
    """Max-recording-time timer vs. key release races."""

    def test_timeout_stops_recording(self, engine_with_mocks):
        mocks = engine_with_mocks
        engine = mocks["engine"]
        mocks["recorder"].stop.return_value = np.ones(16000, dtype=np.float32)
        mocks["transcriber"].transcribe.return_value = "hi"

        engine._on_activate()
        _drain(engine)
        engine._on_timeout(engine._timer_gen)
        _drain(engine)

        mocks["recorder"].stop.assert_called_once()
        mocks["output"].type_text.assert_called_once_with("hi")

    def test_release_and_timeout_together_stop_once(self, engine_with_mocks):
        """Timer fires at the same moment the key is released."""
        mocks = engine_with_mocks
        engine = mocks["engine"]
        mocks["recorder"].stop.return_value = np.ones(16000, dtype=np.float32)
        mocks["transcriber"].transcribe.return_value = "hi"

        engine._on_activate()
        _drain(engine)
        gen = engine._timer_gen
        engine._on_deactivate()
        engine._on_timeout(gen)
        _drain(engine)

        mocks["recorder"].stop.assert_called_once()
        mocks["transcriber"].transcribe.assert_called_once()

class TestEngineToggle:
    def test_press_after_timeout_starts_new_recording(self, engine_with_mocks):
        engine = engine_with_mocks["engine"]
        engine_with_mocks["recorder"].stop.return_value = np.array([], dtype=np.float32)

        engine._on_toggle()  # press 1: start
        _drain(engine)
        engine._on_timeout(engine._timer_gen)  # timer ends it
        _drain(engine)
        engine._on_toggle()  # press 2 must start again
        _drain(engine)

        assert engine._recording
        assert engine_with_mocks["recorder"].start.call_count == 2


class TestEngineWorker:
    """Real worker thread processes events off the listener thread."""

    def test_worker_runs_pipeline_and_quits(self, engine_with_mocks):
        mocks = engine_with_mocks
        engine = mocks["engine"]
        mocks["recorder"].stop.return_value = np.ones(16000, dtype=np.float32)
        mocks["transcriber"].transcribe.return_value = "hello"
        typed = threading.Event()
        mocks["output"].type_text.side_effect = lambda t: typed.set()

        engine.start()
        engine._on_activate()
        engine._on_deactivate()
        assert typed.wait(2)
        engine.stop()

        assert engine._worker is None
        mocks["transcriber"].unload.assert_called_once()

    def test_worker_survives_exception(self, engine_with_mocks):
        mocks = engine_with_mocks
        engine = mocks["engine"]
        mocks["recorder"].stop.return_value = np.ones(16000, dtype=np.float32)
        calls = []
        done = threading.Event()

        def transcribe(_):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            done.set()
            return ""

        mocks["transcriber"].transcribe.side_effect = transcribe
        engine.start()
        for _ in range(2):
            engine._on_activate()
            engine._on_deactivate()
        assert done.wait(2)
        engine.stop()
        assert len(calls) == 2


class TestEngineShutdown:
    """Tests for shutdown()."""

    def test_shutdown_sets_event(self, engine_with_mocks):
        mocks = engine_with_mocks
        engine = mocks["engine"]

        assert not engine._shutdown_event.is_set()
        engine.shutdown()
        assert engine._shutdown_event.is_set()
