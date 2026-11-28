"""Main dictation engine — orchestrates all core components."""

import queue
import signal
import threading
import traceback

from spurt.core.config import Config
from spurt.core.transcriber import Transcriber
from spurt.core.recorder import Recorder
from spurt.core.hotkey import (
    HotkeyListener,
    deserialize_key,
    get_key_mode,
    resolve_key_mode,
)
from spurt.core.output import TextOutput


class Engine:
    """Push-to-talk dictation engine.

    Key callbacks only queue an event; one worker thread records,
    transcribes and types, so the OS keyboard hook never blocks.

    Usage:
        engine = Engine(config)
        engine.run()  # blocks until Ctrl+C or SIGTERM
    """

    _START = "start"
    _STOP = "stop"
    _TOGGLE = "toggle"
    _TIMEOUT = "timeout"
    _CANCEL = "cancel"
    _QUIT = "quit"

    def __init__(
        self,
        config: Config,
        on_state_change=None,
        on_transcript=None,
    ) -> None:
        if not isinstance(config, Config):
            raise TypeError(f"Expected Config instance, got {type(config).__name__}")

        self._config = config
        self._transcriber = Transcriber(config)
        self._recorder = Recorder()
        self._shutdown_event = threading.Event()
        self._max_time_timer: threading.Timer | None = None

        # Only the worker thread touches these.
        self._recording = False
        self._timer_gen = 0
        self._events: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None

        # UI hooks. Both fire from the worker thread, so a TUI/GUI must
        # marshal back to its own event loop (e.g. Textual's call_from_thread).
        #   on_state_change(state: str) — see run() docstring for the states.
        #   on_transcript(text: str)    — the text that was just typed.
        self._on_state_change = on_state_change  # Callable[[str], None] | None
        self._on_transcript = on_transcript      # Callable[[str], None] | None

        # Build key mode + listener
        trigger = deserialize_key(config.trigger_key)
        # Paste output must not press the same Ctrl/Cmd the trigger uses.
        self._output = TextOutput(avoid_key=trigger)
        if resolve_key_mode(config.key_mode).name == "toggle":
            on_activate = on_deactivate = self._on_toggle
        else:
            on_activate, on_deactivate = self._on_activate, self._on_deactivate
        self._mode = get_key_mode(
            mode_name=config.key_mode,
            trigger_key=trigger,
            on_activate=on_activate,
            on_deactivate=on_deactivate,
        )
        self._listener = HotkeyListener(self._mode)

    def _emit(self, state: str) -> None:
        """Notify the state-change hook, if any. UI errors never break the pipeline."""
        if self._on_state_change is not None:
            try:
                self._on_state_change(state)
            except Exception:
                pass

    def _on_activate(self) -> None:
        self._events.put((self._START, None))

    def _on_deactivate(self) -> None:
        self._events.put((self._STOP, None))

    def _on_toggle(self) -> None:
        self._events.put((self._TOGGLE, None))

    def _on_timeout(self, gen: int) -> None:
        self._events.put((self._TIMEOUT, gen))

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop, name="spurt-engine", daemon=True
            )
            self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            kind, arg = self._events.get()
            if kind == self._QUIT:
                return
            try:
                self._handle(kind, arg)
            except Exception:
                traceback.print_exc()
                self._recording = False
                self._emit("idle")

    def _handle(self, kind: str, arg) -> None:
        if kind == self._START:
            self._do_start()
        elif kind == self._STOP:
            self._do_stop()
        elif kind == self._TOGGLE:
            self._do_stop() if self._recording else self._do_start()
        elif kind == self._TIMEOUT:
            if arg == self._timer_gen:
                self._do_stop()
        elif kind == self._CANCEL:
            self._cancel_timer()
            if self._recording:
                self._recording = False
                self._recorder.stop()  # discard audio

    def _cancel_timer(self) -> None:
        # A timer may already have queued its TIMEOUT before we cancel it.
        # Bumping the generation makes _handle ignore that stale event, so it
        # can't end the next recording.
        self._timer_gen += 1
        if self._max_time_timer is not None:
            self._max_time_timer.cancel()
            self._max_time_timer = None

    def _do_start(self) -> None:
        if self._recording:
            return
        self._recorder.start()
        self._recording = True
        self._emit("recording")

        if self._config.max_recording_time > 0:
            self._cancel_timer()
            self._max_time_timer = threading.Timer(
                self._config.max_recording_time,
                self._on_timeout,
                args=(self._timer_gen,),
            )
            self._max_time_timer.daemon = True
            self._max_time_timer.start()

    def _do_stop(self) -> None:
        """Stop recording, transcribe, and type the result."""
        if not self._recording:
            return
        self._cancel_timer()
        self._recording = False

        audio = self._recorder.stop()
        if audio.size == 0:
            self._emit("idle")
            return

        self._emit("transcribing")
        text = self._transcriber.transcribe(audio)
        if text:
            self._emit("typing")
            self._output.type_text(text)
            if self._on_transcript is not None:
                try:
                    self._on_transcript(text)
                except Exception:
                    pass
        self._emit("idle")

    def start(self) -> None:
        """Load the model (downloading on first use) and start listening.

        Non-blocking and installs no signal handlers, so it is safe to call
        from a worker thread of a TUI/GUI. Use pause()/resume() to toggle
        listening without unloading the model, and stop() to fully tear down.
        """
        self._transcriber.ensure_model()
        self.resume()

    def pause(self) -> None:
        """Stop listening but keep the model loaded, so resume() is instant."""
        self._listener.stop()
        self._events.put((self._CANCEL, None))
        self._emit("paused")

    def resume(self) -> None:
        """Resume listening. The model is assumed already loaded."""
        self._ensure_worker()
        self._mode.reset()  # a release may have been missed while paused
        self._listener.start()
        self._emit("idle")

    def stop(self) -> None:
        """Full teardown: stop listening, finish current work, unload the model."""
        self.pause()
        if self._worker is not None:
            self._events.put((self._QUIT, None))
            self._worker.join(timeout=30)
            self._worker = None
        self._transcriber.unload()

    def run(self) -> None:
        """Start the engine. Blocks until Ctrl+C or SIGTERM."""
        # Pre-load the whisper model before starting the listener.
        # Downloads on first use, loads into memory. This ensures the
        # first dictation is instant — no delay waiting for the model.
        self.start()

        print("Model loaded. Press Ctrl+C to stop.")

        # Set up signal handlers for clean shutdown
        def _handle_signal(signum, frame):
            self._shutdown_event.set()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        try:
            # Block until shutdown signal — use timeout loop so Ctrl+C
            # works on Windows (Event.wait() without timeout swallows SIGINT)
            while not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=0.5)
        finally:
            self.stop()

    def shutdown(self) -> None:
        """Programmatic shutdown (e.g., from tests)."""
        self._shutdown_event.set()
