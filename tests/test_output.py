"""Tests for spurt.core.output — text typing simulation."""

from unittest.mock import MagicMock, patch

import pytest

from spurt.core.output import TextOutput


@pytest.fixture
def mock_controller():
    """Patch pynput.keyboard.Controller."""
    with patch("spurt.core.output.Controller") as MockCtrl:
        instance = MagicMock()
        MockCtrl.return_value = instance
        yield instance


class TestTextOutput:
    """Tests for TextOutput typing behavior."""

    def test_type_text(self, mock_controller):
        output = TextOutput(inter_key_delay=0, method="type")
        output.type_text("hi")

        assert mock_controller.type.call_count == 2
        mock_controller.type.assert_any_call("h")
        mock_controller.type.assert_any_call("i")

    def test_empty_text_ignored(self, mock_controller):
        output = TextOutput(inter_key_delay=0, method="type")
        output.type_text("")

        mock_controller.type.assert_not_called()

    def test_prepend_space_on_second_call(self, mock_controller):
        output = TextOutput(inter_key_delay=0, method="type")
        output.type_text("a")
        output.type_text("b")

        # Second call should type " b" (space + b)
        calls = [c[0][0] for c in mock_controller.type.call_args_list]
        assert calls == ["a", " ", "b"]

    def test_no_space_on_first_call(self, mock_controller):
        output = TextOutput(inter_key_delay=0, method="type")
        output.type_text("a")

        calls = [c[0][0] for c in mock_controller.type.call_args_list]
        assert calls == ["a"]

    def test_reset_clears_space_tracker(self, mock_controller):
        output = TextOutput(inter_key_delay=0, method="type")
        output.type_text("a")
        output.reset()
        output.type_text("b")

        # After reset, no prepended space
        calls = [c[0][0] for c in mock_controller.type.call_args_list]
        assert calls == ["a", "b"]

    def test_prepend_space_disabled(self, mock_controller):
        output = TextOutput(inter_key_delay=0, prepend_space=False, method="type")
        output.type_text("a")
        output.type_text("b")

        calls = [c[0][0] for c in mock_controller.type.call_args_list]
        assert calls == ["a", "b"]

    def test_non_string_raises_type_error(self, mock_controller):
        output = TextOutput(inter_key_delay=0, method="type")
        with pytest.raises(TypeError, match="Expected string"):
            output.type_text(123)

    def test_negative_delay_raises(self):
        with pytest.raises(ValueError, match="inter_key_delay"):
            TextOutput(inter_key_delay=-1)


class FakeClipboard:
    def __init__(self, kind="text", content="previous"):
        self.kind, self.content = kind, content
        self.history = []

    def snapshot(self):
        return (self.kind, self.content if self.kind == "text" else None)

    def set_text(self, text, exclude_from_history=True):
        self.history.append(text)
        self.content = text
        return True


@pytest.fixture
def no_settle(monkeypatch):
    monkeypatch.setattr("spurt.core.output._RESTORE_DELAY_SECONDS", 0)


def wait_restore(out):
    """Wait for the pending clipboard-restore timer to finish."""
    t = out._restore_timer
    if t is not None:
        t.join(timeout=5)


class TestPasteOutput:
    """Clipboard + Ctrl+V output (Windows default)."""

    def test_paste_sets_clipboard_sends_ctrl_v_and_restores(self, mock_controller, no_settle):
        cb = FakeClipboard(content="user data")
        out = TextOutput(method="paste", clipboard=cb)
        out.type_text("hello world")
        wait_restore(out)
        assert cb.history == ["hello world", "user data"]
        mock_controller.tap.assert_called_once_with("v")
        mock_controller.type.assert_not_called()

    def test_paste_prepends_space_on_second_call(self, mock_controller, no_settle):
        cb = FakeClipboard()
        out = TextOutput(method="paste", clipboard=cb)
        out.type_text("a")
        wait_restore(out)
        out.type_text("b")
        wait_restore(out)
        assert cb.history == ["a", "previous", " b", "previous"]

    def test_empty_clipboard_is_cleared_after(self, mock_controller, no_settle):
        cb = FakeClipboard(kind="empty", content=None)
        out = TextOutput(method="paste", clipboard=cb)
        out.type_text("hi")
        wait_restore(out)
        assert cb.history == ["hi", None]

    def test_non_text_clipboard_falls_back_to_typing(self, mock_controller, no_settle):
        """Don't destroy an image/file the user copied — type instead."""
        cb = FakeClipboard(kind="other")
        TextOutput(method="paste", clipboard=cb, inter_key_delay=0).type_text("hi")
        assert cb.history == []
        assert mock_controller.type.call_count == 2

    def test_clipboard_error_falls_back_to_typing(self, mock_controller, no_settle):
        cb = FakeClipboard()
        cb.snapshot = MagicMock(side_effect=OSError("locked"))
        TextOutput(method="paste", clipboard=cb, inter_key_delay=0).type_text("hi")
        assert mock_controller.type.call_count == 2

    def test_auto_types_when_no_clipboard_backend(self, mock_controller):
        with patch("spurt.core.output._default_clipboard", return_value=None):
            TextOutput(inter_key_delay=0).type_text("hi")
        assert mock_controller.type.call_count == 2

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            TextOutput(method="telepathy")


class TestPasteTiming:
    """Clipboard restore must happen after type_text() returns (Windows hook)."""

    def test_returns_before_clipboard_restored(self, mock_controller, monkeypatch):
        monkeypatch.setattr("spurt.core.output._RESTORE_DELAY_SECONDS", 0.2)
        cb = FakeClipboard(content="user data")
        out = TextOutput(method="paste", clipboard=cb)
        out.type_text("hello")
        assert cb.content == "hello"  # still ours while the app handles Ctrl+V
        wait_restore(out)
        assert cb.content == "user data"

    def test_back_to_back_pastes_restore_original(self, mock_controller, monkeypatch):
        """A second paste before the restore must not save our own text as the user's."""
        monkeypatch.setattr("spurt.core.output._RESTORE_DELAY_SECONDS", 0.2)
        cb = FakeClipboard(content="user data")
        out = TextOutput(method="paste", clipboard=cb)
        out.type_text("one")
        out.type_text("two")
        wait_restore(out)
        assert cb.content == "user data"
        assert cb.history == ["one", " two", "user data"]

    def test_ctrl_v_error_does_not_type_twice(self, mock_controller, no_settle):
        cb = FakeClipboard()
        mock_controller.tap.side_effect = RuntimeError("inject failed")
        out = TextOutput(method="paste", clipboard=cb, inter_key_delay=0)
        with pytest.raises(RuntimeError):
            out.type_text("hi")
        wait_restore(out)
        mock_controller.type.assert_not_called()
        assert cb.content == "previous"  # clipboard still restored


class TestPasteModifier:
    def test_default_uses_left_ctrl(self, mock_controller, monkeypatch):
        from pynput.keyboard import Key
        monkeypatch.setattr("spurt.core.output.platform.system", lambda: "Linux")
        out = TextOutput(method="paste", clipboard=FakeClipboard(), avoid_key=Key.ctrl_r)
        assert out._paste_modifier == Key.ctrl_l

    def test_left_ctrl_trigger_pastes_with_right_ctrl(self, mock_controller, monkeypatch):
        from pynput.keyboard import Key
        monkeypatch.setattr("spurt.core.output.platform.system", lambda: "Linux")
        for trig in (Key.ctrl_l, Key.ctrl):
            out = TextOutput(method="paste", clipboard=FakeClipboard(), avoid_key=trig)
            assert out._paste_modifier == Key.ctrl_r

    def test_macos_pastes_with_cmd(self, mock_controller, monkeypatch):
        from pynput.keyboard import Key
        monkeypatch.setattr("spurt.core.output.platform.system", lambda: "Darwin")
        # Generic/left Cmd trigger -> paste with right Cmd; otherwise left Cmd.
        assert TextOutput(method="paste", clipboard=FakeClipboard(),
                          avoid_key=Key.cmd)._paste_modifier == Key.cmd_r
        assert TextOutput(method="paste", clipboard=FakeClipboard(),
                          avoid_key=None)._paste_modifier == Key.cmd_l


class TestUnixClipboard:
    """_UnixClipboard builds the right CLI commands and maps their output."""

    def _make(self, monkeypatch, system, tools=()):
        monkeypatch.setattr("spurt.core.output.platform.system", lambda: system)
        monkeypatch.setattr("shutil.which", lambda name: name in tools)
        from spurt.core.output import _UnixClipboard
        return _UnixClipboard()

    def test_macos_uses_pbcopy_pbpaste(self, monkeypatch):
        cb = self._make(monkeypatch, "Darwin")
        assert cb._copy == ["pbcopy"] and cb._paste == ["pbpaste"]

    def test_linux_prefers_wayland(self, monkeypatch):
        cb = self._make(monkeypatch, "Linux", tools={"wl-copy", "wl-paste", "xclip"})
        assert cb._copy == ["wl-copy"]

    def test_linux_falls_back_to_xclip_then_xsel(self, monkeypatch):
        assert self._make(monkeypatch, "Linux", tools={"xclip"})._copy[0] == "xclip"
        assert self._make(monkeypatch, "Linux", tools={"xsel"})._copy[0] == "xsel"

    def test_linux_no_tool_raises(self, monkeypatch):
        with pytest.raises(OSError):
            self._make(monkeypatch, "Linux", tools=set())

    def test_set_text_feeds_copy_tool_via_stdin(self, monkeypatch):
        cb = self._make(monkeypatch, "Darwin")
        calls = {}
        def fake_run(cmd, input=None, **kw):
            calls["cmd"], calls["input"] = cmd, input
            return MagicMock(returncode=0)
        monkeypatch.setattr("spurt.core.output.subprocess.run", fake_run)
        assert cb.set_text("hi") is True
        assert calls["cmd"] == ["pbcopy"] and calls["input"] == b"hi"

    def test_snapshot_reads_text(self, monkeypatch):
        cb = self._make(monkeypatch, "Darwin")
        monkeypatch.setattr("spurt.core.output.subprocess.run",
                            lambda *a, **k: MagicMock(returncode=0, stdout=b"clip text"))
        assert cb.snapshot() == ("text", "clip text")

    def test_snapshot_empty_returns_blank_text(self, monkeypatch):
        cb = self._make(monkeypatch, "Darwin")
        monkeypatch.setattr("spurt.core.output.subprocess.run",
                            lambda *a, **k: MagicMock(returncode=1, stdout=b""))
        assert cb.snapshot() == ("text", "")

    def test_snapshot_error_is_unsafe_to_touch(self, monkeypatch):
        cb = self._make(monkeypatch, "Darwin")
        monkeypatch.setattr("spurt.core.output.subprocess.run",
                            MagicMock(side_effect=OSError("boom")))
        assert cb.snapshot() == ("other", None)
