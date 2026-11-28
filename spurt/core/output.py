"""Type transcribed text into the active window."""

import platform
import subprocess
import sys
import threading
import time

from pynput.keyboard import Controller, Key

OUTPUT_METHODS = ("auto", "paste", "type")

# How long after sending Ctrl+V to restore the user's clipboard.
#
# This must NOT be a sleep inside type_text(): spurt calls type_text() from
# the pynput listener callback, and on Windows pynput runs that callback on
# the same thread as its low-level keyboard hook. Windows routes our injected
# Ctrl+V through that hook before the target app sees it, so the keystroke is
# held back until the callback returns. Restoring the clipboard before then
# would make the app paste the *old* clipboard. So we return immediately and
# restore from a timer thread once the app has had time to read it.
_RESTORE_DELAY_SECONDS = 0.6


class _WindowsClipboard:
    """Minimal CF_UNICODETEXT clipboard access via the Win32 API (ctypes, no deps)."""

    _CF_UNICODETEXT = 13
    _GMEM_MOVEABLE = 0x0002

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        # Explicit signatures: handles are pointer-sized on 64-bit Windows, and
        # ctypes' default int return type would truncate them.
        u32.OpenClipboard.argtypes = [wintypes.HWND]
        u32.OpenClipboard.restype = wintypes.BOOL
        u32.CloseClipboard.restype = wintypes.BOOL
        u32.EmptyClipboard.restype = wintypes.BOOL
        u32.GetClipboardData.argtypes = [wintypes.UINT]
        u32.GetClipboardData.restype = wintypes.HANDLE
        u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        u32.SetClipboardData.restype = wintypes.HANDLE
        u32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        u32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        u32.CountClipboardFormats.restype = ctypes.c_int
        u32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
        u32.RegisterClipboardFormatW.restype = wintypes.UINT
        k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        k32.GlobalAlloc.restype = wintypes.HGLOBAL
        k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        k32.GlobalLock.restype = wintypes.LPVOID
        k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        k32.GlobalUnlock.restype = wintypes.BOOL
        k32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        k32.GlobalFree.restype = wintypes.HGLOBAL

        self._u32 = u32
        self._k32 = k32
        # Asks clipboard-history / cloud-sync tools (Win+V) to skip our
        # temporary entry, so dictations don't flood the user's history.
        self._exclude_fmt = u32.RegisterClipboardFormatW(
            "ExcludeClipboardContentFromMonitorProcessing"
        )

    def _open(self) -> bool:
        # Another app may hold the clipboard briefly; retry for ~0.5 s.
        for _ in range(25):
            if self._u32.OpenClipboard(None):
                return True
            time.sleep(0.02)
        return False

    def snapshot(self):
        """Return the current clipboard as ("text", str), ("empty", None) or ("other", None).

        "other" means the clipboard holds non-text data (an image, files, ...)
        that we can't restore, so the caller should not overwrite it.
        """
        if not self._open():
            return ("other", None)  # can't inspect — treat as unsafe to touch
        try:
            if self._u32.IsClipboardFormatAvailable(self._CF_UNICODETEXT):
                handle = self._u32.GetClipboardData(self._CF_UNICODETEXT)
                if not handle:
                    return ("other", None)
                ptr = self._k32.GlobalLock(handle)
                if not ptr:
                    return ("other", None)
                try:
                    return ("text", self._ctypes.wstring_at(ptr))
                finally:
                    self._k32.GlobalUnlock(handle)
            if self._u32.CountClipboardFormats() == 0:
                return ("empty", None)
            return ("other", None)
        finally:
            self._u32.CloseClipboard()

    def set_text(self, text: str | None, exclude_from_history: bool = True) -> bool:
        """Replace the clipboard with `text` (or just empty it when text is None)."""
        if not self._open():
            return False
        try:
            if not self._u32.EmptyClipboard():
                return False
            if text is None:
                return True
            data = text.encode("utf-16-le") + b"\x00\x00"
            handle = self._k32.GlobalAlloc(self._GMEM_MOVEABLE, len(data))
            if not handle:
                return False
            ptr = self._k32.GlobalLock(handle)
            if not ptr:
                self._k32.GlobalFree(handle)
                return False
            self._ctypes.memmove(ptr, data, len(data))
            self._k32.GlobalUnlock(handle)
            if not self._u32.SetClipboardData(self._CF_UNICODETEXT, handle):
                self._k32.GlobalFree(handle)  # ownership not transferred on failure
                return False
            if exclude_from_history and self._exclude_fmt:
                marker = self._k32.GlobalAlloc(self._GMEM_MOVEABLE, 1)
                if marker and not self._u32.SetClipboardData(self._exclude_fmt, marker):
                    self._k32.GlobalFree(marker)
            return True
        finally:
            self._u32.CloseClipboard()


class _UnixClipboard:
    """Clipboard via the OS's own CLI tools (subprocess, no extra deps).

    Same (snapshot, set_text) contract as _WindowsClipboard, so TextOutput
    treats every platform the same. Backend per OS:
      * macOS: pbcopy / pbpaste (always present).
      * Linux/BSD: wl-copy / wl-paste (Wayland), else xclip, else xsel.

    Raises OSError when no tool is found, so paste falls back to typing.

    Only the *text* clipboard is read and restored. A copied image/file is
    overwritten by the dictation and not restored — acceptable, since the job
    is to drop dictated text where the cursor is.
    """

    def __init__(self) -> None:
        import shutil

        if platform.system() == "Darwin":
            self._copy = ["pbcopy"]
            self._paste = ["pbpaste"]
        elif shutil.which("wl-copy") and shutil.which("wl-paste"):
            self._copy = ["wl-copy"]
            self._paste = ["wl-paste", "--no-newline"]  # don't append a newline
        elif shutil.which("xclip"):
            sel = ["-selection", "clipboard"]
            self._copy = ["xclip", *sel]
            self._paste = ["xclip", *sel, "-o"]
        elif shutil.which("xsel"):
            self._copy = ["xsel", "--clipboard", "--input"]
            self._paste = ["xsel", "--clipboard", "--output"]
        else:
            raise OSError("no clipboard tool (install wl-clipboard, xclip, or xsel)")

    def snapshot(self):
        """("text", str) with the current text, or ("other", None) if unreadable."""
        try:
            out = subprocess.run(self._paste, capture_output=True, timeout=1)
            if out.returncode != 0:
                return ("text", "")  # empty (or non-text): nothing to restore
            return ("text", out.stdout.decode("utf-8", "replace"))
        except (OSError, subprocess.SubprocessError):
            return ("other", None)  # can't read — don't touch, type instead

    def set_text(self, text: str | None, exclude_from_history: bool = True) -> bool:
        """Replace the clipboard with `text` (empty it when text is None).

        exclude_from_history has no portable mac/Linux equivalent and is ignored.
        """
        try:
            done = subprocess.run(
                self._copy, input=(text or "").encode("utf-8"),
                capture_output=True, timeout=1,
            )
            return done.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False


def _default_clipboard():
    """Platform clipboard backend for paste output, or None if unavailable."""
    try:
        if platform.system() == "Windows":
            return _WindowsClipboard()
        return _UnixClipboard()
    except (OSError, AttributeError):
        return None


class TextOutput:
    """Outputs text into the focused window.

    Two strategies:
      * paste (default where a clipboard backend is available): put the text on
        the clipboard, send Ctrl+V (Cmd+V on macOS), then restore the previous
        clipboard text. One keystroke regardless of length, so a 200-character
        dictation takes ~0.3 s instead of 3+ s.
      * type: character-by-character with a small delay for reliability —
        some Electron apps (VS Code, Slack) drop keystrokes in a burst. Used
        as a fallback, when no clipboard tool is available, and when the
        clipboard holds non-text data (images/files) we must not overwrite.

    Args:
        inter_key_delay: Seconds between characters in type mode. Note that on
            Windows time.sleep() granularity is ~15.6 ms, so 0.01 sleeps ~15 ms.
        prepend_space: Separate consecutive dictations with a space.
        method: "auto" (paste where supported, else type), "paste", or "type".
        clipboard: Clipboard backend override (used by tests).
        avoid_key: The dictation trigger key. If it is the left/generic paste
            modifier (Ctrl, or Cmd on macOS), paste uses the right-hand one
            instead, so our own paste shortcut isn't seen by the hotkey
            listener as a trigger press.
    """

    def __init__(
        self,
        inter_key_delay: float = 0.01,
        prepend_space: bool = True,
        method: str = "auto",
        clipboard=None,
        avoid_key=None,
    ) -> None:
        if inter_key_delay < 0:
            raise ValueError(f"inter_key_delay must be >= 0, got {inter_key_delay}")
        if method not in OUTPUT_METHODS:
            raise ValueError(f"method must be one of {OUTPUT_METHODS}, got {method!r}")
        self._controller = Controller()
        self._inter_key_delay = inter_key_delay
        self._prepend_space = prepend_space
        self._has_typed_before = False
        self._method = method
        # Paste shortcut is Cmd+V on macOS, Ctrl+V elsewhere. Use the right-hand
        # modifier when the trigger uses the generic/left one, so our injected
        # modifier isn't seen by the hotkey listener as a trigger press.
        if platform.system() == "Darwin":
            generic, left, right = Key.cmd, Key.cmd_l, Key.cmd_r
        else:
            generic, left, right = Key.ctrl, Key.ctrl_l, Key.ctrl_r
        self._paste_modifier = right if avoid_key in (generic, left) else left
        # Pending clipboard restore (timer) and the user's clipboard to restore.
        self._restore_lock = threading.Lock()
        self._restore_timer: threading.Timer | None = None
        self._saved_clipboard = None
        if method == "type":
            self._clipboard = None
        else:
            self._clipboard = clipboard if clipboard is not None else _default_clipboard()

    def type_text(self, text: str) -> None:
        """Output the given text into the currently focused window.

        Args:
            text: The text to output. Empty strings are silently ignored.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected string, got {type(text).__name__}")
        if not text:
            return

        # Prepend space to separate from previous dictation
        if self._prepend_space and self._has_typed_before:
            text = " " + text

        if not (self._clipboard is not None and self._paste(text)):
            self._type_chars(text)

        self._has_typed_before = True

    def _paste(self, text: str) -> bool:
        """Paste via clipboard + Ctrl+V. Returns False if the caller should type instead.

        Returns as soon as Ctrl+V is sent; the user's clipboard is restored
        later by a timer (see _RESTORE_DELAY_SECONDS for why).
        """
        with self._restore_lock:
            try:
                if self._restore_timer is not None:
                    # A restore is still pending from the previous dictation: the
                    # clipboard currently holds *our* text, and the user's
                    # original is already saved. Keep it and push the restore back.
                    self._restore_timer.cancel()
                    self._restore_timer = None
                else:
                    kind, previous = self._clipboard.snapshot()
                    if kind == "other":
                        return False  # don't destroy an image/file the user copied
                    self._saved_clipboard = previous if kind == "text" else None
                if not self._clipboard.set_text(text):
                    self._restore_now_locked()
                    return False
            except Exception as exc:  # never lose a dictation over a clipboard error
                print(f"spurt: paste failed ({exc}); typing instead", file=sys.stderr)
                return False

            # From here on the text is on the clipboard: don't fall back to
            # typing, or a later error could output the dictation twice.
            try:
                with self._controller.pressed(self._paste_modifier):
                    self._controller.tap("v")
            finally:
                self._restore_timer = threading.Timer(
                    _RESTORE_DELAY_SECONDS, self._restore_clipboard
                )
                self._restore_timer.daemon = True
                self._restore_timer.start()
            return True

    def _restore_clipboard(self) -> None:
        """Timer callback: put the user's clipboard back."""
        with self._restore_lock:
            self._restore_timer = None
            self._restore_now_locked()

    def _restore_now_locked(self) -> None:
        try:
            self._clipboard.set_text(self._saved_clipboard, exclude_from_history=True)
        except Exception as exc:
            print(f"spurt: could not restore clipboard ({exc})", file=sys.stderr)
        finally:
            self._saved_clipboard = None

    def _type_chars(self, text: str) -> None:
        for char in text:
            self._controller.type(char)
            if self._inter_key_delay > 0:
                time.sleep(self._inter_key_delay)

    def reset(self) -> None:
        """Reset state — next type_text() won't prepend a space."""
        self._has_typed_before = False
