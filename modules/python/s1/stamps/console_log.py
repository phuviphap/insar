"""Duplicate stdout/stderr to a log file under the current result tree (keeps repo root clean)."""
from __future__ import annotations

import atexit
import os
import sys
from typing import Optional, TextIO

_orig_stdout: Optional[TextIO] = None
_orig_stderr: Optional[TextIO] = None
_log_fh: Optional[TextIO] = None
_installed = False


class _Tee(TextIO):
    __slots__ = ("_streams",)

    def __init__(self, *streams: TextIO):
        self._streams = streams

    def write(self, s: str) -> int:
        for st in self._streams:
            st.write(s)
        return len(s)

    def flush(self) -> None:
        for st in self._streams:
            st.flush()

    def isatty(self) -> bool:
        return self._streams[0].isatty() if self._streams else False


def _teardown() -> None:
    global _orig_stdout, _orig_stderr, _log_fh, _installed
    if not _installed:
        return
    if _orig_stdout is not None:
        sys.stdout = _orig_stdout
    if _orig_stderr is not None:
        sys.stderr = _orig_stderr
    _orig_stdout = None
    _orig_stderr = None
    _installed = False
    if _log_fh is not None:
        try:
            _log_fh.close()
        except OSError:
            pass
        _log_fh = None


def install_stamps_console_tee(log_path: str) -> None:
    """Append console output to log_path; safe to call once per process."""
    global _orig_stdout, _orig_stderr, _log_fh, _installed
    if _installed:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    _orig_stdout = sys.stdout
    _orig_stderr = sys.stderr
    _log_fh = open(log_path, "a", encoding="utf-8", errors="replace")
    sys.stdout = _Tee(_orig_stdout, _log_fh)
    sys.stderr = _Tee(_orig_stderr, _log_fh)
    _installed = True
    atexit.register(_teardown)
