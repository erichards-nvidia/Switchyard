"""Embed a child process in a PTY with a live footer drawn below it.

Uses DECSTBM to confine the child's output to the upper rows and a
background thread to repaint the footer at a fixed refresh rate.

The footer function signature::

    footer_fn(cols: int) -> list[tuple[str, int]]

Each tuple is ``(styled_line, visible_width)`` — the visible width
excludes ANSI escape sequences so padding is applied correctly for
lines that contain colour codes or multi-cell emoji.
"""

from __future__ import annotations

import errno
import fcntl
import os
import pty
import select
import signal
import struct
import sys
import termios
import threading
import tty
from collections.abc import Callable

ESC = b"\x1b"
CSI = ESC + b"["


def _get_winsize(fd: int) -> tuple[int, int]:
    data = fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\x00" * 8)
    rows, cols, _, _ = struct.unpack("HHHH", data)
    return rows, cols


def _set_winsize(fd: int, rows: int, cols: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


class ShellTUI:
    """Run a child process in a PTY with a live footer drawn below it.

    The terminal is split into two regions via DECSTBM (scroll-region):

    * rows 1 … (total - footer_height): the child process's viewport.
    * rows (total - footer_height + 1) … total: redrawn by a background
      thread at ``refresh_hz`` times per second.

    The child inherits a PTY that reports a reduced row count so its own
    TUI doesn't overlap the footer.  SIGWINCH is forwarded to the child
    and triggers an immediate footer repaint.

    Parameters
    ----------
    command:
        Argv for the child process (``[binary, *args]``).
    footer_fn:
        Called with the current terminal column width; returns a list of
        ``(styled_line, visible_width)`` tuples, one per footer row.
    footer_height:
        Number of rows reserved at the bottom of the terminal.
    refresh_hz:
        Footer repaint frequency in Hz.
    env:
        Optional dict of environment variable overrides merged on top of
        ``os.environ`` before ``execvpe``.  ``TERM`` is set to
        ``xterm-256color`` if not already present.
    """

    def __init__(
        self,
        command: list[str],
        footer_fn: Callable[[int], list[tuple[str, int]]],
        footer_height: int = 1,
        refresh_hz: float = 2.0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.footer_fn = footer_fn
        self.footer_height = footer_height
        self.refresh_interval = 1.0 / refresh_hz
        self._env = env
        self._out_lock = threading.Lock()
        self._stop = threading.Event()
        self._master_fd: int | None = None

    def _write(self, data: bytes) -> None:
        with self._out_lock:
            os.write(sys.stdout.fileno(), data)

    def _apply_scroll_region(self, shell_rows: int) -> None:
        self._write(CSI + f"1;{shell_rows}r".encode() + CSI + b"1;1H")

    def _draw_footer(self, rows: int, cols: int) -> None:
        lines = list(self.footer_fn(cols))[: self.footer_height]
        while len(lines) < self.footer_height:
            lines.append(("", 0))
        shell_rows = max(1, rows - self.footer_height)
        parts = [ESC + b"7"]  # DECSC: save cursor + attrs
        for i, (line, visible) in enumerate(lines):
            row = shell_rows + 1 + i
            padding = max(0, cols - visible)
            parts.append(CSI + f"{row};1H".encode())
            parts.append(CSI + b"2K")
            parts.append(line.encode("utf-8", "replace"))
            if padding:
                parts.append(b" " * padding)
            parts.append(CSI + b"0m")
        parts.append(ESC + b"8")  # DECRC: restore cursor + attrs
        self._write(b"".join(parts))

    def _footer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                rows, cols = _get_winsize(sys.stdout.fileno())
                self._draw_footer(rows, cols)
            except OSError:
                pass
            self._stop.wait(self.refresh_interval)

    def _on_winch(self, _signum, _frame) -> None:
        if self._master_fd is None:
            return
        rows, cols = _get_winsize(sys.stdout.fileno())
        shell_rows = max(1, rows - self.footer_height)
        _set_winsize(self._master_fd, shell_rows, cols)
        self._apply_scroll_region(shell_rows)
        self._draw_footer(rows, cols)

    def run(self) -> int:
        """Start the child and block until it exits.  Returns its exit code."""
        if not os.isatty(sys.stdin.fileno()):
            raise RuntimeError("ShellTUI requires a TTY on stdin")

        rows, cols = _get_winsize(sys.stdout.fileno())
        shell_rows = max(1, rows - self.footer_height)

        pid, master_fd = pty.fork()
        if pid == 0:
            child_env = os.environ.copy()
            child_env.setdefault("TERM", "xterm-256color")
            if self._env:
                child_env.update(self._env)
            try:
                os.execvpe(self.command[0], self.command, child_env)
            except OSError as e:
                sys.stderr.write(f"exec failed: {e}\n")
                os._exit(127)

        self._master_fd = master_fd
        _set_winsize(master_fd, shell_rows, cols)

        stdin_fd = sys.stdin.fileno()
        old_termios = termios.tcgetattr(stdin_fd)
        tty.setraw(stdin_fd)
        old_winch = signal.signal(signal.SIGWINCH, self._on_winch)

        self._write(CSI + b"2J")
        self._apply_scroll_region(shell_rows)
        self._draw_footer(rows, cols)

        footer_thread = threading.Thread(target=self._footer_loop, daemon=True)
        footer_thread.start()

        try:
            while True:
                try:
                    r, _, _ = select.select([stdin_fd, master_fd], [], [], 0.1)
                except (InterruptedError, OSError):
                    continue
                if master_fd in r:
                    try:
                        data = os.read(master_fd, 65536)
                    except OSError as e:
                        if e.errno == errno.EIO:
                            break
                        raise
                    if not data:
                        break
                    self._write(data)
                if stdin_fd in r:
                    data = os.read(stdin_fd, 65536)
                    if not data:
                        break
                    os.write(master_fd, data)
                try:
                    rpid, _ = os.waitpid(pid, os.WNOHANG)
                    if rpid == pid:
                        break
                except ChildProcessError:
                    break
        finally:
            self._stop.set()
            footer_thread.join(timeout=0.5)
            signal.signal(signal.SIGWINCH, old_winch)
            try:
                self._write(CSI + b"r" + CSI + b"?25h")
                rows, _ = _get_winsize(sys.stdout.fileno())
                self._write(CSI + f"{rows};1H".encode() + b"\n")
            except OSError:
                pass
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_termios)
            try:
                os.close(master_fd)
            except OSError:
                pass

        try:
            _, status = os.waitpid(pid, 0)
            return os.WEXITSTATUS(status) if os.WIFEXITED(status) else 1
        except ChildProcessError:
            return 0
