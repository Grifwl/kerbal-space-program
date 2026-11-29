"""A terminal line that shows a launch countdown, updated in place."""

from __future__ import annotations

import sys
from typing import TextIO

from ksp_control.domain.satellite import format_countdown


class CountdownLine:
    """One terminal line that shows the launch countdown, updated in place.

    Responsibilities: rewrite the same line (carriage return, no new line)
    while the director waits for the launch window, and end it with a new
    line when the wait is over, so the log goes on below it.

    Usage notes: pass an instance as the director's ``on_countdown``. Log
    messages written during the wait would land on the same line; the
    director writes none then.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        """Prepare the line.

        Args:
            stream: Where to write; ``None`` uses the standard error, like
                the log.
        """
        self._stream = stream
        self._last = ""

    def __call__(self, remaining: float, rate: int) -> None:
        """Show the time left, or close the line when it is 0.

        Args:
            remaining: Game seconds left; 0 or less ends the countdown.
            rate: Time warp rate (1 = normal time).
        """
        stream = self._stream or sys.stderr
        if remaining <= 0:
            if self._last:
                stream.write("\n")
                stream.flush()
                self._last = ""
            return
        warp = f"   (time warp {rate:,}x)" if rate > 1 else ""
        text = f"Waiting for the launch window: {format_countdown(remaining)}{warp}"
        if text != self._last:
            # Pad with spaces so a shorter line hides the end of a longer one.
            stream.write("\r" + text.ljust(max(len(text), len(self._last))))
            stream.flush()
            self._last = text
