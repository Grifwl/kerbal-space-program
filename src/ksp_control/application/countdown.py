"""Wait on the launch pad for a launch window, showing a countdown.

Shared by the flights that wait for a window (a satellite, a tourist flight
that rescues a kerbal). Time warp is driven step by step rather than with
one blocking jump, so the countdown can be shown (and cancelled)
throughout: the fastest rate that still leaves a couple of real seconds,
slowing down as the moment nears, and normal time for the last
``LAUNCH_MARGIN`` seconds. The line is shown on a panel of the game screen
and handed to a callback (the terminal).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Protocol

from ksp_control.domain.satellite import (
    RAILS_WARP_RATES,
    countdown_warp_factor,
    format_countdown,
)

logger = logging.getLogger(__name__)

# The last seconds of the countdown run in normal time.
LAUNCH_MARGIN = 10.0


class LaunchCancelled(RuntimeError):
    """The countdown was cancelled: the vessel is still on the pad, untouched."""


class CountdownPort(Protocol):
    """What the countdown needs from the game (satellite and rescue ports)."""

    def ut(self) -> float:
        """Read the universal time."""

    def max_rails_warp(self) -> int:
        """Highest time warp factor allowed now."""

    def set_rails_warp(self, factor: int) -> None:
        """Set the time warp factor."""

    def show_countdown(self, text: str | None) -> None:
        """Show (or, with ``None``, remove) the countdown panel."""


def count_down(game: CountdownPort, launch_ut: float, vessel: str, warp: bool,
               sleep: Callable[[float], None], interval: float = 0.2,
               on_countdown: Callable[[float, int], None] | None = None,
               cancelled: Callable[[], bool] | None = None) -> None:
    """Wait until a launch time, showing the time left.

    Args:
        game: Port to the game.
        launch_ut: Universal time of the lift-off.
        vessel: Name of the vessel on the pad, for messages.
        warp: Whether time warp may be used.
        sleep: Function used to wait (real time).
        interval: Real seconds between readings.
        on_countdown: Called on each reading with the game seconds left and
            the warp rate (1 = normal); a last call with 0 seconds left
            marks the end of the wait.
        cancelled: Checked on each reading; True calls the launch off.

    Raises:
        LaunchCancelled: When ``cancelled`` returned True.
    """
    max_factor = game.max_rails_warp() if warp else 0
    factor = 0
    now = game.ut()
    logger.info("Waiting for the launch window: %s", format_countdown(launch_ut - now))
    try:
        while now < launch_ut:
            if cancelled is not None and cancelled():
                raise LaunchCancelled(
                    f"launch called off; {vessel} is still on the pad (recover it for its full "
                    "cost, or run the script again)")
            remaining = launch_ut - now
            wanted = countdown_warp_factor(remaining - LAUNCH_MARGIN, max_factor)
            if wanted != factor:
                game.set_rails_warp(wanted)
                factor = wanted
            rate = RAILS_WARP_RATES[factor]
            shown = f"   (time warp {rate:,}x)" if factor else ""
            game.show_countdown(f"Launch window: {format_countdown(remaining)}{shown}")
            if on_countdown is not None:
                on_countdown(remaining, rate)
            sleep(interval)
            now = game.ut()
    finally:
        if factor:
            game.set_rails_warp(0)
        game.show_countdown(None)
        if on_countdown is not None:
            on_countdown(0.0, 1)
