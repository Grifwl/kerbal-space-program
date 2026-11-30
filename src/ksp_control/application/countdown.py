"""Wait on the launch pad for a launch window, showing a countdown.

Shared by the flights that wait for a window (a satellite, a tourist flight
that rescues a kerbal). Time warp is driven step by step rather than with
one blocking jump, so the countdown can be shown (and cancelled)
throughout: the fastest rate that still leaves a couple of real seconds,
slowing down as the moment nears, and normal time for the last
``LAUNCH_MARGIN`` seconds. The line is shown on a panel of the game screen
and handed to a callback (the terminal).

A long wait is not spent on the pad: a craft commanded by a probe core
drains its battery meanwhile, and solar panels give nothing at night (seen
in game: a craft left on the pad through the night could not lift off).
``wait_off_the_pad`` counts down *before* the craft is launched, from the
space center, until ``PAD_LEAD`` before the window; the craft then goes to
the pad and the usual countdown covers the last minutes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Protocol

from ksp_control.application.ports import GameUnavailableError
from ksp_control.domain.satellite import (
    RAILS_WARP_RATES,
    countdown_warp_factor,
    format_countdown,
)

logger = logging.getLogger(__name__)

# The last seconds of the countdown run in normal time.
LAUNCH_MARGIN = 10.0
# Game seconds before the window at which a craft waiting off the pad is
# launched: time to load the flight scene, check the craft and gather the
# science of the pad, short enough for its battery.
PAD_LEAD = 300.0
# A wait no longer than this beyond ``PAD_LEAD`` is spent on the pad.
OFF_PAD_MIN = 60.0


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


def wait_off_the_pad(game: CountdownPort, launch_ut: float, warp: bool,
                     sleep: Callable[[float], None], interval: float = 0.2,
                     on_countdown: Callable[[float, int], None] | None = None,
                     cancelled: Callable[[], bool] | None = None) -> None:
    """Wait for a launch window before the craft goes to the pad.

    Counts down to ``PAD_LEAD`` before the window (see the module): call it
    before launching the craft, then ``count_down`` on the pad. A wait too
    short to be worth it returns at once. Should the game refuse the time
    warp where the player is (an editor, say), the craft goes to the pad
    at once and waits there, as before.

    Args:
        game: Port to the game.
        launch_ut: Universal time of the lift-off.
        warp: Whether time warp may be used.
        sleep: Function used to wait (real time).
        interval: Real seconds between readings.
        on_countdown: As for ``count_down``.
        cancelled: As for ``count_down``.

    Raises:
        LaunchCancelled: When ``cancelled`` returned True.
    """
    try:
        if launch_ut - game.ut() <= PAD_LEAD + OFF_PAD_MIN:
            return
        logger.info("The craft goes to the launch pad %.0f min before the window: on the pad "
                    "its probe core would drain the battery meanwhile", PAD_LEAD / 60.0)
        count_down(game, launch_ut, "the craft", warp, sleep, interval, on_countdown,
                   cancelled, stop_before=PAD_LEAD)
    except GameUnavailableError as error:
        logger.warning("Could not wait off the pad (%s): the craft waits on the pad", error)


def count_down(game: CountdownPort, launch_ut: float, vessel: str, warp: bool,
               sleep: Callable[[float], None], interval: float = 0.2,
               on_countdown: Callable[[float, int], None] | None = None,
               cancelled: Callable[[], bool] | None = None,
               stop_before: float = 0.0) -> None:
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
        stop_before: Return this many game seconds before the launch time
            (the time shown still counts down to the launch).

    Raises:
        LaunchCancelled: When ``cancelled`` returned True.
    """
    max_factor = game.max_rails_warp() if warp else 0
    end = launch_ut - stop_before
    factor = 0
    now = game.ut()
    logger.info("Waiting for the launch window: %s", format_countdown(launch_ut - now))
    try:
        while now < end:
            if cancelled is not None and cancelled():
                raise LaunchCancelled(
                    f"launch called off; {vessel} is still on the pad (recover it for its full "
                    "cost, or run the script again)")
            remaining = launch_ut - now
            wanted = countdown_warp_factor(end - now - LAUNCH_MARGIN, max_factor)
            if wanted != factor:
                game.set_rails_warp(wanted)
                factor = wanted
            rate = RAILS_WARP_RATES[factor]
            shown = f"   (time warp {rate:,}x)" if factor else ""
            _show(game, f"Launch window: {format_countdown(remaining)}{shown}")
            if on_countdown is not None:
                on_countdown(remaining, rate)
            sleep(interval)
            now = game.ut()
    finally:
        if factor:
            game.set_rails_warp(0)
        _show(game, None)
        if on_countdown is not None:
            on_countdown(0.0, 1)


def _show(game: CountdownPort, text: str | None) -> None:
    """Show the countdown panel; a panel the game refuses is no reason to stop.

    Args:
        game: Port to the game.
        text: The line, or ``None`` to remove the panel.
    """
    try:
        game.show_countdown(text)
    except GameUnavailableError as error:
        logger.debug("Countdown panel not shown: %s", error)
