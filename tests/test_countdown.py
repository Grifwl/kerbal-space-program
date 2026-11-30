"""Tests of the launch countdown: on the pad, and off it for long waits."""

from __future__ import annotations

import pytest

from ksp_control.application.countdown import (
    PAD_LEAD,
    LaunchCancelled,
    count_down,
    wait_off_the_pad,
)
from ksp_control.application.ports import GameUnavailableError
from ksp_control.domain.satellite import RAILS_WARP_RATES


class Clock:
    """Game time that runs at the warp rate set, one real second per sleep."""

    def __init__(self, now: float = 0.0, refuse_warp: bool = False) -> None:
        self.now = now
        self.factor = 0
        self.refuse_warp = refuse_warp
        self.panel: list[str | None] = []
        self.refuse_panel = False
        self.sleeps = 0

    def ut(self) -> float: return self.now
    def max_rails_warp(self) -> int: return 7

    def set_rails_warp(self, factor: int) -> None:
        if self.refuse_warp and factor:
            raise GameUnavailableError("no time warp in the editor")
        self.factor = factor

    def show_countdown(self, text: str | None) -> None:
        if self.refuse_panel:
            raise GameUnavailableError("no panel in this scene")
        self.panel.append(text)

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds * RAILS_WARP_RATES[self.factor]


def test_a_long_wait_ends_a_few_minutes_before_the_window_off_the_pad():
    clock = Clock()
    wait_off_the_pad(clock, 6 * 3_600.0, True, clock.sleep, interval=1.0)
    # Hours warped through; it stops PAD_LEAD before the window (the panel
    # still counted down to the window itself), in normal time.
    assert 6 * 3_600.0 - PAD_LEAD <= clock.now < 6 * 3_600.0 - PAD_LEAD + 30.0
    assert clock.factor == 0 and clock.panel[-1] is None
    assert clock.sleeps < 500


def test_a_short_wait_stays_for_the_pad():
    clock = Clock()
    wait_off_the_pad(clock, PAD_LEAD + 30.0, True, clock.sleep)
    assert clock.now == 0.0 and clock.sleeps == 0


def test_without_time_warp_where_the_player_is_the_craft_waits_on_the_pad(caplog):
    clock = Clock(refuse_warp=True)
    wait_off_the_pad(clock, 6 * 3_600.0, True, clock.sleep, interval=1.0)
    assert clock.now < 60.0 and "waits on the pad" in caplog.text


def test_the_wait_off_the_pad_can_be_called_off():
    clock = Clock()
    with pytest.raises(LaunchCancelled):
        wait_off_the_pad(clock, 6 * 3_600.0, True, clock.sleep, cancelled=lambda: True)


def test_the_pad_countdown_still_reaches_the_window():
    clock = Clock(now=6 * 3_600.0 - PAD_LEAD)
    count_down(clock, 6 * 3_600.0, "Cruise Ann", True, clock.sleep, interval=1.0)
    assert 6 * 3_600.0 <= clock.now < 6 * 3_600.0 + 5.0


def test_a_panel_the_game_refuses_does_not_stop_the_wait():
    clock = Clock()
    clock.refuse_panel = True
    wait_off_the_pad(clock, 6 * 3_600.0, True, clock.sleep, interval=1.0)
    assert clock.now >= 6 * 3_600.0 - PAD_LEAD
