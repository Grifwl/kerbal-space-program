"""Tests of the flight turn shared by the scripts: rules, file and waiting."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from ksp_control.adapters.persistence.json_flight_turn import (
    JsonFlightTurn,
    MemoryFlightTurn,
    MemoryTurnBoard,
)
from ksp_control.application.flight_turn import FlightTurn
from ksp_control.application.ports import GameUnavailableError, Notice, TurnGamePort
from ksp_control.domain.flight_turn import (
    STALE_AFTER,
    TurnEntry,
    TurnState,
    in_flight,
    may_command,
)
from ksp_control.domain.model import GameScene
from ksp_control.domain.tourism import GameAlarm

# ------------------------------------------------------------------ rules


def entry(script: str, token: str, beat: float = 0.0, **kwargs) -> TurnEntry:
    """An entry for the tests."""
    return TurnEntry(script, token, kwargs.pop("doing", script), beat, **kwargs)


def test_one_script_holds_the_turn_until_it_gives_it_up():
    state, refused = TurnState().take(entry("tourism", "a"), 0.0)
    assert refused is None and state.holder.token == "a"
    same, refused = state.take(entry("satellite", "b"), 1.0)
    assert refused.token == "a" and same.holder.token == "a"
    # Taking it again renews it; giving it up frees it.
    again, refused = state.take(entry("tourism", "a", 2.0), 2.0)
    assert refused is None and again.holder.heartbeat == 2.0
    free = again.release("a")
    assert free.holder is None
    assert again.release("b") == again               # only the holder gives it up


def test_a_dead_script_blocks_nobody():
    state, _ = TurnState().take(entry("tourism", "a", 0.0), 0.0)
    state = state.park(entry("satellite", "b", 0.0, doing="Sonda", until_ut=50.0))
    later = STALE_AFTER + 1.0
    assert state.alive(later).holder is None and state.alive(later).parked == ()
    _, refused = state.take(entry("constellation", "c", later), later)
    assert refused is None
    # A heartbeat keeps the entries alive.
    beaten = state.beat("a", later).beat("b", later)
    assert beaten.alive(later).holder is not None
    assert beaten.alive(later).parked_vessels() == {"Sonda"}


def test_parked_and_left_vessels():
    state = TurnState().park(entry("satellite", "b", doing="Sonda", until_ut=10.0,
                                   alarm_prefix="Sonda: "))
    assert state.parked_vessels() == {"Sonda"}
    assert state.parked_alarm("Sonda: Raise apoapsis")
    assert not state.parked_alarm("Mun flyby")
    state = state.leave("Sonda")                      # done with it: left, not parked
    assert state.parked_vessels() == set() and state.left == ("Sonda",)
    assert state.forget_left("Sonda").left == ("Sonda",)
    assert state.forget_left("Cruise").left == ()     # the player moved on
    assert state.unpark("Sonda").parked == ()
    dropped = state.park(entry("tourism", "a", doing="Cruise")).drop("a")
    assert dropped.parked_vessels() == set() and dropped.left == ("Sonda",)


def test_the_state_goes_through_json():
    state, _ = TurnState().take(entry("tourism", "a", 3.0, doing="flight 2"), 3.0)
    state = state.park(entry("satellite", "b", 4.0, doing="Sonda", until_ut=99.5,
                             alarm_prefix="Sonda: ")).leave("CA-40")
    assert TurnState.from_json(json.loads(json.dumps(state.to_json()))) == state
    assert TurnState.from_json({}) == TurnState()


def test_a_script_takes_command_only_where_the_player_is_not_busy():
    def may(scene, active, own=(), parked=(), left=()):
        return may_command(scene, active, set(own), set(parked), set(left))

    assert may(GameScene.SPACE_CENTER, None) and may(GameScene.TRACKING_STATION, None)
    assert not may(GameScene.EDITOR_VAB, None)
    assert may(GameScene.FLIGHT, "Sonda", own={"Sonda"})
    assert may(GameScene.FLIGHT, "Cruise", parked={"Cruise"})
    assert may(GameScene.FLIGHT, "CA-40", left={"CA-40"})
    assert not may(GameScene.FLIGHT, "Rover")         # the player's
    assert in_flight("orbiting") and in_flight("sub_orbital")
    assert not in_flight("landed") and not in_flight("pre_launch") and not in_flight(None)


# ------------------------------------------------------------------- file


def test_scripts_in_other_processes_share_the_turn_through_the_file(tmp_path):
    now = {"t": 1_000.0}
    path = tmp_path / "data" / "flight-lock.json"
    tourism = JsonFlightTurn(path, "ksp-tourism", clock=lambda: now["t"], heartbeat=False)
    satellite = JsonFlightTurn(path, "ksp-satellite", clock=lambda: now["t"], heartbeat=False)
    assert tourism.take("flight 1") is None
    holder = satellite.take("contract")
    assert holder.script == "ksp-tourism" and holder.doing == "flight 1"
    tourism.park("Cruise Ann", 5_000.0, "Cruise Ann: ")
    tourism.release()
    assert satellite.take("contract") is None
    assert satellite.state().parked_vessels() == {"Cruise Ann"}
    # The tourism script dies: its parked vessel goes stale, the satellite's
    # turn (renewed) stays.
    now["t"] += STALE_AFTER + 1.0
    satellite.beat()
    state = satellite.state()
    assert state.holder.script == "ksp-satellite" and state.parked == ()
    satellite.leave("Sonda Bob")
    satellite.close()
    assert JsonFlightTurn(path, "x", heartbeat=False).state() == TurnState(left=("Sonda Bob",))
    assert not list(tmp_path.glob("data/*.mutex")) and not list(tmp_path.glob("data/*.tmp"))


def test_a_mutex_left_by_a_dead_process_is_removed(tmp_path):
    path = tmp_path / "flight-lock.json"
    mutex = tmp_path / "flight-lock.json.mutex"
    mutex.write_text("")
    old = time.time() - 60.0
    os.utime(mutex, (old, old))
    assert JsonFlightTurn(path, "ksp-tourism", heartbeat=False).take("flight") is None


def test_an_unreadable_file_starts_afresh(tmp_path, caplog):
    path = tmp_path / "flight-lock.json"
    path.write_text("{ not json", encoding="utf-8")
    assert JsonFlightTurn(path, "ksp-tourism", heartbeat=False).take("flight") is None
    assert "Unreadable" in caplog.text


# ---------------------------------------------------------------- waiting


@dataclass
class TurnGame(TurnGamePort):
    """The game as the turn sees it; game time moves with each sleep."""

    now: float = 0.0
    current_scene: GameScene = GameScene.FLIGHT
    active: str | None = "Sonda"
    situation: str | None = "orbiting"
    is_paused: bool = False
    alarms: list[tuple[float, str]] = field(default_factory=list)
    warp: int = 0
    warps: list[int] = field(default_factory=list)   # every warp factor set
    switches: list[str] = field(default_factory=list)
    unpauses: int = 0
    notices: list[Notice] = field(default_factory=list)
    # Game seconds per real second at each warp factor.
    rates: tuple[int, ...] = (1, 5, 10, 50, 100, 1_000, 10_000, 100_000)
    on_sleep: list = field(default_factory=list)

    def tick(self, seconds: float) -> None:
        if not self.is_paused:
            self.now += seconds * self.rates[self.warp]
            for ut, _ in self.alarms:
                if ut <= self.now:
                    # A stock alarm: it stops the warp and pauses the game.
                    self.is_paused, self.warp = True, 0
                    self.alarms = [a for a in self.alarms if a[0] > self.now]
                    break
        for hook in list(self.on_sleep):
            hook(self)

    def ut(self) -> float: return self.now
    def scene(self) -> GameScene: return self.current_scene

    def active_vessel(self) -> str | None:
        return self.active if self.current_scene is GameScene.FLIGHT else None

    def active_situation(self) -> str | None:
        return self.situation if self.current_scene is GameScene.FLIGHT else None

    def switch_to(self, vessel: str) -> None:
        self.switches.append(vessel)
        self.current_scene, self.active, self.situation = GameScene.FLIGHT, vessel, "orbiting"

    def paused(self) -> bool: return self.is_paused

    def set_paused(self, paused: bool) -> None:
        if not paused and self.is_paused:
            self.unpauses += 1
        self.is_paused = paused

    def remove_alarms(self, title_prefix: str) -> int:
        before = len(self.alarms)
        self.alarms = [a for a in self.alarms if not a[1].startswith(title_prefix)]
        return before - len(self.alarms)

    def max_rails_warp(self) -> int: return 7
    def set_rails_warp(self, factor: int) -> None:
        self.warp = factor
        self.warps.append(factor)
    def show(self, notice: Notice) -> None: self.notices.append(notice)


def turn_for(game: TurnGame, board: MemoryTurnBoard, script: str = "ksp-satellite"):
    """A script's turn on a shared board, with time moving as it sleeps."""
    real = {"t": 0.0}

    def sleep(seconds: float) -> None:
        real["t"] += seconds
        if real["t"] > 100_000:
            raise AssertionError("waited forever")
        game.tick(seconds)

    return FlightTurn(MemoryFlightTurn(board, script), game, sleep=sleep,
                      clock=lambda: real["t"], poll=1.0)


def test_waiting_leaves_the_time_alone_then_takes_the_game_back_from_its_pause():
    game = TurnGame(alarms=[(20_000.0, "Sonda: Raise apoapsis")])
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    assert turn.take("contract")
    assert turn.wait_for("Sonda", 20_000.0, "Sonda: ")
    # No time warp: the time is the player's and the other scripts' (the
    # player's rule). The alarm paused the game; the script, watching,
    # unpaused it, removed the alarm and holds the turn.
    assert game.warps == []
    assert game.now >= 20_000.0 and not game.is_paused and game.unpauses == 1
    assert game.alarms == [] and game.switches == []
    assert board.state.holder.script == "ksp-satellite" and board.state.parked == ()


def test_meanwhile_another_script_may_fly_and_the_alarm_waits_for_it():
    game = TurnGame(alarms=[(500.0, "Sonda: Raise apoapsis")])
    board = MemoryTurnBoard()
    satellite = turn_for(game, board)
    tourism = MemoryFlightTurn(board, "ksp-tourism")

    def tourist_flight(sim: TurnGame) -> None:
        # The tourism script takes the turn and launches while the probe
        # waits; it is still flying when the probe's alarm goes off, and
        # lands a while later.
        if sim.now > 100.0 and board.state.holder is None and sim.active == "Sonda":
            assert tourism.take("flight 3") is None
            assert "Sonda" in board.state.parked_vessels()      # it may switch away
            sim.active = "Cruise Ann"
        if sim.now > 900.0 and sim.active == "Cruise Ann" and not sim.is_paused:
            tourism.release()
            sim.current_scene, sim.active = GameScene.SPACE_CENTER, None

    game.on_sleep.append(tourist_flight)
    assert satellite.wait_for("Sonda", 500.0, "Sonda: ")
    # The alarm paused the game while the tourist flight flew: the probe's
    # script unpaused it for that flight and waited for the turn, then took
    # the probe from the space center.
    assert game.unpauses == 1 and game.now > 900.0
    assert game.switches == ["Sonda"] and game.active == "Sonda"
    assert board.state.holder.script == "ksp-satellite"


def test_while_the_player_flies_another_vessel_the_pause_stays_for_them(caplog):
    game = TurnGame(alarms=[(300.0, "Sonda: Trim")], active="Rover", situation="landed")
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    seen = {"paused_warning": False}

    def player(sim: TurnGame) -> None:
        if sim.is_paused and sim.notices:
            # Warned while the game stays paused: the player unpauses and
            # goes to the space center.
            seen["paused_warning"] = True
            sim.is_paused = False
            sim.current_scene, sim.active = GameScene.SPACE_CENTER, None

    game.on_sleep.append(player)
    assert turn.wait_for("Sonda", 300.0, "Sonda: ")
    assert seen["paused_warning"] and game.unpauses == 0
    assert "stays paused for you" in game.notices[0].text
    assert game.switches == ["Sonda"]


def test_a_pause_after_the_script_unpaused_belongs_to_the_player():
    game = TurnGame(alarms=[(300.0, "Sonda: Trim")], active="Cruise Ann")
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    tourism = MemoryFlightTurn(board, "ksp-tourism")
    tourism.take("flight 3")
    state = {"phase": 0}

    def others(sim: TurnGame) -> None:
        if state["phase"] == 0 and sim.unpauses == 1:
            # The tourism flight lands and is recovered, but the player
            # pauses the game.
            tourism.release()
            sim.current_scene, sim.active = GameScene.SPACE_CENTER, None
            sim.is_paused = True
            state["phase"] = 1
        elif state["phase"] == 1 and sim.now >= 300.0:
            state["phase"] = 2
        elif state["phase"] == 2:
            sim.is_paused = False                     # the player, later
            state["phase"] = 3

    game.on_sleep.append(others)
    assert turn.wait_for("Sonda", 300.0, "Sonda: ")
    assert game.unpauses == 1                          # only the alarm's pause
    assert game.switches == ["Sonda"]                  # from the space center


def test_taking_the_turn_waits_for_the_holder_and_can_be_cancelled():
    game = TurnGame()
    board = MemoryTurnBoard()
    tourism = MemoryFlightTurn(board, "ksp-tourism")
    tourism.take("flight 1")
    turn = turn_for(game, board)
    assert not turn.take("contract", cancelled=lambda: True)
    game.on_sleep.append(lambda sim: tourism.release())
    assert turn.take("contract")
    assert board.state.holder.script == "ksp-satellite"


def test_a_vessel_in_flight_is_busy_unless_a_script_parked_or_left_it():
    game = TurnGame(active="Rover", situation="flying")
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    assert turn.busy_vessel() == "Rover"
    assert turn.busy_vessel(own={"Rover"}) is None
    game.situation = "landed"
    assert turn.busy_vessel() is None
    game.active, game.situation = "Sonda", "orbiting"
    MemoryFlightTurn(board, "ksp-satellite").park("Sonda", 10.0)
    assert turn.busy_vessel() is None
    board.state = TurnState(left=("Sonda",))
    assert turn.busy_vessel() is None
    game.current_scene = GameScene.SPACE_CENTER
    assert turn.busy_vessel() is None


def test_release_leaves_the_vessel_in_orbit_for_the_others():
    game = TurnGame(active="Sonda")
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    turn.take("contract")
    turn.release(leave="Sonda")
    assert board.state.holder is None and board.state.left == ("Sonda",)
    turn.release(leave="Other")                       # not active: nothing left
    assert board.state.left == ("Sonda",)


def test_alarms_of_parked_scripts_are_theirs_alone():
    game = TurnGame()
    board = MemoryTurnBoard()
    MemoryFlightTurn(board, "ksp-satellite").park("Sonda", 10.0, "Sonda: ")
    turn = turn_for(game, board, "ksp-tourism")
    alarms = [GameAlarm("Sonda: Raise apoapsis", 600.0), GameAlarm("Mun flyby", 900.0)]
    assert [a.title for a in turn.foreign_alarms(alarms)] == ["Mun flyby"]


def test_the_game_not_answering_is_waited_out():
    game = TurnGame(alarms=[(50.0, "Sonda: Trim")])
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    calls = {"n": 0}
    real_ut = game.ut

    def flaky() -> float:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise GameUnavailableError("scene loading")
        return real_ut()

    game.ut = flaky  # type: ignore[method-assign]
    assert turn.wait_for("Sonda", 50.0, "Sonda: ")


# ------------------------------------------------------------------ queue


def test_the_turn_goes_to_the_scripts_in_the_order_they_asked():
    state, _ = TurnState().take(entry("tourism", "a"), 0.0)
    state, ahead = state.take(entry("satellite", "b"), 1.0)
    assert ahead.token == "a" and [q.token for q in state.queue] == ["b"]
    state, ahead = state.take(entry("constellation", "c"), 2.0)
    assert [q.token for q in state.queue] == ["b", "c"]
    # The tourism campaign gives the turn up between rounds and asks again
    # at once: it goes to the back, behind those already waiting.
    state, ahead = state.release("a").take(entry("tourism", "a", 3.0), 3.0)
    assert ahead.token == "b" and [q.token for q in state.queue] == ["b", "c", "a"]
    # The constellation asks again before the satellite: still not its turn.
    state, ahead = state.take(entry("constellation", "c", 4.0), 4.0)
    assert ahead.token == "b" and [q.token for q in state.queue] == ["b", "c", "a"]
    state, ahead = state.take(entry("satellite", "b", 5.0), 5.0)
    assert ahead is None and state.holder.token == "b"
    assert [q.token for q in state.queue] == ["c", "a"]


def test_a_dead_or_tired_waiter_loses_its_place():
    state, _ = TurnState().take(entry("tourism", "a"), 0.0)
    state, _ = state.take(entry("satellite", "b", 0.0), 0.0)
    assert state.leave_queue("b").queue == ()
    # Nobody renews the satellite's place: it goes stale.
    later = STALE_AFTER + 1.0
    state, ahead = state.release("a").take(entry("tourism", "a", later), later)
    assert ahead is None and state.holder.token == "a"
    assert TurnState.from_json(json.loads(json.dumps(state.to_json()))) == state


def test_a_campaign_asking_again_at_once_does_not_keep_the_turn_from_a_waiting_alarm():
    game = TurnGame(alarms=[(300.0, "Sonda: Trim")], active="Cruise Ann")
    board = MemoryTurnBoard()
    satellite = turn_for(game, board)
    tourism = MemoryFlightTurn(board, "ksp-tourism")
    tourism.take("flight 1")
    rounds = {"n": 0}

    def campaign(sim: TurnGame) -> None:
        # Between rounds the campaign gives the turn up and asks again in
        # the same instant (well within the satellite's poll).
        holder = board.state.holder
        if holder is not None and holder.script == "ksp-tourism" and sim.now > 400.0:
            rounds["n"] += 1
            tourism.release()
            sim.current_scene, sim.active = GameScene.SPACE_CENTER, None
            tourism.take(f"flight {rounds['n'] + 1}")

    game.on_sleep.append(campaign)
    assert satellite.wait_for("Sonda", 300.0, "Sonda: ")
    assert rounds["n"] == 1 and board.state.holder.script == "ksp-satellite"
    assert [q.script for q in board.state.queue] == ["ksp-tourism"]


# ------------------------------------------------- parked alarms come first


def _parked_satellite(board: MemoryTurnBoard, game: TurnGame, alarm_ut: float,
                      next_alarm: float | None = None) -> MemoryFlightTurn:
    """A satellite parked for an alarm; at it, it maneuvers and parks again."""
    satellite = MemoryFlightTurn(board, "ksp-satellite")
    satellite.park("Sonda", alarm_ut, "Sonda: ")
    game.alarms.append((alarm_ut, "Sonda: Raise apoapsis"))
    state = {"since": None}

    def maneuver(sim: TurnGame) -> None:
        if state["since"] is None and sim.is_paused and board.state.holder is None:
            # Its alarm went off: it takes the turn back and unpauses.
            assert satellite.take("Sonda") is None
            satellite.unpark("Sonda")
            sim.set_paused(False)
            state["since"] = sim.now
        elif state["since"] is not None and sim.now > state["since"] + 120.0:
            satellite.release()
            if next_alarm is not None:
                satellite.park("Sonda", next_alarm, "Sonda: ")
            state["since"] = float("inf")

    game.on_sleep.append(maneuver)
    return satellite


def test_a_job_that_would_run_into_a_parked_alarm_waits_for_that_maneuver():
    game = TurnGame(current_scene=GameScene.SPACE_CENTER, active=None)
    board = MemoryTurnBoard()
    _parked_satellite(board, game, 1_800.0, next_alarm=50_000.0)
    tourism = turn_for(game, board, "ksp-tourism")
    assert tourism.make_room("Passatgers flight 1", 4_500.0)
    # Without warping, it let the satellite fly its maneuver at its alarm
    # and went ahead once the probe parked again far enough.
    assert game.warps == []
    assert game.now > 1_800.0 + 120.0
    assert board.state.holder.script == "ksp-tourism"
    assert board.state.parked[0].until_ut == 50_000.0


def test_a_launch_window_is_waited_for_on_the_ground_without_warp():
    game = TurnGame(current_scene=GameScene.SPACE_CENTER, active=None, situation=None,
                    alarms=[(3_000.0, "Launch of Sonda: launch window")])
    board = MemoryTurnBoard()
    turn = turn_for(game, board)
    assert turn.take("satellite contract")
    assert turn.wait_for("Launch of Sonda", 3_000.0, "Launch of Sonda: ", on_ground=True)
    assert game.warps == [] and game.switches == [] and game.alarms == []
    assert board.state.holder.script == "ksp-satellite" and board.state.parked == ()


def test_a_job_that_fits_before_the_parked_alarm_goes_at_once():
    game = TurnGame(current_scene=GameScene.SPACE_CENTER, active=None)
    board = MemoryTurnBoard()
    _parked_satellite(board, game, 20_000.0)
    tourism = turn_for(game, board, "ksp-tourism")
    assert tourism.make_room("Passatgers flight 1", 4_500.0)
    assert game.now == 0.0 and board.state.holder.script == "ksp-tourism"
    # Its own parked vessels never stand in its way.
    tourism._port.park("Cruise", 100.0)
    assert tourism.parked_before(30_000.0).doing == "Sonda"


def test_waiting_for_a_parked_alarm_can_be_called_off():
    game = TurnGame(current_scene=GameScene.SPACE_CENTER, active=None)
    board = MemoryTurnBoard()
    _parked_satellite(board, game, 1_800.0)
    tourism = turn_for(game, board, "ksp-tourism")
    assert not tourism.make_room("flight", 4_500.0, cancelled=lambda: game.now > 100.0)
    assert board.state.holder is None and board.state.queue == ()
