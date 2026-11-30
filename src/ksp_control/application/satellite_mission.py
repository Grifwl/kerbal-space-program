"""Use case: fly one satellite positioning contract, from accepting it to the last burn.

Steps (see ``domain.satellite`` for the orbital mechanics):

1. **Contract**: an accepted satellite contract around the body is flown
   first; only without one is the best offered contract accepted. Its
   orbit comes from the contract text; when it is so eccentric that the
   game checks where its periapsis lies, the text must say where (the
   argument of periapsis), and the apoapsis burn waits for that point.
2. **Launch window**: the next time the launch site passes under the
   target plane. Game alarms that would go off before the launch (plus a
   margin for the climb) stop the mission before anything happens. With
   a shared flight turn and a window further than ``alarm_threshold``
   (plus ``LAUNCH_ALARM_LEAD``), the contract is accepted, a game alarm
   is set ``LAUNCH_ALARM_LEAD`` before the window and the turn is given
   up meanwhile (``FlightTurn.wait_for`` on the ground), so the other
   scripts may fly; when it goes off, the window is worked out again and
   the launch goes on.
3. **Launch**: the craft is launched and renamed after an invented person
   ("Sonda John Doe"), different from every other vessel, and its design
   is recorded for the economy monitor.
4. **Parking orbit**: the director flies to a circular orbit on the
   heading of the target plane.
5. **Burns**: the plane change (usually small after a launch window), the
   burn that raises the apoapsis and the one that raises the periapsis.
   A burn due within ``alarm_threshold`` is executed at once (warping to
   it). A later one, and the ones after it, are left as maneuver nodes,
   each with a game alarm that pauses the game and rings; the mission then
   waits while the player plays (``wait``), and executes the burn itself
   when its alarm time comes. Without ``wait`` it stops there and leaves
   the burns to the player. After each executed burn the next ones are
   planned again from the real orbit.

When an alarm time comes the probe must be the active vessel:

* if it is, the burn goes ahead (once the player unpauses the game the
  alarm paused);
* from the space center or the tracking station, the mission switches to
  it (loading the flight scene);
* while the player flies another vessel, or is in a building or an editor,
  it takes nothing from them: it warns on screen and in the log every
  ``WARNING_INTERVAL`` and waits until they switch to the probe or go to
  the space center.

With a shared flight turn (``FlightTurn``) the mission waits for the
turn before doing anything, and refuses to launch or switch vessels while
the player is in the middle of a flight with another vessel. While it
waits for an alarm the probe is parked and the turn given up, so the other
scripts may fly; meanwhile, while the probe is the active vessel and
nobody holds the turn, time is warped towards the alarm. When the alarm
goes off it pauses the game; the mission, which is watching, unpauses it,
removes the alarm and takes the probe back if it may: the turn is free and
the player is in the space center, the tracking station or on a vessel
parked or left by a script. If another script is flying, the game is
unpaused for it and the mission waits for the turn; if the player is busy
with another vessel, the pause stays and the warnings above repeat. The
burns are always planned again once the turn is back. Alarms of scripts
parked waiting for them do not stop a launch. When the mission ends the
probe, left active in orbit, is recorded as left: the other scripts may
switch away from it.

A contract already accepted whose probe is in orbit is **resumed** instead
of launching another probe. Each launched probe is written down against
its contract (``SatelliteMissionsPort``, keyed by the orbit the contract
asks for); that record decides, the probe's plane only confirming it. A
contract with no record (launched before the registry existed) falls back
on the plane: a probe of ours, named with the prefix, in the contract's
plane and recorded for no other contract; that is only trusted for an
orbit inclined enough for its plane to be distinctive. Once resumed: where the mission stands comes from the probe's
orbit (``mission_step``), and the burns still to do are planned from it.
That covers a run stopped while waiting, the game closed meanwhile, or
burns flown by hand in between. Once both apsides are up, small trim
burns at the apsides bring them within ``TRIM_TOLERANCE`` of the target.

**Moving a probe.** With no contract under way, offers to move a vessel
already in space are looked at before any new probe is launched. Only
probes recorded for satellite contracts that still exist qualify: an
offer to move any other vessel of the player (a relay, a probe renamed or
launched by hand), or a vessel that is gone, is declined so that KSP
offers something else in its place (``OfferCleanup``, shared with the
tourist campaign). A probe whose fuel does not cover the move (its
delta-v, as recorded the last time the script flew it, or measured by
switching to it, against ``move_delta_v`` plus a margin) gets its offer
declined; the best paid offer it can fly is accepted, and the probe is
flown to the new orbit like a resumed one: plane change, then apsis burns
(``plan_trim``). Without such an offer, a new probe is launched.

Before the apoapsis burn, KSP's predicted path is checked for an encounter
with another body (the Mun, whose sphere of influence reaches down to
orbits like the contracts' ones): both the transfer up to the periapsis
burn and the final orbit after it. The transfer is delayed by whole laps of
the parking orbit until both are clear; failing that, until the transfer
is clear and the final orbit only meets the body well after the last burn
(the contract completes once the satellite has held the orbit for ten
seconds, before the body pulls it away).

The apoapsis and periapsis burns stop as soon as the real orbit reaches
the target altitude, rather than on the node's delta-v alone. After each
burn the orbit and its deviation from the target, measured as the game
does, are logged.

A stop request (first Ctrl+C) never interrupts a climb or a burn: before
the lift-off (the countdown included) it calls the launch off, leaving the
vessel on the pad; afterwards (also while waiting for an alarm) the
remaining burns are left as nodes with alarms instead of being executed.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from ksp_control.application.flight_turn import FlightTurn
from ksp_control.application.ports import (
    Notice,
    NoticeLevel,
    NoticePlacement,
    SatelliteGamePort,
    SatelliteMissionsPort,
    VesselDesignsPort,
)
from ksp_control.application.satellite_flight import LaunchCancelled, SatelliteFlightDirector
from ksp_control.domain.constellation import Orbit, format_duration
from ksp_control.domain.model import GameScene
from ksp_control.domain.satellite import (
    KSC_LAUNCH_PAD,
    PLANE_CHANGE,
    RAISE_APOAPSIS,
    RAISE_PERIAPSIS,
    STEP_DONE,
    STEP_PERIAPSIS,
    STEP_PLANE,
    STEP_TRANSFER,
    STEP_TRIM,
    TRIM_APOAPSIS,
    TRIM_PERIAPSIS,
    LaunchWindow,
    MissionEstimate,
    PlannedBurn,
    SatelliteContract,
    TargetOrbit,
    PROBE_PLANE_DEGREES,
    can_move,
    choose_contract,
    contract_key,
    estimate_mission,
    find_probe,
    launch_window,
    mission_step,
    move_delta_v,
    move_offers,
    orbit_after,
    orbit_deviation,
    plan_periapsis_burn,
    plan_plane_change,
    plan_transfer,
    plan_trim,
    plane_identifies_probe,
    relative_inclination,
    unique_vessel_name,
)
from ksp_control.domain.contract_offers import OfferCleanup, movable_probes
from ksp_control.domain.tourism import (
    ContractStatus,
    FlightTelemetry,
    GameAlarm,
    alarm_in_the_way,
    burn_time,
)

logger = logging.getLogger(__name__)

# Game seconds from the lift-off until the probe is in its parking orbit,
# at the worst (the turn is held meanwhile).
CLIMB_TIME = 1_800.0
# Game seconds added to the burns flown at once, for planning and turning.
TURN_SLACK = 600.0
# Times the launch window is worked out again after waiting for a parked
# script's maneuver, before launching anyway.
MAX_ROOM_TRIES = 5

# Game seconds between now and the earliest launch: the launch itself
# (loading the flight scene) takes a while.
LAUNCH_PREPARATION = 120.0
# Game seconds before a far launch window at which its alarm goes off:
# time to take the turn back, wait off the pad and roll out.
LAUNCH_ALARM_LEAD = 900.0
# Earliest burn after the previous step, in game seconds: time to turn.
BURN_LEAD = 90.0
# Real seconds KSP is given to update the predicted path after a node is
# added, before it is read.
PATH_UPDATE_DELAY = 0.5
# A plane change node whose predicted orbit is further than this from the
# target plane (in degrees) was planned wrongly.
PLANE_CHECK_DEGREES = 0.5
# Real seconds between two readings while waiting for an alarm, and
# between two warnings while the player is on another vessel.
WAIT_POLL = 2.0
WARNING_INTERVAL = 30.0
# Trim burns never take the periapsis below this altitude, in metres.
MIN_TRIM_ALTITUDE = 75_000.0
# Game seconds the final orbit must stay clear of other bodies after the
# last burn when no lap gives a final orbit clear for good: the contract
# needs ten seconds of stability; an hour leaves room for a late burn.
FINAL_ORBIT_CLEARANCE = 3600.0


class MissionError(RuntimeError):
    """The mission cannot start or go on; the vessel (if any) is left safe."""


@dataclass(frozen=True)
class MissionOptions:
    """How to fly the mission.

    Attributes:
        craft: VAB craft to launch.
        vessel_prefix: First word of the vessel's name.
        body: Body the contract orbit must be around.
        use_launch_window: Wait on the pad for the target plane.
        alarm_threshold: Game seconds; a burn due sooner is executed at
            once, a later one is left as a node with an alarm.
        alarm_lead: Game seconds between an alarm and the start of its burn.
        alarm_margin: Game seconds after the launch that must be free of
            game alarms; ``None`` ignores them.
        max_encounter_laps: Laps of the parking orbit the apoapsis burn may
            be delayed to avoid an encounter.
        wait: Keep running until a far burn's alarm and execute it (else
            stop once the nodes and alarms are set).
    """

    craft: str
    vessel_prefix: str = "Sonda"
    body: str = "Kerbin"
    use_launch_window: bool = True
    alarm_threshold: float = 3600.0
    alarm_lead: float = 300.0
    alarm_margin: float | None = 3600.0
    max_encounter_laps: int = 20
    wait: bool = True


@dataclass(frozen=True)
class MissionPreview:
    """What the mission would do now, without touching anything.

    Attributes:
        contracts: Every satellite contract seen.
        contract: The one that would be flown, or ``None``.
        window: The launch window, or ``None`` (no window wanted, or the
            target inclination is below the latitude of the site).
        estimate: Delta-v of the burns after the parking orbit.
        alarm: A game alarm that would stop the mission, if any.
        now: Universal time of the preview.
        probe: The probe already in orbit for the contract, which would be
            resumed instead of launching one, if any.
        moves: What would happen to each offer to move one of our probes,
            one line each.
    """

    contracts: tuple[SatelliteContract, ...]
    contract: SatelliteContract | None
    window: LaunchWindow | None
    estimate: MissionEstimate | None
    alarm: GameAlarm | None
    now: float
    probe: str | None = None
    moves: tuple[str, ...] = ()


@dataclass(frozen=True)
class MissionResult:
    """How the mission ended.

    Attributes:
        contract: The contract flown.
        accepted: Whether this run accepted it.
        vessel: Name of the launched vessel.
        executed: Burns executed, in order.
        scheduled: Burns left as maneuver nodes with alarms, in order.
        orbit: The vessel's orbit at the end.
        stopped: Whether a stop request cut the run short.
    """

    contract: SatelliteContract
    accepted: bool
    vessel: str
    executed: tuple[PlannedBurn, ...]
    scheduled: tuple[PlannedBurn, ...]
    orbit: Orbit | None
    stopped: bool


class SatelliteMission:
    """Flies one satellite contract, as the module docstring describes.

    Responsibilities: choose and accept the contract, time the launch,
    launch and name the probe, have the director reach the parking orbit,
    then plan the burns, executing the near ones and leaving the far ones
    as nodes with alarms.

    Usage notes: ``run`` blocks for the whole mission (minutes to tens of
    minutes of real time). ``request_stop`` may be called from a signal
    handler.
    """

    def __init__(self, game: SatelliteGamePort, director: SatelliteFlightDirector,
                 options: MissionOptions, person_name: Callable[[], str],
                 designs: VesselDesignsPort | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 missions: SatelliteMissionsPort | None = None,
                 turn: FlightTurn | None = None) -> None:
        """Create the mission.

        Args:
            game: Port to the game.
            director: Flies the vessel.
            options: How to fly.
            person_name: Source of invented names for the vessel.
            designs: Where to record the craft of the vessel; ``None``:
                nowhere.
            sleep: Function used to wait (real time).
            clock: Monotonic clock (real time), in seconds.
            missions: Where each probe is written down against its
                contract; ``None``: nowhere (resuming then relies on the
                probe's plane).
            turn: The flight turn shared with the other scripts; ``None``
                runs as if alone (waiting for alarms the old way).
        """
        self._turn = turn
        self._clock = clock
        self._missions = missions
        self._game = game
        self._director = director
        self._options = options
        self._person_name = person_name
        self._designs = designs
        self._sleep = sleep
        self._stop = False
        self._vessel = ""

    def request_stop(self) -> None:
        """Ask the mission to stop at the next safe point."""
        self._stop = True

    # -------------------------------------------------------------- preview

    def preview(self) -> MissionPreview:
        """Say what the mission would do, changing nothing in the game.

        Returns:
            The preview.
        """
        options = self._options
        contracts = tuple(self._game.read_satellite_contracts())
        rotation = self._game.body_rotation(options.body)
        contract = choose_contract(list(contracts), rotation.radius, options.body)
        window = estimate = alarm = None
        probe = self._probe_for(contract)
        if probe is not None:
            return MissionPreview(contracts, contract, None, None, None, rotation.ut, probe)
        moves: tuple[str, ...] = ()
        if contract is None or contract.status is not ContractStatus.ACTIVE:
            moves = tuple(self._judge_moves(list(contracts), rotation.radius, act=False)[1])
        if contract is not None and contract.target is not None:
            window = self._window(contract.target, KSC_LAUNCH_PAD,
                                  rotation.ut + LAUNCH_PREPARATION)
            estimate = estimate_mission(rotation.mu, rotation.radius,
                                        self._director_altitude(), contract.target)
            alarm = self._alarm_in_the_way(rotation.ut, window)
        return MissionPreview(contracts, contract, window, estimate, alarm, rotation.ut,
                              moves=moves)

    # ------------------------------------------------------------------ run

    def run(self) -> MissionResult:
        """Fly the mission, holding the flight turn (when shared) meanwhile.

        Returns:
            The result, once every burn is executed or left with an alarm.

        Raises:
            MissionError: When there is no contract to fly, an alarm is in
                the way, accepting fails, the burns cannot be planned, the
                player is in the middle of another flight, or a stop came
                while waiting for the turn.
            SatelliteFlightError: When the flight fails.
            GameUnavailableError: When the game stops answering.
        """
        if self._turn is not None and not self._turn.take(
                f"satellite contract ({self._options.craft})", cancelled=lambda: self._stop):
            raise MissionError("stopped while waiting for the flight turn")
        try:
            return self._run()
        finally:
            if self._turn is not None:
                self._turn.release(leave=self._vessel or None)

    def _run(self) -> MissionResult:
        """Fly the mission (see ``run``).

        Returns:
            The result.
        """
        options = self._options
        contracts = self._game.read_satellite_contracts()
        rotation = self._game.body_rotation(options.body)
        contract = choose_contract(contracts, rotation.radius, options.body)
        if contract is None or contract.status is not ContractStatus.ACTIVE:
            # Nothing under way: moving one of our probes comes before a
            # new one.
            move, _ = self._judge_moves(contracts, rotation.radius, act=True)
            if move is not None:
                self._make_room(f"moving {move.moves}", options.alarm_threshold + TURN_SLACK)
                return self._take_move(move, rotation.radius)
        if contract is None or contract.target is None:
            raise MissionError(_why_no_contract(contracts, options.body))
        target = contract.target
        logger.info("Contract \"%s\" (%s, %s funds): %s", contract.title, contract.status.value,
                    f"{contract.reward:,.0f}", target.describe())
        probe = self._probe_for(contract)
        if probe is not None:
            self._make_room(f"resuming {probe}", options.alarm_threshold + TURN_SLACK)
            return self._resume(contract, probe, rotation.radius)

        accepted = False
        while True:
            window = self._window(target, KSC_LAUNCH_PAD, rotation.ut + LAUNCH_PREPARATION)
            if self._far_window(window, rotation.ut):
                # Waited for with an alarm, without the turn: the checks
                # below are made once the window is near. A player in the
                # middle of another flight is told so at once, as before.
                self._check_no_flight()
                accepted = self._accept(contract) or accepted
                self._wait_for_window(window)
                rotation = self._game.body_rotation(options.body)
                continue
            for _ in range(MAX_ROOM_TRIES):
                # Held from now until the probe parks: the wait for the
                # window, the climb and the burns near enough to fly at
                # once.
                wait = (window.ut - rotation.ut) if window is not None else LAUNCH_PREPARATION
                duration = wait + CLIMB_TIME + options.alarm_threshold
                if self._turn is None or self._turn.parked_before(rotation.ut + duration) is None:
                    break
                self._make_room(f"launching {options.craft}", duration)
                rotation = self._game.body_rotation(options.body)
                window = self._window(target, KSC_LAUNCH_PAD, rotation.ut + LAUNCH_PREPARATION)
            if not self._far_window(window, rotation.ut):
                break
            # Making room for the others' maneuvers pushed it to a later
            # window: wait for that one with an alarm too.
        alarm = self._alarm_in_the_way(rotation.ut, window)
        if alarm is not None:
            raise MissionError(
                f"game alarm \"{alarm.title}\" goes off in {format_duration(alarm.seconds_away)}, "
                "before the probe would be in orbit: deal with it first (or lower "
                "--alarm-margin)")
        if self._stop:
            raise MissionError("stopped before the launch")
        accepted = self._accept(contract) or accepted

        if window is not None:
            # Off the pad: the probe core drains the battery while it waits.
            try:
                self._director.wait_off_the_pad(window.ut, cancelled=lambda: self._stop)
            except LaunchCancelled as error:
                raise MissionError("stopped before the launch") from error
        self._check_no_flight()
        name = unique_vessel_name(options.vessel_prefix, self._game.vessel_names(),
                                  self._person_name)
        self._vessel = self._game.launch(options.craft, [], name)
        if self._designs is not None:
            self._designs.record(self._vessel, options.craft)
        if self._missions is not None:
            self._missions.record(contract_key(contract), self._vessel)
        logger.info("%s on the launch pad", self._vessel)

        # The window again, from where the vessel really stands.
        heading, launch_ut = 90.0, None
        if options.use_launch_window:
            rotation = self._game.body_rotation(options.body)
            window = self._window(target, self._game.launch_site(), rotation.ut + 5.0)
        if window is not None:
            heading, launch_ut = window.heading, window.ut
            logger.info("Launch window in %s, %s pass: heading %.1f°",
                        format_duration(window.ut - rotation.ut),
                        "northbound" if window.ascending else "southbound", window.heading)
        self._director.ascend(heading, launch_ut, cancelled=lambda: self._stop)
        self._note_delta_v()

        executed, scheduled = self._burns(target, rotation.radius)
        orbit = self._game.orbit_elements()
        return MissionResult(contract, accepted, self._vessel, tuple(executed), tuple(scheduled),
                             orbit, self._stop)

    def _accept(self, contract: SatelliteContract) -> bool:
        """Accept the contract if it is still an offer.

        Args:
            contract: The contract to fly.

        Returns:
            True when this call accepted it.

        Raises:
            MissionError: When the game does not accept it.
        """
        if contract.status is not ContractStatus.OFFERED:
            return False
        status = self._game.contract_status(contract.contract_id)
        if status is ContractStatus.ACTIVE:
            return False  # accepted before a wait for the launch window
        logger.info("Accepting the contract")
        self._game.accept_contract(contract.contract_id)
        status = self._game.contract_status(contract.contract_id)
        if status is not ContractStatus.ACTIVE:
            raise MissionError(f"the game did not accept the contract (it is {status.value})")
        return True

    def _far_window(self, window: LaunchWindow | None, now: float) -> bool:
        """Whether a launch window is far enough to wait for it with an alarm.

        Only with a shared flight turn (the others fly meanwhile) and when
        the mission waits for its alarms at all.

        Args:
            window: The launch window, if any.
            now: Universal time now.

        Returns:
            True when its alarm would go off more than ``alarm_threshold``
            from now.
        """
        return (window is not None and self._turn is not None and self._options.wait
                and window.ut - LAUNCH_ALARM_LEAD - now > self._options.alarm_threshold)

    def _wait_for_window(self, window: LaunchWindow) -> None:
        """Wait for a far launch window without holding the turn.

        A game alarm goes off ``LAUNCH_ALARM_LEAD`` before the window (it
        pauses the game and rings, like the burns' ones); meanwhile the
        turn is free for the other scripts, and time is warped while
        nobody plays. The accepted contract stays: a run stopped here
        launches for it the next time.

        Args:
            window: The launch window.

        Raises:
            MissionError: When a stop is requested meanwhile.
        """
        assert self._turn is not None
        label = f"Launch of {self._options.craft}"
        prefix = f"{label}: "
        alarm_ut = window.ut - LAUNCH_ALARM_LEAD
        self._game.remove_alarms(prefix)
        self._game.set_alarm(alarm_ut, f"{prefix}launch window",
                             f"{'Northbound' if window.ascending else 'Southbound'} launch "
                             f"window, heading {window.heading:.1f}°; the ksp-satellite script "
                             "takes over")
        logger.info("Launch window in %s: an alarm %s before it, and other scripts may fly "
                    "meanwhile", format_duration(window.ut - self._game.ut()),
                    format_duration(LAUNCH_ALARM_LEAD))
        if not self._turn.wait_for(label, alarm_ut, prefix, cancelled=lambda: self._stop,
                                   on_ground=True):
            raise MissionError("stopped before the launch: the contract stays accepted, and the "
                               "next run launches for it (its alarm stays for you)")

    # --------------------------------------------------------------- resume

    def _probe_for(self, contract: SatelliteContract | None) -> str | None:
        """The probe already in orbit for an accepted contract, if any.

        Args:
            contract: The contract to fly.

        Returns:
            The probe's name, or ``None`` (also for an offered contract).
        """
        if (contract is None or contract.target is None
                or contract.status is not ContractStatus.ACTIVE):
            return None
        options = self._options
        target = contract.target
        key = contract_key(contract)
        recorded = self._missions.vessel_for(key) if self._missions is not None else None
        if contract.moves is not None:
            # A contract to move a probe names it.
            recorded = contract.moves
        if recorded is not None:
            orbiting = self._game.orbiting_vessels(options.body, recorded)
            orbit = orbiting.get(recorded)
            if orbit is None:
                logger.warning("%s, recorded for this contract, is no longer in orbit around "
                               "%s: a new probe is needed", recorded, options.body)
                return None
            angle = math.degrees(relative_inclination(orbit.normal, target.normal()))
            if angle > PROBE_PLANE_DEGREES:
                logger.info("%s is %.1f° off the contract's plane: the resumed mission starts "
                            "with a plane change", recorded, angle)
            return recorded
        # No record (a probe launched before the registry): its plane, if
        # distinctive, and no other contract's probe.
        if not plane_identifies_probe(target):
            return None
        taken = set(self._missions.vessels().values()) if self._missions is not None else set()
        candidates = {name: orbit for name, orbit in self._game.orbiting_vessels(
            options.body, f"{options.vessel_prefix} ").items() if name not in taken}
        return find_probe(candidates, target)

    def _resume(self, contract: SatelliteContract, probe: str,
                body_radius: float, accepted: bool = False) -> MissionResult:
        """Carry on with the probe already in orbit for the contract.

        For a contract to move the probe, the burns go from whatever orbit
        it is in: a plane change if needed, then apsis burns either way.

        Args:
            contract: The contract.
            probe: The probe's name.
            body_radius: Radius of the body, in metres.
            accepted: Whether this run accepted the contract.

        Returns:
            The result, as for a new probe.
        """
        target = contract.target
        assert target is not None
        self._vessel = probe
        if self._missions is not None:
            self._missions.record(contract_key(contract), probe)
        if self._game.active_vessel() != probe:
            self._check_no_flight({probe})
            logger.info("Taking command of %s", probe)
            self._game.switch_to(probe)
        orbit = self._orbit()
        self._note_delta_v()
        general = contract.moves is not None
        step = mission_step(orbit, target, body_radius)
        if general and step != STEP_PLANE:
            # Moving from any orbit: apsis burns, whichever way they go.
            step = STEP_TRIM if step != STEP_DONE else STEP_DONE
        logger.info("%s %s for this contract: %s", "Moving" if general else "Resuming with",
                    probe, _STEP_NAMES[step])
        self._log_orbit("Now", target, body_radius)
        executed, scheduled = self._burns(target, body_radius, step, general)
        return MissionResult(contract, accepted, probe, tuple(executed), tuple(scheduled),
                             self._game.orbit_elements(), self._stop)

    # --------------------------------------------------------------- burns

    def _burns(self, target: TargetOrbit, body_radius: float, step: int = STEP_PLANE,
               general: bool = False) -> tuple[list[PlannedBurn], list[PlannedBurn]]:
        """Execute the near burns and leave the far ones as nodes with alarms.

        Args:
            target: The target orbit.
            body_radius: Radius of the body, in metres.
            step: Where the mission stands (see ``mission_step``).
            general: The probe starts from any orbit (a move): after the
                plane change, apsis burns either way instead of the
                transfer from a low parking orbit.

        Returns:
            The executed and the scheduled burns.

        Raises:
            MissionError: When the orbit cannot be read or a burn cannot be
                planned.
        """
        executed: list[PlannedBurn] = []
        while step < STEP_DONE:
            orbit = self._orbit()
            now = self._game.ut()
            burns = self._remaining(orbit, now + BURN_LEAD, target, body_radius, step,
                                    general)
            if not burns:
                break
            first = burns[0]
            if first.label == RAISE_APOAPSIS:
                burns = self._clear_of_encounters(orbit, burns)
                first = burns[0]
            wait = first.ut - now
            if self._stop or wait > self._options.alarm_threshold:
                alarm_ut = self._schedule(burns)
                # Whoever waits next (this mission, another script or the
                # player) warps with the probe as it is: sun on its panels.
                self._face_the_sun()
                if self._stop or not self._options.wait or not self._wait_for(alarm_ut):
                    return executed, burns
                # The alarm time has come: plan again from the real orbit,
                # with fresh nodes and no stale alarms.
                self._game.remove_alarms(self._alarm_prefix)
                continue
            if first.label == PLANE_CHANGE:
                first = self._checked_plane_change(first, target)
            self._director.execute(first, stop=_reached(first, target))
            executed.append(first)
            self._note_delta_v()
            self._log_orbit(f"After the {first.label.lower()}", target, body_radius)
            step = {PLANE_CHANGE: STEP_TRIM if general else STEP_TRANSFER,
                    RAISE_APOAPSIS: STEP_PERIAPSIS}.get(first.label, STEP_TRIM)
        # Done: the probe stays in its orbit for good, often active while
        # the player warps.
        self._face_the_sun()
        return executed, []

    def _face_the_sun(self) -> None:
        """Turn the probe sideways to the sun and report what its panels make.

        Only while the probe is the active vessel (commands act on it);
        see ``SatelliteFlightDirector.face_the_sun``. A probe in sunlight
        whose panels make nothing even so (broken or retracted panels)
        gets a warning, with its battery, so the player can check it
        before a long warp; in the planet's shadow the log only says so.
        """
        if self._game.active_vessel() != self._vessel:
            return
        state = self._director.face_the_sun()
        if state is None:
            return
        if state.power > 0.0:
            logger.info("%s: %s", self._vessel, state.describe())
            return
        if state.in_shadow:
            logger.info("%s is in the shadow of the planet: no solar power until it comes out; "
                        "battery %s/%s EC", self._vessel, f"{state.charge:,.0f}",
                        f"{state.capacity:,.0f}")
            return
        message = (f"{self._vessel}: its solar panels make nothing in the sunlight (retracted, "
                   f"broken or facing away); battery {state.charge:,.0f}/{state.capacity:,.0f} "
                   "EC: check it before warping for long")
        logger.warning(message)
        self._game.show(Notice(message, NoticeLevel.WARNING, NoticePlacement.BANNER, 10.0))

    def _log_orbit(self, when: str, target: TargetOrbit, body_radius: float) -> None:
        """Log the vessel's orbit and its deviation from the target.

        Args:
            when: Start of the line (``After the plane change``).
            target: The target orbit.
            body_radius: Radius of the body, in metres.
        """
        orbit = self._game.orbit_elements()
        if orbit is None:
            logger.warning("%s: not on a closed orbit", when)
            return
        plane = math.degrees(relative_inclination(orbit.normal, target.normal()))
        logger.info("%s: Pe %s m, Ap %s m, i %.2f°, LAN %.2f° (%.2f° from the target plane); "
                    "deviation as the game measures it: %s", when,
                    f"{orbit.periapsis_radius - body_radius:,.0f}",
                    f"{orbit.apoapsis_radius - body_radius:,.0f}",
                    math.degrees(orbit.inclination),
                    math.degrees(orbit.longitude_of_ascending_node), plane,
                    orbit_deviation(orbit, target, body_radius).describe())

    def _remaining(self, orbit: Orbit, after: float, target: TargetOrbit, body_radius: float,
                   step: int, general: bool = False) -> list[PlannedBurn]:
        """Plan every burn still to do, from the orbit now.

        Args:
            orbit: The orbit now.
            after: Earliest universal time for the first burn.
            target: The target orbit.
            body_radius: Radius of the body, in metres.
            step: Where the mission is (see ``_burns``).
            general: Apsis burns either way after the plane change (a move).

        Returns:
            The burns, in order.
        """
        burns: list[PlannedBurn] = []
        if step == STEP_PLANE:
            plane = plan_plane_change(orbit, after, target.normal())
            if plane is not None:
                burns.append(plane)
                orbit = orbit_after(orbit, plane)
                after = plane.ut + BURN_LEAD
            step = STEP_TRIM if general else mission_step(orbit, target, body_radius)
            if step == STEP_PLANE:
                step = STEP_TRANSFER  # the plane change is already planned
        if step == STEP_TRANSFER:
            burns.extend(plan_transfer(orbit, after, target, body_radius))
        elif step == STEP_PERIAPSIS:
            burns.append(plan_periapsis_burn(orbit, after, target, body_radius))
        elif step == STEP_TRIM:
            trim = plan_trim(orbit, after, target, body_radius, MIN_TRIM_ALTITUDE)
            if trim is not None:
                burns.append(trim)
        return burns

    def _checked_plane_change(self, burn: PlannedBurn, target: TargetOrbit) -> PlannedBurn:
        """Make sure KSP turns the orbit the way the plan says.

        The node is added and the orbit KSP predicts after it is compared
        with the target plane. Should the game read the normal component
        the other way round, the flipped burn is tried before giving up.

        Args:
            burn: The planned plane change.
            target: The target orbit.

        Returns:
            The burn to execute.

        Raises:
            MissionError: When neither way reaches the target plane.
        """
        best: tuple[float, PlannedBurn] | None = None
        flipped = PlannedBurn(burn.label, burn.ut, burn.prograde, -burn.normal, burn.radial)
        for candidate in (burn, flipped):
            self._game.remove_nodes()
            self._game.add_maneuver(candidate)
            self._sleep(PATH_UPDATE_DELAY)
            predicted = self._game.node_orbit(0)
            self._game.remove_nodes()
            if predicted is None:
                continue
            error = math.degrees(relative_inclination(predicted.normal, target.normal()))
            if error <= PLANE_CHECK_DEGREES:
                if candidate is flipped:
                    logger.warning("KSP reads the normal component the other way round: "
                                   "burning it flipped")
                return candidate
            if best is None or error < best[0]:
                best = (error, candidate)
        found = "no orbit" if best is None else f"{best[0]:.1f}° off"
        raise MissionError(f"the plane change node does not reach the target plane ({found}); "
                           "the vessel is left in its parking orbit")

    def _clear_of_encounters(self, orbit: Orbit, burns: list[PlannedBurn]) -> list[PlannedBurn]:
        """Delay the transfer by whole laps until its path meets no other body.

        For each lap both burns are added as nodes and KSP's prediction is
        read: the path after the first node must not leave the body's
        influence before the second burn, and the final orbit after the
        second node should not leave it at all. When no lap gives that,
        the first lap whose final orbit stays clear for
        ``FINAL_ORBIT_CLEARANCE`` after the last burn is taken, with a
        warning.

        Args:
            orbit: The parking orbit.
            burns: The apoapsis burn and the periapsis burn after it.

        Returns:
            The burns, maybe later.

        Raises:
            MissionError: When every delay tried meets a body too soon.
        """
        fallback: tuple[list[PlannedBurn], tuple[float, str]] | None = None
        for lap in range(self._options.max_encounter_laps + 1):
            shift = lap * orbit.period
            moved = [PlannedBurn(b.label, b.ut + shift, b.prograde, b.normal, b.radial)
                     for b in burns]
            self._game.remove_nodes()
            for burn in moved:
                self._game.add_maneuver(burn)
            self._sleep(PATH_UPDATE_DELAY)
            transfer = self._game.node_soi_change(0)
            final = self._game.node_soi_change(1) if len(moved) > 1 else None
            self._game.remove_nodes()
            last_ut = moved[-1].ut
            transfer_clear = transfer is None or transfer[0] > last_ut
            logger.info("Lap %d: transfer %s, final orbit %s", lap,
                        "clear" if transfer_clear else f"meets {transfer[1]}",
                        "clear" if final is None else
                        f"meets {final[1]} {format_duration(final[0] - last_ut)} after the "
                        "last burn")
            if transfer_clear and final is None:
                if lap:
                    logger.info("Transfer delayed %d lap(s) to stay clear of other bodies", lap)
                return moved
            if (transfer_clear and final is not None and fallback is None
                    and final[0] - last_ut >= FINAL_ORBIT_CLEARANCE):
                fallback = (moved, final)
        if fallback is not None:
            moved, final = fallback
            logger.warning(
                "No lap keeps the final orbit clear of %s: taking one where it meets it %s after "
                "the last burn. The contract completes after ten seconds in the orbit; later "
                "%s will pull the satellite away from it.", final[1],
                format_duration(final[0] - moved[-1].ut), final[1])
            return moved
        raise MissionError(
            f"the transfer or the final orbit meets another body too soon on each of the next "
            f"{self._options.max_encounter_laps + 1} laps; the vessel is left in its parking "
            "orbit: try again later (or raise --max-encounter-laps)")

    @property
    def _alarm_prefix(self) -> str:
        """Start of the titles of this mission's game alarms."""
        return f"{self._vessel}: "

    def _schedule(self, burns: list[PlannedBurn]) -> float:
        """Leave burns as maneuver nodes, each with a game alarm.

        The mission's earlier alarms are replaced, so planning again never
        piles them up.

        Args:
            burns: The burns, in order.

        Returns:
            Universal time of the first burn's alarm.
        """
        propulsion = self._game.read_propulsion()
        self._game.remove_nodes()
        self._game.remove_alarms(self._alarm_prefix)
        first_alarm = math.inf
        for burn in burns:
            self._game.add_maneuver(burn)
            duration = burn_time(burn.delta_v, propulsion.thrust, propulsion.isp,
                                 propulsion.mass)
            if not math.isfinite(duration):
                duration = 0.0
            alarm_ut = burn.ut - duration / 2.0 - self._options.alarm_lead
            first_alarm = min(first_alarm, alarm_ut)
            self._game.set_alarm(alarm_ut, f"{self._alarm_prefix}{burn.label}",
                                 f"{burn.describe()}; burn of about {duration:.0f} s")
            logger.info("Node and alarm: %s, due in %s", burn.describe(),
                        format_duration(burn.ut - self._game.ut()))
        return first_alarm

    def _wait_for(self, alarm_ut: float) -> bool:
        """Wait for an alarm time, then make sure the probe is active.

        Nothing is commanded meanwhile: the player plays (and may warp; the
        alarm pauses the game when it goes off). See the module docstring
        for what happens when the time comes.

        Args:
            alarm_ut: Universal time of the alarm.

        Returns:
            True once the time has come, the game is not paused and the
            probe is the active vessel; False when a stop was requested.
        """
        vessel = self._vessel
        if self._turn is not None:
            return self._turn.wait_for(vessel, alarm_ut, self._alarm_prefix,
                                       cancelled=lambda: self._stop)
        logger.info("Waiting for the alarm in %s of game time; play meanwhile (Ctrl+C leaves "
                    "the burns to you)", format_duration(alarm_ut - self._game.ut()))
        last_warning = -math.inf
        paused_noted = False
        while not self._stop:
            if self._game.ut() >= alarm_ut:
                if self._game.paused():
                    if not paused_noted:
                        logger.info("The game is paused (the alarm): unpause it to let %s burn",
                                    vessel)
                        paused_noted = True
                elif self._game.active_vessel() == vessel:
                    logger.info("%s is the active vessel: going ahead", vessel)
                    return True
                elif self._game.scene() in (GameScene.SPACE_CENTER, GameScene.TRACKING_STATION):
                    logger.info("Taking command of %s", vessel)
                    self._game.switch_to(vessel)
                    continue
                elif self._clock() - last_warning >= WARNING_INTERVAL:
                    message = (f"{vessel} has to burn: switch to it, or go to the space center "
                               "and the script will take it")
                    logger.warning(message)
                    self._game.show(Notice(message, NoticeLevel.WARNING,
                                           NoticePlacement.BANNER, 10.0))
                    last_warning = self._clock()
            self._sleep(WAIT_POLL)
        return False

    # ---------------------------------------------------------------- moves

    def _judge_moves(self, contracts: list[SatelliteContract], body_radius: float,
                     act: bool) -> tuple[SatelliteContract | None, list[str]]:
        """Pick the offer to move one of our probes, declining the others.

        Offers to move a vessel that is not one of our probes, or that no
        longer exists, are declined, and so are those a probe has no fuel
        for. Without a registry nothing is judged: no vessel is known to
        be ours.

        Args:
            contracts: Every satellite contract.
            body_radius: Radius of the body, in metres.
            act: Whether to act on it: decline the unwanted offers, and
                switch to a probe whose fuel is unknown to measure it.
                Without it (a dry run) nothing changes.

        Returns:
            The offer to take (or ``None``) and a line per offer saying
            what happens to it.
        """
        options = self._options
        if self._missions is None:
            return None, []
        existing = set(self._game.vessel_names())
        cleanup = OfferCleanup(movable=movable_probes(self._missions.vessels().values(),
                                                      existing))
        notes = []
        for unwanted in [c for c in contracts
                         if c.status is ContractStatus.OFFERED and cleanup.unwanted_move(c.moves)]:
            why = ("is not one of the contract probes" if unwanted.moves in existing
                   else "no longer exists in the game")
            if act:
                logger.warning("Declining \"%s\": %s %s", unwanted.title, unwanted.moves, why)
                self._game.decline_contract(unwanted.contract_id)
                notes.append(f"{unwanted.title}: {unwanted.moves} {why}: declined")
            else:
                notes.append(f"{unwanted.title}: {unwanted.moves} {why}: would be declined")
        assert cleanup.movable is not None
        offers = move_offers(contracts, body_radius, set(cleanup.movable), options.body)
        if not offers:
            return None, notes
        orbiting = self._game.orbiting_vessels(options.body, "")
        now = self._game.ut()
        chosen = None
        for offer in offers:
            assert offer.target is not None and offer.moves is not None
            orbit = orbiting.get(offer.moves)
            if orbit is None:
                notes.append(f"{offer.title}: {offer.moves} is not in orbit, left aside")
                continue
            needed = move_delta_v(orbit, offer.target, body_radius, now + BURN_LEAD,
                                  MIN_TRIM_ALTITUDE)
            left = self._probe_delta_v(offer.moves, measure=act)
            if left is None:
                notes.append(f"{offer.title}: {offer.moves} needs about {needed:,.0f} m/s; its "
                             "fuel is unknown (measured on a real run)")
                if chosen is None and not act:
                    chosen = offer
                continue
            if not can_move(left, needed):
                notes.append(f"{offer.title}: {offer.moves} needs about {needed:,.0f} m/s and "
                             f"has {left:,.0f}: declined")
                if act:
                    logger.warning("Declining \"%s\": %s needs about %s m/s and has %s left",
                                   offer.title, offer.moves, f"{needed:,.0f}", f"{left:,.0f}")
                    self._game.decline_contract(offer.contract_id)
                continue
            if chosen is None:
                chosen = offer
                notes.append(f"{offer.title}: {offer.moves} needs about {needed:,.0f} m/s and "
                             f"has {left:,.0f}: would be flown")
            else:
                notes.append(f"{offer.title}: {offer.moves} could fly it too; a better paid "
                             "offer comes first")
        return chosen, notes

    def _probe_delta_v(self, vessel: str, measure: bool) -> float | None:
        """The delta-v a probe has left.

        Args:
            vessel: The probe's name.
            measure: When the registry does not know it, switch to the
                probe and read it (else return ``None``).

        Returns:
            The delta-v, in m/s, or ``None``.
        """
        assert self._missions is not None
        known = self._missions.delta_v(vessel)
        if known is not None or not measure:
            return known
        self._check_no_flight({vessel})
        logger.info("Taking command of %s to see how much fuel it has", vessel)
        self._game.switch_to(vessel)
        left = self._game.read_propulsion().delta_v
        self._missions.record_delta_v(vessel, left)
        return left

    def _take_move(self, offer: SatelliteContract, body_radius: float) -> MissionResult:
        """Accept an offer to move one of our probes and fly it.

        Args:
            offer: The offer.
            body_radius: Radius of the body, in metres.

        Returns:
            The result, as for a resumed probe.

        Raises:
            MissionError: When the game does not accept it.
        """
        assert offer.moves is not None and offer.target is not None
        logger.info("Accepting \"%s\" (%s funds): moving %s to %s", offer.title,
                    f"{offer.reward:,.0f}", offer.moves, offer.target.describe())
        if self._stop:
            raise MissionError("stopped before accepting")
        self._game.accept_contract(offer.contract_id)
        status = self._game.contract_status(offer.contract_id)
        if status is not ContractStatus.ACTIVE:
            raise MissionError(f"the game did not accept the contract (it is {status.value})")
        return self._resume(replace(offer, status=ContractStatus.ACTIVE), offer.moves,
                            body_radius, accepted=True)

    def _note_delta_v(self) -> None:
        """Write down the delta-v the probe has left, for later moves."""
        if self._missions is None or not self._vessel:
            return
        self._missions.record_delta_v(self._vessel, self._game.read_propulsion().delta_v)

    # -------------------------------------------------------------- helpers

    def _window(self, target: TargetOrbit, site: tuple[float, float],
                after: float) -> LaunchWindow | None:
        """The launch window, when the options want one.

        Args:
            target: The target orbit.
            site: Latitude and longitude of the launch site, in degrees.
            after: Earliest launch, universal time.

        Returns:
            The window, or ``None``.
        """
        if not self._options.use_launch_window:
            return None
        rotation = self._game.body_rotation(self._options.body)
        return launch_window(rotation, site[0], site[1], target, self._director_altitude(),
                             after)

    def _alarm_in_the_way(self, now: float, window: LaunchWindow | None) -> GameAlarm | None:
        """A game alarm going off before the probe would be in orbit.

        Args:
            now: Universal time now.
            window: The launch window, if any.

        Returns:
            The alarm, or ``None``.
        """
        if self._options.alarm_margin is None:
            return None
        wait = (window.ut - now) if window is not None else LAUNCH_PREPARATION
        alarms = self._game.read_alarms()
        if self._turn is not None:
            # A parked script's alarm is its business: it waits for the turn.
            alarms = self._turn.foreign_alarms(alarms)
        return alarm_in_the_way(alarms, wait + self._options.alarm_margin)

    def _make_room(self, doing: str, duration: float) -> None:
        """Hold the turn once the job fits before every parked alarm.

        Without a shared turn nothing happens.

        Args:
            doing: What the mission is about to do.
            duration: Game seconds it holds the turn, at the worst.

        Raises:
            MissionError: When a stop was requested while waiting.
        """
        if self._turn is not None and not self._turn.make_room(doing, duration,
                                                               cancelled=lambda: self._stop):
            raise MissionError("stopped while waiting for the flight turn")

    def _check_no_flight(self, own: set[str] | None = None) -> None:
        """Refuse to launch or switch while the player flies another vessel.

        Without a shared turn nothing is checked (as before the turn).

        Args:
            own: The mission's own vessels (the probe being resumed).

        Raises:
            MissionError: When the active vessel is in the middle of a
                flight and is neither ours nor parked or left by a script.
        """
        if self._turn is None:
            return
        busy = self._turn.busy_vessel(own)
        if busy is not None:
            raise MissionError(f"{busy} is in flight: finish that flight (or go to the space "
                               "center) and run the mission again")

    def _director_altitude(self) -> float:
        """Altitude of the parking orbit the director flies to.

        Returns:
            In metres.
        """
        return self._director.parking_altitude

    def _orbit(self) -> Orbit:
        """Read the vessel's orbit, which must be closed.

        Returns:
            The orbit.

        Raises:
            MissionError: When it is not a closed orbit.
        """
        orbit = self._game.orbit_elements()
        if orbit is None:
            raise MissionError("the vessel is not on a closed orbit")
        return orbit


def _reached(burn: PlannedBurn, target: TargetOrbit) -> Callable[[FlightTelemetry], bool] | None:
    """When an apsis burn has done its job, judged on the real orbit.

    The node's remaining delta-v drifts during a long burn; the apsis the
    burn raises is what the contract checks.

    Args:
        burn: The burn.
        target: The target orbit.

    Returns:
        A check on the telemetry, or ``None`` for a burn judged on its node
        alone (the plane change).
    """
    if burn.label == RAISE_APOAPSIS:
        return lambda t: t.apoapsis >= target.apoapsis
    if burn.label == RAISE_PERIAPSIS:
        return lambda t: t.periapsis >= target.periapsis
    if burn.label == TRIM_APOAPSIS:
        if burn.prograde >= 0:
            return lambda t: t.apoapsis >= target.apoapsis
        return lambda t: t.apoapsis <= target.apoapsis
    if burn.label == TRIM_PERIAPSIS:
        if burn.prograde >= 0:
            return lambda t: t.periapsis >= target.periapsis
        return lambda t: t.periapsis <= target.periapsis
    return None


_STEP_NAMES = {
    STEP_PLANE: "the plane needs a change",
    STEP_TRANSFER: "the apoapsis is still to raise",
    STEP_PERIAPSIS: "the periapsis is still to raise",
    STEP_TRIM: "the apsides need adjusting",
    STEP_DONE: "the orbit is already right",
}


def _why_no_contract(contracts: list[SatelliteContract], body: str) -> str:
    """Explain why no contract can be flown.

    Args:
        contracts: Every satellite contract seen.
        body: The body the mission flies around.

    Returns:
        A message for the player.
    """
    if not contracts:
        return "there is no satellite contract on offer or accepted"
    around = [c for c in contracts if c.body == body]
    if not around:
        return f"no satellite contract around {body} (only other bodies)"
    if all(c.target is None for c in around):
        return "the orbit of the satellite contracts could not be read from their text"
    return ("every satellite contract asks for an orbit so eccentric (above 0.05) that the game "
            "checks where its periapsis lies, and its text does not say where")
