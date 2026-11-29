"""Use case: fly one satellite positioning contract, from accepting it to the last burn.

Steps (see ``domain.satellite`` for the orbital mechanics):

1. **Contract**: an accepted satellite contract around the body is flown
   first; only without one is the best offered contract accepted. Its
   orbit comes from the contract text, and must not be so eccentric that
   the game checks where its periapsis lies (the text does not say).
2. **Launch window**: the next time the launch site passes under the
   target plane. Game alarms that would go off before the launch (plus a
   margin for the climb) stop the mission before anything happens.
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
from dataclasses import dataclass

from ksp_control.application.ports import (
    Notice,
    NoticeLevel,
    NoticePlacement,
    SatelliteGamePort,
    VesselDesignsPort,
)
from ksp_control.application.satellite_flight import SatelliteFlightDirector
from ksp_control.domain.constellation import Orbit, format_duration
from ksp_control.domain.model import GameScene
from ksp_control.domain.satellite import (
    KSC_LAUNCH_PAD,
    PLANE_CHANGE,
    RAISE_APOAPSIS,
    RAISE_PERIAPSIS,
    LaunchWindow,
    MissionEstimate,
    PlannedBurn,
    SatelliteContract,
    TargetOrbit,
    choose_contract,
    estimate_mission,
    launch_window,
    orbit_after,
    orbit_deviation,
    plan_periapsis_burn,
    plan_plane_change,
    plan_transfer,
    relative_inclination,
    unique_vessel_name,
)
from ksp_control.domain.tourism import (
    ContractStatus,
    FlightTelemetry,
    GameAlarm,
    alarm_in_the_way,
    burn_time,
)

logger = logging.getLogger(__name__)

# Game seconds between now and the earliest launch: the launch itself
# (loading the flight scene) takes a while.
LAUNCH_PREPARATION = 120.0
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
    """

    contracts: tuple[SatelliteContract, ...]
    contract: SatelliteContract | None
    window: LaunchWindow | None
    estimate: MissionEstimate | None
    alarm: GameAlarm | None
    now: float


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
                 clock: Callable[[], float] = time.monotonic) -> None:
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
        """
        self._clock = clock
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
        if contract is not None and contract.target is not None:
            window = self._window(contract.target, KSC_LAUNCH_PAD,
                                  rotation.ut + LAUNCH_PREPARATION)
            estimate = estimate_mission(rotation.mu, rotation.radius,
                                        self._director_altitude(), contract.target)
            alarm = self._alarm_in_the_way(rotation.ut, window)
        return MissionPreview(contracts, contract, window, estimate, alarm, rotation.ut)

    # ------------------------------------------------------------------ run

    def run(self) -> MissionResult:
        """Fly the mission.

        Returns:
            The result, once every burn is executed or left with an alarm.

        Raises:
            MissionError: When there is no contract to fly, an alarm is in
                the way, accepting fails, or the burns cannot be planned.
            SatelliteFlightError: When the flight fails.
            GameUnavailableError: When the game stops answering.
        """
        options = self._options
        contracts = self._game.read_satellite_contracts()
        rotation = self._game.body_rotation(options.body)
        contract = choose_contract(contracts, rotation.radius, options.body)
        if contract is None or contract.target is None:
            raise MissionError(_why_no_contract(contracts, options.body))
        target = contract.target
        logger.info("Contract \"%s\" (%s, %s funds): %s", contract.title, contract.status.value,
                    f"{contract.reward:,.0f}", target.describe())

        window = self._window(target, KSC_LAUNCH_PAD, rotation.ut + LAUNCH_PREPARATION)
        alarm = self._alarm_in_the_way(rotation.ut, window)
        if alarm is not None:
            raise MissionError(
                f"game alarm \"{alarm.title}\" goes off in {format_duration(alarm.seconds_away)}, "
                "before the probe would be in orbit: deal with it first (or lower "
                "--alarm-margin)")
        if self._stop:
            raise MissionError("stopped before the launch")

        accepted = False
        if contract.status is ContractStatus.OFFERED:
            logger.info("Accepting the contract")
            self._game.accept_contract(contract.contract_id)
            status = self._game.contract_status(contract.contract_id)
            if status is not ContractStatus.ACTIVE:
                raise MissionError(f"the game did not accept the contract (it is {status.value})")
            accepted = True

        name = unique_vessel_name(options.vessel_prefix, self._game.vessel_names(),
                                  self._person_name)
        self._vessel = self._game.launch(options.craft, [], name)
        if self._designs is not None:
            self._designs.record(self._vessel, options.craft)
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

        executed, scheduled = self._burns(target, rotation.radius)
        orbit = self._game.orbit_elements()
        return MissionResult(contract, accepted, self._vessel, tuple(executed), tuple(scheduled),
                             orbit, self._stop)

    # --------------------------------------------------------------- burns

    def _burns(self, target: TargetOrbit,
               body_radius: float) -> tuple[list[PlannedBurn], list[PlannedBurn]]:
        """Execute the near burns and leave the far ones as nodes with alarms.

        Args:
            target: The target orbit.
            body_radius: Radius of the body, in metres.

        Returns:
            The executed and the scheduled burns.

        Raises:
            MissionError: When the orbit cannot be read or a burn cannot be
                planned.
        """
        executed: list[PlannedBurn] = []
        # 0: plane change still to do; 1: transfer still to start;
        # 2: only the periapsis burn is left; 3: done.
        step = 0
        while step < 3:
            orbit = self._orbit()
            now = self._game.ut()
            burns = self._remaining(orbit, now + BURN_LEAD, target, body_radius, step)
            if not burns:
                break
            first = burns[0]
            if first.label == RAISE_APOAPSIS:
                burns = self._clear_of_encounters(orbit, burns)
                first = burns[0]
            wait = first.ut - now
            if self._stop or wait > self._options.alarm_threshold:
                alarm_ut = self._schedule(burns)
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
            self._log_orbit(f"After the {first.label.lower()}", target, body_radius)
            step = {PLANE_CHANGE: 1, RAISE_APOAPSIS: 2}.get(first.label, 3)
        return executed, []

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
                   step: int) -> list[PlannedBurn]:
        """Plan every burn still to do, from the orbit now.

        Args:
            orbit: The orbit now.
            after: Earliest universal time for the first burn.
            target: The target orbit.
            body_radius: Radius of the body, in metres.
            step: Where the mission is (see ``_burns``).

        Returns:
            The burns, in order.
        """
        burns: list[PlannedBurn] = []
        if step == 0:
            plane = plan_plane_change(orbit, after, target.normal())
            if plane is not None:
                burns.append(plane)
                orbit = orbit_after(orbit, plane)
                after = plane.ut + BURN_LEAD
            step = 1
        if step == 1:
            burns.extend(plan_transfer(orbit, after, target, body_radius))
        elif step == 2:
            burns.append(plan_periapsis_burn(orbit, after, target, body_radius))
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
        return alarm_in_the_way(self._game.read_alarms(), wait + self._options.alarm_margin)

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
    return None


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
            "checks where its periapsis lies, which the contract text does not say")
