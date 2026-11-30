"""Use case: fly an uncrewed probe from the launch pad to a parking orbit, and burn nodes.

The ascent is the orbital ascent of the tourist flights, without anything
about coming back:

1. **Launch**: optionally wait on the pad for the launch window, with a
   countdown on the game screen (and to a callback, for the terminal);
   time warp runs fast at first and slows down as the moment nears, so
   the countdown stays readable. Then full throttle, straight up, ignite
   the first stage.
2. **Ascent**: vertical for the first kilometre, then the gravity turn
   driven by the apoapsis (see ``apoapsis_pitch``) on the heading of the
   target plane; throttle down while the air pushes back too hard; stage
   when the engines of a stage burn out; cut the engines when the apoapsis
   reaches the parking orbit (relight if the air pulls it clearly below).
   Above the atmosphere the fairings are jettisoned.
3. **Circularization**: a node at the apoapsis raises the periapsis to the
   same altitude. A long burn loses some of its push past the apoapsis; if
   the periapsis is still in the atmosphere, a prograde top-up lifts it
   out. Then the solar panels and antennas are deployed.

Stages are never activated below the last one that ignites an engine: the
stages under it (the probe's own separation, say) would leave the probe
without engines for the burns still to come.

Node burns (``execute``) aim along the node, warp until shortly before
it, burn centred on it and stop when the node's remaining delta-v is
(nearly) zero or starts growing again.

The RCS stays off for the whole flight, and is switched off before every
burn (a probe resumed from an earlier flight may have it on). Learnt in
flight: with the RCS on, the autopilot fires the translation thrusters
while it turns the probe, and their push changes the orbit noticeably
(the same seen on the rescue approaches, see ``rescue_operation``).

While the player switches to another vessel the director waits without
commanding anything: every control acts on the active vessel.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

from ksp_control.application.ports import SatelliteGamePort
from ksp_control.application.countdown import LaunchCancelled as CountdownCancelled
from ksp_control.application.countdown import count_down, wait_off_the_pad
from ksp_control.domain.satellite import (
    PlannedBurn,
    SolarState,
    needs_sun_turn,
    sideways_to_sun,
)
from ksp_control.domain.tourism import (
    FlightProfile,
    FlightTelemetry,
    air_limited_throttle,
    apoapsis_pitch,
    apsis_burn_dv,
    ascent_throttle,
    burn_throttle,
    burn_time,
    should_stage_on_ascent,
)

logger = logging.getLogger(__name__)

# Seconds the autopilot is given to turn the vessel before a burn starts;
# time warp stops this long before the burn.
TURN_MARGIN = 30.0
# The burn is aimed well enough below this pointing error, in degrees.
ALIGNED_DEGREES = 5.0
# A node burn ends when this little delta-v is left, in m/s.
NODE_TOLERANCE = 0.2
# A periapsis top-up stops this far above the atmosphere, in metres.
PERIAPSIS_MARGIN = 1_000.0
# Real seconds the solar panels are given to report their output after a
# turn towards the sun.
SUN_SETTLE = 1.0
# Real seconds tracking solar panels are given to swing to the sun before
# the probe itself is turned.
TRACKING_SETTLE = 15.0
class SatelliteFlightError(RuntimeError):
    """The flight cannot go on (vessel lost, no control, out of fuel...)."""


class LaunchCancelled(SatelliteFlightError, CountdownCancelled):
    """The countdown was cancelled: the vessel is still on the pad, untouched."""


class SatelliteFlightDirector:
    """Flies the active probe to a parking orbit and executes node burns.

    Responsibilities: run the ascent described in the module docstring,
    execute maneuver burns, and stage as engines burn out without ever
    dropping the last engine. It knows nothing about contracts.

    Usage notes: ``sleep`` and ``clock`` are injectable so tests run
    instantly. ``ascend`` and ``execute`` block until done (minutes of real
    time each); each has its own real-time limit.
    """

    def __init__(
        self,
        game: SatelliteGamePort,
        profile: FlightProfile,
        interval: float = 0.2,
        stage_delay: float = 1.0,
        timeout: float = 1800.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        on_countdown: Callable[[float, int], None] | None = None,
    ) -> None:
        """Create the director.

        Args:
            game: Port to the game.
            profile: How to climb (turn, air limits, parking orbit
                altitude in ``orbit_apoapsis``, warp). Its ``use_rcs``
                is ignored: the RCS always stays off (see the module
                docstring).
            interval: Seconds between readings.
            stage_delay: Minimum seconds between two stagings.
            timeout: Real seconds each ascent or burn may take.
            sleep: Function used to wait.
            clock: Monotonic clock, in seconds.
            on_countdown: Called on each reading while waiting for the
                launch window, with the game seconds left and the time
                warp rate (1 = normal); a last call with 0 seconds left
                marks the end of the wait.
        """
        self._game = game
        self._on_countdown = on_countdown
        self._profile = profile
        self._interval = interval
        self._stage_delay = stage_delay
        self._timeout = timeout
        self._sleep = sleep
        self._clock = clock
        self._last_stage_at = float("-inf")
        self._vessel = ""
        self._deadline = math.inf
        # Stages from this one down are never activated (no engine left).
        self._keep_stage = -1

    @property
    def vessel(self) -> str:
        """Name of the vessel being flown (empty before ``ascend``)."""
        return self._vessel

    @property
    def parking_altitude(self) -> float:
        """Altitude of the circular parking orbit, in metres."""
        return self._profile.orbit_apoapsis

    # --------------------------------------------------------------- ascent

    def ascend(self, heading: float, launch_ut: float | None = None,
               cancelled: Callable[[], bool] | None = None) -> FlightTelemetry:
        """Fly from the launch pad to a circular parking orbit.

        Args:
            heading: Compass heading of the gravity turn, in degrees.
            launch_ut: Universal time to lift off (the launch window);
                ``None`` lifts off now.
            cancelled: Checked during the countdown; when it returns True
                the launch is called off.

        Returns:
            The telemetry once in orbit, with the equipment deployed.

        Raises:
            LaunchCancelled: When ``cancelled`` said so before lift-off.
            SatelliteFlightError: When the vessel is not on the pad, cannot
                be controlled, falls back or cannot circularize.
            GameUnavailableError: When the game stops answering.
        """
        profile = self._profile
        t = self._read()
        if t.situation != "pre_launch":
            raise SatelliteFlightError(f"{t.vessel} is not on the launch pad ({t.situation})")
        if not self._game.has_control():
            raise SatelliteFlightError(
                f"{t.vessel} cannot be controlled: does the probe core have power?")
        self._vessel = t.vessel
        last_engine = self._game.last_engine_stage()
        self._keep_stage = -1 if last_engine is None else last_engine - 1

        if launch_ut is not None and launch_ut > t.ut:
            self._count_down(launch_ut, cancelled)
            if not self._game.has_control():
                raise SatelliteFlightError(
                    f"{t.vessel} lost control while waiting on the pad: is its battery flat "
                    "(a probe core through the night)?")

        self._deadline = self._clock() + self._timeout
        target = profile.orbit_apoapsis
        logger.info("Lift-off: heading %.1f°, parking orbit %.0f m", heading, target)
        self._game.set_throttle(1.0)
        self._game.point(90.0, heading)
        self._do_stage()

        throttle = 1.0
        drag_limit = 1.0
        pitch = 90.0
        last_ut = t.ut
        reached_space = False
        turn_start_apoapsis: float | None = None
        peak_apoapsis = 0.0
        stagings = 0
        while True:
            self._sleep(self._interval)
            t = self._read_own()
            dt, last_ut = t.ut - last_ut, t.ut
            if not reached_space and t.altitude >= t.atmosphere_depth:
                reached_space = True
                jettisoned = self._game.jettison_fairings()
                logger.info("Above %.0f m (apoapsis %.0f m)%s", t.atmosphere_depth, t.apoapsis,
                            f": {jettisoned} fairing(s) jettisoned" if jettisoned else "")
            if reached_space and (throttle == 0.0 or t.vertical_speed < 0):
                break
            if t.vertical_speed < 0 and t.altitude > profile.turn_altitude:
                self._game.release_controls()
                raise SatelliteFlightError(
                    f"out of thrust at {t.altitude:,.0f} m without reaching space: the craft "
                    "needs more thrust or fuel")
            if t.altitude <= profile.turn_altitude or (
                    profile.turn_after_first_stage and stagings == 0):
                wanted_pitch = 90.0
            else:
                if turn_start_apoapsis is None:
                    turn_start_apoapsis = t.apoapsis
                    logger.info("Gravity turn from %.0f m (apoapsis %.0f m)",
                                t.altitude, t.apoapsis)
                peak_apoapsis = max(peak_apoapsis, t.apoapsis)
                wanted_pitch = apoapsis_pitch(peak_apoapsis, turn_start_apoapsis, target,
                                              profile.orbit_turn_shape)
            # Re-aim only every half degree: one RPC per change.
            if abs(wanted_pitch - pitch) >= 0.5 or (wanted_pitch == 0.0 != pitch):
                self._game.point(wanted_pitch, heading)
                pitch = wanted_pitch
            drag_limit = air_limited_throttle(
                drag_limit, t.dynamic_pressure, profile.max_dynamic_pressure,
                t.drag, t.weight, profile.max_drag_ratio, dt,
                floor=profile.min_throttle,
                heat_ratio=t.heat_ratio, max_heat_ratio=profile.max_heat_ratio,
            )
            cut = ascent_throttle(t.apoapsis, target, cut=throttle == 0.0)
            wanted = min(cut, drag_limit)
            # Small changes are not worth an RPC each reading.
            if abs(wanted - throttle) >= 0.02 or (wanted in (0.0, 1.0) and wanted != throttle):
                if cut == 0.0 and throttle > 0.0:
                    logger.info("Engines cut at %.0f m: apoapsis %.0f m", t.altitude, t.apoapsis)
                self._game.set_throttle(wanted)
                throttle = wanted
            if self._stage_if_burnt_out(t):
                stagings += 1

        self._game.set_throttle(0.0)
        return self._circularize(t)

    def wait_off_the_pad(self, launch_ut: float,
                         cancelled: Callable[[], bool] | None = None) -> None:
        """Wait for a launch window before the probe is launched.

        The probe does not wait for hours on the pad, draining its battery
        (see ``application.countdown``); ``ascend``'s countdown covers the
        last minutes.

        Args:
            launch_ut: Universal time of the lift-off.
            cancelled: Checked on each reading; True calls the launch off.

        Raises:
            LaunchCancelled: When ``cancelled`` returned True.
        """
        try:
            wait_off_the_pad(self._game, launch_ut, self._profile.warp, self._sleep,
                             self._interval, self._on_countdown, cancelled)
        except CountdownCancelled as error:
            raise LaunchCancelled(str(error)) from error

    def _count_down(self, launch_ut: float, cancelled: Callable[[], bool] | None) -> None:
        """Wait on the pad for the launch window, showing what is left.

        See ``application.countdown``.

        Args:
            launch_ut: Universal time of the lift-off.
            cancelled: Checked on each reading; True calls the launch off.

        Raises:
            LaunchCancelled: When ``cancelled`` returned True.
        """
        try:
            count_down(self._game, launch_ut, self._vessel, self._profile.warp, self._sleep,
                       self._interval, self._on_countdown, cancelled)
        except CountdownCancelled as error:
            raise LaunchCancelled(str(error)) from error

    def _circularize(self, t: FlightTelemetry) -> FlightTelemetry:
        """Raise the periapsis to the apoapsis, then deploy the equipment.

        Args:
            t: Telemetry above the atmosphere, engines cut.

        Returns:
            The telemetry once in orbit.

        Raises:
            SatelliteFlightError: When the vessel is past the apoapsis
                without an orbit, or the burn falls short.
        """
        if t.vertical_speed < 0 and not t.in_orbit:
            self._game.release_controls()
            raise SatelliteFlightError(
                f"past the apoapsis ({t.apoapsis:,.0f} m) before the engines were cut: the "
                "craft needs more thrust")
        radius = t.body_radius + t.apoapsis
        delta_v = apsis_burn_dv(t.mu, radius, t.semi_major_axis, radius)
        self.execute(PlannedBurn("Circularization", t.ut + t.time_to_apoapsis, delta_v))
        t = self._read_own()
        if not t.in_orbit:
            # A long burn centred on the apoapsis loses some of its push past
            # it: top it up now, stopping once the periapsis is out.
            left = self._game.read_propulsion()
            if left.delta_v > 0:
                logger.info("Periapsis still at %.0f m: burning prograde to lift it above the "
                            "atmosphere", t.periapsis)
                self.execute(PlannedBurn("Periapsis top-up", t.ut + TURN_MARGIN,
                                         min(left.delta_v, max(2.0 * delta_v, 50.0))),
                             stop=lambda r: r.periapsis > r.atmosphere_depth + PERIAPSIS_MARGIN)
                t = self._read_own()
        if not t.in_orbit:
            self._game.release_controls()
            raise SatelliteFlightError(
                f"circularization fell short (periapsis {t.periapsis:,.0f} m): the craft needs "
                "more fuel")
        deployed = self._game.deploy_equipment()
        left = self._game.read_propulsion()
        logger.info("In orbit: periapsis %.0f m, apoapsis %.0f m; %.0f m/s left%s",
                    t.periapsis, t.apoapsis, left.delta_v,
                    f"; {deployed} solar panel(s)/antenna(s) deployed" if deployed else "")
        return t

    # ---------------------------------------------------------------- burns

    def execute(self, burn: PlannedBurn,
                stop: Callable[[FlightTelemetry], bool] | None = None) -> None:
        """Execute one burn: plan its node, aim, wait (warping), burn, clean up.

        Every other node of the vessel is removed first. The burn is centred
        on the node, so it starts half its duration before.

        Args:
            burn: The burn.
            stop: Ends the burn early when it returns True for the latest
                telemetry (the node's delta-v is then only an upper bound).

        Raises:
            SatelliteFlightError: When the burn takes too long.
            GameUnavailableError: When the game stops answering.
        """
        self._deadline = self._clock() + self._timeout
        if not self._vessel:
            self._vessel = self._read().vessel
        if self._keep_stage < 0:
            last_engine = self._game.last_engine_stage()
            self._keep_stage = -1 if last_engine is None else last_engine - 1
        propulsion = self._game.read_propulsion()
        duration = burn_time(burn.delta_v, propulsion.thrust, propulsion.isp, propulsion.mass)
        if not math.isfinite(duration):
            duration = 0.0  # no thrust now; staging may bring some
        start = burn.ut - duration / 2.0
        self._game.remove_nodes()
        self._game.add_maneuver(burn)
        # Turning with the RCS on fires its thrusters and pushes the probe
        # off its orbit: the reaction wheels and the engine gimbal aim it.
        self._game.set_rcs(False)
        self._game.aim_at_node()
        t = self._read_own()
        logger.info("%s, about %.0f s of burn, starting in %.0f s", burn.describe(), duration,
                    start - t.ut)
        self._wait_aligned()

        t = self._read_own()
        if self._profile.warp and start - TURN_MARGIN > t.ut:
            # Orientation is frozen during warp: aim first (done above),
            # and again afterwards in case the vessel drifted.
            self._game.warp_to(start - TURN_MARGIN)
            self._game.aim_at_node()
        while t.ut < start:
            self._sleep(self._interval)
            t = self._read_own()

        throttle = 0.0
        best = math.inf
        while True:
            t = self._read_own()
            if stop is not None and stop(t):
                break
            remaining = self._game.node_remaining_dv()
            if remaining is None or remaining < NODE_TOLERANCE or remaining > best + 1.0:
                break
            best = min(best, remaining)
            wanted = burn_throttle(remaining, t.thrust, t.mass)
            if abs(wanted - throttle) >= 0.02:
                self._game.set_throttle(wanted)
                throttle = wanted
            if self._stage_if_burnt_out(t):
                continue
            if not any(e.active and e.has_fuel for e in self._game.read_engines()):
                logger.warning("%s: out of fuel with %.1f m/s still to burn", burn.label,
                               remaining)
                break
            self._sleep(self._interval)
        self._game.set_throttle(0.0)
        self._game.remove_nodes()

    def face_the_sun(self) -> SolarState | None:
        """Make sure the sun reaches the solar panels, before a long wait.

        Time warp freezes the vessel's attitude, so a probe left pointing
        at its last burn keeps the sun wherever it was: on its roof, the
        fixed side panels of Sonda Jennifer Pena drained its battery in a
        13 h wait (2026-11-30). The light each panel gets is read first,
        and tracking panels are given ``TRACKING_SETTLE`` seconds to swing
        to the sun. Only when the probe is in sunlight and its best-lit
        panel still stays dim (``needs_sun_turn``) does the autopilot turn
        it the least it takes to put the sun on its sides
        (``sideways_to_sun``), with the RCS off (its thrusters would push
        the orbit), and then let go.

        Returns:
            The panels' state after the turn (to tell the player how much
            they make), or ``None`` when the probe has no solar panels.

        Raises:
            GameUnavailableError: When the game stops answering.
        """
        state = self._game.read_solar()
        if state is None:
            return None
        end = self._clock() + TRACKING_SETTLE
        while needs_sun_turn(state) and self._clock() < end:
            self._sleep(1.0)
            state = self._game.read_solar() or state
        if not needs_sun_turn(state):
            return state
        direction = sideways_to_sun(state.roof, state.sun)
        if direction is None:
            return state  # the sun is on the sides already: turning would not help
        self._deadline = self._clock() + self._timeout
        if not self._vessel:
            self._vessel = self._read().vessel  # a resumed probe, no burn yet
        angle = math.degrees(math.acos(max(-1.0, min(1.0, sum(
            a * b for a, b in zip(state.roof, state.sun))))))
        logger.info("The best-lit solar panel gets %.0f%% of the light, with the sun %.0f° from "
                    "the roof of the probe: turning it sideways to the sun",
                    state.exposure * 100, angle)
        self._game.set_rcs(False)
        self._game.point_along(direction)
        self._wait_aligned(then="leaving it there")
        self._game.release_controls()
        # The panels report their output on the next physics frames.
        self._sleep(SUN_SETTLE)
        return self._game.read_solar()

    def _wait_aligned(self, timeout: float = 60.0, then: str = "burning anyway") -> None:
        """Wait until the autopilot points where it was asked.

        Args:
            timeout: Seconds after which the caller goes ahead anyway.
            then: What happens after the timeout, for the warning.
        """
        end = self._clock() + timeout
        error = math.inf
        while self._clock() < end:
            self._sleep(self._interval)
            self._read_own()
            error = self._game.pointing_error()
            if error < ALIGNED_DEGREES:
                return
        logger.warning("Still %.0f degrees off target after %.0f s: %s", error, timeout, then)

    # -------------------------------------------------------------- helpers

    def _stage_if_burnt_out(self, t: FlightTelemetry) -> bool:
        """Activate the next stage when its engines are spent.

        Args:
            t: Latest telemetry.

        Returns:
            True when a stage was activated.
        """
        if not self._can_stage():
            return False
        if not should_stage_on_ascent(t.current_stage, self._keep_stage,
                                      self._game.read_engines()):
            return False
        logger.info("Staging: activating stage %d", t.current_stage - 1)
        self._do_stage()
        return True

    def _read(self) -> FlightTelemetry:
        """Read the active vessel, failing when it is gone.

        Returns:
            The telemetry.

        Raises:
            SatelliteFlightError: When there is no active vessel any more.
        """
        telemetry = self._game.read_flight()
        if telemetry is None:
            raise SatelliteFlightError(
                "the vessel is gone (destroyed, or the game left the flight)")
        return telemetry

    def _read_own(self) -> FlightTelemetry:
        """Read the flown vessel, waiting while another one is active.

        Returns:
            The telemetry of the flown vessel.

        Raises:
            SatelliteFlightError: When the step takes too long or the
                vessel is gone.
        """
        away = False
        while True:
            if self._clock() > self._deadline:
                self._game.release_controls()
                raise SatelliteFlightError(f"not finished after {self._timeout:.0f} s")
            t = self._read()
            if t.vessel == self._vessel:
                if away:
                    logger.info("Back on %s", self._vessel)
                return t
            if not away:
                logger.warning("%s is active instead of %s: waiting, no commands until you "
                               "switch back", t.vessel, self._vessel)
                away = True
            self._sleep(self._interval)

    def _can_stage(self) -> bool:
        """Tell whether enough time passed since the last staging.

        Returns:
            True when staging again is allowed.
        """
        return self._clock() - self._last_stage_at >= self._stage_delay

    def _do_stage(self) -> None:
        """Activate the next stage and remember when."""
        self._game.stage()
        self._last_stage_at = self._clock()
        # Give the game time to separate the parts before reading again.
        self._sleep(self._stage_delay)
