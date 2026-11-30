"""Use case: pick up a stranded kerbal in orbit, from a craft already in orbit.

Called by the tourist flight once its parking orbit is reached (see
``domain.rescue`` for the orbital mechanics):

1. **Plane change** at the node, when the launch window left any
   difference with the pod's plane.
2. **Intercept**: the burn that sends the craft to meet the pod, at the
   right moment of the parking orbit.
3. **Match velocity** at the closest approach.
4. **Close in**: short burns, aimed by the autopilot, towards a velocity
   that brings the craft to ``hold`` metres from the pod and stops it
   there (``approach_velocity``).
5. **EVA**: the kerbal leaves the pod, deploys its jetpack and flies to the
   side of the craft's part with a free seat, then round it until the game
   reports a hatch, and boards. How each jetpack control pushes the kerbal
   is measured first, so the guidance does not depend on how the kerbal is
   turned.

A flight may rescue two kerbals. Between the two, the first one moves
from the command pod to a passenger cabin (``move_to_cabin``), and the
second rescue starts from the first pod's orbit: when the intercept from
there would be too far away (``RescuePlan.max_intercept_wait``; pods in
low orbit drift apart slowly), the craft first moves to a circular
phasing orbit, above or below, chosen for the least delta-v
(``domain.rescue.plan_phasing``).

Anything that makes the rendezvous unsafe or impossible (not enough
delta-v, no intercept found, a miss too wide, the approach taking too long)
gives the rescue up: the craft stays in its orbit, safe, and the tourist
flight goes on; the contract stays accepted for another flight.

Learnt on the first real rescue: the RCS stays off during the rescue (when
the craft turns with it on, the thrusters push it off its orbit); a seat
is freed in the command pod first, as it surely has a hatch (a crew cabin
may not); the kerbal lets go of the pod's ladder before deploying the
jetpack; it circles close to the part's side, at several heights. Later
flights taught two more things: the craft kept turning while the kerbal
looked for the hatch (the SAS now steadies it first, and holds it during
the EVA), and floating by the hatch the game only offered to grab it, not
to board (the kerbal now takes hold of a ladder within reach, boards if
that puts it at the hatch and lets go to search on otherwise). When
the EVA fails with the kerbal drifted far from the craft, the craft goes
to fetch it and the EVA is tried again; only then is the player asked to
bring the kerbal aboard by hand, and the operation waits until they
have.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from ksp_control.application.ports import (
    GameUnavailableError,
    Notice,
    NoticeLevel,
    NoticePlacement,
    RescuePort,
)
from ksp_control.domain.constellation import Orbit, Vector
from ksp_control.domain.rescue import (
    approach_velocity,
    closest_approach,
    eva_velocity,
    match_velocity_burn,
    plan_circularization,
    plan_intercept,
    plan_phasing,
    ring_target,
    solve_translation,
)
from ksp_control.domain.satellite import (
    LaunchWindow,
    PlannedBurn,
    orbit_after,
    plan_plane_change,
)

logger = logging.getLogger(__name__)

# The craft stops this far from the pod, in metres: far enough not to bump
# into it, near enough for a short jetpack flight.
HOLD_DISTANCE = 40.0
# A closest approach further than this is given up, in metres.
MAX_MISS = 20_000.0
# Delta-v kept for the close-in burns, in m/s.
APPROACH_BUDGET = 40.0
# Close-in burns aim for the wanted velocity within this, in m/s.
VELOCITY_DEADBAND = 0.4
# The craft is aimed well enough for a close-in burn below this, degrees.
AIMED_DEGREES = 5.0
# The kerbal circles the part this far outside its widest side, in metres:
# a pod narrows towards its top, and at 0.7 m the game did not count the
# kerbal at the hatch of a Mk1 pod (seen in game).
EVA_CLEARANCE = 0.25
# Heights along the part's axis tried in turn, one lap each, in metres.
EVA_RING_HEIGHTS = (0.0, -0.25, 0.25, -0.45, 0.45)
# A kerbal further than this from the craft is fetched by the craft before
# trying the EVA again, in metres.
FETCH_DISTANCE = 30.0
# The kerbal circles the part once within this of the ring, in metres.
ON_RING = 0.4
# Angle the circling target is turned ahead of the kerbal, in radians.
CIRCLING_STEP = math.radians(25.0)
# Gain from velocity error to jetpack input.
EVA_GAIN = 2.0
# Real seconds between two warnings while the player boards by hand.
MANUAL_WARNING_INTERVAL = 60.0
# The craft is steady enough for the EVA below this, in rad/s (0.1 deg/s).
STEADY_RATE = 0.002
# Real seconds the SAS gets to steady the craft before the EVA goes ahead.
STEADY_TIMEOUT = 60.0
# The kerbal tries to grab a ladder within this of the ring, in metres.
GRAB_REACH = 1.0
# Real seconds between two attempts to grab a ladder.
GRAB_INTERVAL = 1.0
# Real seconds holding a ladder without reaching a hatch before letting go.
LADDER_PATIENCE = 3.0
# Real seconds after letting go of a ladder before grabbing again, so the
# kerbal moves on round the part instead of catching the same ladder.
REGRAB_DELAY = 6.0


class RescueAborted(RuntimeError):
    """The rendezvous was given up; the craft is safe in its orbit."""


class EvaFailed(RuntimeError):
    """The automatic EVA did not bring the kerbal aboard."""


@dataclass(frozen=True)
class RescuePlan:
    """The rescue a tourist flight takes on.

    Attributes:
        contract_id: Identifier of the rescue contract.
        kerbal: Full name of the stranded kerbal.
        vessel: Name of the pod the kerbal is in.
        reward: Funds the contract pays on completion (the advance came
            with the acceptance).
        parking_altitude: Altitude of the parking orbit, in metres.
        window: When and on which heading to launch, or ``None`` to launch
            east at once.
        duration: Game seconds the whole flight may take, at the worst.
        planned_intercept_wait: For a launch timed for the intercept, the
            wait from reaching orbit to the intercept burn it aimed for, in
            game seconds; ``None`` otherwise.
        max_intercept_wait: Longest wait for the intercept from where the
            craft is, in game seconds; beyond it the craft first moves to
            a phasing orbit (``domain.rescue.plan_phasing``). ``None``: any
            wait within a synodic period, never a detour (the first rescue
            of a flight, whose parking orbit already bounds the wait).
        lowest_radius: Lowest radius a phasing orbit may have, in metres
            (needed with ``max_intercept_wait``).

    The launch fields (``parking_altitude``, ``window``,
    ``planned_intercept_wait``) only matter for the first rescue of a
    flight; ``duration`` is the whole flight's, up to and including this
    rescue.
    """

    contract_id: str
    kerbal: str
    vessel: str
    reward: float
    parking_altitude: float
    window: LaunchWindow | None
    duration: float
    planned_intercept_wait: float | None = None
    max_intercept_wait: float | None = None
    lowest_radius: float | None = None


class RescueOperation:
    """Brings a stranded kerbal aboard the active craft, as the module says.

    Responsibilities: plan and order the rendezvous burns (executed by the
    flight's own burn routine, ``execute``), fly the close-in burns and the
    kerbal's jetpack, and fall back to the player for the boarding.

    Usage notes: ``pick_up`` blocks until the kerbal is aboard or the
    rescue is given up (tens of minutes of real time at most, apart from a
    manual boarding, which waits for the player). ``sleep`` and ``clock``
    are injectable so tests run instantly.
    """

    def __init__(self, port: RescuePort, execute: Callable[[PlannedBurn], None],
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, interval: float = 0.2,
                 hold: float = HOLD_DISTANCE, approach_timeout: float = 1800.0,
                 eva_timeout: float = 300.0) -> None:
        """Create the operation.

        Args:
            port: Port to the game.
            execute: Executes one planned burn on the active craft (plans
                its node, aims, warps, burns, removes the node).
            sleep: Function used to wait (real time).
            clock: Monotonic clock, in seconds.
            interval: Real seconds between readings while steering.
            hold: Distance from the pod to stop at, in metres.
            approach_timeout: Real seconds the close-in may take.
            eva_timeout: Real seconds the automatic EVA may take.
        """
        self._port = port
        self._execute = execute
        self._sleep = sleep
        self._clock = clock
        self._interval = interval
        self._hold = hold
        self._approach_timeout = approach_timeout
        self._eva_timeout = eva_timeout

    def pick_up(self, plan: RescuePlan, home: str, spare_delta_v: float) -> bool:
        """Meet the pod and bring the kerbal aboard.

        Args:
            plan: The rescue.
            home: Name of the craft (the active vessel).
            spare_delta_v: Delta-v the craft may spend on the rescue, in m/s
                (what is left beyond its way home and a reserve).

        Returns:
            True with the kerbal aboard and the craft active again; False
            when the rescue was given up (the craft is safe in orbit).
        """
        # Turning with the RCS on pushes the craft off its orbit.
        self._port.set_rcs(False)
        try:
            try:
                self._rendezvous(plan, spare_delta_v)
                self._close_in(plan.vessel)
            except RescueAborted as error:
                self._port.release_controls()
                logger.warning("Rescue of %s given up: %s. The contract stays accepted for "
                               "another flight", plan.kerbal, error)
                return False
            self.bring_aboard(plan.kerbal, home)
            return True
        finally:
            if self._port.active_vessel() == home:
                self._port.set_rcs(True)

    # ------------------------------------------------------------ rendezvous

    def _rendezvous(self, plan: RescuePlan, spare_delta_v: float) -> None:
        """Plane change, phasing, intercept and velocity match, executed as burns.

        Everything is planned, and its delta-v checked, before the first
        burn: a rescue that cannot be afforded leaves the craft where it
        is. A detour by a phasing orbit is only taken when the plan bounds
        the intercept wait (``RescuePlan.max_intercept_wait``, the second
        rescue of a flight) and the intercept from where the craft is
        would come later than that.

        Args:
            plan: The rescue.
            spare_delta_v: Delta-v the rescue may spend, in m/s.

        Raises:
            RescueAborted: When the pod is gone, no intercept is found, the
                delta-v does not cover it or the approach misses.
        """
        orbit, target = self._orbits(plan.vessel)
        now = self._port.ut()
        plane = plan_plane_change(orbit, now + 90.0, target.normal)
        start_orbit = orbit if plane is None else orbit_after(orbit, plane)
        start = (plane.ut if plane else now) + 90.0
        found = plan_intercept(start_orbit, target, start, max_wait=plan.max_intercept_wait)
        phasing = None
        if found is None and plan.max_intercept_wait is not None:
            phasing = plan_phasing(start_orbit, target, start, plan.max_intercept_wait,
                                   plan.lowest_radius or 0.0)
        plane_dv = plane.delta_v if plane else 0.0
        if phasing is not None:
            # Both phasing burns, then the intercept and the match from there.
            needed = plane_dv + phasing.delta_v + APPROACH_BUDGET
            how = (f"phasing orbit at {(phasing.radius - target.semi_major_axis) / 1000.0:+,.0f} "
                   f"km from the pod's, then an intercept in about "
                   f"{phasing.wait / 60.0:.0f} min")
        elif found is not None:
            intercept, _ = found
            # The velocity match costs about as much as the intercept.
            needed = plane_dv + 2.0 * abs(intercept.delta_v) + APPROACH_BUDGET
            how = (f"intercept {abs(intercept.delta_v):.1f} m/s in "
                   f"{(intercept.ut - now) / 60.0:.0f} min")
        else:
            raise RescueAborted("no intercept within a synodic period")
        aimed = ("" if plan.planned_intercept_wait is None
                 else f" (the launch aimed for {plan.planned_intercept_wait / 60.0:.0f} min)")
        logger.info("Rescue of %s from %s: plane change %.1f m/s, %s%s; about %.0f m/s needed, "
                    "%.0f m/s spare", plan.kerbal, plan.vessel, plane_dv, how, aimed, needed,
                    spare_delta_v)
        if needed > spare_delta_v:
            raise RescueAborted(f"not enough delta-v ({spare_delta_v:,.0f} of {needed:,.0f} m/s)")
        if plane is not None:
            self._execute(plane)
        if phasing is not None:
            self._phase(plan)
        if plane is not None or phasing is not None:
            # Planned again from the real orbit, wherever the burns left it.
            orbit, target = self._orbits(plan.vessel)
            found = plan_intercept(orbit, target, self._port.ut() + 90.0)
            if found is None:
                raise RescueAborted("no intercept within a synodic period")
        assert found is not None
        intercept, arrival = found
        self._execute(intercept)

        orbit, target = self._orbits(plan.vessel)
        when, distance = closest_approach(orbit, target, arrival)
        logger.info("Closest approach to %s: %.0f m in %.0f min", plan.vessel, distance,
                    (when - self._port.ut()) / 60.0)
        if distance > MAX_MISS:
            raise RescueAborted(f"the intercept misses the pod by {distance:,.0f} m")
        self._execute(match_velocity_burn(orbit, target, when))

    def _phase(self, plan: RescuePlan) -> None:
        """Move to the phasing orbit: out to its height, then circular there.

        The first burn is planned again from the real orbit (the plane
        change may have shifted it a little), the second from the orbit
        the first one left.

        Args:
            plan: The rescue (its pod and wait limit).

        Raises:
            RescueAborted: When the orbits cannot be read, or no phasing
                orbit is found any more.
        """
        assert plan.max_intercept_wait is not None
        orbit, target = self._orbits(plan.vessel)
        phasing = plan_phasing(orbit, target, self._port.ut() + 90.0, plan.max_intercept_wait,
                               plan.lowest_radius or 0.0)
        if phasing is None:
            raise RescueAborted("no phasing orbit brings the intercept soon enough")
        self._execute(phasing.burn)
        orbit, _ = self._orbits(plan.vessel)
        self._execute(plan_circularization(orbit, self._port.ut() + 60.0, phasing.raises))
        logger.info("In the phasing orbit: the intercept of %s should come in about %.0f min",
                    plan.vessel, phasing.wait / 60.0)

    def _orbits(self, vessel: str) -> tuple[Orbit, Orbit]:
        """Read the craft's orbit and the pod's.

        Args:
            vessel: Name of the pod.

        Returns:
            ``(craft orbit, pod orbit)``.

        Raises:
            RescueAborted: When either is not a closed orbit (or the pod is
                gone).
        """
        orbit = self._port.orbit_elements()
        target = self._port.vessel_orbit(vessel)
        if orbit is None or target is None:
            raise RescueAborted(f"cannot read the orbit of the craft or of {vessel}")
        return orbit, target

    def _close_in(self, vessel: str, hold: float | None = None) -> None:
        """Short burns until the craft holds still near the pod.

        Each step compares the craft's velocity relative to the pod with
        the wanted one (``approach_velocity``); beyond a dead band the
        autopilot aims along the difference and the engines burn it away,
        throttled by how much is left.

        Args:
            vessel: Name of the pod (or of a kerbal to fetch).
            hold: Distance to stop at, in metres; ``None``: the operation's.

        Raises:
            RescueAborted: When the pod drifts out of reach or the approach
                takes too long.
        """
        hold = self._hold if hold is None else hold
        start = self._clock()
        while True:
            if self._clock() - start > self._approach_timeout:
                raise RescueAborted("the approach took too long")
            state = self._port.relative_state(vessel)
            if state is None:
                raise RescueAborted(f"{vessel} is gone")
            offset = state.position
            distance = _norm(offset)
            if distance > MAX_MISS:
                raise RescueAborted(f"{vessel} is {distance:,.0f} m away")
            ours = _scale(state.velocity, -1.0)
            error = _sub(approach_velocity(offset, hold), ours)
            if distance <= hold + 15.0 and _norm(ours) < 0.3:
                self._port.set_throttle(0.0)
                self._port.release_controls()
                logger.info("Holding %.0f m from %s (%.2f m/s)", distance, vessel, _norm(ours))
                return
            if _norm(error) < VELOCITY_DEADBAND:
                self._sleep(1.0)
                continue
            self._burn_towards(vessel, error, hold)

    def _burn_towards(self, vessel: str, error: Vector, hold: float) -> None:
        """Aim along a velocity change and burn it.

        Args:
            vessel: Name of the pod.
            error: Velocity change wanted, in m/s.
            hold: Distance the approach stops at, in metres.
        """
        direction = _unit(error)
        self._port.set_throttle(0.0)
        self._port.point_along(direction)
        end = self._clock() + 30.0
        while self._clock() < end and self._port.pointing_error() > AIMED_DEGREES:
            self._sleep(self._interval)
        propulsion = self._port.read_propulsion()
        acceleration = propulsion.thrust / propulsion.mass if propulsion.mass > 0 else 0.0
        if acceleration <= 0:
            raise RescueAborted("no thrust left for the approach")
        while True:
            state = self._port.relative_state(vessel)
            if state is None:
                break
            ours = _scale(state.velocity, -1.0)
            left = _sub(approach_velocity(state.position, hold), ours)
            along = _dot(left, direction)
            if along < 0.15:
                break
            # Ease off near the end: what is left over a second of thrust.
            self._port.set_throttle(min(1.0, max(0.02, along / acceleration)))
            self._sleep(self._interval)
        self._port.set_throttle(0.0)

    # ------------------------------------------------------------------- EVA

    def bring_aboard(self, kerbal: str, home: str) -> None:
        """Bring a kerbal in orbit aboard, automatically or else by the player.

        Used for the rescued kerbal, and for a kerbal of the craft that
        went out for science and let go of it.

        Args:
            kerbal: Full name.
            home: Name of the craft.
        """
        self._port.free_command_seat(home)
        self._steady(home)
        try:
            self._eva(kerbal, home)
        except (EvaFailed, GameUnavailableError) as error:
            logger.warning("Automatic EVA failed (%s)", error)
            if not self._fetch_and_retry(kerbal, home):
                logger.warning("Bring %s aboard %s by hand", kerbal, home)
                self._wait_for_boarding(kerbal, home)
        if self._port.active_vessel() != home:
            self._port.switch_to(home)
        # The SAS held the craft still for the EVA; the flight steers it
        # with the autopilot from here on.
        self._port.set_sas(False)
        logger.info("%s is aboard %s", kerbal, home)

    def move_to_cabin(self, kerbal: str, home: str) -> None:
        """Move a rescued kerbal out of the command pod into a passenger cabin.

        Done between two rescues of one flight: the command pod's seat is
        the one by a hatch for sure (a crew cabin may have none), so the
        next kerbal must find it free. A kerbal that cannot move is no
        reason to stop: ``bring_aboard`` frees a seat in the pod again
        before the next EVA, moving whoever it can.

        Args:
            kerbal: Full name of the kerbal just brought aboard.
            home: Name of the craft (the active vessel).
        """
        try:
            cabin = self._port.move_to_cabin(home, kerbal)
        except GameUnavailableError as error:
            logger.warning("%s could not move to a passenger cabin: %s", kerbal, error)
            return
        if cabin is None:
            logger.warning("No passenger cabin of %s has a free seat for %s", home, kerbal)
        else:
            logger.info("%s moves to %s, leaving the seat by the hatch for the next rescue",
                        kerbal, cabin)

    def _steady(self, home: str) -> None:
        """Stop the craft turning before the kerbal looks for its hatch.

        The close-in leaves the craft turning slowly (seen in game), and a
        hatch that keeps moving is hard to catch. The SAS (stability assist)
        is switched on and kept on during the EVA: it keeps holding the
        craft while the game follows the kerbal, and against the kerbal's
        bumps. A craft that does not steady in time is no reason to give
        up: the EVA goes ahead anyway.

        Args:
            home: Name of the craft.
        """
        try:
            if self._port.active_vessel() != home:
                self._port.switch_to(home)
            self._port.set_sas(True)
            end = self._clock() + STEADY_TIMEOUT
            rate = self._port.angular_speed()
            while rate > STEADY_RATE and self._clock() < end:
                self._sleep(0.5)
                rate = self._port.angular_speed()
        except GameUnavailableError as error:
            logger.warning("Could not steady %s: %s", home, error)
            return
        if rate > STEADY_RATE:
            logger.warning("%s still turns at %.2f deg/s; the EVA goes ahead", home,
                           math.degrees(rate))
        else:
            logger.info("%s is steady (%.2f deg/s)", home, math.degrees(rate))

    def _fetch_and_retry(self, kerbal: str, home: str) -> bool:
        """Fly the craft to a kerbal that drifted away, then try the EVA again.

        Args:
            kerbal: Full name.
            home: Name of the craft.

        Returns:
            True with the kerbal aboard; False when it did not work (or the
            kerbal was not far: nothing to fetch).
        """
        if kerbal in self._port.crew(home):
            return True
        try:
            if self._port.active_vessel() != home:
                self._port.switch_to(home)
            state = self._port.relative_state(kerbal)
            if state is None or _norm(state.position) < FETCH_DISTANCE:
                return False
            logger.info("%s drifted %.0f m away: the craft goes to fetch them", kerbal,
                        _norm(state.position))
            self._close_in(kerbal, hold=15.0)
            self._port.switch_to(kerbal)
            self._eva(kerbal, home)
            return True
        except (RescueAborted, EvaFailed, GameUnavailableError) as error:
            logger.warning("Fetching %s failed: %s", kerbal, error)
            return False

    def _eva(self, kerbal: str, home: str) -> None:
        """Fly the kerbal from the pod to a hatch of the craft and board.

        Args:
            kerbal: Full name.
            home: Name of the craft.

        Raises:
            EvaFailed: When the kerbal is not aboard in time.
            GameUnavailableError: When the game refuses a step.
        """
        if kerbal in self._port.crew(home):
            return
        if self._port.active_vessel() != kerbal:
            logger.info("EVA: %s leaves the pod", kerbal)
            self._port.go_eva(kerbal)
            self._sleep(2.0)
        else:
            logger.info("EVA: %s is already out; taking over", kerbal)
        # A kerbal out of a pod holds its ladder: no jetpack until it lets go.
        self._port.release_ladder()
        self._sleep(0.5)
        self._port.set_jetpack(True)
        self._sleep(1.0)
        columns = self._calibrate(home)
        end = self._clock() + self._eva_timeout
        last_report = -math.inf
        # Circling: the angle swept on the ring so far, and the ring height.
        swept, ring_index, last_angle = 0.0, 0, None
        # Ladders: when one was last tried, when one was let go, and since
        # when the kerbal holds the present one.
        last_grab, released, holding_since = -math.inf, -math.inf, None
        try:
            while self._clock() < end:
                state = self._port.eva_state(home)
                if state is None:
                    if kerbal in self._port.crew(home):
                        return
                    raise EvaFailed(f"{home} has no free seat, or the kerbal is not on EVA")
                if state.at_hatch:
                    self._port.translate(0.0, 0.0, 0.0)
                    if self._try_board(kerbal, home):
                        return
                    if not state.on_ladder and self._port.grab_ladder():
                        # Floating at the hatch, the game wants it held first.
                        logger.info("EVA: %s holds on at the hatch", kerbal)
                        holding_since = self._clock()
                        continue
                if state.on_ladder:
                    # Holding on beside the part but not at a hatch: wait a
                    # moment (the game may count it at the hatch once it
                    # settles), then let go and search on.
                    self._port.translate(0.0, 0.0, 0.0)
                    if holding_since is None:
                        holding_since = self._clock()
                    if self._clock() - holding_since >= LADDER_PATIENCE:
                        logger.info("EVA: this ladder is not by a hatch; letting go")
                        self._port.release_ladder()
                        self._port.set_jetpack(True)
                        released, holding_since = self._clock(), None
                    self._sleep(self._interval)
                    continue
                holding_since = None
                ring = state.part_radius + EVA_CLEARANCE
                height = EVA_RING_HEIGHTS[ring_index % len(EVA_RING_HEIGHTS)]
                near = ring_target(state.part_center, state.part_axis, ring, 0.0, height)
                if self._clock() - last_report >= 5.0:
                    logger.info("EVA: %.1f m from the part, %.2f m/s", _norm(state.part_center),
                                _norm(state.velocity))
                    last_report = self._clock()
                on_ring = _norm(near) < ON_RING
                now = self._clock()
                if (_norm(near) < GRAB_REACH and now - last_grab >= GRAB_INTERVAL
                        and now - released >= REGRAB_DELAY):
                    # Near the part's side: hold on to a ladder within reach,
                    # if any; the next reading tells whether it is a hatch.
                    last_grab = now
                    if self._port.grab_ladder():
                        logger.info("EVA: %s grabbed a ladder", kerbal)
                        self._port.translate(0.0, 0.0, 0.0)
                        continue
                advance = CIRCLING_STEP if on_ring else 0.0
                if on_ring:
                    # Count the lap; after a whole one, try another height.
                    angle = _angle_round(state.part_center, state.part_axis)
                    if last_angle is not None:
                        swept += abs(_wrap(angle - last_angle))
                    last_angle = angle
                    if swept >= 2.0 * math.pi:
                        swept, last_angle = 0.0, None
                        ring_index += 1
                        logger.info("EVA: no hatch found round this height; trying %.2f m",
                                    EVA_RING_HEIGHTS[ring_index % len(EVA_RING_HEIGHTS)])
                target = ring_target(state.part_center, state.part_axis, ring, advance, height)
                error = _sub(eva_velocity(target), state.velocity)
                self._port.translate(*solve_translation(columns, _scale(error, EVA_GAIN)))
                self._sleep(self._interval)
        finally:
            self._port.translate(0.0, 0.0, 0.0)
        raise EvaFailed(f"no hatch reached in {self._eva_timeout:.0f} s")

    def _try_board(self, kerbal: str, home: str) -> bool:
        """Board through the hatch the kerbal is at.

        Args:
            kerbal: Full name.
            home: Name of the craft.

        Returns:
            True with the kerbal aboard; False when the game refused (it
            may want the kerbal to hold on first) or it did not happen.
        """
        try:
            self._port.board()
        except GameUnavailableError as error:
            logger.info("EVA: boarding refused (%s)", error)
            return False
        self._sleep(2.0)
        return kerbal in self._port.crew(home)

    def _calibrate(self, home: str) -> tuple[Vector, Vector, Vector]:
        """Measure how each jetpack control pushes the kerbal.

        Each control (right, forward, up) is held for half a second; the
        change of velocity, in the kerbal's frame, is its column. A short
        opposite push afterwards takes most of it back.

        Args:
            home: Name of the craft (the velocities are relative to it).

        Returns:
            The three columns (acceleration per unit input).

        Raises:
            EvaFailed: When a control does not move the kerbal.
        """
        columns = []
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            before = self._velocity(home)
            self._port.translate(*axis)
            self._sleep(0.5)
            self._port.translate(0.0, 0.0, 0.0)
            self._sleep(0.3)
            after = self._velocity(home)
            column = _scale(_sub(after, before), 1.0 / 0.5)
            if _norm(column) < 0.01:
                raise EvaFailed("a jetpack control does not move the kerbal")
            columns.append(column)
            # Undo most of the push before measuring the next control.
            self._port.translate(*(-c for c in axis))
            self._sleep(0.5)
            self._port.translate(0.0, 0.0, 0.0)
        return columns[0], columns[1], columns[2]

    def _velocity(self, home: str) -> Vector:
        """The kerbal's velocity relative to the craft, in its own frame.

        Args:
            home: Name of the craft.

        Returns:
            The velocity, in m/s.

        Raises:
            EvaFailed: When the kerbal is not on EVA.
        """
        state = self._port.eva_state(home)
        if state is None:
            raise EvaFailed("the kerbal is not on EVA, or the craft has no free seat")
        return state.velocity

    def _wait_for_boarding(self, kerbal: str, home: str) -> None:
        """Wait until the player has brought the kerbal aboard.

        Args:
            kerbal: Full name.
            home: Name of the craft.
        """
        last_warning = -math.inf
        while kerbal not in self._port.crew(home):
            if self._clock() - last_warning >= MANUAL_WARNING_INTERVAL:
                message = (f"Bring {kerbal} aboard {home} by hand (EVA and board): the script "
                           "waits and takes over again afterwards")
                logger.warning(message)
                self._port.show(Notice(message, NoticeLevel.ACTION, NoticePlacement.BANNER,
                                       15.0))
                last_warning = self._clock()
            self._sleep(2.0)


def _angle_round(center: Vector, axis: Vector) -> float:
    """Angle of the kerbal round a part's axis, seen from the part.

    Args:
        center: Centre of the part, relative to the kerbal.
        axis: The part's axis.

    Returns:
        The angle, in radians, in a frame fixed to the axis (only changes of
        it matter).
    """
    axis = _unit(axis)
    towards = _scale(center, -1.0)
    side = _sub(towards, _scale(axis, _dot(towards, axis)))
    # Any two fixed directions square to the axis will do.
    base = (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0)
    first = _unit(_sub(base, _scale(axis, _dot(base, axis))))
    second = (axis[1] * first[2] - axis[2] * first[1], axis[2] * first[0] - axis[0] * first[2],
              axis[0] * first[1] - axis[1] * first[0])
    return math.atan2(_dot(side, second), _dot(side, first))


def _wrap(angle: float) -> float:
    """Wrap an angle into (-pi, pi].

    Args:
        angle: In radians.

    Returns:
        The same direction.
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _dot(a: Vector, b: Vector) -> float:
    """Dot product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: Vector, b: Vector) -> Vector:
    """Vector difference."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vector, k: float) -> Vector:
    """Vector times a number."""
    return (a[0] * k, a[1] * k, a[2] * k)


def _norm(a: Vector) -> float:
    """Length of a vector."""
    return math.sqrt(_dot(a, a))


def _unit(a: Vector) -> Vector:
    """Vector of length one in the same direction (zero stays zero)."""
    length = _norm(a)
    return a if length == 0 else _scale(a, 1.0 / length)
