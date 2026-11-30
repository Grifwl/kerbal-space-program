"""Rules for rescuing a kerbal stranded in orbit (pure, no I/O).

A rescue contract ("Rescata a Samlin de la órbita de Kerbin") puts a kerbal
in a lone pod in orbit when it is accepted. The tourist craft, flown
without a pilot by its probe core, picks the kerbal up on its way:

1. **Launch time**: for a pod in an inclined orbit, as for a satellite,
   the launch waits until the pad passes under its plane
   (``satellite.launch_window``). For a pod in a (nearly) equatorial
   orbit any moment puts the craft in its plane, so the launch is timed
   instead for the craft to reach orbit some way behind the pod, ready to
   intercept it soon (``phased_launch``).
2. **Parking orbit**: circular, below the pod (or above it, when the pod
   is too low to stay under it). The gap sets how fast the two drift
   apart along the orbit, hence the longest wait for the intercept, and
   how much delta-v the rendezvous costs. A launch waiting for the pod's
   plane cannot choose the phase, so it keeps ``PHASING_GAP`` (100 km:
   under 3 hours in low Kerbin orbit). A launch timed for the intercept
   needs no such bound and keeps the cheaper ``TIMED_PHASING_GAP``.
3. **Plane change** at the node, if the launch left any difference.
4. **Intercept**: a burn at the right moment sends the craft on half an
   ellipse that touches the pod's orbit just when the pod gets there
   (``plan_intercept``).
5. **Match velocities** at the closest approach, then close in with short
   burns until the craft holds still a few tens of metres from the pod
   (``approach_velocity``).
6. **EVA**: the kerbal leaves the pod and flies its jetpack to a free
   hatch of the craft. How the jetpack's controls push the kerbal is
   measured first (``solve_translation``), then each step aims for a
   velocity that brings the kerbal to the side of the seat's part and
   round it (``ring_target``) until the game reports a hatch.

   kRPC does not tell where a part's hatch is, only whether a kerbal is
   at one. So where the game counted a kerbal at a hatch is remembered,
   per kind of part (``HatchSpot``, from ``hatch_spot``). With the hatch
   of the craft's part known, the craft first rolls about its nose until
   that hatch faces the kerbal (``roof_facing``), and the kerbal flies
   straight to it (``hatch_point``) instead of searching round the part.

When a flight leaves a passenger seat empty it may take on a second
rescue (``MAX_RESCUES``). The first kerbal picked up moves to a passenger
cabin, which frees the command pod's seat by the hatch, and the craft goes
on from the first pod's orbit to the second pod:

7. **Order**: the pod reached first is the one that makes the whole route
   cheaper in delta-v (``rescue_order``): mostly, turning the plane in the
   higher (slower) of the two orbits, a launch timed for the intercept
   when one pod is equatorial, and the climb and the deorbit.
8. **Plane change** into the second pod's plane, at the node.
9. **Phasing**: pods in low orbit sit at similar heights, so from one the
   other may take days to come round to the right place for the
   intercept. The craft then first moves to the circular orbit, above or
   below, that brings the intercept within ``TRANSFER_INTERCEPT_WAIT`` for
   the least delta-v (``plan_phasing``).
10. **Intercept**, velocity match, close-in and EVA as for the first pod.

Vectors use the inertial frame of ``constellation.Orbit``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ksp_control.domain.constellation import Orbit, Vector
from ksp_control.domain.satellite import (
    PlannedBurn,
    TargetOrbit,
    relative_inclination,
    true_anomaly_of_direction,
)
from ksp_control.domain.tourism import ContractStatus

RESCUE_CONTRACT_TYPE = "Contracts.Templates.RecoverAsset"

# The parking orbit stays this far from the pod's altitude: the difference
# sets how fast the two drift apart, so how long the craft may have to
# wait for the right moment (9.5 h at 26 km in low Kerbin orbit, 2.8 h at
# 100 km; the bigger gap costs some 50 m/s more).
PHASING_GAP = 100_000.0
# The gap for a launch timed for the intercept: the phase is chosen at the
# launch, so a small gap only makes the timing error cost a little more
# wait, and it saves delta-v on the climb, the intercept, the velocity
# match and the way down (and a gentler reentry). From 181 km (100 km
# above a pod at 80 km) a tourist craft lacked 112 m/s and its hottest
# part reached 92% coming down.
TIMED_PHASING_GAP = 40_000.0
# Pods inclined at most this much (degrees) are launched to at any time,
# east: the plane change left is cheap (about 40 m/s per degree in low
# orbit), and the launch can be timed for the intercept instead.
FREE_LAUNCH_INCLINATION = 1.0
# Rough figures of the climb to the parking orbit, for timing the launch:
# game seconds from lift-off to the circularization, and the angle the
# craft travels round the body meanwhile, in degrees. They only aim the
# launch; the intercept is worked out again from the real orbit. Measured
# on the rescue flights (tourist craft, turn shape 0.3): at 181 km, 488 s
# to the circularization and an intercept 36 min away where 45° predicted
# 30 min (13° further); then with 58°, at 121 km and 131 km, intercepts
# 57 and 54 min away where 45 min was aimed for (11° and 9° further).
ASCENT_TIME = 480.0
ASCENT_DOWNRANGE = 68.0
# Wait for the intercept that a timed launch aims for, in game seconds:
# long enough that the uncertainty of the climb never makes it miss the
# moment (which would cost a whole synodic period). With the small gap
# each degree of error costs about a minute.
WANTED_INTERCEPT_WAIT = 2_700.0
# Extra wait allowed for when the climb ends earlier or later than aimed.
PHASED_LAUNCH_MARGIN = 1_800.0
# Lowest parking orbit, a little above Kerbin's atmosphere.
LOWEST_PARKING = 75_000.0
# Name of the intercept burn and of the velocity matching burn.
INTERCEPT = "Intercept"
MATCH_VELOCITY = "Match velocity"
# Names of the two burns of a detour by a phasing orbit.
PHASING = "Phasing"
PHASING_ORBIT = "Phasing orbit"
# A flight rescues two kerbals at most: the second takes a passenger seat,
# and every further one would cost another rendezvous and its delta-v.
MAX_RESCUES = 2
# Longest wait for the intercept of the second pod of a flight, in game
# seconds. Rescue pods in low orbit sit at similar heights, and from one
# of them the other drifts by so slowly that the moment for the intercept
# may be days away: when it is beyond this, the craft first moves to a
# phasing orbit that brings it within. The shorter the wait, the further
# that orbit and the dearer: between pods at 80 and 88 km, over every
# phase, 44 m/s on average and 100 at the worst with 6 hours (one Kerbin
# day), but 100 and 219 m/s with 3 hours. Game time costs little (the
# wait is warped through), delta-v is short on a tourist craft.
TRANSFER_INTERCEPT_WAIT = 21_600.0
# Furthest from its orbit a phasing orbit may be, and the search step, in
# metres.
MAX_PHASING_GAP = 150_000.0
PHASING_STEP = 1_000.0
# Periapsis of the deorbit burn assumed when comparing rescue orders, in
# metres (the tourist flights' default).
DEORBIT_REFERENCE = 35_000.0
# The other order of two rescues is only taken when it saves more than
# this, in m/s.
ORDER_TOLERANCE = 1.0

# Every stock kerbal is called "<first name> Kerman".
_KERBAL = re.compile(r"(\S+ Kerman)\b")
# Words of a rescue synopsis that say the pod is in a low orbit.
_LOW_ORBIT = ("órbita baja", "orbita baja", "low orbit", "low kerbin orbit")


@dataclass(frozen=True)
class RescueContract:
    """A contract to bring a stranded kerbal home.

    Attributes:
        contract_id: Identifier for the game adapter.
        title: Contract title.
        status: Offered, active...
        reward: Funds it pays in all.
        kerbal: Full name of the stranded kerbal ("Samlin Kerman").
        body: Body whose orbit the kerbal is in (``None`` when unknown).
        low_orbit: Whether the synopsis says it is a low orbit.
        picked_up: Whether the kerbal is already aboard a vessel of ours
            (the first objective is done).
        advance: Part of ``reward`` paid on acceptance.
    """

    contract_id: str
    title: str
    status: ContractStatus
    reward: float
    kerbal: str
    body: str | None
    low_orbit: bool
    picked_up: bool = False
    advance: float = 0.0


def kerbal_in(text: str) -> str | None:
    """Find a kerbal's full name in a contract text.

    Args:
        text: An objective title ("Guardar Samlin Kerman") or a synopsis.

    Returns:
        The name ("Samlin Kerman"), or ``None``.
    """
    match = _KERBAL.search(text or "")
    return match.group(1) if match else None


def is_low_orbit(synopsis: str) -> bool:
    """Tell whether a rescue synopsis places the kerbal in a low orbit.

    Args:
        synopsis: The contract synopsis ("... varado/a en la órbita baja de
            Kerbin ...").

    Returns:
        True for a low orbit.
    """
    text = (synopsis or "").casefold()
    return any(words in text for words in _LOW_ORBIT)


def choose_rescue(contracts: list[RescueContract], body: str = "Kerbin") -> RescueContract | None:
    """Pick the rescue to fly: the accepted one first, else the best low-orbit offer.

    Args:
        contracts: Every rescue contract, offered or active.
        body: Body launched from.

    Returns:
        The contract, or ``None``.
    """
    chosen = choose_rescues(contracts, body, 1)
    return chosen[0] if chosen else None


def choose_rescues(contracts: list[RescueContract], body: str = "Kerbin",
                   count: int = 1) -> list[RescueContract]:
    """Pick up to ``count`` rescues to fly: accepted ones first, then the best offers.

    Accepted rescues always come before offers (they are already paid
    for, and the game may fail them if they wait too long); within each
    group the best paid come first. Only low-orbit rescues around the
    body, whose kerbal is still waiting, count.

    Args:
        contracts: Every rescue contract, offered or active.
        body: Body launched from.
        count: Most rescues wanted.

    Returns:
        The contracts, in that order (fewer than ``count`` when there are
        not enough).
    """
    def flyable(contract: RescueContract) -> bool:
        return contract.body == body and contract.low_orbit and not contract.picked_up

    def best_first(status: ContractStatus) -> list[RescueContract]:
        group = [c for c in contracts if c.status is status and flyable(c)]
        return sorted(group, key=lambda c: c.reward, reverse=True)

    return (best_first(ContractStatus.ACTIVE) + best_first(ContractStatus.OFFERED))[:count]


# ----------------------------------------------------------- the rendezvous


def target_orbit_of(orbit: Orbit) -> TargetOrbit:
    """Describe a vessel's orbit as a target (for the launch window).

    Args:
        orbit: The vessel's orbit; ``mu`` and the radii are used as is.

    Returns:
        Its apoapsis and periapsis radii (not altitudes: only the plane
        matters to the launch window), inclination and LAN in degrees.
    """
    return TargetOrbit(orbit.apoapsis_radius, orbit.periapsis_radius,
                       math.degrees(orbit.inclination),
                       math.degrees(orbit.longitude_of_ascending_node))


def parking_altitude(target_periapsis: float, target_apoapsis: float,
                     lowest: float = LOWEST_PARKING, gap: float = PHASING_GAP) -> float:
    """Altitude of the circular parking orbit for a rendezvous.

    Below the pod when there is room (the craft then catches up from
    behind and the intercept is a prograde burn), above it otherwise.

    Args:
        target_periapsis: Altitude of the pod's periapsis, in metres.
        target_apoapsis: Altitude of the pod's apoapsis, in metres.
        lowest: Lowest safe parking altitude, in metres.
        gap: Distance kept from the pod's orbit, in metres.

    Returns:
        The altitude, in metres.
    """
    below = target_periapsis - gap
    if below >= lowest:
        return below
    return max(lowest, target_apoapsis + gap)


def synodic_period(period_a: float, period_b: float) -> float:
    """Time for two orbits to come back to the same relative position.

    Args:
        period_a: One period, in seconds.
        period_b: The other, in seconds.

    Returns:
        Seconds (infinite for equal periods).
    """
    rate = abs(1.0 / period_a - 1.0 / period_b)
    return math.inf if rate == 0 else 1.0 / rate


def estimate_rescue_time(parking: float, target: Orbit, body_radius: float,
                         timed_launch: bool = False) -> float:
    """Game seconds the rescue adds to a flight, at the worst.

    Counts a lap of the parking orbit for the plane change, the wait for
    the intercept, half the transfer orbit and half an hour to close in
    and bring the kerbal aboard. The wait is a whole synodic period, or,
    after a launch timed for the intercept, the wait aimed for plus a
    margin (never more than the synodic period).

    Args:
        parking: Altitude of the parking orbit, in metres.
        target: The pod's orbit.
        body_radius: Radius of the body, in metres.
        timed_launch: Whether the launch was timed for the intercept.

    Returns:
        Seconds.
    """
    radius = body_radius + parking
    period = 2.0 * math.pi * math.sqrt(radius ** 3 / target.mu)
    transfer_axis = (radius + target.semi_major_axis) / 2.0
    half_transfer = math.pi * math.sqrt(transfer_axis ** 3 / target.mu)
    wait = synodic_period(period, target.period)
    if timed_launch:
        wait = min(wait, WANTED_INTERCEPT_WAIT + PHASED_LAUNCH_MARGIN)
    return period + wait + half_transfer + 1_800.0


def true_longitude(orbit: Orbit, ut: float) -> float:
    """Angle of a vessel round the body from the LAN reference, in radians.

    LAN + argument of periapsis + true anomaly: well defined even for an
    equatorial or circular orbit, where the three alone are not.

    Args:
        orbit: The vessel's orbit.
        ut: Universal time, in seconds.

    Returns:
        The angle, within [0, 2 pi).
    """
    return (orbit.longitude_of_ascending_node + orbit.argument_of_periapsis
            + orbit.true_anomaly(ut)) % (2.0 * math.pi)


def intercept_wait(radius: float, longitude: float, target: Orbit, ut: float) -> float:
    """Wait from a circular orbit until the intercept burn, roughly.

    The craft on a circular orbit of ``radius`` and the target (taken as
    circular too) drift apart at the difference of their angular speeds.
    A transfer of half an ellipse meets the target when, at the burn, the
    target leads the craft by ``pi - n_target * transfer time``.

    Args:
        radius: Radius of the craft's circular orbit, in metres.
        longitude: The craft's true longitude at ``ut``, in radians.
        target: The target's orbit.
        ut: Universal time of the reading, in seconds.

    Returns:
        Game seconds until that lead comes (infinite for equal orbits).
    """
    mu = target.mu
    own_rate = math.sqrt(mu / radius ** 3)
    target_rate = target.mean_motion
    transfer = math.pi * math.sqrt(((radius + target.semi_major_axis) / 2.0) ** 3 / mu)
    lead = math.pi - target_rate * transfer
    phase = true_longitude(target, ut) - longitude
    rate = target_rate - own_rate
    if rate == 0:
        return math.inf
    if rate > 0:
        return ((lead - phase) % (2.0 * math.pi)) / rate
    return ((phase - lead) % (2.0 * math.pi)) / -rate


def phased_launch(rotation_angle: float, rotational_speed: float, rotation_ut: float,
                  site_longitude: float, target: Orbit, parking_radius: float,
                  after: float, wanted_wait: float = WANTED_INTERCEPT_WAIT,
                  ascent_time: float = ASCENT_TIME,
                  downrange: float = ASCENT_DOWNRANGE, step: float = 5.0) -> tuple[float, float]:
    """When to launch east so the intercept comes ``wanted_wait`` after reaching orbit.

    The craft reaches its circular orbit about ``ascent_time`` after the
    lift-off, ``downrange`` degrees east of where the launch site was. Its
    phase with the target then changes with the launch time at the
    difference between the target's angular speed and the ground's, so
    every phase comes round within some tens of minutes; the first launch
    time whose intercept wait is nearest the wanted one is taken.

    Args:
        rotation_angle: Celestial longitude of the prime meridian at
            ``rotation_ut``, in radians.
        rotational_speed: The body's rotation, in radians per second.
        rotation_ut: Universal time of ``rotation_angle``, in seconds.
        site_longitude: Geographic longitude of the launch site, degrees.
        target: The pod's orbit (nearly equatorial).
        parking_radius: Radius of the parking orbit, in metres.
        after: Earliest launch, universal time in seconds.
        wanted_wait: Intercept wait to aim for, in game seconds.
        ascent_time: Lift-off to circular orbit, in game seconds.
        downrange: Angle travelled meanwhile, in degrees.
        step: Search step, in seconds.

    Returns:
        The launch time and the intercept wait it should give, in seconds.
    """
    own_period = 2.0 * math.pi * math.sqrt(parking_radius ** 3 / target.mu)
    # Every phase between the craft and the target comes round within one
    # of these.
    cycle = 1.0 / abs(1.0 / target.period - rotational_speed / (2.0 * math.pi))
    span = min(cycle, 3.0 * own_period) + 60.0
    best: tuple[float, float, float] | None = None
    launch = after
    while launch <= after + span:
        arrival = launch + ascent_time
        longitude = (rotation_angle + math.radians(site_longitude)
                     + rotational_speed * (launch - rotation_ut) + math.radians(downrange))
        wait = intercept_wait(parking_radius, longitude, target, arrival)
        miss = abs(wait - wanted_wait)
        if best is None or miss < best[0] - 1.0:
            best = (miss, launch, wait)
        launch += step
    assert best is not None
    return best[1], best[2]


def plan_intercept(chaser: Orbit, target: Orbit, after: float,
                   max_wait: float | None = None, step: float = 20.0
                   ) -> tuple[PlannedBurn, float] | None:
    """The burn that sends the chaser to meet the target on its orbit.

    From a (nearly) circular orbit in the target's plane, a prograde (or,
    from above, retrograde) burn puts the opposite side of the orbit at
    the target's distance there; half the new orbit later the chaser gets
    there. The burn goes at the first moment when the target reaches that
    point at the same time.

    Args:
        chaser: The chaser's orbit.
        target: The target's orbit.
        after: Earliest universal time of the burn, in seconds.
        max_wait: Longest wait for that moment, in seconds; ``None`` uses
            one synodic period plus a lap.
        step: Search step, in seconds.

    Returns:
        The burn and the universal time of the arrival, or ``None`` when no
        moment within the wait works.
    """
    if max_wait is None:
        max_wait = synodic_period(chaser.period, target.period) + chaser.period
    max_wait = min(max_wait, 30 * 86_400.0)

    def phase_error(ut: float) -> tuple[float, float, float]:
        """Angle by which the target misses the arrival point, and the transfer."""
        position = chaser.position(ut)
        arrival_direction = tuple(-c for c in position)
        radius = _norm(position)
        far = _radius_towards(target, arrival_direction)
        axis = (radius + far) / 2.0
        arrival = ut + math.pi * math.sqrt(axis ** 3 / chaser.mu)
        error = _angle_about(target.position(arrival), arrival_direction, chaser.normal)
        return error, arrival, far

    ut = after
    previous, _, _ = phase_error(ut)
    while ut < after + max_wait:
        nxt = ut + step
        error, _, _ = phase_error(nxt)
        # A change of sign near zero (not the jump at half a turn).
        if (previous <= 0.0 < error or error <= 0.0 < previous) and abs(error - previous) < math.pi:
            low, high, low_error = ut, nxt, previous
            for _ in range(40):
                middle = (low + high) / 2.0
                middle_error, _, _ = phase_error(middle)
                if (middle_error <= 0.0) == (low_error <= 0.0):
                    low, low_error = middle, middle_error
                else:
                    high = middle
            burn_ut = (low + high) / 2.0
            _, arrival, far = phase_error(burn_ut)
            radius = chaser.radius_at(burn_ut)
            delta_v = _speed_change(chaser.mu, radius, chaser.semi_major_axis, far)
            return PlannedBurn(INTERCEPT, burn_ut, delta_v), arrival
        ut, previous = nxt, error
    return None


# ------------------------------------------------- two rescues in one flight


def _hohmann(mu: float, radius_a: float, radius_b: float) -> float:
    """Delta-v of both burns of a transfer between two circular orbits.

    Args:
        mu: Gravitational parameter, in m^3/s^2.
        radius_a: Radius of one orbit, in metres.
        radius_b: Radius of the other, in metres.

    Returns:
        The total, in m/s (the same either way).
    """
    axis = (radius_a + radius_b) / 2.0
    return (abs(_speed_change(mu, radius_a, radius_a, radius_b))
            + abs(_speed_change(mu, radius_b, axis, radius_b)))


def _timed_launch_possible(orbit: Orbit) -> bool:
    """Whether a launch to this pod is timed for the intercept (see the module).

    Args:
        orbit: The pod's orbit.

    Returns:
        True for a (nearly) equatorial pod.
    """
    return math.degrees(orbit.inclination) <= FREE_LAUNCH_INCLINATION


def rescue_route_delta_v(first: Orbit, second: Orbit, body_radius: float,
                         deorbit_periapsis: float = DEORBIT_REFERENCE) -> float:
    """Rough delta-v of a flight that rescues two pods in the given order.

    What changes with the order is counted, from a reference low orbit
    just above the atmosphere back to the deorbit:

    - the climb above that reference to the parking orbit of the first pod
      (nearer it after a launch timed for the intercept, see
      ``parking_altitude``);
    - the rendezvous with the first pod (as the intercept and the velocity
      match: a transfer between the two orbits);
    - the way to the second pod: the plane change, done in the first pod's
      orbit (cheaper the higher and slower that is), and the transfer
      between the two orbits;
    - the deorbit burn from the second pod's orbit.

    The phasing the second rendezvous may need is left out: it costs about
    the same either way.

    Args:
        first: The orbit of the pod reached first.
        second: The orbit of the pod reached last.
        body_radius: Radius of the body, in metres.
        deorbit_periapsis: Periapsis the deorbit burn aims for, in metres.

    Returns:
        The delta-v, in m/s.
    """
    mu = first.mu
    gap = TIMED_PHASING_GAP if _timed_launch_possible(first) else PHASING_GAP
    parking = body_radius + parking_altitude(first.periapsis_radius - body_radius,
                                             first.apoapsis_radius - body_radius, gap=gap)
    climb = _hohmann(mu, body_radius + LOWEST_PARKING, parking)
    meet_first = _hohmann(mu, parking, first.semi_major_axis)
    turn = relative_inclination(first.normal, second.normal)
    plane = 2.0 * math.sqrt(mu / first.semi_major_axis) * math.sin(turn / 2.0)
    move = _hohmann(mu, first.semi_major_axis, second.semi_major_axis)
    home = abs(_speed_change(mu, second.apoapsis_radius, second.semi_major_axis,
                             body_radius + deorbit_periapsis))
    return climb + meet_first + plane + move + home


def rescue_order(first: Orbit, second: Orbit, body_radius: float,
                 deorbit_periapsis: float = DEORBIT_REFERENCE) -> bool:
    """Whether two pods are best rescued in the order given.

    Args:
        first: The orbit of the pod given first.
        second: The orbit of the pod given second.
        body_radius: Radius of the body, in metres.
        deorbit_periapsis: Periapsis the deorbit burn aims for, in metres.

    Returns:
        True to keep the order, False to swap it (only when that saves
        more than ``ORDER_TOLERANCE``).
    """
    kept = rescue_route_delta_v(first, second, body_radius, deorbit_periapsis)
    swapped = rescue_route_delta_v(second, first, body_radius, deorbit_periapsis)
    return not swapped < kept - ORDER_TOLERANCE


@dataclass(frozen=True)
class PhasingPlan:
    """A detour by a circular orbit so the next intercept comes soon enough.

    From one pod's orbit another one at a similar height drifts by very
    slowly: the moment for the intercept may be days away. A circular
    orbit further from the target's makes the two drift faster.

    Attributes:
        burn: The first burn, which puts the far side of the orbit at the
            phasing orbit's height; the second, half a lap later, makes it
            circular there (``plan_circularization``).
        radius: Radius of the phasing orbit, in metres.
        wait: Expected wait in it until the intercept burn, in seconds.
        delta_v: Delta-v of both phasing burns and of the intercept and
            velocity match from there, in m/s.
    """

    burn: PlannedBurn
    radius: float
    wait: float
    delta_v: float

    @property
    def raises(self) -> bool:
        """Whether the phasing orbit is above the orbit now."""
        return self.burn.prograde > 0


def plan_phasing(chaser: Orbit, target: Orbit, after: float, max_wait: float,
                 lowest_radius: float, max_gap: float = MAX_PHASING_GAP,
                 step: float = PHASING_STEP) -> PhasingPlan | None:
    """The cheapest phasing orbit whose intercept comes within ``max_wait``.

    Every circular orbit up to ``max_gap`` above or below the chaser's (but
    not below ``lowest_radius``) is tried: a transfer of half an ellipse
    takes the chaser there, and ``intercept_wait`` tells how long it would
    then wait for the intercept of the target. Of those within
    ``max_wait``, the one with the least delta-v in all (the way there,
    the intercept and the velocity match) is taken.

    Args:
        chaser: The chaser's orbit, nearly circular and in the target's
            plane.
        target: The target's orbit.
        after: Universal time of the first burn, in seconds.
        max_wait: Longest wait for the intercept in the phasing orbit, in
            seconds.
        lowest_radius: Lowest radius the phasing orbit may have, in metres.
        max_gap: Furthest from the chaser's radius tried, in metres.
        step: Search step, in metres.

    Returns:
        The plan, or ``None`` when no orbit tried gives a short enough wait.
    """
    mu = chaser.mu
    start = chaser.radius_at(after)
    longitude = true_longitude(chaser, after)
    best: PhasingPlan | None = None
    gap = step
    while gap <= max_gap:
        for radius in (start + gap, start - gap):
            if radius < lowest_radius:
                continue
            axis = (start + radius) / 2.0
            arrival = after + math.pi * math.sqrt(axis ** 3 / mu)
            # Half a lap later the chaser is on the opposite side.
            wait = intercept_wait(radius, longitude + math.pi, target, arrival)
            if wait > max_wait:
                continue
            delta_v = _hohmann(mu, start, radius) + _hohmann(mu, radius, target.semi_major_axis)
            if best is None or delta_v < best.delta_v:
                burn = PlannedBurn(PHASING, after,
                                   _speed_change(mu, start, chaser.semi_major_axis, radius))
                best = PhasingPlan(burn, radius, wait, delta_v)
        gap += step
    return best


def plan_circularization(orbit: Orbit, after: float, at_apoapsis: bool) -> PlannedBurn:
    """Burn that makes an orbit circular at one of its apsides.

    Args:
        orbit: The orbit now.
        after: Universal time to search the apsis from, in seconds.
        at_apoapsis: Burn at the apoapsis (raising the periapsis to it),
            or else at the periapsis (lowering the apoapsis).

    Returns:
        The burn, prograde at the apoapsis, retrograde at the periapsis.
    """
    if at_apoapsis:
        ut, radius = orbit.next_apoapsis(after), orbit.apoapsis_radius
    else:
        ut, radius = orbit.next_periapsis(after), orbit.periapsis_radius
    return PlannedBurn(PHASING_ORBIT, ut,
                       _speed_change(orbit.mu, radius, orbit.semi_major_axis, radius))


def estimate_transfer_time(first: Orbit, second: Orbit, max_wait: float) -> float:
    """Game seconds the second rescue of a flight adds, at the worst.

    A lap of the first pod's orbit for the plane change, another for the
    detour by a phasing orbit (half a lap to get there, and the burn that
    makes it circular), the wait for the intercept, half the transfer
    orbit and half an hour to close in and bring the kerbal aboard.

    Args:
        first: The orbit of the pod reached first (where the craft starts).
        second: The orbit of the second pod.
        max_wait: Longest wait allowed for the intercept, in seconds.

    Returns:
        Seconds.
    """
    mu = first.mu
    half_transfer = math.pi * math.sqrt(
        ((first.semi_major_axis + second.semi_major_axis) / 2.0) ** 3 / mu)
    return 2.0 * first.period + max_wait + half_transfer + 1_800.0


def closest_approach(chaser: Orbit, target: Orbit, around: float, span: float = 600.0,
                     step: float = 2.0) -> tuple[float, float]:
    """When two orbits bring their vessels closest, near a given time.

    Args:
        chaser: One orbit.
        target: The other.
        around: Universal time to search around, in seconds.
        span: Seconds searched before and after.
        step: Search step, in seconds.

    Returns:
        The universal time and the distance, in metres.
    """
    best_ut, best = around, math.inf
    ut = around - span
    while ut <= around + span:
        distance = _norm(_sub(target.position(ut), chaser.position(ut)))
        if distance < best:
            best_ut, best = ut, distance
        ut += step
    # Refine around the best sample.
    low, high = best_ut - step, best_ut + step
    for _ in range(40):
        a = low + (high - low) / 3.0
        b = high - (high - low) / 3.0
        da = _norm(_sub(target.position(a), chaser.position(a)))
        db = _norm(_sub(target.position(b), chaser.position(b)))
        if da < db:
            high = b
        else:
            low = a
    best_ut = (low + high) / 2.0
    return best_ut, _norm(_sub(target.position(best_ut), chaser.position(best_ut)))


def match_velocity_burn(chaser: Orbit, target: Orbit, ut: float) -> PlannedBurn:
    """Burn that leaves the chaser at rest relative to the target.

    Args:
        chaser: The chaser's orbit.
        target: The target's orbit.
        ut: Universal time of the burn (the closest approach).

    Returns:
        The burn, in KSP's node components.
    """
    position = chaser.position(ut)
    velocity = chaser.velocity(ut)
    change = _sub(target.velocity(ut), velocity)
    prograde = _unit(velocity)
    normal = _unit(_cross(position, velocity))
    radial = _cross(prograde, normal)
    return PlannedBurn(MATCH_VELOCITY, ut, _dot(change, prograde), _dot(change, normal),
                       _dot(change, radial))


def approach_velocity(offset: Vector, hold: float, max_speed: float = 10.0,
                      braking: float = 0.2) -> Vector:
    """Velocity to have relative to the target while closing in.

    Towards the target, as fast as allows stopping at ``hold`` metres with
    a gentle ``braking`` deceleration, never faster than ``max_speed``,
    and slower still close in so the last metres take their time.

    Args:
        offset: Where the target is, relative to the craft, in metres.
        hold: Distance to stop at, in metres.
        max_speed: Fastest approach, in m/s.
        braking: Deceleration the approach plans to stop with, in m/s^2.

    Returns:
        The wanted velocity of the craft relative to the target, in m/s
        (zero once within ``hold``).
    """
    distance = _norm(offset)
    left = distance - hold
    if left <= 0.0:
        return (0.0, 0.0, 0.0)
    speed = min(max_speed, math.sqrt(2.0 * braking * left), left / 10.0 + 0.3)
    return _scale(_unit(offset), speed)


# --------------------------------------------------------------------- EVA


def ring_target(center: Vector, axis: Vector, radius: float, advance: float,
                height: float = 0.0) -> Vector:
    """Next point to fly to while circling a part in search of its hatch.

    The point is on a ring around the part's axis, ``height`` metres along
    it from the part's middle, ``radius`` from the axis: the point of the
    ring nearest the kerbal, turned ``advance`` radians further round.
    Recomputed at each step, with ``advance`` 0 it leads the kerbal
    straight to the part's side, and with a small angle it makes the kerbal
    circle the part, sweeping past every hatch on its side at that height.

    Args:
        center: Centre of the part, relative to the kerbal.
        axis: The part's axis (unit vector).
        radius: Distance from the axis to keep, in metres.
        advance: Angle to turn round the axis, in radians.
        height: Offset of the ring along the axis, in metres.

    Returns:
        The point, relative to the kerbal, in the frame of the inputs.
    """
    axis = _unit(axis)
    center = _add(center, _scale(axis, height))
    towards_kerbal = _scale(center, -1.0)
    side = _sub(towards_kerbal, _scale(axis, _dot(towards_kerbal, axis)))
    if _norm(side) < 1e-6:
        side = _cross(axis, (1.0, 0.0, 0.0))
        if _norm(side) < 1e-6:
            side = _cross(axis, (0.0, 1.0, 0.0))
    first = _unit(side)
    second = _cross(axis, first)
    direction = _add(_scale(first, math.cos(advance)), _scale(second, math.sin(advance)))
    return _add(center, _scale(direction, radius))


def solve_translation(columns: tuple[Vector, Vector, Vector], wanted: Vector) -> Vector:
    """Control inputs that push in a wanted direction.

    The jetpack's three controls (right, forward, up) each push the kerbal
    along some direction of its own frame, measured beforehand
    (``columns``). Solving ``M u = wanted`` gives the inputs; they are
    scaled down so none exceeds 1.

    Args:
        columns: Acceleration per unit input of each control, in the
            kerbal's frame.
        wanted: Wanted acceleration (any scale: only the direction and the
            relative size matter).

    Returns:
        The inputs (right, forward, up), each within [-1, 1].
    """
    a, b, c = columns
    # Cramer's rule on the 3x3 matrix whose columns are a, b and c.
    det = _dot(a, _cross(b, c))
    if abs(det) < 1e-12:
        return (0.0, 0.0, 0.0)
    u = (_dot(wanted, _cross(b, c)) / det,
         _dot(a, _cross(wanted, c)) / det,
         _dot(a, _cross(b, wanted)) / det)
    biggest = max(abs(x) for x in u)
    return u if biggest <= 1.0 else tuple(x / biggest for x in u)  # type: ignore[return-value]


def eva_velocity(offset: Vector, max_speed: float = 1.2, gain: float = 0.4) -> Vector:
    """Velocity for a kerbal on EVA heading for a point.

    Args:
        offset: Where the point is, relative to the kerbal, in metres.
        max_speed: Fastest, in m/s.
        gain: Speed per metre left.

    Returns:
        The wanted velocity relative to the craft, in m/s.
    """
    distance = _norm(offset)
    if distance < 1e-6:
        return (0.0, 0.0, 0.0)
    return _scale(_unit(offset), min(max_speed, gain * distance))


@dataclass(frozen=True)
class HatchSpot:
    """Where the game counts a kerbal at the hatch of a kind of part.

    Measured in the part's own frame, whose y axis runs along the part:
    the kerbal's position when the game reported it at the hatch, as an
    angle round that axis, a height along it and a distance from it.

    Attributes:
        azimuth: Angle round the part's axis, from its x axis towards its
            z axis, in radians.
        height: Offset along the axis from the part's origin, in metres.
        distance: Distance from the axis, in metres.
    """

    azimuth: float
    height: float
    distance: float


def hatch_spot(position: Vector) -> HatchSpot:
    """The hatch spot of a kerbal seen at a part's hatch.

    Args:
        position: The kerbal's position in the part's own frame (y along
            the part), in metres.

    Returns:
        The spot.
    """
    x, y, z = position
    return HatchSpot(azimuth=math.atan2(z, x), height=y, distance=math.hypot(x, z))


def same_hatch(a: HatchSpot, b: HatchSpot, angle: float = math.radians(20.0),
               height: float = 0.25) -> bool:
    """Whether two hatch spots are at the same hatch.

    The game counts a kerbal at a hatch anywhere within some reach of it,
    so a kerbal coming in sees it a little to one side, or further out,
    than one that came round the part: those are the same hatch, and a
    spot that works is kept rather than rewritten at every boarding. The
    distance out is left out of the comparison for that reason.

    Args:
        a: One spot.
        b: The other.
        angle: Largest azimuth difference, in radians.
        height: Largest height difference, in metres.

    Returns:
        True when they agree.
    """
    turn = abs(math.atan2(math.sin(a.azimuth - b.azimuth), math.cos(a.azimuth - b.azimuth)))
    return turn <= angle and abs(a.height - b.height) <= height


def hatch_direction(spot: HatchSpot, x_axis: Vector, z_axis: Vector) -> Vector:
    """The direction from a part's axis out to its hatch.

    Args:
        spot: The part's hatch spot.
        x_axis: The part's x axis, in the frame wanted.
        z_axis: The part's z axis, in the same frame.

    Returns:
        A unit vector in that frame, square to the part's axis.
    """
    return _unit(_add(_scale(x_axis, math.cos(spot.azimuth)),
                      _scale(z_axis, math.sin(spot.azimuth))))


def hatch_point(center: Vector, axis: Vector, direction: Vector, spot: HatchSpot,
                stand_off: float = 0.0) -> Vector:
    """A point in front of a part's hatch.

    With ``stand_off`` 0 it is where the game counts the kerbal at the
    hatch; further out, a point on the line straight out of the hatch,
    from which the kerbal flies in without brushing the part's side.

    Args:
        center: The part's origin, relative to the kerbal.
        axis: The part's axis (unit vector).
        direction: From the axis out to the hatch (``hatch_direction``).
        spot: The part's hatch spot.
        stand_off: Extra distance out from the hatch, in metres.

    Returns:
        The point, relative to the kerbal, in the frame of the inputs.
    """
    return _add(_add(center, _scale(_unit(axis), spot.height)),
                _scale(direction, spot.distance + stand_off))


def facing_angle(nose: Vector, hatch: Vector, target: Vector) -> float:
    """How far a craft must roll about its nose for a hatch to face a target.

    Args:
        nose: The craft's nose (unit vector).
        hatch: Direction from the craft out to its hatch.
        target: Direction from the craft to the target.

    Returns:
        The signed angle from the hatch to the target round the nose, in
        radians, in (-pi, pi]; 0 when the target lies along the nose.
    """
    flat_hatch = _sub(hatch, _scale(nose, _dot(hatch, nose)))
    flat_target = _sub(target, _scale(nose, _dot(target, nose)))
    if _norm(flat_hatch) < 1e-9 or _norm(flat_target) < 1e-9:
        return 0.0
    return _angle_about(flat_target, flat_hatch, nose)


def roof_facing(nose: Vector, roof: Vector, hatch: Vector, target: Vector) -> Vector:
    """Where a craft's roof must point for its hatch to face a target.

    The craft keeps its nose where it is and only rolls about it: the roof
    turns by the angle that brings the hatch round to the target's side
    (``facing_angle``). Only rolling keeps the move small and leaves the
    craft where the close-in left it; a target off to one end of the
    craft still sees the hatch turned its way.

    The rotation is worked out with the same cross product as the angle,
    so the result holds in left-handed frames (the game's) as well.

    Args:
        nose: The craft's nose (unit vector).
        roof: The craft's roof (dorsal) direction now.
        hatch: Direction from the craft out to its hatch.
        target: Direction from the craft to the target.

    Returns:
        The roof direction wanted, in the frame of the inputs.
    """
    angle = facing_angle(nose, hatch, target)
    axis = _unit(nose)
    # Rodrigues' rotation of the roof by ``angle`` about the nose.
    return _add(_add(_scale(roof, math.cos(angle)),
                     _scale(_cross(axis, roof), math.sin(angle))),
                _scale(axis, _dot(axis, roof) * (1.0 - math.cos(angle))))


# ------------------------------------------------------------------ helpers


def _radius_towards(orbit: Orbit, direction: Vector) -> float:
    """Distance of an orbit from the centre in a direction of its plane.

    Args:
        orbit: The orbit.
        direction: The direction (projected onto the orbit's plane).

    Returns:
        The radius, in metres.
    """
    true = true_anomaly_of_direction(orbit, direction)
    e = orbit.eccentricity
    return orbit.semi_major_axis * (1.0 - e * e) / (1.0 + e * math.cos(true))


def _angle_about(a: Vector, b: Vector, axis: Vector) -> float:
    """Signed angle from ``b`` to ``a`` about an axis, in (-pi, pi].

    Positive when ``a`` is ahead of ``b`` in the sense of motion about the
    axis (counter-clockwise seen from its tip).

    Args:
        a: One vector.
        b: The other.
        axis: The axis.

    Returns:
        The angle, in radians.
    """
    return math.atan2(_dot(axis, _cross(b, a)), _dot(a, b))


def _speed_change(mu: float, radius: float, semi_major_axis: float,
                  new_opposite_radius: float) -> float:
    """Prograde delta-v that puts the far side of an orbit at a new distance.

    Args:
        mu: Gravitational parameter, in m^3/s^2.
        radius: Distance where the burn happens, in metres.
        semi_major_axis: Semi-major axis now, in metres.
        new_opposite_radius: Wanted distance on the other side, in metres.

    Returns:
        The delta-v, in m/s (negative: retrograde).
    """
    new_axis = (radius + new_opposite_radius) / 2.0
    after = math.sqrt(mu * (2.0 / radius - 1.0 / new_axis))
    before = math.sqrt(mu * (2.0 / radius - 1.0 / semi_major_axis))
    return after - before


def _dot(a: Vector, b: Vector) -> float:
    """Dot product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector, b: Vector) -> Vector:
    """Cross product (right-handed)."""
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _add(a: Vector, b: Vector) -> Vector:
    """Vector sum."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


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
