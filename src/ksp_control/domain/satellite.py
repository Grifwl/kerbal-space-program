"""Rules for putting a satellite on the orbit a contract asks for (pure, no I/O).

A satellite contract ("position a satellite in a specific orbit") gives an
orbit by its apoapsis, periapsis, inclination and longitude of the
ascending node (LAN), and some also by the argument of periapsis (where
the periapsis lies inside the plane, "Argumento del Periapsis"). The game
only checks that one when the orbit's eccentricity is above 0.05. Read in
KSP 1.12's ``FinePrint.Utilities.VesselUtilities.VesselAtOrbit``: the
vessel must be orbiting the body with its Pe and Ap within the deviation,
its inclination within ``deviation% * 90°``, its LAN within
``deviation% * 360°`` (when the target is inclined at least 1°), and its
argument of periapsis within ``deviation% * 360°`` only past that
eccentricity. On the orbits under it the periapsis may go anywhere; the
more eccentric ones are flown only when their text gives the argument of
periapsis. The mission flies:

1. **Launch window**: the plane of the target orbit passes over the launch
   site twice per rotation of the body. Launching then, on the heading of
   that plane, puts the parking orbit (almost) in the target plane, which
   saves the expensive plane change in low orbit.
2. **Parking orbit**: a circular orbit just above the atmosphere.
3. **Plane change**: two planes through the centre of the body cross along
   a line (the *line of nodes*); only where the orbit passes through that
   line can a burn turn the orbit into the other plane without bending it
   elsewhere. The burn rotates the horizontal velocity into the target
   plane and keeps the speed.
4. **Transfer**: a prograde burn raises the far side of the orbit to the
   target apoapsis; a second burn at that new apoapsis raises the near
   side to the target periapsis. The orbit then has the right size, shape
   and plane. The point of the first burn becomes the periapsis (the
   second burn does not move the line of the apsides): when the game
   checks where the periapsis lies, the first burn waits for the moment
   the probe passes that direction, at most one lap of the parking orbit.

Vectors live in the same inertial frame as ``constellation.Orbit``: ``z``
towards the north pole, ``x`` towards the direction the LAN is measured
from, angles growing eastwards (the way the body turns). Checked in game:
the LAN that kRPC reports and the one a contract stores are both measured
that way, and a point of the surface lies at the celestial longitude
``rotation angle + geographic longitude``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from ksp_control.domain.constellation import Orbit, Vector, orbit_from_state
from ksp_control.domain.constellation import plan_transfer as plan_apsis_burns
from ksp_control.domain.tourism import ContractStatus

SATELLITE_CONTRACT_TYPE = "FinePrint.Contracts.SatelliteContract"

# Latitude and longitude of the launch pad of the Kerbal Space Center
# (KSP 1.12), in degrees. Used before the vessel is on the pad; once it is,
# its real position is read instead.
KSC_LAUNCH_PAD = (-0.0972, -74.5577)

# Planes closer than this (in radians) need no plane change burn: the
# contract tolerates far more, and a burn this small is mostly noise.
MIN_PLANE_CHANGE = math.radians(0.02)

# Above this eccentricity the game also checks where the periapsis lies
# (the argument of periapsis), which the contract text does not give.
CHECKED_ECCENTRICITY = 0.05

# Names of the burns, shown in the log and in the game alarms.
PLANE_CHANGE = "Plane change"
RAISE_APOAPSIS = "Raise apoapsis"
RAISE_PERIAPSIS = "Raise periapsis"
TRIM_APOAPSIS = "Adjust apoapsis"
TRIM_PERIAPSIS = "Adjust periapsis"

# Apsides further than this from the target (the game's measure, see
# ``OrbitDeviation``) get a trim burn: the contract tolerates several times
# more, but a trim this size costs next to nothing.
TRIM_TOLERANCE = 0.01
# A trim pair whose first burn is below this (in m/s) and whose second is
# not starts with the big one instead (see ``plan_trim``).
LEADING_TRIM = 5.0
# A probe in sunlight whose best-lit solar panel gets less than this
# fraction of full light is turned before a long wait (see
# ``needs_sun_turn``).
MIN_SUN_EXPOSURE = 0.5
# When it is, the sun is brought within this many degrees of square to its
# long axis (see ``sideways_to_sun``): a side panel facing the sun then
# still gets cos 30° = 87% of the light it would square on.
SUN_SIDE_DEGREES = 30.0
# A probe of ours within this angle of the target plane is taken for the
# contract's probe, in degrees.
PROBE_PLANE_DEGREES = 2.0

# Where a mission stands, from the probe's orbit (see ``mission_step``).
STEP_PLANE = 0
STEP_TRANSFER = 1
STEP_PERIAPSIS = 2
STEP_TRIM = 3
STEP_DONE = 4


class SatelliteError(ValueError):
    """A satellite mission cannot be planned (no contract, bad orbit...)."""


@dataclass(frozen=True)
class TargetOrbit:
    """The orbit a satellite contract asks for.

    Attributes:
        apoapsis: Apoapsis altitude above sea level, in metres.
        periapsis: Periapsis altitude above sea level, in metres.
        inclination: In degrees.
        longitude_of_ascending_node: In degrees, measured eastwards from
            the game's reference direction.
        argument_of_periapsis: In degrees, from the ascending node in the
            direction of motion; ``None`` when the contract text does not
            give it.
    """

    apoapsis: float
    periapsis: float
    inclination: float
    longitude_of_ascending_node: float
    argument_of_periapsis: float | None = None

    def eccentricity(self, body_radius: float) -> float:
        """Eccentricity of the orbit.

        Args:
            body_radius: Radius of the body, in metres.

        Returns:
            ``(Ra - Rp) / (Ra + Rp)``, with distances from the centre.
        """
        apoapsis = body_radius + self.apoapsis
        periapsis = body_radius + self.periapsis
        return (apoapsis - periapsis) / (apoapsis + periapsis)

    def checks_periapsis(self, body_radius: float) -> bool:
        """Whether the game checks where the periapsis lies on this orbit.

        Args:
            body_radius: Radius of the body, in metres.

        Returns:
            True when the eccentricity is above ``CHECKED_ECCENTRICITY``.
        """
        return self.eccentricity(body_radius) > CHECKED_ECCENTRICITY

    def flyable(self, body_radius: float) -> bool:
        """Whether the mission can fly this orbit as the game checks it.

        Args:
            body_radius: Radius of the body, in metres.

        Returns:
            True when the game ignores where the periapsis lies, or when
            the contract says where it must be.
        """
        return (not self.checks_periapsis(body_radius)
                or self.argument_of_periapsis is not None)

    def periapsis_direction(self) -> Vector | None:
        """Unit vector from the body's centre towards the target periapsis.

        Returns:
            The direction, in the inertial frame of the module docstring,
            or ``None`` without an argument of periapsis.
        """
        if self.argument_of_periapsis is None:
            return None
        node = math.radians(self.longitude_of_ascending_node)
        towards_node = (math.cos(node), math.sin(node), 0.0)
        # In the plane, 90° past the node along the direction of motion.
        ahead = _cross(self.normal(), towards_node)
        angle = math.radians(self.argument_of_periapsis)
        return _add(_scale(towards_node, math.cos(angle)), _scale(ahead, math.sin(angle)))

    def normal(self) -> Vector:
        """Unit vector perpendicular to the orbit's plane (angular momentum).

        Returns:
            The normal, in the inertial frame of the module docstring.
        """
        return plane_normal(math.radians(self.inclination),
                            math.radians(self.longitude_of_ascending_node))

    def describe(self) -> str:
        """Render the orbit for the log.

        Returns:
            A line such as ``Pe 9,937,672 m, Ap 10,568,990 m, i 5.4°, LAN 107.1°``.
        """
        line = (f"Pe {self.periapsis:,.0f} m, Ap {self.apoapsis:,.0f} m, "
                f"i {self.inclination:.1f}°, LAN {self.longitude_of_ascending_node:.1f}°")
        if self.argument_of_periapsis is not None:
            line += f", argPe {self.argument_of_periapsis:.1f}°"
        return line


@dataclass(frozen=True)
class OrbitDeviation:
    """How far an orbit is from the target, measured the way the game does.

    KSP 1.12 (``FinePrint.Utilities.SystemUtilities``) measures Pe and Ap
    as ``|a - b| / ((a + b) / 2)`` of the altitudes, the inclination as
    ``|a - b| / 90°`` and the LAN as the angle between them over 360°; each
    must stay within the contract's deviation (a percentage, 7% on the
    contract seen in game, not shown in the contract text).

    Attributes:
        periapsis: Fraction (0.01 = 1%).
        apoapsis: Fraction.
        inclination: Fraction.
        node: Fraction.
        periapsis_direction: The argument of periapsis's gap over 360°,
            or ``None`` when the game does not check it.
    """

    periapsis: float
    apoapsis: float
    inclination: float
    node: float
    periapsis_direction: float | None = None

    @property
    def worst(self) -> float:
        """The largest of the fractions the game checks."""
        return max(self.periapsis, self.apoapsis, self.inclination, self.node,
                   self.periapsis_direction or 0.0)

    def describe(self) -> str:
        """Render the deviations as percentages.

        Returns:
            A line such as ``Pe 0.4%, Ap 1.2%, i 0.1%, LAN 0.3%``.
        """
        line = (f"Pe {self.periapsis:.1%}, Ap {self.apoapsis:.1%}, "
                f"i {self.inclination:.1%}, LAN {self.node:.1%}")
        if self.periapsis_direction is not None:
            line += f", argPe {self.periapsis_direction:.1%}"
        return line


def orbit_deviation(orbit: Orbit, target: TargetOrbit, body_radius: float) -> OrbitDeviation:
    """Measure how far an orbit is from the target, as the game does.

    Args:
        orbit: The vessel's orbit.
        target: The target orbit.
        body_radius: Radius of the body, in metres.

    Returns:
        The deviations.
    """
    def relative(a: float, b: float) -> float:
        mean = (a + b) / 2.0
        return abs(a - b) / mean if mean else math.inf

    def gap(a: float, b: float) -> float:
        degrees = abs(a - b) % 360.0
        return min(degrees, 360.0 - degrees)

    node_gap = gap(math.degrees(orbit.longitude_of_ascending_node),
                   target.longitude_of_ascending_node)
    periapsis_gap = None
    if target.checks_periapsis(body_radius) and target.argument_of_periapsis is not None:
        periapsis_gap = gap(math.degrees(orbit.argument_of_periapsis),
                            target.argument_of_periapsis) / 360.0
    return OrbitDeviation(
        periapsis=relative(orbit.periapsis_radius - body_radius, target.periapsis),
        apoapsis=relative(orbit.apoapsis_radius - body_radius, target.apoapsis),
        inclination=abs(math.degrees(orbit.inclination) - target.inclination) / 90.0,
        node=node_gap / 360.0,
        periapsis_direction=periapsis_gap,
    )


@dataclass(frozen=True)
class SatelliteContract:
    """A satellite positioning contract, offered or accepted.

    Attributes:
        contract_id: Identifier for the game adapter.
        title: Contract title.
        status: Offered, active...
        reward: Funds it pays in all (advance, completion and objectives).
        body: Name of the body the orbit is around (``None`` when the text
            does not say).
        target: The orbit, or ``None`` when it could not be read.
        objectives: Titles of its objectives (what the satellite must
            carry, the orbit, the stability), for the player.
        moves: For a contract to move a vessel already in space ("Posiciona
            Sonda Jennifer Pena en una órbita ajustada..."), that vessel's
            name, even when it no longer exists; ``None`` for a new
            satellite. Never chosen as a new satellite's contract.
    """

    contract_id: str
    title: str
    status: ContractStatus
    reward: float
    body: str | None
    target: TargetOrbit | None
    objectives: tuple[str, ...] = ()
    moves: str | None = None


def choose_contract(contracts: list[SatelliteContract], body_radius: float,
                    body: str = "Kerbin") -> SatelliteContract | None:
    """Pick the contract to fly: one already accepted, else the best new-probe offer.

    An accepted contract always comes first, whatever its kind: it is
    already running against its deadline, and the player asked never to
    pile up a second one while one is pending. Among several, the best paid
    wins. Only contracts around ``body`` whose orbit could be read, and that
    either is not so eccentric that the game checks where its periapsis
    lies or says where that is, qualify. Offers to move a vessel already in space are not chosen here
    (see ``move_offers``).

    Args:
        contracts: Every satellite contract, offered or active.
        body_radius: Radius of the body, in metres.
        body: Body the mission can fly around.

    Returns:
        The contract, or ``None`` when none qualifies.
    """
    def flyable(contract: SatelliteContract) -> bool:
        return (contract.body == body and contract.target is not None
                and contract.target.flyable(body_radius))

    active = [c for c in contracts if c.status is ContractStatus.ACTIVE and flyable(c)]
    if active:
        return max(active, key=lambda c: c.reward)
    offers = [c for c in contracts
              if c.status is ContractStatus.OFFERED and c.moves is None and flyable(c)]
    return max(offers, key=lambda c: c.reward, default=None)


def move_offers(contracts: list[SatelliteContract], body_radius: float, movable: set[str],
                body: str = "Kerbin") -> list[SatelliteContract]:
    """Offers to move one of our contract probes, best paid first.

    Only probes launched for satellite contracts may be moved: any other
    vessel (a relay, a satellite the player placed for their own needs) is
    never offered to a contract. Moves to an orbit whose periapsis the game
    checks are left out: the apsis burns of a move keep the probe's line
    of apsides wherever it happens to be.

    Args:
        contracts: Every satellite contract, offered or active.
        body_radius: Radius of the body, in metres.
        movable: Names of the probes launched for contracts.
        body: Body the mission flies around.

    Returns:
        The offers, best paid first.
    """
    offers = [c for c in contracts
              if c.status is ContractStatus.OFFERED and c.moves in movable
              and c.body == body and c.target is not None
              and not c.target.checks_periapsis(body_radius)]
    return sorted(offers, key=lambda c: c.reward, reverse=True)


def unique_vessel_name(prefix: str, existing: list[str], person_name: Callable[[], str],
                       attempts: int = 50) -> str:
    """Name a new probe after an invented person, unlike any other vessel.

    Args:
        prefix: First word, e.g. ``Sonda``.
        existing: Names of the vessels already in the game.
        person_name: Source of invented ``First Last`` names.
        attempts: Names tried before numbering one.

    Returns:
        A name such as ``Sonda John Doe``.
    """
    taken = {name.casefold() for name in existing}
    name = f"{prefix} {person_name()}".strip()
    for _ in range(attempts):
        if name.casefold() not in taken:
            return name
        name = f"{prefix} {person_name()}".strip()
    # Very unlikely: number the last one until it is free.
    number = 2
    while f"{name} {number}".casefold() in taken:
        number += 1
    return f"{name} {number}"


# ------------------------------------------------------------ geometry


def plane_normal(inclination: float, longitude_of_ascending_node: float) -> Vector:
    """Unit normal of an orbit plane given by its inclination and LAN.

    Args:
        inclination: In radians.
        longitude_of_ascending_node: In radians.

    Returns:
        The normal (the direction of the angular momentum).
    """
    i, node = inclination, longitude_of_ascending_node
    return (math.sin(node) * math.sin(i), -math.cos(node) * math.sin(i), math.cos(i))


def relative_inclination(normal_a: Vector, normal_b: Vector) -> float:
    """Angle between two orbit planes.

    Args:
        normal_a: Normal of the first plane.
        normal_b: Normal of the second plane.

    Returns:
        The angle, in radians (0 to pi).
    """
    cosine = _dot(_unit(normal_a), _unit(normal_b))
    return math.acos(max(-1.0, min(1.0, cosine)))


def true_anomaly_of_direction(orbit: Orbit, direction: Vector) -> float:
    """Where an orbit passes closest to a direction from the centre.

    The direction is projected onto the orbit's plane; for a direction in
    the plane (a node, say) the orbit passes exactly through it.

    Args:
        orbit: The orbit.
        direction: Any vector from the centre of the body.

    Returns:
        The true anomaly of that point, in radians within [0, 2 pi).
    """
    node = orbit.longitude_of_ascending_node
    towards_node = (math.cos(node), math.sin(node), 0.0)
    ahead = _cross(orbit.normal, towards_node)
    latitude = math.atan2(_dot(direction, ahead), _dot(direction, towards_node))
    return (latitude - orbit.argument_of_periapsis) % (2.0 * math.pi)


def time_at_true_anomaly(orbit: Orbit, true_anomaly: float, after: float) -> float:
    """First time after a given one at which the orbit passes a true anomaly.

    Args:
        orbit: The orbit.
        true_anomaly: In radians.
        after: Universal time to search from, in seconds.

    Returns:
        The universal time, in seconds (within one period after ``after``).
    """
    e = orbit.eccentricity
    eccentric = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(true_anomaly / 2.0),
                                 math.sqrt(1.0 + e) * math.cos(true_anomaly / 2.0))
    mean = (eccentric - e * math.sin(eccentric)) % (2.0 * math.pi)
    wait = (mean - orbit.mean_anomaly(after)) % (2.0 * math.pi)
    return after + wait / orbit.mean_motion


# ------------------------------------------------------------- burns


@dataclass(frozen=True)
class PlannedBurn:
    """A maneuver node, in the components KSP's node editor uses.

    Attributes:
        label: What it does, for the log and the alarm.
        ut: Universal time of the node (the middle of the burn), in s.
        prograde: Delta-v along the velocity, in m/s (negative: backwards).
        normal: Delta-v along the orbit normal, in m/s (negative:
            anti-normal).
        radial: Delta-v outwards, perpendicular to the velocity in the
            orbit's plane, in m/s (negative: radial in).
    """

    label: str
    ut: float
    prograde: float
    normal: float = 0.0
    radial: float = 0.0

    @property
    def delta_v(self) -> float:
        """Size of the burn, in m/s."""
        return math.sqrt(self.prograde ** 2 + self.normal ** 2 + self.radial ** 2)

    def describe(self) -> str:
        """Render the burn for the log.

        Returns:
            A line such as ``Plane change: 41 m/s (prograde -0.4, ...)``.
        """
        return (f"{self.label}: {self.delta_v:,.1f} m/s (prograde {self.prograde:+,.1f}, "
                f"normal {self.normal:+,.1f}, radial {self.radial:+,.1f})")


def plan_plane_change(orbit: Orbit, after: float, target_normal: Vector,
                      label: str = PLANE_CHANGE) -> PlannedBurn | None:
    """Burn that turns an orbit into another plane, at the next node.

    The two nodes are where the orbit crosses the target plane, half a lap
    apart. The burn goes at the first one after ``after``, except that on
    an elliptical orbit the higher node is taken when it comes within the
    same lap, since turning a slower velocity costs less. At the node it
    rotates the horizontal part of the velocity into the target plane and
    keeps the vertical part, so the size and shape of the orbit stay.

    Args:
        orbit: The orbit now.
        after: Earliest universal time for the burn (time to turn the
            vessel), in seconds.
        target_normal: Normal of the target plane.
        label: Name of the burn.

    Returns:
        The burn, or ``None`` when the planes already match (within
        ``MIN_PLANE_CHANGE``).
    """
    if relative_inclination(orbit.normal, target_normal) < MIN_PLANE_CHANGE:
        return None
    line = _cross(orbit.normal, target_normal)
    candidates = []
    for direction in (line, _scale(line, -1.0)):
        true = true_anomaly_of_direction(orbit, direction)
        candidates.append(time_at_true_anomaly(orbit, true, after))
    first, second = sorted(candidates)
    # The second node is only half a lap later: worth waiting for when it
    # is clearly higher (cheaper).
    ut = second if orbit.radius_at(second) > orbit.radius_at(first) * 1.05 else first
    return _rotate_into_plane(orbit, ut, target_normal, label)


def _rotate_into_plane(orbit: Orbit, ut: float, target_normal: Vector,
                       label: str) -> PlannedBurn:
    """Burn at a node that puts the velocity in the target plane.

    Args:
        orbit: The orbit now.
        ut: Universal time of the node.
        target_normal: Normal of the target plane.
        label: Name of the burn.

    Returns:
        The burn, split into prograde, normal and radial components.
    """
    position = orbit.position(ut)
    velocity = orbit.velocity(ut)
    n_target = _unit(target_normal)
    up = _unit(position)
    vertical_speed = _dot(velocity, up)
    horizontal_speed = _norm(_sub(velocity, _scale(up, vertical_speed)))
    # At the node the position is in both planes; projecting it on the
    # target one only removes rounding errors. "Forward" in the target
    # plane is the direction of motion of an orbit with that normal.
    up_target = _unit(_sub(position, _scale(n_target, _dot(position, n_target))))
    forward = _unit(_cross(n_target, up_target))
    new_velocity = _add(_scale(up_target, vertical_speed), _scale(forward, horizontal_speed))
    return _burn_from_vector(label, ut, position, velocity, _sub(new_velocity, velocity))


def plan_transfer(orbit: Orbit, after: float, target: TargetOrbit, body_radius: float,
                  ) -> tuple[PlannedBurn, PlannedBurn]:
    """The two burns from a (near) circular orbit in the target plane to the target.

    The first burn, prograde, raises the opposite side of the orbit to the
    target apoapsis; the second, at that new apoapsis, raises the near
    side to the target periapsis. The point of the first burn becomes the
    periapsis. When the game checks where the periapsis lies (see the
    module docstring) the first burn goes where the probe passes the
    target's periapsis direction, the first time after ``after``;
    otherwise at ``after`` itself.

    The second burn is predicted from the first: execute the first one and
    plan the second again from the real orbit (``plan_periapsis_burn``) for
    the best accuracy.

    Args:
        orbit: The orbit now, already in (or very near) the target plane.
        after: Earliest universal time of the first burn, in seconds.
        target: The target orbit.
        body_radius: Radius of the body, in metres.

    Returns:
        The two burns, in order.

    Raises:
        SatelliteError: When the target apoapsis is below the orbit now.
    """
    ut = after
    direction = target.periapsis_direction()
    if direction is not None and target.checks_periapsis(body_radius):
        # Waiting whole laps (for the Mun, say) keeps this direction.
        ut = time_at_true_anomaly(orbit, true_anomaly_of_direction(orbit, direction), after)
    radius = orbit.radius_at(ut)
    apoapsis_radius = body_radius + target.apoapsis
    periapsis_radius = body_radius + target.periapsis
    if apoapsis_radius < radius:
        raise SatelliteError(
            f"the target apoapsis ({target.apoapsis:,.0f} m) is below the orbit now "
            f"({radius - body_radius:,.0f} m): only raising transfers are supported")
    raise_apoapsis = _speed_change(orbit.mu, radius, orbit.semi_major_axis, apoapsis_radius)
    first = PlannedBurn(RAISE_APOAPSIS, ut, raise_apoapsis)
    # After the first burn the orbit has its periapsis there (``radius``)
    # and its apoapsis at the target: half a lap of that orbit later comes
    # the second burn.
    transfer_axis = (radius + apoapsis_radius) / 2.0
    half_lap = math.pi * math.sqrt(transfer_axis ** 3 / orbit.mu)
    raise_periapsis = _speed_change(orbit.mu, apoapsis_radius, transfer_axis, periapsis_radius)
    second = PlannedBurn(RAISE_PERIAPSIS, ut + half_lap, raise_periapsis)
    return first, second


def plan_periapsis_burn(orbit: Orbit, after: float, target: TargetOrbit,
                        body_radius: float) -> PlannedBurn:
    """The second transfer burn, from the real orbit after the first one.

    Args:
        orbit: The transfer orbit (its apoapsis at the target apoapsis).
        after: Universal time to search the next apoapsis from, in seconds.
        target: The target orbit.
        body_radius: Radius of the body, in metres.

    Returns:
        A prograde burn at the next apoapsis that puts the periapsis at the
        target.
    """
    ut = orbit.next_apoapsis(after)
    delta_v = _speed_change(orbit.mu, orbit.apoapsis_radius, orbit.semi_major_axis,
                            body_radius + target.periapsis)
    return PlannedBurn(RAISE_PERIAPSIS, ut, delta_v)


def contract_key(contract: SatelliteContract) -> str:
    """A key for a contract that survives a restart of the game.

    Made of the body and the orbit as the contract text gives it (rounded
    the same way, so the same contract always gives the same key).

    Args:
        contract: The contract; its orbit must be known.

    Returns:
        A key such as ``Kerbin|10568990|9937672|5.4|107.1``.
    """
    target = contract.target
    assert target is not None
    return (f"{contract.body}|{target.apoapsis:.0f}|{target.periapsis:.0f}|"
            f"{target.inclination:.1f}|{target.longitude_of_ascending_node:.1f}")


def plane_identifies_probe(target: TargetOrbit, max_plane: float = PROBE_PLANE_DEGREES) -> bool:
    """Whether a probe can be told apart by its plane alone.

    For an orbit inclined less than ``max_plane`` the LAN means little:
    every probe near the equator would be within ``max_plane`` of it.

    Args:
        target: The contract's orbit.
        max_plane: Angle within which a probe is taken for the contract's.

    Returns:
        True when the plane is distinctive enough.
    """
    return target.inclination >= max_plane


def find_probe(candidates: dict[str, Orbit], target: TargetOrbit,
               max_plane: float = PROBE_PLANE_DEGREES) -> str | None:
    """The probe already launched for a contract, among vessels in orbit.

    A probe launched for the contract is in (or near) its plane, which no
    other vessel shares by chance; the nearest plane wins.

    Args:
        candidates: Names and orbits of the vessels that could be it (in
            orbit around the body, named like the probes).
        target: The contract's orbit.
        max_plane: Largest angle to the target plane, in degrees.

    Returns:
        The probe's name, or ``None``.
    """
    best: tuple[float, str] | None = None
    for name, orbit in candidates.items():
        angle = math.degrees(relative_inclination(orbit.normal, target.normal()))
        if angle <= max_plane and (best is None or angle < best[0]):
            best = (angle, name)
    return None if best is None else best[1]


def mission_step(orbit: Orbit, target: TargetOrbit, body_radius: float,
                 tolerance: float = TRIM_TOLERANCE) -> int:
    """Where a mission stands, judged from the probe's orbit.

    Args:
        orbit: The probe's orbit.
        target: The contract's orbit.
        body_radius: Radius of the body, in metres.
        tolerance: Deviation below which the apsides are right.

    Returns:
        ``STEP_PLANE`` while the plane is off, then ``STEP_TRANSFER``
        until the apoapsis is up, ``STEP_PERIAPSIS`` until the periapsis
        is, ``STEP_TRIM`` while either is off by more than ``tolerance``,
        and ``STEP_DONE``.
    """
    if relative_inclination(orbit.normal, target.normal()) >= MIN_PLANE_CHANGE:
        return STEP_PLANE
    apoapsis = orbit.apoapsis_radius - body_radius
    periapsis = orbit.periapsis_radius - body_radius
    if apoapsis < target.apoapsis * (1.0 - tolerance):
        return STEP_TRANSFER
    if periapsis < target.periapsis * (1.0 - tolerance):
        return STEP_PERIAPSIS
    if (_relative_gap(apoapsis, target.apoapsis) > tolerance
            or _relative_gap(periapsis, target.periapsis) > tolerance):
        return STEP_TRIM
    return STEP_DONE


def plan_trim(orbit: Orbit, after: float, target: TargetOrbit, body_radius: float,
              min_altitude: float, tolerance: float = TRIM_TOLERANCE) -> PlannedBurn | None:
    """The next small burn at an apsis that brings the apsides to the target.

    The cheapest pair of apsis burns is worked out
    (``constellation.plan_transfer``); only the first one is returned, as
    the second is best planned again from the real orbit afterwards.

    Args:
        orbit: The probe's orbit.
        after: Earliest universal time of the burn, in seconds.
        target: The contract's orbit.
        body_radius: Radius of the body, in metres.
        min_altitude: Lowest periapsis allowed on the way, in metres.
        tolerance: Deviation the apsides may keep.

    Returns:
        The burn, or ``None`` when the apsides are already right.
    """
    periapsis_radius = body_radius + target.periapsis
    apoapsis_radius = body_radius + target.apoapsis
    keep = tolerance * min(target.periapsis, target.apoapsis)

    def plan(periapsis: float, apoapsis: float) -> list:
        return plan_apsis_burns(orbit.mu, orbit.periapsis_radius, orbit.apoapsis_radius,
                                periapsis, apoapsis, min_radius=body_radius + min_altitude,
                                tolerance=keep)

    burns = plan(periapsis_radius, apoapsis_radius)
    if (len(burns) == 2 and abs(burns[0].delta_v) < LEADING_TRIM
            and abs(burns[1].delta_v) >= LEADING_TRIM):
        # The cheapest pair starts with a nudge to an apsis that is nearly
        # right, but on a high orbit getting to it takes a whole lap (13 h
        # for Sonda Jennifer Pena, which ran flat in the meantime). The big
        # burn goes first, keeping that apsis as it is; the nudge is then
        # planned again from the new, much shorter orbit, for a metre per
        # second more at most.
        if burns[0].at_periapsis:
            apoapsis_radius = orbit.apoapsis_radius
        else:
            periapsis_radius = orbit.periapsis_radius
        try:
            burns = plan(periapsis_radius, apoapsis_radius) or burns
        except ValueError:
            pass  # no safe way round: keep the cheapest pair
    if not burns:
        return None
    first = burns[0]
    if first.at_periapsis:
        # A burn at the periapsis moves the apoapsis.
        return PlannedBurn(TRIM_APOAPSIS, orbit.next_periapsis(after), first.delta_v)
    return PlannedBurn(TRIM_PERIAPSIS, orbit.next_apoapsis(after), first.delta_v)


def move_delta_v(orbit: Orbit, target: TargetOrbit, body_radius: float, after: float,
                 min_altitude: float) -> float:
    """Rough delta-v to take a probe from its orbit to a target orbit.

    The plane change at the better node, then the cheapest pair of apsis
    burns.

    Args:
        orbit: The probe's orbit.
        target: The target orbit.
        body_radius: Radius of the body, in metres.
        after: Universal time from which the burns may go, in seconds.
        min_altitude: Lowest periapsis allowed on the way, in metres.

    Returns:
        The delta-v, in m/s (infinite when no safe pair of burns exists).
    """
    plane = plan_plane_change(orbit, after, target.normal())
    turned = orbit if plane is None else orbit_after(orbit, plane)
    try:
        burns = plan_apsis_burns(
            turned.mu, turned.periapsis_radius, turned.apoapsis_radius,
            body_radius + target.periapsis, body_radius + target.apoapsis,
            min_radius=body_radius + min_altitude)
    except ValueError:
        return math.inf
    return (plane.delta_v if plane else 0.0) + sum(abs(b.delta_v) for b in burns)


def can_move(delta_v_left: float, needed: float, margin: float = 0.1,
             reserve: float = 20.0) -> bool:
    """Whether a probe has the fuel for a move, with some to spare.

    Args:
        delta_v_left: The probe's delta-v, in m/s.
        needed: Estimated delta-v of the move, in m/s.
        margin: Fraction added to the estimate.
        reserve: Delta-v kept on top, in m/s.

    Returns:
        True when it covers the estimate, the margin and the reserve.
    """
    return delta_v_left >= needed * (1.0 + margin) + reserve


def _relative_gap(a: float, b: float) -> float:
    """Difference of two values over their mean, as the game measures it.

    Args:
        a: One value.
        b: The other.

    Returns:
        ``|a - b| / ((a + b) / 2)``.
    """
    mean = (a + b) / 2.0
    return abs(a - b) / mean if mean else math.inf


def orbit_after(orbit: Orbit, burn: PlannedBurn) -> Orbit:
    """Predict the orbit after an instant burn.

    Args:
        orbit: The orbit before.
        burn: The burn (its components in KSP's node directions).

    Returns:
        The orbit after, with its epoch at the burn.

    Raises:
        ConstellationError: When the burn leads out of a closed orbit.
    """
    position = orbit.position(burn.ut)
    velocity = orbit.velocity(burn.ut)
    prograde = _unit(velocity)
    normal = _unit(_cross(position, velocity))
    radial = _cross(prograde, normal)
    change = _add(_add(_scale(prograde, burn.prograde), _scale(normal, burn.normal)),
                  _scale(radial, burn.radial))
    return orbit_from_state(orbit.mu, position, _add(velocity, change), burn.ut)


def circular_speed(mu: float, radius: float) -> float:
    """Speed of a circular orbit.

    Args:
        mu: Gravitational parameter of the body, in m^3/s^2.
        radius: Orbit radius, in metres.

    Returns:
        The speed, in m/s.
    """
    return math.sqrt(mu / radius)


@dataclass(frozen=True)
class MissionEstimate:
    """Delta-v of the burns after the parking orbit, for the player.

    Attributes:
        plane_change: Delta-v of the plane change from an equatorial
            parking orbit (what a launch window saves almost entirely), in
            m/s.
        raise_apoapsis: First transfer burn, in m/s.
        raise_periapsis: Second transfer burn, in m/s.
    """

    plane_change: float
    raise_apoapsis: float
    raise_periapsis: float

    @property
    def transfer(self) -> float:
        """Delta-v of both transfer burns, in m/s."""
        return self.raise_apoapsis + self.raise_periapsis


def estimate_mission(mu: float, body_radius: float, parking_altitude: float,
                     target: TargetOrbit) -> MissionEstimate:
    """Rough delta-v of the burns after reaching a circular parking orbit.

    Args:
        mu: Gravitational parameter of the body, in m^3/s^2.
        body_radius: Radius of the body, in metres.
        parking_altitude: Altitude of the circular parking orbit, in metres.
        target: The target orbit.

    Returns:
        The estimate.
    """
    radius = body_radius + parking_altitude
    speed = circular_speed(mu, radius)
    plane = 2.0 * speed * math.sin(math.radians(target.inclination) / 2.0)
    apoapsis_radius = body_radius + target.apoapsis
    periapsis_radius = body_radius + target.periapsis
    transfer_axis = (radius + apoapsis_radius) / 2.0
    return MissionEstimate(
        plane_change=plane,
        raise_apoapsis=abs(_speed_change(mu, radius, radius, apoapsis_radius)),
        raise_periapsis=abs(_speed_change(mu, apoapsis_radius, transfer_axis, periapsis_radius)),
    )


def _speed_change(mu: float, radius: float, semi_major_axis: float,
                  new_opposite_radius: float) -> float:
    """Prograde delta-v that puts the far side of the orbit at a new distance.

    Exact at an apsis; elsewhere on a nearly circular orbit it is a close
    estimate, which the burn after it corrects.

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


def _burn_from_vector(label: str, ut: float, position: Vector, velocity: Vector,
                      delta_v: Vector) -> PlannedBurn:
    """Split a delta-v vector into KSP's node components.

    KSP's node directions: prograde along the velocity, normal along the
    angular momentum (north for an eastward equatorial orbit), radial out
    perpendicular to both, away from the body.

    Args:
        label: Name of the burn.
        ut: Universal time of the node.
        position: Position at the node.
        velocity: Velocity at the node, before the burn.
        delta_v: The change of velocity.

    Returns:
        The burn.
    """
    prograde = _unit(velocity)
    normal = _unit(_cross(position, velocity))
    radial = _cross(prograde, normal)
    return PlannedBurn(label, ut, _dot(delta_v, prograde), _dot(delta_v, normal),
                       _dot(delta_v, radial))


# ------------------------------------------------------- launch window


@dataclass(frozen=True)
class BodyRotation:
    """How a body turns at a moment, to find when a site passes under a plane.

    Attributes:
        ut: Universal time of the reading, in seconds.
        rotation_angle: Celestial longitude of the prime meridian, in
            radians.
        rotational_speed: In radians per second (eastwards).
        radius: Equatorial radius, in metres.
        mu: Gravitational parameter, in m^3/s^2.
    """

    ut: float
    rotation_angle: float
    rotational_speed: float
    radius: float
    mu: float


@dataclass(frozen=True)
class LaunchWindow:
    """When and where to launch so the orbit lands in the target plane.

    Attributes:
        ut: Universal time of the launch, in seconds.
        ascending: True when the site passes under the plane where the
            orbit goes north (launch to the north-east), False where it goes
            south (south-east).
        heading: Compass heading of the ascent, relative to the ground, in
            degrees.
    """

    ut: float
    ascending: bool
    heading: float


def launch_window(rotation: BodyRotation, latitude: float, longitude: float,
                  target: TargetOrbit, parking_altitude: float,
                  after: float) -> LaunchWindow | None:
    """The next moment the launch site passes under the target plane.

    A site at latitude ``phi`` lies in a plane of inclination ``i`` when
    its celestial longitude is ``LAN + asin(tan phi / tan i)`` (the orbit
    goes north there) or ``LAN + 180° - asin(tan phi / tan i)`` (south).
    The heading launches into the plane, corrected for the speed the
    ground already has eastwards.

    Args:
        rotation: The body's rotation.
        latitude: Of the launch site, in degrees.
        longitude: Of the launch site, in degrees.
        target: The target orbit.
        parking_altitude: Altitude of the parking orbit, in metres (for the
            heading correction).
        after: Earliest universal time of the launch, in seconds.

    Returns:
        The window, or ``None`` when no plane through the site has that
        inclination (it is below the site's latitude): then launch east.
    """
    phi = math.radians(latitude)
    inclination = math.radians(target.inclination)
    if math.sin(inclination) < 1e-6 or abs(math.tan(phi)) >= abs(math.tan(inclination)):
        return None
    offset = math.asin(math.tan(phi) / math.tan(inclination))
    node = math.radians(target.longitude_of_ascending_node)
    site_now = rotation.rotation_angle + math.radians(longitude) + rotation.rotational_speed * (
        after - rotation.ut)
    best: LaunchWindow | None = None
    for ascending, wanted in ((True, node + offset), (False, node + math.pi - offset)):
        wait = ((wanted - site_now) % (2.0 * math.pi)) / rotation.rotational_speed
        heading = launch_heading(target.inclination, latitude, ascending,
                                 circular_speed(rotation.mu, rotation.radius + parking_altitude),
                                 rotation.rotational_speed * rotation.radius * math.cos(phi))
        window = LaunchWindow(after + wait, ascending, heading)
        if best is None or window.ut < best.ut:
            best = window
    return best


#: Rates of KSP's stock time warp "on rails", by warp factor (0 = normal).
RAILS_WARP_RATES = (1, 5, 10, 50, 100, 1_000, 10_000, 100_000)


def countdown_warp_factor(remaining: float, max_factor: int,
                          reaction: float = 2.0) -> int:
    """Time warp factor for a countdown, slowing down as the moment nears.

    The fastest rate that still leaves ``reaction`` real seconds before
    the moment: the game needs a little real time to slow down again, and
    the countdown stays readable to the end.

    Args:
        remaining: Game seconds left.
        max_factor: Highest factor the game allows now.
        reaction: Real seconds to keep in hand at the chosen rate.

    Returns:
        The factor (an index into ``RAILS_WARP_RATES``), 0 for normal time.
    """
    best = 0
    for factor, rate in enumerate(RAILS_WARP_RATES[:max_factor + 1]):
        if rate * reaction <= remaining:
            best = factor
    return best


def format_countdown(seconds: float) -> str:
    """Render the time left before a launch, like a mission clock.

    Args:
        seconds: Game seconds left.

    Returns:
        ``T-1:31:05`` (or ``T-04:59`` under an hour).
    """
    left = max(0, math.ceil(seconds))
    hours, rest = divmod(left, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"T-{hours}:{minutes:02d}:{secs:02d}"
    return f"T-{minutes:02d}:{secs:02d}"


def launch_heading(inclination: float, latitude: float, ascending: bool,
                   orbital_speed: float, ground_speed: float) -> float:
    """Ground heading that puts the orbit at an inclination.

    In space, the azimuth ``beta`` with ``sin beta = cos i / cos phi``
    reaches inclination ``i`` from latitude ``phi``. The ground already
    moves east, so the rocket must add the orbital velocity minus that.

    Args:
        inclination: In degrees.
        latitude: Of the site, in degrees.
        ascending: Towards the north-east (else south-east).
        orbital_speed: Speed of the parking orbit, in m/s.
        ground_speed: Eastward speed of the site, in m/s.

    Returns:
        The compass heading, in degrees (90 = east).
    """
    ratio = math.cos(math.radians(inclination)) / math.cos(math.radians(latitude))
    azimuth = math.asin(max(-1.0, min(1.0, ratio)))
    if not ascending:
        azimuth = math.pi - azimuth
    east = orbital_speed * math.sin(azimuth) - ground_speed
    north = orbital_speed * math.cos(azimuth)
    return math.degrees(math.atan2(east, north)) % 360.0


# --------------------------------------------------------------- power


@dataclass(frozen=True)
class SolarState:
    """How the probe's solar panels stand towards the sun.

    The directions share one inertial frame (any will do: only angles
    between them matter).

    Attributes:
        panels: How many solar panels the vessel has.
        roof: Unit vector along the vessel's long axis, out of its top.
        sun: Unit vector from the vessel to the sun.
        power: Electric charge the panels make now, in units per second.
        charge: Electric charge stored, in units.
        capacity: Most electric charge the batteries hold, in units.
        exposure: Light on the best-lit panel, from 0 (none) to 1 (square
            on, full light), as the game rates it.
        in_shadow: Whether the planet hides the sun from the vessel.
    """

    panels: int
    roof: Vector
    sun: Vector
    power: float
    charge: float
    capacity: float
    exposure: float = 1.0
    in_shadow: bool = False

    def describe(self) -> str:
        """Render the power for the log.

        Returns:
            A line such as ``4 solar panel(s) make 2.4 EC/s, battery 150/200 EC``.
        """
        return (f"{self.panels} solar panel(s) make {self.power:.2f} EC/s, battery "
                f"{self.charge:,.0f}/{self.capacity:,.0f} EC")


def in_planet_shadow(position: Vector, sun: Vector, radius: float) -> bool:
    """Whether a planet hides the sun from a point near it.

    The shadow is taken as a cylinder of the planet's radius behind it
    (the sun is far enough for that).

    Args:
        position: The point, from the planet's centre, in metres.
        sun: Unit vector from the planet towards the sun.
        radius: The planet's radius, in metres.

    Returns:
        True inside the shadow.
    """
    sun = _unit(sun)
    along = _dot(position, sun)
    return along < 0 and _norm(_sub(position, _scale(sun, along))) < radius


def needs_sun_turn(state: SolarState, min_exposure: float = MIN_SUN_EXPOSURE) -> bool:
    """Whether the probe's attitude keeps the light off its solar panels.

    Judged from the light the game says each panel gets, not from the
    geometry: tracking panels turn to the sun on their own from almost any
    attitude, so only a probe whose best-lit panel stays dim needs
    turning. In the planet's shadow no attitude helps.

    Args:
        state: The panels now.
        min_exposure: Light the best-lit panel should get, 0 to 1.

    Returns:
        True when the probe is in sunlight and no panel gets enough.
    """
    return not state.in_shadow and state.exposure < min_exposure


def sideways_to_sun(roof: Vector, sun: Vector,
                    max_off: float = SUN_SIDE_DEGREES) -> Vector | None:
    """Where to point the vessel's roof so the sun shines on its sides.

    Fixed panels sit on the probes' sides: they make the most with the sun
    square to the long axis, and nothing with the sun on the roof or the
    bottom. Learnt with Sonda Jennifer Pena (2026-11-30): left pointing at
    its last burn, with the sun over its roof, it ran flat in a 13 h wait.
    The new direction is the smallest turn that puts the sun square to the
    axis. Tracking panels seldom need it (see ``needs_sun_turn``).

    Args:
        roof: Unit vector along the long axis, out of the top.
        sun: Unit vector towards the sun.
        max_off: Degrees the sun may stand away from square to the axis
            before a turn is worth it.

    Returns:
        The direction for the roof (a unit vector square to the sun), or
        ``None`` when the sun already falls on the sides.
    """
    sun = _unit(sun)
    along = _dot(_unit(roof), sun)  # cosine of the roof-to-sun angle
    if abs(along) <= math.sin(math.radians(max_off)):
        return None
    square = _sub(roof, _scale(sun, _dot(roof, sun)))
    if _norm(square) < 1e-6:
        # The roof points straight at (or away from) the sun: any
        # direction square to the sun is as near as any other.
        helper = (1.0, 0.0, 0.0) if abs(sun[0]) < 0.9 else (0.0, 1.0, 0.0)
        square = _cross(sun, helper)
    return _unit(square)


# ------------------------------------------------------------- vectors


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
