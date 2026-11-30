"""kRPC adapter for the tourism campaign.

Notes on kRPC 0.8.0 and KSP 1.12 that shape this adapter (checked on a
Spanish game):

* Tourism contracts are ``FinePrint.Contracts.TourismContract``. Each
  top-level objective is one tourist's itinerary ("Itinerario de viaje de
  Samroda") and its children are the destinations ("Vuelo espacial
  suborbital en Kerbin"). The rewards sit on the itineraries and their
  destinations (e.g. 9,750 + 3,250 for a 13,000 tourist); the contract's own
  advance and completion rewards are zero.
* The tourists of an *offered* contract already exist in the roster, as
  type ``unowned`` and status ``assigned``; accepting the contract makes
  them ``tourist`` and ``available``.
* ``launch_vessel`` takes the craft *file* name, in which KSP replaced
  characters such as ``.`` ("Passatgers v1.1" is saved as
  "Passatgers v1_1.craft"). Named crew fill the seats in part order, so
  the pilot must come first to sit in the command pod when it is the root
  part. The call blocks until the vessel is on the pad.
* The autopilot is switched with the ``AutoPilot.engaged`` property
  (0.8 has no ``engage``/``disengage`` methods any more).
* ``Parachute.safe_state`` is the game's own "safe to open" rating (the
  colour of the staging icon).
* ``Vessel.recalculate_delta_v`` brings KSP's own delta-v figures up to
  date (they are computed over several frames) before reading them.
* Maneuver nodes: ``Node.reference_frame`` has its y axis along the burn,
  so aiming the autopilot at (0, 1, 0) in that frame follows the node.
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any

from ksp_control.adapters.game.krpc_connection import (
    RECOVERABLE_ERRORS,
    KrpcEndpoint,
    connect,
    is_connection_problem,
    read_scene,
    show_notice,
)
from ksp_control.adapters.game.satellite_text import moved_vessel
from ksp_control.application.ports import (
    DiscardOutcome,
    EvaState,
    GameUnavailableError,
    HatchSighting,
    KerbalHold,
    Notice,
    RelativeState,
    RescuePort,
    SciencePort,
    TourismGamePort,
    TurnGamePort,
)
from ksp_control.domain.constellation import Orbit
from ksp_control.domain.contract_offers import OfferedContract
from ksp_control.domain.model import GameScene
from ksp_control.domain.rescue import (
    RESCUE_CONTRACT_TYPE,
    HatchSpot,
    RescueContract,
    facing_angle,
    is_low_orbit,
    kerbal_in,
    roof_facing,
)
from ksp_control.domain.satellite import SATELLITE_CONTRACT_TYPE, BodyRotation, PlannedBurn
from ksp_control.domain.science import (
    ExperimentState,
    ScienceSpot,
    ScienceSubject,
    science_situation,
)
from ksp_control.domain.tourism import (
    ContractStatus,
    EngineState,
    FlightTelemetry,
    GameAlarm,
    Kerbal,
    Propulsion,
    Tourist,
    TourismContract,
    match_kerbal,
)

logger = logging.getLogger(__name__)

TOURISM_CONTRACT_TYPE = "FinePrint.Contracts.TourismContract"

# Above this pitch the autopilot aims at the zenith: kRPC documents the
# heading as ill-defined near the vertical.
VERTICAL_PITCH = 89.5

# Seconds between two readings of the part temperatures: two calls per
# part, and temperatures change slowly.
HEAT_INTERVAL = 1.0

# Real seconds a switch to another vessel may take (loading the flight
# scene), and to let the vessel settle once it is shown.
SWITCH_TIMEOUT = 180.0
SETTLE_AFTER_SWITCH = 3.0
# Real seconds after asking the solar panels to fold back before looking
# which ones are still fully out (they cannot be retracted).
PANEL_FOLD_CHECK = 1.0
# States of a solar panel fully out. kRPC 0.8 says "deployed"
# (``DeployableState``, seen in game 2026-11-30: the check for
# "extended" alone, the older name, folded nothing back); both count.
PANEL_OUT_STATES = frozenset({"deployed", "extended"})

# Size of the countdown panel, and how far its centre sits below the top
# edge of the screen, in pixels.
PANEL_WIDTH = 420.0
PANEL_HEIGHT = 44.0
PANEL_TOP = 110.0


def craft_file_name(craft: str, available: list[str]) -> str | None:
    """Find the file name KSP gave to a craft.

    Args:
        craft: Craft name as typed by the player ("Passatgers v1.1").
        available: File names of the launchable crafts (no extension).

    Returns:
        The matching file name, or ``None``.
    """
    def normalize(name: str) -> str:
        # KSP replaces characters that are not safe in file names (".",
        # "/", ":"...) with "_" when saving; compare without case too.
        return re.sub(r"[^\w\- ]", "_", name).casefold()

    wanted = normalize(craft)
    for name in available:
        if name == craft:
            return name
    matches = [name for name in available if normalize(name) == wanted]
    return matches[0] if len(matches) == 1 else None


def _enum_name(value: Any) -> str:
    """Lower-case name of a kRPC enum value.

    Args:
        value: kRPC enum member.

    Returns:
        Its name, e.g. ``"sub_orbital"``.
    """
    return str(getattr(value, "name", value)).lower()


def _total_funds(parameters: list[Any]) -> float:
    """Add up the funds paid by a tree of objectives.

    Args:
        parameters: Remote ``ContractParameter`` objects.

    Returns:
        Funds paid on completion of all of them and their children.
    """
    total = 0.0
    for parameter in parameters:
        total += float(parameter.funds_completion)
        total += _total_funds(list(parameter.children))
    return total


class KrpcTourismGame(TourismGamePort, RescuePort, SciencePort, TurnGamePort):
    """Reads tourism contracts and the roster, launches and flies the craft.

    Responsibilities: translate remote contracts and kerbals into domain
    values, keep the remote contract objects so that later calls act on
    the same contracts, and drive the active vessel (throttle, staging,
    autopilot, time warp).

    Usage notes: not thread safe; one instance per campaign. Every kRPC
    failure is turned into ``GameUnavailableError``; the connection is
    reopened on the next call when the socket broke.
    """

    def __init__(self, endpoint: KrpcEndpoint, client_name: str = "KSP tourism") -> None:
        """Configure the adapter; the connection is opened on first use.

        Args:
            endpoint: kRPC server location.
            client_name: Name shown in the kRPC server window in KSP.
        """
        self._endpoint = endpoint
        self._client_name = client_name
        self._conn: Any = None
        self._contracts: dict[str, Any] = {}
        # (vessel, stage) -> highest parachute stage; refreshed on staging.
        self._chutes: tuple[Any, int, int | None] | None = None
        # Engine -> decouple stage of its part; it never changes.
        self._decouple_stage: dict[Any, int] = {}
        # Body name -> (atmosphere depth, gravitational parameter, radius).
        self._bodies: dict[str, tuple[float, float, float]] = {}
        # Part -> (max temperature, max skin temperature); never change.
        self._max_temperatures: dict[Any, tuple[float, float]] = {}
        # (monotonic time, heat ratio) of the last temperature reading.
        self._heat: tuple[float, float] = (float("-inf"), 0.0)
        # The countdown panel on the game screen and its text, once made.
        self._panel: tuple[Any, Any] | None = None
        # Remote vessels kept by name (a kerbal on EVA; see _find_vessel).
        self._vessels_seen: dict[str, Any] = {}
        # (remote vessel id, experiment index) already reported unreadable.
        self._unreadable_experiments: set[tuple[str, int]] = set()

    # ---------------------------------------------------------- space center

    def funds(self) -> float:
        """Return the current funds balance.

        Returns:
            Funds.
        """
        return self._call(lambda conn: float(conn.space_center.funds))

    def science(self) -> float:
        """Return the current science points.

        Returns:
            Science.
        """
        return self._call(lambda conn: float(conn.space_center.science))

    def read_tourism_contracts(self) -> list[TourismContract]:
        """Read the tourism contracts on offer and accepted.

        Returns:
            The contracts, with their tourists matched to the roster.
        """
        def read(conn: Any) -> list[TourismContract]:
            space_center = conn.space_center
            kerbals = list(space_center.kerbals)
            # Tourists are "unowned" before the contract is accepted and
            # "tourist" after; matching only among them avoids confusing a
            # tourist with a crew member who has the same first name.
            tourist_names = [str(k.name) for k in kerbals
                             if _enum_name(k.type) in ("tourist", "unowned")]
            manager = space_center.contract_manager
            result = []
            for remote in [*manager.offered_contracts, *manager.active_contracts]:
                if str(remote.type) != TOURISM_CONTRACT_TYPE:
                    continue
                contract_id = str(getattr(remote, "_object_id", id(remote)))
                self._contracts[contract_id] = remote
                itineraries = list(remote.parameters)
                # Each itinerary is completed (and paid) on its own, when its
                # tourist is recovered: that is what lets a contract with
                # more tourists than seats be flown over several flights.
                tourists = tuple(
                    Tourist(
                        itinerary=str(itinerary.title),
                        destinations=tuple(str(d.title) for d in itinerary.children),
                        kerbal=match_kerbal(str(itinerary.title), tourist_names),
                        reward=_total_funds([itinerary]),
                        completed=bool(itinerary.completed),
                        # The game marks each destination as soon as it is
                        # reached, before the recovery completes the
                        # itinerary: that tells when an orbit counts.
                        visited=tuple(str(d.title) for d in itinerary.children
                                      if bool(d.completed)),
                    )
                    for itinerary in itineraries
                )
                reward = (float(remote.funds_advance) + float(remote.funds_completion)
                          + _total_funds(itineraries))
                result.append(TourismContract(
                    contract_id=contract_id,
                    title=str(remote.title),
                    status=ContractStatus.from_name(_enum_name(remote.state)),
                    tourists=tourists,
                    reward=reward,
                ))
            return result

        return self._call(read)

    def accept_contract(self, contract_id: str) -> None:
        """Accept an offered contract.

        Args:
            contract_id: Identifier from ``read_tourism_contracts``.
        """
        remote = self._contracts[contract_id]
        self._call(lambda conn: remote.accept())

    def read_offers(self) -> list[OfferedContract]:
        """Read every contract on offer, of any type.

        A satellite contract that asks to move a vessel already in space
        carries that vessel's name (see ``satellite_text.moved_vessel``);
        its objectives are only read for those, and the vessels of the
        game only once.

        Returns:
            The offers.
        """
        def read(conn: Any) -> list[OfferedContract]:
            result = []
            vessels: list[str] | None = None
            for remote in conn.space_center.contract_manager.offered_contracts:
                contract_id = str(getattr(remote, "_object_id", id(remote)))
                self._contracts[contract_id] = remote
                kind = str(remote.type)
                title = str(remote.title)
                moves = None
                if kind == SATELLITE_CONTRACT_TYPE:
                    if vessels is None:
                        vessels = [str(v.name) for v in conn.space_center.vessels]
                    objectives = [str(p.title) for p in remote.parameters]
                    moves = moved_vessel(title, objectives, vessels)
                result.append(OfferedContract(
                    contract_id=contract_id,
                    title=title,
                    kind=kind,
                    can_decline=bool(remote.can_be_declined),
                    moves=moves,
                ))
            return result

        return self._call(read)

    def read_alarms(self) -> list[GameAlarm]:
        """Read the alarms of the stock alarm clock.

        Returns:
            Every alarm, with the game seconds until it goes off.
        """
        def read(conn: Any) -> list[GameAlarm]:
            space_center = conn.space_center
            now = float(space_center.ut)
            return [GameAlarm(str(alarm.title), float(alarm.time) - now)
                    for alarm in space_center.alarm_manager.alarms]

        return self._call(read)

    def decline_contract(self, contract_id: str) -> None:
        """Decline an offered contract.

        Args:
            contract_id: Identifier from ``read_offers``.
        """
        remote = self._contracts[contract_id]
        self._call(lambda conn: remote.decline())

    def contract_status(self, contract_id: str) -> ContractStatus:
        """Read the status of a contract seen earlier.

        Args:
            contract_id: Identifier from ``read_tourism_contracts``.

        Returns:
            Its current status.
        """
        remote = self._contracts[contract_id]
        return self._call(lambda conn: ContractStatus.from_name(_enum_name(remote.state)))

    def roster(self) -> list[Kerbal]:
        """Read the astronaut roster.

        Returns:
            Every kerbal, hired or not.
        """
        def read(conn: Any) -> list[Kerbal]:
            return [
                Kerbal(
                    name=str(k.name),
                    kind=_enum_name(k.type),
                    trait=str(k.trait),
                    available=_enum_name(k.roster_status) == "available" and not bool(k.inactive),
                )
                for k in conn.space_center.kerbals
            ]

        return self._call(read)

    def launch(self, craft: str, crew: list[str], name: str | None = None) -> str:
        """Launch a VAB craft from the launch pad with the given crew.

        Args:
            craft: Craft name as shown in the VAB.
            crew: Kerbals to board, the pilot first.
            name: Name to give the vessel on the pad (its debris are then
                named after it); ``None`` keeps the craft's name.

        Returns:
            The name of the launched vessel.

        Raises:
            GameUnavailableError: When the craft does not exist or the
                game refuses the launch.
        """
        def launch(conn: Any) -> str:
            space_center = conn.space_center
            available = [str(name) for name in space_center.launchable_vessels("VAB")]
            file_name = craft_file_name(craft, available)
            if file_name is None:
                raise GameUnavailableError(
                    f"no VAB craft named '{craft}' (available: {', '.join(available)})"
                )
            space_center.launch_vessel(
                craft_directory="VAB", name=file_name, launch_site="LaunchPad",
                crew=list(crew), recover=True,
            )
            self._chutes = None
            vessel = space_center.active_vessel
            if name:
                vessel.name = name
            return str(vessel.name)

        return self._call(launch)

    def read_crew(self) -> tuple[int, list[str]]:
        """Read who is on board the active vessel and how many fit.

        Returns:
            The crew capacity and the names of the kerbals on board.
        """
        def read(conn: Any) -> tuple[int, list[str]]:
            vessel = conn.space_center.active_vessel
            return int(vessel.crew_capacity), [str(k.name) for k in vessel.crew]

        return self._call(read)

    # ---------------------------------------------------------------- flight

    def read_flight(self) -> FlightTelemetry | None:
        """Read the active vessel.

        Returns:
            Its telemetry, or ``None`` outside the flight scene.
        """
        def read(conn: Any) -> FlightTelemetry | None:
            if read_scene(conn) is not GameScene.FLIGHT:
                return None
            space_center = conn.space_center
            vessel = space_center.active_vessel
            if vessel is None:
                return None
            orbit = vessel.orbit
            body = orbit.body
            body_name = str(body.name)
            if body_name not in self._bodies:
                self._bodies[body_name] = (float(body.atmosphere_depth),
                                           float(body.gravitational_parameter),
                                           float(body.equatorial_radius))
            atmosphere, mu, body_radius = self._bodies[body_name]
            # The body's rotating frame gives surface-relative speeds.
            flight = vessel.flight(body.reference_frame)
            stage = int(vessel.control.current_stage)
            # Drag is a vector; its length does not depend on the frame.
            drag = math.sqrt(sum(c * c for c in flight.drag))
            radius = float(orbit.radius)
            mass = float(vessel.mass)
            return FlightTelemetry(
                vessel=str(vessel.name),
                situation=_enum_name(vessel.situation),
                altitude=float(flight.mean_altitude),
                vertical_speed=float(flight.vertical_speed),
                surface_speed=float(flight.speed),
                apoapsis=float(orbit.apoapsis_altitude),
                time_to_apoapsis=float(orbit.time_to_apoapsis),
                ut=float(space_center.ut),
                current_stage=stage,
                parachute_stage=self._parachute_stage(vessel, stage),
                atmosphere_depth=atmosphere,
                drag=drag,
                # Local weight: m * mu / r^2 (gravity weakens with height).
                weight=mass * mu / (radius * radius),
                dynamic_pressure=float(flight.dynamic_pressure),
                periapsis=float(orbit.periapsis_altitude),
                semi_major_axis=float(orbit.semi_major_axis),
                eccentricity=float(orbit.eccentricity),
                radius=radius,
                time_to_periapsis=float(orbit.time_to_periapsis),
                period=float(orbit.period),
                mu=mu,
                body_radius=body_radius,
                thrust=float(vessel.available_thrust),
                mass=mass,
                heat_ratio=self._heat_ratio(vessel),
                # Above the terrain, or above the sea where it is closer.
                height=float(flight.surface_altitude),
            )

        return self._call(read)

    def _heat_ratio(self, vessel: Any) -> float:
        """Temperature of the hottest part over its limit (cached for a second).

        Args:
            vessel: Remote active vessel.

        Returns:
            The highest of temperature / max temperature and skin
            temperature / max skin temperature over every part.
        """
        now = time.monotonic()
        if now - self._heat[0] < HEAT_INTERVAL:
            return self._heat[1]
        worst = 0.0
        for part in vessel.parts.all:
            try:
                if part not in self._max_temperatures:
                    self._max_temperatures[part] = (float(part.max_temperature),
                                                    float(part.max_skin_temperature))
                limit, skin_limit = self._max_temperatures[part]
                if limit > 0:
                    worst = max(worst, float(part.temperature) / limit)
                if skin_limit > 0:
                    worst = max(worst, float(part.skin_temperature) / skin_limit)
            except RECOVERABLE_ERRORS as error:
                # A part decoupled or destroyed while being read: skip it.
                # A broken connection is still a failure of the whole read.
                if is_connection_problem(error):
                    raise
        self._heat = (now, worst)
        return worst

    def _parachute_stage(self, vessel: Any, stage: int) -> int | None:
        """Highest activation stage of the vessel's parachutes (cached).

        Args:
            vessel: Remote active vessel.
            stage: Its current stage; the cache is refreshed when it changes.

        Returns:
            The stage, or ``None`` without parachutes.
        """
        if self._chutes is not None and self._chutes[0] == vessel and self._chutes[1] == stage:
            return self._chutes[2]
        stages = [int(chute.part.stage) for chute in vessel.parts.parachutes]
        value = max(stages) if stages else None
        self._chutes = (vessel, stage, value)
        return value

    def read_engines(self) -> list[EngineState]:
        """Read the engines of the active vessel.

        Returns:
            One entry per engine.
        """
        def read(conn: Any) -> list[EngineState]:
            engines = []
            for engine in conn.space_center.active_vessel.parts.engines:
                if engine not in self._decouple_stage:
                    self._decouple_stage[engine] = int(engine.part.decouple_stage)
                engines.append(EngineState(
                    active=bool(engine.active),
                    has_fuel=bool(engine.has_fuel),
                    decouple_stage=self._decouple_stage[engine],
                ))
            return engines

        return self._call(read)

    def parachutes_safe(self) -> bool:
        """Tell whether the game rates a parachute safe to open now.

        Returns:
            True when at least one parachute is rated safe.
        """
        return self._call(lambda conn: any(
            _enum_name(chute.safe_state) == "safe"
            for chute in conn.space_center.active_vessel.parts.parachutes
        ))

    def parachutes_open(self) -> bool:
        """Tell whether a parachute of the vessel has opened.

        Returns:
            True when at least one is semi-deployed or deployed.
        """
        return self._call(lambda conn: any(
            _enum_name(chute.state) in ("semi_deployed", "deployed")
            for chute in conn.space_center.active_vessel.parts.parachutes
        ))

    def has_control(self) -> bool:
        """Tell whether the active vessel can be controlled.

        Returns:
            False when neither a pilot nor a probe core is in command.
        """
        return self._call(
            lambda conn: _enum_name(conn.space_center.active_vessel.control.source) != "none"
        )

    def stage(self) -> None:
        """Activate the next stage."""
        self._call(lambda conn: conn.space_center.active_vessel.control.activate_next_stage())

    def set_throttle(self, value: float) -> None:
        """Set the main throttle.

        Args:
            value: Between 0 and 1.
        """
        def write(conn: Any) -> None:
            conn.space_center.active_vessel.control.throttle = float(value)

        self._call(write)

    def point(self, pitch: float, heading: float) -> None:
        """Hold a pitch and heading with the autopilot.

        Args:
            pitch: Degrees above the horizon.
            heading: Compass degrees.
        """
        def write(conn: Any) -> None:
            vessel = conn.space_center.active_vessel
            autopilot = vessel.auto_pilot
            # Frame first, then target: kRPC 0.8 re-interprets the target
            # when the frame changes.
            autopilot.reference_frame = vessel.surface_reference_frame
            if pitch >= VERTICAL_PITCH:
                # The heading is ill-defined straight up; aim at the zenith
                # (+x in the surface frame) instead.
                autopilot.target_direction = (1.0, 0.0, 0.0)
            else:
                autopilot.target_pitch_and_heading(float(pitch), float(heading))
            autopilot.engaged = True

        self._call(write)

    def hold_retrograde(self) -> None:
        """Point the nose against the surface velocity (heat shield first)."""
        def write(conn: Any) -> None:
            vessel = conn.space_center.active_vessel
            autopilot = vessel.auto_pilot
            # In this frame +y is the direction of travel over the surface,
            # so -y is surface retrograde.
            autopilot.reference_frame = vessel.surface_velocity_reference_frame
            autopilot.target_direction = (0.0, -1.0, 0.0)
            autopilot.engaged = True

        self._call(write)

    def set_rcs(self, on: bool) -> None:
        """Switch the RCS on or off (the R key).

        Args:
            on: True to let the autopilot use the RCS thrusters.
        """
        def write(conn: Any) -> None:
            conn.space_center.active_vessel.control.rcs = bool(on)

        self._call(write)

    def release_controls(self) -> None:
        """Disengage the autopilot and leave the throttle at zero."""
        def write(conn: Any) -> None:
            vessel = conn.space_center.active_vessel
            vessel.auto_pilot.engaged = False
            vessel.control.throttle = 0.0

        self._call(write)

    def deploy_landing_gear(self) -> int:
        """Lower the landing legs and retractable wheels of the vessel.

        Each leg and wheel is deployed one by one rather than through the
        Gear action group alone: a part left out of the group (it can be
        edited in the VAB) would stay up. The group is switched on too, so
        the gear button of the game shows them down.

        Returns:
            How many parts were lowered; 0 when the vessel has none (or
            only fixed ones, which need nothing).
        """
        def write(conn: Any) -> int:
            vessel = conn.space_center.active_vessel
            lowered = 0
            for gear in (*vessel.parts.legs, *vessel.parts.wheels):
                if gear.deployable and not gear.deployed:
                    gear.deployed = True
                    lowered += 1
            if lowered:
                vessel.control.gear = True
            return lowered

        return int(self._call(write))

    def deploy_solar_panels(self) -> int:
        """Deploy the solar panels of the active vessel that are retracted.

        A panel that refuses (broken, under a fairing) is skipped: the
        others still deploy.

        Returns:
            How many panels this call deployed.
        """
        def act(conn: Any) -> int:
            deployed = 0
            for panel in conn.space_center.active_vessel.parts.solar_panels:
                try:
                    if panel.deployable and not panel.deployed:
                        panel.deployed = True
                        deployed += 1
                except RECOVERABLE_ERRORS as error:
                    if is_connection_problem(error):
                        raise
            return deployed

        return int(self._call(act))

    def retract_solar_panels(self) -> tuple[int, int]:
        """Fold back the deployed solar panels of the active vessel.

        kRPC 0.8 does not tell whether a panel can fold back: every
        deployable one fully out (``PANEL_OUT_STATES``) is asked to, and
        those still fully out a moment later are the ones that cannot
        (KSP ignores the request). Fixed panels (not deployable) are left
        alone: they have nothing to fold.

        Returns:
            How many panels are folding back, and how many stay out.
        """
        def ask(conn: Any) -> list[Any]:
            asked = []
            for panel in conn.space_center.active_vessel.parts.solar_panels:
                try:
                    if panel.deployable and _enum_name(panel.state) in PANEL_OUT_STATES:
                        panel.deployed = False
                        asked.append(panel)
                except RECOVERABLE_ERRORS as error:
                    if is_connection_problem(error):
                        raise
                    asked.append(panel)  # refused: counted as staying out
            return asked

        asked = self._call(ask)
        if not asked:
            return 0, 0
        time.sleep(PANEL_FOLD_CHECK)

        def check(conn: Any) -> tuple[int, int]:
            del conn
            stuck = 0
            for panel in asked:
                try:
                    stuck += _enum_name(panel.state) in PANEL_OUT_STATES
                except RECOVERABLE_ERRORS as error:
                    if is_connection_problem(error):
                        raise
            return len(asked) - stuck, stuck

        return self._call(check)

    def warp_to(self, ut: float) -> None:
        """Time warp until a universal time (blocks).

        Args:
            ut: Universal time to reach.
        """
        self._call(lambda conn: conn.space_center.warp_to(float(ut)))

    def set_physics_warp(self, factor: int) -> None:
        """Set the physics warp factor.

        Args:
            factor: 0 (normal speed) to 3 (4x).
        """
        def write(conn: Any) -> None:
            conn.space_center.physics_warp_factor = int(factor)

        self._call(write)

    # ------------------------------------------------------------- orbital

    def read_propulsion(self) -> Propulsion:
        """Read what the active vessel can still do with its engines.

        Returns:
            Thrust, vacuum specific impulse, mass and vacuum delta-v left.
        """
        def read(conn: Any) -> Propulsion:
            vessel = conn.space_center.active_vessel
            # Blocks until KSP's figures are current (a few frames).
            vessel.recalculate_delta_v()
            return Propulsion(
                thrust=float(vessel.available_thrust),
                isp=float(vessel.vacuum_specific_impulse),
                mass=float(vessel.mass),
                delta_v=float(vessel.vacuum_delta_v),
            )

        return self._call(read)

    def add_node(self, ut: float, prograde: float) -> None:
        """Plan a maneuver node, replacing any other one.

        Args:
            ut: Universal time of the burn.
            prograde: Delta-v along the velocity, in m/s.
        """
        def write(conn: Any) -> None:
            control = conn.space_center.active_vessel.control
            control.remove_nodes()
            control.add_node(float(ut), prograde=float(prograde))

        self._call(write)

    def node_remaining_dv(self) -> float | None:
        """Read the delta-v still to burn for the first maneuver node.

        Returns:
            The remaining delta-v in m/s, or ``None`` without a node.
        """
        def read(conn: Any) -> float | None:
            nodes = list(conn.space_center.active_vessel.control.nodes)
            return float(nodes[0].remaining_delta_v) if nodes else None

        return self._call(read)

    def aim_at_node(self) -> None:
        """Point the vessel along the burn of the first maneuver node."""
        def write(conn: Any) -> None:
            vessel = conn.space_center.active_vessel
            nodes = list(vessel.control.nodes)
            if not nodes:
                return
            autopilot = vessel.auto_pilot
            # Frame first, then target (see ``point``); +y is the burn.
            autopilot.reference_frame = nodes[0].reference_frame
            autopilot.target_direction = (0.0, 1.0, 0.0)
            autopilot.engaged = True

        self._call(write)

    def remove_nodes(self) -> None:
        """Delete every maneuver node of the active vessel."""
        self._call(lambda conn: conn.space_center.active_vessel.control.remove_nodes())

    def pointing_error(self) -> float:
        """Angle between the autopilot's target and the nose.

        Returns:
            Degrees.
        """
        return self._call(lambda conn: float(conn.space_center.active_vessel.auto_pilot.error))

    # ---------------------------------------------------- shared with others

    def vessel_names(self) -> list[str]:
        """List every vessel of the game.

        Returns:
            Their names.
        """
        return self._call(lambda conn: [str(v.name) for v in conn.space_center.vessels])

    def ut(self) -> float:
        """Read the universal time.

        Returns:
            Seconds since the start of the game.
        """
        return self._call(lambda conn: float(conn.space_center.ut))

    def body_rotation(self, body: str) -> BodyRotation:
        """Read how a body turns now.

        Args:
            body: Its name.

        Returns:
            The rotation.
        """
        def read(conn: Any) -> BodyRotation:
            space_center = conn.space_center
            remote = space_center.bodies[body]
            return BodyRotation(
                ut=float(space_center.ut),
                rotation_angle=float(remote.rotation_angle),
                rotational_speed=float(remote.rotational_speed),
                radius=float(remote.equatorial_radius),
                mu=float(remote.gravitational_parameter),
            )

        return self._call(read)

    def launch_site(self) -> tuple[float, float]:
        """Read where the active vessel stands.

        Returns:
            Latitude and longitude, in degrees.
        """
        def read(conn: Any) -> tuple[float, float]:
            vessel = conn.space_center.active_vessel
            flight = vessel.flight(vessel.orbit.body.reference_frame)
            return float(flight.latitude), float(flight.longitude)

        return self._call(read)

    # ---------------------------------------------------------------- flight

    def max_rails_warp(self) -> int:
        """Highest time warp factor the game allows right now.

        Returns:
            The factor.
        """
        return self._call(lambda conn: int(conn.space_center.maximum_rails_warp_factor))

    def set_rails_warp(self, factor: int) -> None:
        """Set the time warp factor.

        Args:
            factor: 0 (normal time) to 7.
        """
        def write(conn: Any) -> None:
            conn.space_center.rails_warp_factor = int(factor)

        self._call(write)

    def show_countdown(self, text: str | None) -> None:
        """Show a line on a panel at the top of the game screen.

        The panel is made on first use and its text replaced afterwards,
        so a countdown updates in place instead of piling up messages.

        Args:
            text: The line, or ``None`` to remove the panel.
        """
        def act(conn: Any) -> None:
            if text is None:
                if self._panel is not None:
                    self._panel[0].remove()
                    self._panel = None
                return
            if self._panel is None:
                canvas = conn.ui.stock_canvas
                screen = canvas.rect_transform.size
                panel = canvas.add_panel()
                # Remembered at once, so a failure while setting it up
                # still lets the next call (or ``close``) remove it.
                self._panel = (panel, None)
                panel.rect_transform.size = (PANEL_WIDTH, PANEL_HEIGHT)
                # Positions are measured from the centre of the screen:
                # just under the top edge, clear of the time warp gauge.
                panel.rect_transform.position = (0.0, screen[1] / 2.0 - PANEL_TOP)
                label = panel.add_text("")
                label.rect_transform.size = (PANEL_WIDTH - 10, PANEL_HEIGHT - 6)
                label.alignment = conn.ui.TextAnchor.middle_center
                label.size = 20
                # kRPC colours are RGBA tuples (a ColorRGBA struct).
                label.color = (1.0, 1.0, 1.0, 1.0)
                self._panel = (panel, label)
            if self._panel[1] is not None:
                self._panel[1].content = text

        try:
            self._call(act)
        except Exception as error:  # noqa: BLE001 - a display must never stop a flight
            logger.debug("Countdown not shown: %s", error)
            if isinstance(error, GameUnavailableError):
                self._panel = None

    def orbit_elements(self) -> Orbit | None:
        """Read the orbit of the active vessel.

        Returns:
            The orbit, or ``None`` when it is not closed.
        """
        return self._call(lambda conn: _to_orbit(conn.space_center.active_vessel.orbit))

    def add_maneuver(self, burn: PlannedBurn) -> None:
        """Add a maneuver node after the existing ones.

        Args:
            burn: When and what to burn.
        """
        def act(conn: Any) -> None:
            conn.space_center.active_vessel.control.add_node(
                float(burn.ut), prograde=float(burn.prograde), normal=float(burn.normal),
                radial=float(burn.radial))

        self._call(act)


    # ------------------------------------------------------------- waiting

    def scene(self) -> GameScene:
        """Read the current game scene.

        Returns:
            The scene.
        """
        return self._call(read_scene)

    def active_vessel(self) -> str | None:
        """Name the vessel the player flies.

        Returns:
            Its name, or ``None`` outside the flight scene.
        """
        def read(conn: Any) -> str | None:
            if read_scene(conn) is not GameScene.FLIGHT:
                return None
            vessel = conn.space_center.active_vessel
            return None if vessel is None else str(vessel.name)

        return self._call(read)

    def switch_to(self, vessel: str) -> None:
        """Make a vessel the active one, from any scene, and wait for it.

        Args:
            vessel: Its name.

        Raises:
            GameUnavailableError: When there is no such vessel or the switch
                does not happen in time.
        """
        def start(conn: Any) -> None:
            space_center = conn.space_center
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                raise GameUnavailableError(f"no vessel named {vessel}")
            if read_scene(conn) is GameScene.FLIGHT and space_center.active_vessel == remote:
                return
            # The countdown panel lives on the scene being left.
            self._panel = None
            space_center.active_vessel = remote

        self._call(start)
        end = time.monotonic() + SWITCH_TIMEOUT
        while time.monotonic() < end:
            try:
                ready = self._call(lambda conn: read_scene(conn) is GameScene.FLIGHT
                                   and conn.space_center.active_vessel is not None
                                   and str(conn.space_center.active_vessel.name) == vessel
                                   and not conn.space_center.active_vessel.packed)
            except GameUnavailableError:
                ready = False  # the scene is loading
            if ready:
                time.sleep(SETTLE_AFTER_SWITCH)
                return
            time.sleep(1.0)
        raise GameUnavailableError(f"the game did not switch to {vessel}")

    def paused(self) -> bool:
        """Tell whether the game is paused.

        Returns:
            True while paused.
        """
        return self._call(lambda conn: bool(conn.krpc.paused))

    def set_paused(self, paused: bool) -> None:
        """Pause or unpause the game (``KRPC.paused`` can be written too).

        Args:
            paused: True to pause.
        """
        def write(conn: Any) -> None:
            conn.krpc.paused = bool(paused)

        self._call(write)

    def active_situation(self) -> str | None:
        """Read the situation of the active vessel.

        Returns:
            The situation in lower case ("orbiting"), ``None`` outside the
            flight scene.
        """
        def read(conn: Any) -> str | None:
            if read_scene(conn) is not GameScene.FLIGHT:
                return None
            vessel = conn.space_center.active_vessel
            return None if vessel is None else _enum_name(vessel.situation)

        return self._call(read)

    def set_alarm(self, ut: float, title: str, description: str) -> None:
        """Create a game alarm linked to the active vessel, if there is one.

        Outside the flight scene (a launch window awaited from the space
        center) the alarm is linked to no vessel. Both kRPC calls take the
        seconds from now.

        Args:
            ut: Universal time when it goes off.
            title: Its title.
            description: Its text.
        """
        def act(conn: Any) -> None:
            space_center = conn.space_center
            seconds = max(1.0, float(ut) - float(space_center.ut))
            vessel = space_center.active_vessel  # None outside the flight scene
            manager = space_center.AlarmManager
            if vessel is None:
                alarm = manager.add_alarm(seconds, title, description)
            else:
                alarm = manager.add_vessel_alarm(seconds, vessel, title, description)
            # Pause the game, ring and show the message: the player may not
            # be watching. Each setting is tried on its own, so one the game
            # refuses does not lose the others (nor the alarm).
            settings = (
                ("warp_action", space_center.AlarmWarpAction.pause_game),
                ("play_sound", True),
                ("message_action", space_center.AlarmMessageAction.message),
            )
            for name, value in settings:
                try:
                    setattr(alarm, name, value)
                except RECOVERABLE_ERRORS as error:
                    if is_connection_problem(error):
                        raise
                    logger.debug("Alarm setting %s refused: %s", name, error)

        self._call(act)

    def remove_alarms(self, title_prefix: str) -> int:
        """Delete the game alarms whose titles start with a text.

        Args:
            title_prefix: Start of the titles.

        Returns:
            How many were deleted.
        """
        def act(conn: Any) -> int:
            removed = 0
            for alarm in conn.space_center.alarm_manager.alarms:
                if str(alarm.title).startswith(title_prefix):
                    alarm.remove()
                    removed += 1
            return removed

        return int(self._call(act))

    def show(self, notice: Notice) -> None:
        """Show a message on the game screen; never fails.

        Args:
            notice: The message.
        """
        try:
            self._call(lambda conn: show_notice(conn, notice))
        except GameUnavailableError as error:
            logger.debug("Message not shown: %s", error)

    # ---------------------------------------------------------------- rescue

    def read_rescue_contracts(self) -> list[RescueContract]:
        """Read the rescue contracts on offer and accepted.

        Returns:
            The contracts whose stranded kerbal could be named.
        """
        def read(conn: Any) -> list[RescueContract]:
            manager = conn.space_center.contract_manager
            bodies = list(conn.space_center.bodies)
            result = []
            for remote in [*manager.offered_contracts, *manager.active_contracts]:
                if str(remote.type) != RESCUE_CONTRACT_TYPE:
                    continue
                parameters = list(remote.parameters)
                titles = [str(p.title) for p in parameters]
                synopsis = str(remote.synopsis)
                kerbal = next((name for name in map(kerbal_in, [*titles, synopsis]) if name),
                              None)
                if kerbal is None:
                    continue  # recovering a part, not a kerbal
                contract_id = str(getattr(remote, "_object_id", id(remote)))
                self._contracts[contract_id] = remote
                result.append(RescueContract(
                    contract_id=contract_id,
                    title=str(remote.title),
                    status=ContractStatus.from_name(_enum_name(remote.state)),
                    reward=(float(remote.funds_advance) + float(remote.funds_completion)
                            + _total_funds(parameters)),
                    kerbal=kerbal,
                    body=next((b for b in bodies
                               if re.search(rf"\b{re.escape(b)}\b", f"{remote.title} {synopsis}")),
                              None),
                    low_orbit=is_low_orbit(synopsis),
                    picked_up=bool(parameters and parameters[0].completed),
                    advance=float(remote.funds_advance),
                ))
            return result

        return self._call(read)

    def rescue_vessel(self, kerbal: str) -> str | None:
        """Name the vessel a kerbal is in.

        Args:
            kerbal: Full name.

        Returns:
            The vessel's name, or ``None``.
        """
        def read(conn: Any) -> str | None:
            for vessel in conn.space_center.vessels:
                if any(str(member.name) == kerbal for member in vessel.crew):
                    return str(vessel.name)
            return None

        return self._call(read)

    def vessel_orbit(self, vessel: str) -> Orbit | None:
        """Read the orbit of any vessel.

        Args:
            vessel: Its name.

        Returns:
            The orbit, or ``None``.
        """
        def read(conn: Any) -> Orbit | None:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            return None if remote is None else _to_orbit(remote.orbit)

        return self._call(read)

    def crew(self, vessel: str) -> list[str]:
        """Read who is aboard a vessel.

        Args:
            vessel: Its name.

        Returns:
            The names aboard (empty without such a vessel).
        """
        def read(conn: Any) -> list[str]:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            return [] if remote is None else [str(member.name) for member in remote.crew]

        return self._call(read)

    def discard_abandoned_vessel(self, vessel: str) -> DiscardOutcome:
        """Remove an empty vessel from the game, as the tracking station does.

        Only ``SpaceCenter.vessels`` is searched, not the fallbacks of
        ``_find_vessel`` (the target, a kerbal on EVA...): removing a
        vessel cannot be undone, so it must be a plain, unambiguous match.
        kRPC refuses to terminate the active vessel; it is checked first
        anyway, for a clear answer.

        Args:
            vessel: Its name.

        Returns:
            ``DiscardOutcome.DISCARDED`` when ``Vessel.terminate`` was
            called (the game removes it a moment later), else why not.
        """
        def discard(conn: Any) -> DiscardOutcome:
            space_center = conn.space_center
            matches = [v for v in space_center.vessels if str(v.name) == vessel]
            if not matches:
                return DiscardOutcome.NOT_FOUND
            if len(matches) > 1:
                return DiscardOutcome.AMBIGUOUS
            remote, = matches
            # Outside the flight scene no vessel is being flown.
            if (read_scene(conn) is GameScene.FLIGHT
                    and space_center.active_vessel == remote):
                return DiscardOutcome.ACTIVE
            if list(remote.crew):
                return DiscardOutcome.CREWED
            remote.terminate()
            return DiscardOutcome.DISCARDED

        return self._call(discard)

    def relative_state(self, vessel: str) -> RelativeState | None:
        """Where another vessel is and how it moves, from the active vessel.

        Args:
            vessel: Its name.

        Returns:
            Position and velocity differences in the body's non-rotating
            frame, or ``None`` without such a vessel.
        """
        def read(conn: Any) -> RelativeState | None:
            active = conn.space_center.active_vessel
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                return None
            frame = active.orbit.body.non_rotating_reference_frame
            here, there = active.position(frame), remote.position(frame)
            speed_here, speed_there = active.velocity(frame), remote.velocity(frame)
            return RelativeState(
                position=tuple(b - a for a, b in zip(here, there)),
                velocity=tuple(b - a for a, b in zip(speed_here, speed_there)),
            )

        return self._call(read)

    def point_along(self, direction: tuple[float, float, float]) -> None:
        """Point the active vessel along a direction of the non-rotating frame.

        Args:
            direction: The direction.
        """
        def write(conn: Any) -> None:
            vessel = conn.space_center.active_vessel
            autopilot = vessel.auto_pilot
            # Frame first, then target (see ``point``).
            autopilot.reference_frame = vessel.orbit.body.non_rotating_reference_frame
            autopilot.target_direction = tuple(float(c) for c in direction)
            autopilot.engaged = True

        self._call(write)

    def go_eva(self, kerbal: str) -> str:
        """Send a kerbal out on EVA; the game switches to it.

        Args:
            kerbal: Full name.

        Returns:
            The EVA vessel's name.
        """
        def act(conn: Any) -> str:
            for vessel in conn.space_center.vessels:
                for member in vessel.crew:
                    if str(member.name) == kerbal:
                        eva = member.eva()
                        # Kept: once unloaded (far away) the kerbal drops out
                        # of ``SpaceCenter.vessels``.
                        self._vessels_seen[str(eva.name)] = eva
                        return str(eva.name)
            raise GameUnavailableError(f"{kerbal} is in no vessel")

        return self._call(act)

    def eva_state(self, vessel: str) -> EvaState | None:
        """Read the active kerbal on EVA and the part it is heading for.

        Args:
            vessel: The vessel to board.

        Returns:
            The state in the kerbal's frame, or ``None``.
        """
        def read(conn: Any) -> EvaState | None:
            space_center = conn.space_center
            kerbal = space_center.active_vessel
            home = _find_vessel(conn, vessel, self._vessels_seen)
            if kerbal is None or home is None or home == kerbal:
                return None
            seat = _boarding_part(home)
            if seat is None:
                return None
            frame = kerbal.reference_frame
            own = seat.reference_frame
            inertial = home.orbit.body.non_rotating_reference_frame
            low, high = seat.bounding_box(seat.reference_frame)
            # The part's own frame has its y axis along the part: the side
            # is in x and z.
            radius = max(abs(low[0]), abs(high[0]), abs(low[2]), abs(high[2]))
            relative = tuple(a - b for a, b in zip(kerbal.velocity(inertial),
                                                   home.velocity(inertial)))
            return EvaState(
                part_center=tuple(seat.position(frame)),
                part_axis=tuple(seat.direction(frame)),
                part_radius=float(radius),
                velocity=tuple(space_center.transform_direction(relative, inertial, frame)),
                at_hatch=kerbal.control.airlock is not None,
                on_ladder=kerbal.control.ladder is not None,
                part_name=str(seat.name),
                part_x=tuple(space_center.transform_direction((1.0, 0.0, 0.0), own, frame)),
                part_z=tuple(space_center.transform_direction((0.0, 0.0, 1.0), own, frame)),
            )

        return self._call(read)

    def hatch_sighting(self) -> HatchSighting | None:
        """Read which part's hatch the active kerbal is at, and where.

        Returns:
            The part's internal name and the kerbal's position in the
            part's own frame, or ``None`` when not at a hatch.
        """
        def read(conn: Any) -> HatchSighting | None:
            kerbal = conn.space_center.active_vessel
            if kerbal is None:
                return None
            # ``Control.airlock`` is the part whose hatch the kerbal is at
            # (null away from hatches, or for a vessel that is no kerbal).
            part = kerbal.control.airlock
            if part is None:
                return None
            return HatchSighting(part=str(part.name),
                                 position=tuple(kerbal.position(part.reference_frame)))

        return self._call(read)

    def hatch_part(self, vessel: str) -> str | None:
        """Name the part a kerbal boarding the vessel would head for.

        Args:
            vessel: The vessel to board.

        Returns:
            The part's internal name, or ``None`` without a free seat.
        """
        def read(conn: Any) -> str | None:
            home = _find_vessel(conn, vessel, self._vessels_seen)
            seat = None if home is None else _boarding_part(home)
            return None if seat is None else str(seat.name)

        return self._call(read)

    def face_hatch(self, vessel: str, spot: HatchSpot, target: str) -> float | None:
        """Roll the vessel about its nose until its hatch faces a target.

        The geometry is worked out in the vessel's own frame (x right, y
        nose, z belly, so the roof is -z), where the hatch of the boarding
        part and the target are read; the autopilot then gets the nose and
        the roof wanted in the body's non-rotating frame, which does not
        turn with the vessel (``AutoPilot.set_direction_and_up``, roll 0:
        the roof along ``up``).

        Args:
            vessel: The vessel to turn (the active one).
            spot: Where the hatch of its boarding part is.
            target: Name of the vessel the hatch is to face.

        Returns:
            Degrees still to roll, or ``None`` when something is missing.
        """
        def act(conn: Any) -> float | None:
            space_center = conn.space_center
            home = _find_vessel(conn, vessel, self._vessels_seen)
            other = _find_vessel(conn, target, self._vessels_seen)
            if home is None or other is None or home == other:
                return None
            seat = _boarding_part(home)
            if seat is None:
                return None
            frame = home.reference_frame
            outwards = (math.cos(spot.azimuth), 0.0, math.sin(spot.azimuth))
            hatch = tuple(space_center.transform_direction(outwards, seat.reference_frame,
                                                           frame))
            towards = tuple(other.position(frame))
            nose, roof = (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)
            left = abs(math.degrees(facing_angle(nose, hatch, towards)))
            up = roof_facing(nose, roof, hatch, towards)
            inertial = home.orbit.body.non_rotating_reference_frame
            autopilot = home.auto_pilot
            # Frame first, then target (see ``point``).
            autopilot.reference_frame = inertial
            autopilot.set_direction_and_up(
                tuple(space_center.transform_direction(nose, frame, inertial)),
                tuple(space_center.transform_direction(up, frame, inertial)))
            autopilot.engaged = True
            return left

        return self._call(act)

    def set_jetpack(self, on: bool) -> None:
        """Deploy or stow the jetpack of the active kerbal.

        Args:
            on: True to deploy it.
        """
        def write(conn: Any) -> None:
            conn.space_center.active_vessel.control.rcs = bool(on)

        self._call(write)

    def release_ladder(self) -> None:
        """Let the active kerbal go of the ladder it holds, if any."""
        def act(conn: Any) -> None:
            control = conn.space_center.active_vessel.control
            if control.ladder is not None:
                control.release_ladder()

        self._call(act)

    def grab_ladder(self) -> bool:
        """Make the active kerbal take hold of the ladder beside it.

        Returns:
            True when it holds a ladder afterwards.
        """
        def act(conn: Any) -> bool:
            control = conn.space_center.active_vessel.control
            if control.ladder is None:
                try:
                    control.grab_ladder()
                except RECOVERABLE_ERRORS as error:
                    # No ladder within reach: an ordinary answer while the
                    # kerbal searches round the part, unless the link broke.
                    if is_connection_problem(error):
                        raise
                    return False
            return control.ladder is not None

        return bool(self._call(act))

    def set_sas(self, on: bool) -> None:
        """Switch the SAS of the active vessel on (stability assist) or off.

        Args:
            on: True to switch it on.
        """
        def write(conn: Any) -> None:
            control = conn.space_center.active_vessel.control
            control.sas = bool(on)
            if on:
                control.sas_mode = conn.space_center.SASMode.stability_assist

        self._call(write)

    def angular_speed(self) -> float:
        """Read how fast the active vessel turns.

        Returns:
            Its angular speed, in radians per second.
        """
        def read(conn: Any) -> float:
            vessel = conn.space_center.active_vessel
            spin = vessel.angular_velocity(vessel.orbit.body.non_rotating_reference_frame)
            return math.sqrt(sum(float(c) ** 2 for c in spin))

        return float(self._call(read))

    def free_command_seat(self, vessel: str) -> str | None:
        """Make room in the vessel's command pod for a kerbal to board.

        Args:
            vessel: The vessel.

        Returns:
            The pod's title, or ``None``.
        """
        def act(conn: Any) -> str | None:
            home = _find_vessel(conn, vessel, self._vessels_seen)
            if home is None:
                return None
            parts = [p for p in home.parts.all if int(p.crew_capacity) > 0]
            pods = [p for p in parts if _is_command(p)]
            for pod in pods:
                if int(pod.crew_capacity) > len(list(pod.crew)):
                    return str(pod.title)
            for pod in pods:
                elsewhere = next((p for p in parts if not _is_command(p)
                                  and int(p.crew_capacity) > len(list(p.crew))), None)
                if elsewhere is None or not list(pod.crew):
                    continue
                member = list(pod.crew)[0]
                conn.space_center.transfer_crew(member, elsewhere)
                logger.info("%s moves from %s to %s to free a seat by the hatch",
                            member.name, pod.title, elsewhere.title)
                return str(pod.title)
            return None

        return self._call(act)

    def move_to_cabin(self, vessel: str, kerbal: str) -> str | None:
        """Move a crew member into a part that is not a command pod.

        kRPC's ``SpaceCenter.transfer_crew`` moves a crew member between
        two parts of one vessel, as the game's crew transfer does (the
        same call ``free_command_seat`` uses).

        Args:
            vessel: The vessel.
            kerbal: Full name of a crew member on board.

        Returns:
            The title of the part the kerbal is now in, or ``None``.
        """
        def act(conn: Any) -> str | None:
            home = _find_vessel(conn, vessel, self._vessels_seen)
            if home is None:
                return None
            parts = [p for p in home.parts.all if int(p.crew_capacity) > 0]
            where = next((p for p in parts if any(str(m.name) == kerbal for m in p.crew)), None)
            if where is None:
                return None
            if not _is_command(where):
                return str(where.title)
            cabin = next((p for p in parts if not _is_command(p)
                          and int(p.crew_capacity) > len(list(p.crew))), None)
            if cabin is None:
                return None
            member = next(m for m in where.crew if str(m.name) == kerbal)
            conn.space_center.transfer_crew(member, cabin)
            return str(cabin.title)

        return self._call(act)

    def translate(self, right: float, forward: float, up: float) -> None:
        """Set the translation controls of the active vessel.

        Args:
            right: -1 to 1.
            forward: -1 to 1.
            up: -1 to 1.
        """
        def write(conn: Any) -> None:
            control = conn.space_center.active_vessel.control
            control.right = float(right)
            control.forward = float(forward)
            control.up = float(up)

        self._call(write)

    def board(self) -> None:
        """Climb the active kerbal into the part whose hatch it is at."""
        self._call(lambda conn: conn.space_center.active_vessel.control.board())

    # --------------------------------------------------------------- science

    def science_spot(self) -> ScienceSpot | None:
        """Read the situation and biome of the active vessel, for science.

        Returns:
            The spot, or ``None`` outside the flight scene.
        """
        def read(conn: Any) -> ScienceSpot | None:
            if read_scene(conn) is not GameScene.FLIGHT:
                return None
            vessel = conn.space_center.active_vessel
            if vessel is None:
                return None
            body = vessel.orbit.body
            flight = vessel.flight(body.reference_frame)
            altitude = float(flight.mean_altitude)
            depth = float(body.atmosphere_depth) if body.has_atmosphere else 0.0
            situation = science_situation(
                _enum_name(vessel.situation), altitude, depth,
                float(body.flying_high_altitude_threshold),
                float(body.space_high_altitude_threshold))
            # Above the ground, or above the sea where it is closer.
            return ScienceSpot(str(body.name), situation, str(vessel.biome),
                               float(flight.surface_altitude))

        return self._call(read)

    def experiments(self, vessel: str) -> list[ExperimentState]:
        """Read every science experiment of a vessel.

        The key of each one is its position in ``Parts.experiments``,
        which stays the same while the vessel does not change (the
        application reads again right before running one).

        Args:
            vessel: Its name.

        Returns:
            The experiments; empty without such a vessel.
        """
        def read(conn: Any) -> list[ExperimentState]:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                return []
            found = []
            for index, experiment in enumerate(remote.parts.experiments):
                # One experiment the game cannot describe must not hide the
                # others: kRPC threw a NullReferenceException reading
                # ``available`` of one of a kerbal's EVA experiments, under
                # the parachutes (seen in game). It is left out.
                try:
                    found.append(_experiment_state(index, experiment))
                except RECOVERABLE_ERRORS as error:
                    if is_connection_problem(error):
                        raise
                    # The experiments are read twice a second while a
                    # kerbal is out, so the same failure came back about
                    # 25 times in one EVA (seen in game): it is said once
                    # per vessel, and each EVA is a new vessel (a new
                    # remote id), so a later outing says it again.
                    seen = (str(getattr(remote, "_object_id", id(remote))), index)
                    level = logging.DEBUG if seen in self._unreadable_experiments else logging.INFO
                    self._unreadable_experiments.add(seen)
                    logger.log(level, "Experiment %d of %s left out: %s", index, vessel,
                               str(error).splitlines()[0] if str(error) else
                               type(error).__name__)
            return found

        return self._call(read)

    def run_experiment(self, vessel: str, key: str) -> None:
        """Run one experiment of a vessel.

        Args:
            vessel: Its name.
            key: ``ExperimentState.key`` from a reading just made.
        """
        def act(conn: Any) -> None:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                raise GameUnavailableError(f"no vessel named {vessel}")
            remote.parts.experiments[int(key)].run()

        self._call(act)

    def eva_crew(self, vessel: str) -> list[str]:
        """Name the crew of a vessel that may go out (no tourists).

        A rescued kerbal is "unowned" until recovered; it comes after the
        vessel's own crew.

        Args:
            vessel: Its name.

        Returns:
            Full names: crew first, then unowned kerbals, in seat order.
        """
        def read(conn: Any) -> list[str]:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                return []
            members = [(str(m.name), _enum_name(m.type)) for m in remote.crew]
            return ([name for name, kind in members if kind == "crew"]
                    + [name for name, kind in members if kind == "unowned"])

        return self._call(read)

    def close_covers(self, vessel: str, key: str) -> int:
        """Close the doors or cover of an experiment's part, if open.

        Doors and covers are ``ModuleAnimateGeneric``: its ``Toggle``
        event flips them, and its ``animTime`` field tells how far open
        they are (0 closed, 1 open).

        Args:
            vessel: Its name.
            key: ``ExperimentState.key`` of the experiment.

        Returns:
            How many were closed.
        """
        def act(conn: Any) -> int:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                return 0
            part = remote.parts.experiments[int(key)].part
            closed = 0
            for module in part.modules:
                if str(module.name) != "ModuleAnimateGeneric":
                    continue
                opened = next((_field_number(f) for f in module.field_list
                               if str(f.name) == "animTime"), 0.0)
                toggle = next((e for e in module.event_list if str(e.name) == "Toggle"), None)
                if opened > 0.5 and toggle is not None:
                    toggle.trigger()
                    closed += 1
            return closed

        try:
            return int(self._call(act))
        except GameUnavailableError as error:
            logger.warning("Could not close the experiment's doors: %s", error)
            return 0

    def store_experiments(self, vessel: str) -> int:
        """Collect every result into the vessel's experiment storage units.

        Triggers "Collect All" (``CollectAllEvent`` of
        ``ModuleScienceContainer``) on ONE storage unit only. The game
        shows that event on every container, command pods and crew cabins
        too, and each one takes the results from all the others: triggered
        on all of them, the results ended up in the last crew cabin and the
        Experiment Storage Unit showed none (seen in game). A storage unit
        is told apart by holding no crew.

        Args:
            vessel: Its name.

        Returns:
            1 when a storage unit collected, 0 when the vessel has none.
        """
        def act(conn: Any) -> int:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                return 0
            for module in remote.parts.modules_with_name("ModuleScienceContainer"):
                if int(module.part.crew_capacity) > 0:
                    continue
                event = next((e for e in module.event_list
                              if str(e.name) == "CollectAllEvent" and bool(e.visible)), None)
                if event is not None:
                    event.trigger()
                    return 1
            return 0

        return int(self._call(act))

    def kerbal_hold(self) -> KerbalHold | None:
        """Read how the active kerbal on EVA holds on.

        Returns:
            The state, or ``None`` when the active vessel is not a kerbal.
        """
        def read(conn: Any) -> KerbalHold | None:
            if read_scene(conn) is not GameScene.FLIGHT:
                return None
            kerbal = conn.space_center.active_vessel
            if kerbal is None or _enum_name(kerbal.type) != "eva":
                return None
            control = kerbal.control
            return KerbalHold(situation=_enum_name(kerbal.situation),
                              at_hatch=control.airlock is not None,
                              on_ladder=control.ladder is not None)

        return self._call(read)

    def deploy_kerbal_chute(self) -> bool:
        """Open the personal parachute of the active kerbal on EVA.

        The kerbal's parachute module is a kind of stock parachute, so
        kRPC's parachute controls reach it.

        Returns:
            Whether the game took the order.
        """
        def act(conn: Any) -> bool:
            kerbal = conn.space_center.active_vessel
            chutes = list(kerbal.parts.parachutes)
            for chute in chutes:
                chute.deploy()
            if not chutes:
                kerbal.control.parachutes = True
            return True

        try:
            return bool(self._call(act))
        except GameUnavailableError as error:
            logger.warning("The kerbal's parachute did not open: %s", error)
            return False

    def vessel_situation(self, vessel: str) -> str | None:
        """Read the situation of any vessel, a kerbal on EVA included.

        Args:
            vessel: Its name.

        Returns:
            The situation in lower case, or ``None`` when it is gone (a
            kerbal that boarded no longer exists as a vessel).
        """
        def read(conn: Any) -> str | None:
            remote = _find_vessel(conn, vessel, self._vessels_seen)
            if remote is None:
                return None
            try:
                return _enum_name(remote.situation)
            except RECOVERABLE_ERRORS as error:
                if is_connection_problem(error):
                    raise
                return None  # a handle kept from before it boarded

        return self._call(read)

    # ------------------------------------------------------------- plumbing

    def close(self) -> None:
        """Remove the countdown panel, if any, and close the kRPC connection."""
        if self._panel is not None and self._conn is not None:
            self.show_countdown(None)
        self._panel = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001 - closing must never fail
                pass
        self._conn = None
        self._contracts.clear()
        self._decouple_stage.clear()
        self._max_temperatures.clear()
        self._heat = (float("-inf"), 0.0)
        self._chutes = None
        # Remote object ids are only meaningful within a server session.
        self._vessels_seen.clear()

    def _call(self, action: Any) -> Any:
        """Run an action against the game, translating kRPC errors.

        Args:
            action: Callable receiving the kRPC client.

        Returns:
            Whatever the action returns.

        Raises:
            GameUnavailableError: On any kRPC failure.
        """
        if self._conn is None:
            self._conn = connect(self._endpoint, self._client_name)
        try:
            return action(self._conn)
        except RECOVERABLE_ERRORS as error:
            if is_connection_problem(error):
                self.close()
            # kRPC appends the C# stack trace; the first line is enough.
            message = str(error).splitlines()[0] if str(error) else type(error).__name__
            raise GameUnavailableError(message) from error


def _to_orbit(orbit: Any) -> Orbit | None:
    """Turn a remote orbit into Keplerian elements.

    Args:
        orbit: Remote ``Orbit``.

    Returns:
        The orbit, or ``None`` for an escape trajectory.
    """
    eccentricity = float(orbit.eccentricity)
    semi_major_axis = float(orbit.semi_major_axis)
    if eccentricity >= 1.0 or semi_major_axis <= 0:
        return None
    return Orbit(
        mu=float(orbit.body.gravitational_parameter),
        semi_major_axis=semi_major_axis,
        eccentricity=eccentricity,
        inclination=float(orbit.inclination),
        longitude_of_ascending_node=float(orbit.longitude_of_ascending_node),
        argument_of_periapsis=float(orbit.argument_of_periapsis),
        mean_anomaly_at_epoch=float(orbit.mean_anomaly_at_epoch),
        epoch=float(orbit.epoch),
    )


def _field_number(field: Any) -> float:
    """Read a numeric part module field, whatever its exact type.

    Args:
        field: Remote ``PartField``.

    Returns:
        Its value (0 when it cannot be read as a number).
    """
    try:
        return float(field.float_value)
    except RECOVERABLE_ERRORS as error:
        if is_connection_problem(error):
            raise
    try:
        # The string shown in the menu; the game is in Spanish (comma).
        return float(str(field.value).replace(",", "."))
    except ValueError:
        return 0.0


def _experiment_state(index: int, experiment: Any) -> ExperimentState:
    """Turn a remote experiment into a domain value.

    Args:
        index: Its position in ``Parts.experiments`` (its key).
        experiment: Remote ``Experiment``.

    Returns:
        The experiment, with its subject when it is available here.
    """
    available = bool(experiment.available)
    subject = None
    if available:
        # A structure since kRPC 0.8: a named tuple with snake_case fields.
        remote = experiment.science_subject
        if remote is not None:
            subject = ScienceSubject(str(remote.id), str(remote.title), float(remote.science),
                                     float(remote.science_cap))
    has_data = bool(experiment.has_data)
    data_value = (sum(float(d.science_value) for d in experiment.data) if has_data else 0.0)
    return ExperimentState(key=str(index), name=str(experiment.name), title=str(experiment.title),
                           available=available, has_data=has_data,
                           inoperable=bool(experiment.inoperable), subject=subject,
                           data_value=data_value)


def _is_command(part: Any) -> bool:
    """Whether a part is a crewed command pod (it has a hatch).

    Args:
        part: Remote part.

    Returns:
        True for a part with crew seats and a command module.
    """
    if int(part.crew_capacity) <= 0:
        return False
    return any(str(module.name) == "ModuleCommand" for module in part.modules)


def _boarding_part(vessel: Any) -> Any:
    """The part a kerbal boarding a vessel heads for.

    ``Part.available_seats`` read 0 for a Mk1 crew cabin with one of its
    two seats free (seen in game), so the seats are counted instead. A
    command pod comes first: it surely has a hatch.

    Args:
        vessel: Remote vessel (loaded).

    Returns:
        The remote part, or ``None`` when no part has a free seat.
    """
    free = [p for p in vessel.parts.all if int(p.crew_capacity) > len(list(p.crew))]
    return next((p for p in free if _is_command(p)), free[0] if free else None)


def _find_vessel(conn: Any, name: str, seen: dict[str, Any] | None = None) -> Any:
    """Find a vessel of the game by name.

    ``SpaceCenter.vessels`` leaves out a kerbal on EVA (seen in game, both
    beyond the 2.3 km physics range and 27 m away), though the vessel
    still exists and can be read. So vessels the adapter got hold of
    earlier (``seen``: the kerbal sent out on EVA), the targeted one, the
    active one and a kerbal of the roster by that name are looked at too.

    Args:
        conn: kRPC client.
        name: Its name.
        seen: Remote vessels kept by name.

    Returns:
        The remote vessel, or ``None``.
    """
    space_center = conn.space_center
    found = next((v for v in space_center.vessels if str(v.name) == name), None)
    if found is not None:
        return found
    if seen is not None and name in seen:
        return seen[name]
    for extra in (space_center.target_vessel, space_center.active_vessel):
        if extra is not None and str(extra.name) == name:
            return extra
    # A kerbal on EVA was left out of ``SpaceCenter.vessels`` even loaded,
    # 27 m from the craft (seen in game); the roster still leads to it,
    # through the part that is the kerbal itself.
    kerbal = space_center.get_kerbal(name)
    part = kerbal.part if kerbal is not None else None
    if part is not None and str(part.vessel.name) == name:
        return part.vessel
    return None
