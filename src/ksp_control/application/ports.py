"""Driven ports: the interfaces the use cases need from the outside world.

The use cases only know these abstract classes. Concrete adapters (kRPC,
SQLite, the simulator, in-memory fakes for tests) implement them and are
plugged in by an entrypoint, so the core never imports an infrastructure
library.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from ksp_control.domain.constellation import Body, Orbit
from ksp_control.domain.contract_offers import OfferedContract
from ksp_control.domain.flight_turn import TurnEntry, TurnState
from ksp_control.domain.model import GameScene, GameSnapshot, LedgerEvent, ResourceSample
from ksp_control.domain.part_tests import EditorState, FlightState, TestContract
from ksp_control.domain.recovery import VesselReport
from ksp_control.domain.rescue import HatchSpot, RescueContract
from ksp_control.domain.satellite import BodyRotation, PlannedBurn, SatelliteContract, SolarState
from ksp_control.domain.science import ExperimentState, ScienceSpot
from ksp_control.domain.tourism import (
    ContractStatus,
    EngineState,
    FlightTelemetry,
    GameAlarm,
    Kerbal,
    Propulsion,
    TourismContract,
)


class GameUnavailableError(RuntimeError):
    """The game cannot be read right now.

    Raised by telemetry adapters when KSP is not running, the kRPC server is
    stopped, a scene is loading, or the save is not a career game. It is an
    expected, recoverable situation: callers should wait and retry.
    """


class GameTelemetryPort(ABC):
    """Reads the current economic state of the game."""

    @abstractmethod
    def read_snapshot(self) -> GameSnapshot:
        """Take a consistent reading of balances, scene and contracts.

        Returns:
            The current game snapshot.

        Raises:
            GameUnavailableError: When the game cannot be read at the moment.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the adapter."""


class EconomyRepositoryPort(ABC):
    """Persists the balance history and the ledger events.

    Implementations must be safe to call from several threads, because the
    polling loop writes while the web server reads.
    """

    @abstractmethod
    def add_sample(self, sample: ResourceSample) -> None:
        """Store one point of the balance history.

        Args:
            sample: The point to store.
        """

    @abstractmethod
    def last_sample(self) -> ResourceSample | None:
        """Return the most recent stored point.

        Returns:
            The newest sample, or ``None`` when the history is empty.
        """

    @abstractmethod
    def first_sample(self) -> ResourceSample | None:
        """Return the oldest stored point (when tracking started).

        Returns:
            The oldest sample, or ``None`` when the history is empty.
        """

    @abstractmethod
    def list_samples(self, since: datetime | None = None, limit: int = 5000) -> list[ResourceSample]:
        """Return the balance history in chronological order.

        Args:
            since: Only return samples taken at or after this time.
            limit: Maximum number of samples; the most recent ones are kept.

        Returns:
            Samples ordered from oldest to newest.
        """

    @abstractmethod
    def add_events(self, events: list[LedgerEvent]) -> None:
        """Store ledger events.

        Args:
            events: Events to append to the ledger.
        """

    @abstractmethod
    def paid_objectives(self) -> set[tuple[str, int]]:
        """Return the contract objectives known to be paid already.

        Returns:
            ``(contract key, objective index)`` pairs.
        """

    @abstractmethod
    def add_paid_objectives(self, objectives: set[tuple[str, int]], ut: float) -> None:
        """Remember contract objectives that have been paid.

        Args:
            objectives: ``(contract key, objective index)`` pairs.
            ut: Game time of the payment.
        """

    @abstractmethod
    def forget_contract_objectives(self, contract_key: str, ut: float) -> None:
        """Drop the paid objectives of a contract that is finished.

        They are only set aside, with the game time, so that going back to
        before that time (``rollback``) brings them back.

        Args:
            contract_key: Key of the contract.
            ut: Game time the contract finished.
        """

    @abstractmethod
    def rollback(self, ut: float) -> tuple[int, int]:
        """Undo everything recorded after a game time.

        Called when the game goes back in time (a flight reverted, an older
        save loaded): what happened later did not happen any more.
        Samples, events and paid objectives later than ``ut`` are deleted;
        objectives set aside later than ``ut`` come back.

        Args:
            ut: Game time to go back to.

        Returns:
            How many samples and how many events were deleted.
        """

    @abstractmethod
    def list_events(self, limit: int | None = None) -> list[LedgerEvent]:
        """Return ledger events, newest first.

        Args:
            limit: Maximum number of events, or ``None`` for all of them.

        Returns:
            Events ordered from newest to oldest.
        """


class FleetPort(ABC):
    """Lists the vessels of the save and recovers them."""

    @abstractmethod
    def scene(self) -> GameScene:
        """Return the scene the game is in.

        Returns:
            The current scene.

        Raises:
            GameUnavailableError: When the game cannot be reached.
        """

    @abstractmethod
    def funds(self) -> float:
        """Return the current funds balance.

        Returns:
            Funds.

        Raises:
            GameUnavailableError: When the game cannot be reached.
        """

    @abstractmethod
    def list_vessels(self) -> list[VesselReport]:
        """Read every vessel of the save with what is needed to value it.

        Returns:
            One report per vessel.

        Raises:
            GameUnavailableError: When the game cannot be reached or the
                current scene does not give access to the vessels.
        """

    @abstractmethod
    def vessel_exists(self, vessel_id: str) -> bool:
        """Tell whether a vessel listed earlier is still in the game.

        Args:
            vessel_id: Identifier from ``list_vessels``.

        Returns:
            False once the vessel has been recovered or destroyed.
        """

    @abstractmethod
    def recover(self, vessel_id: str) -> None:
        """Ask the game to recover a vessel (returns without waiting).

        Args:
            vessel_id: Identifier from ``list_vessels``.

        Raises:
            GameUnavailableError: When the game refuses or cannot be reached.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the adapter."""


class HatchBookPort(ABC):
    """Remembers where the hatch of each kind of part is.

    kRPC tells whether a kerbal is at a hatch, never where the hatch is,
    so the rescue learns it by watching kerbals at hatches and keeps it
    here for the next flights.
    """

    @abstractmethod
    def spot(self, part: str) -> HatchSpot | None:
        """Read where the hatch of a kind of part is.

        Args:
            part: The part's internal name (e.g. "mk1pod.v2").

        Returns:
            The spot, or ``None`` when it was never seen.
        """

    @abstractmethod
    def remember(self, part: str, spot: HatchSpot) -> None:
        """Keep where the hatch of a kind of part is; never fails.

        Args:
            part: The part's internal name.
            spot: Where the game counted a kerbal at its hatch.
        """


class ScienceSpotsPort(ABC):
    """Remembers the spots where a kerbal already stepped out for science.

    A kerbal's experiments can only be read outside, so each spot is tried
    once by going out; kept here, a spot is not tried again in later runs.
    """

    @abstractmethod
    def done(self) -> set[str]:
        """Read the spots already tried.

        Returns:
            Their keys (``domain.science.spot_key``).
        """

    @abstractmethod
    def remember(self, keys: set[str]) -> None:
        """Add spots to the ones already tried; never fails.

        Args:
            keys: Their keys.
        """


class VesselDesignsPort(ABC):
    """Remembers the craft design renamed vessels were launched from.

    A script that renames the vessels it launches ("Cruise John Doe")
    records the craft ("Passatgers v1.3"), so the economy monitor can add
    up every flight of the same design.
    """

    @abstractmethod
    def designs(self) -> dict[str, str]:
        """Read every known vessel and its design.

        Returns:
            Vessel name -> craft design (empty when nothing is known).
        """

    @abstractmethod
    def record(self, vessel: str, design: str) -> None:
        """Remember the design of a vessel; never fails.

        Args:
            vessel: Vessel name.
            design: Craft it was launched from.
        """


class NoticeLevel(Enum):
    """What a message means to the player; adapters pick the colour."""

    SUCCESS = "success"  # something was achieved (green)
    ACTION = "action"    # the player has to do something now (yellow)
    INFO = "info"        # for information (white)
    WARNING = "warning"  # a problem (orange)
    ERROR = "error"      # something is missing or wrong (red)


class NoticePlacement(Enum):
    """Where a message is shown."""

    BANNER = "banner"  # large, centred: needs attention now
    SIDE = "side"      # small, at the side of the screen: background info


@dataclass(frozen=True)
class Notice:
    """A message for the player.

    Attributes:
        text: The message.
        level: Its meaning.
        placement: Where to show it.
        duration: Seconds on screen.
    """

    text: str
    level: NoticeLevel = NoticeLevel.INFO
    placement: NoticePlacement = NoticePlacement.SIDE
    duration: float = 6.0


class PartTestGamePort(ABC):
    """What the part test assistant needs from the game."""

    @abstractmethod
    def read_test_contracts(self) -> list[TestContract]:
        """Read the active part test contracts and their live progress.

        Returns:
            The contracts; empty outside a career game.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def contract_state(self, contract_id: str) -> str | None:
        """Tell what happened to a contract that is no longer active.

        Args:
            contract_id: Identifier from ``read_test_contracts``.

        Returns:
            ``"completed"``, ``"failed"``, ``"cancelled"``... or ``None``
            when unknown.
        """

    @abstractmethod
    def read_flight(self) -> FlightState | None:
        """Read the active vessel.

        Returns:
            Its state, or ``None`` outside the flight scene.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def read_editor(self) -> EditorState | None:
        """Read the craft being designed.

        Returns:
            The craft, or ``None`` outside the VAB and the SPH.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def set_throttle(self, value: float) -> None:
        """Set the active vessel's main throttle.

        Args:
            value: Between 0 and 1.
        """

    @abstractmethod
    def run_test(self, part_title: str) -> bool:
        """Press "Run Test" on a part of the active vessel.

        Args:
            part_title: Title of the part.

        Returns:
            True when a part offered the action and it was triggered.
        """

    @abstractmethod
    def show(self, notice: Notice) -> None:
        """Show a message on the game screen.

        Args:
            notice: The message.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the adapter."""


class TourismGamePort(ABC):
    """What the tourism campaign needs from the game.

    Covers the space center side (funds, contracts, roster, launching) and
    the flight side (telemetry and the controls a suborbital hop or a
    flight to orbit and back needs, maneuver nodes included). Recovering
    vessels goes through ``FleetPort``.
    """

    # ---------------------------------------------------------- space center

    @abstractmethod
    def funds(self) -> float:
        """Return the current funds balance.

        Returns:
            Funds.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def science(self) -> float:
        """Return the current science points.

        Returns:
            Science.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def read_tourism_contracts(self) -> list[TourismContract]:
        """Read the tourism contracts on offer and accepted.

        Returns:
            The contracts, with their tourists matched to the roster.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def accept_contract(self, contract_id: str) -> None:
        """Accept an offered contract (returns without checking).

        Args:
            contract_id: Identifier from ``read_tourism_contracts``.

        Raises:
            GameUnavailableError: When the game refuses or cannot be reached.
        """

    @abstractmethod
    def read_offers(self) -> list[OfferedContract]:
        """Read every contract on offer, of any type.

        Returns:
            The offers; a contract to move a vessel already in space
            names that vessel (``OfferedContract.moves``).

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def read_alarms(self) -> list[GameAlarm]:
        """Read the alarms of the game's alarm clock.

        Returns:
            Every alarm, with the game seconds until it goes off.
        """

    @abstractmethod
    def vessel_names(self) -> list[str]:
        """List every vessel of the game.

        Returns:
            Their names.
        """

    @abstractmethod
    def decline_contract(self, contract_id: str) -> None:
        """Decline an offered contract (it costs reputation).

        Args:
            contract_id: Identifier from ``read_offers``.

        Raises:
            GameUnavailableError: When the game refuses or cannot be reached.
        """

    @abstractmethod
    def contract_status(self, contract_id: str) -> ContractStatus:
        """Read the status of a contract seen earlier.

        Args:
            contract_id: Identifier from ``read_tourism_contracts``.

        Returns:
            Its current status.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def roster(self) -> list[Kerbal]:
        """Read the astronaut roster.

        Returns:
            Every kerbal, hired or not.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def launch(self, craft: str, crew: list[str], name: str | None = None) -> str:
        """Launch a VAB craft from the launch pad with the given crew.

        Blocks until the flight scene is loaded and the vessel is on the pad.

        Args:
            craft: Craft name as shown in the VAB.
            crew: Kerbals to board, in seat order (the pilot first).
            name: Name to give the vessel on the pad, before anything
                separates from it; ``None`` keeps the craft's name.

        Returns:
            The name of the launched vessel.

        Raises:
            GameUnavailableError: When the game refuses the launch.
        """

    @abstractmethod
    def read_crew(self) -> tuple[int, list[str]]:
        """Read who is on board the active vessel and how many fit.

        Returns:
            The crew capacity (pilot seat included) and the names of the
            kerbals on board.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    # ---------------------------------------------------------------- flight

    @abstractmethod
    def read_flight(self) -> FlightTelemetry | None:
        """Read the active vessel.

        Returns:
            Its telemetry, or ``None`` when there is no active vessel (the
            game left the flight scene or the vessel was destroyed).

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def read_engines(self) -> list[EngineState]:
        """Read the engines of the active vessel.

        Returns:
            One entry per engine.
        """

    @abstractmethod
    def parachutes_safe(self) -> bool:
        """Tell whether the game rates a parachute safe to open now.

        Returns:
            True when at least one parachute of the vessel is safe.
        """

    @abstractmethod
    def parachutes_open(self) -> bool:
        """Tell whether a parachute of the vessel has opened.

        Returns:
            True when at least one is semi-deployed or deployed.
        """

    @abstractmethod
    def has_control(self) -> bool:
        """Tell whether the active vessel can be controlled.

        Returns:
            False when no pilot or probe core is in command.
        """

    @abstractmethod
    def stage(self) -> None:
        """Activate the next stage (like pressing space)."""

    @abstractmethod
    def set_throttle(self, value: float) -> None:
        """Set the main throttle.

        Args:
            value: Between 0 and 1.
        """

    @abstractmethod
    def point(self, pitch: float, heading: float) -> None:
        """Hold a pitch and heading with the autopilot.

        Args:
            pitch: Degrees above the horizon.
            heading: Compass degrees.
        """

    @abstractmethod
    def hold_retrograde(self) -> None:
        """Point the nose against the surface velocity (heat shield first)."""

    @abstractmethod
    def set_rcs(self, on: bool) -> None:
        """Switch the reaction control system (RCS) on or off.

        Args:
            on: True to let the autopilot use the RCS thrusters.
        """

    @abstractmethod
    def release_controls(self) -> None:
        """Disengage the autopilot and leave the throttle at zero."""

    @abstractmethod
    def deploy_landing_gear(self) -> int:
        """Lower the landing legs and retractable wheels of the vessel.

        Returns:
            How many parts were lowered; 0 when the vessel has none (or
            only fixed ones, which need nothing).
        """

    @abstractmethod
    def deploy_solar_panels(self) -> int:
        """Deploy the solar panels of the active vessel that are retracted.

        Returns:
            How many panels this call deployed (0 when all were out
            already, or when it has none).
        """

    @abstractmethod
    def retract_solar_panels(self) -> tuple[int, int]:
        """Fold back the deployed solar panels of the active vessel.

        Returns:
            How many panels are folding back, and how many stay out
            because they cannot be retracted.
        """

    @abstractmethod
    def warp_to(self, ut: float) -> None:
        """Time warp until a universal time (blocks).

        Args:
            ut: Universal time to reach.
        """

    @abstractmethod
    def set_physics_warp(self, factor: int) -> None:
        """Set the physics warp factor.

        Args:
            factor: 0 (normal speed) to 3 (4x).
        """

    # ------------------------------------------------------------- orbital

    @abstractmethod
    def read_propulsion(self) -> Propulsion:
        """Read what the active vessel can still do with its engines.

        Blocks while the game brings its delta-v figures up to date.

        Returns:
            Thrust, specific impulse, mass and delta-v left.
        """

    @abstractmethod
    def add_node(self, ut: float, prograde: float) -> None:
        """Plan a maneuver node, replacing any other one.

        Args:
            ut: Universal time of the burn.
            prograde: Delta-v along the velocity, in m/s (negative:
                retrograde).
        """

    @abstractmethod
    def node_remaining_dv(self) -> float | None:
        """Read the delta-v still to burn for the maneuver node.

        Returns:
            The remaining delta-v, in m/s, or ``None`` without a node. It
            grows again if the burn goes past the node.
        """

    @abstractmethod
    def aim_at_node(self) -> None:
        """Point the vessel along the burn of the maneuver node."""

    @abstractmethod
    def remove_nodes(self) -> None:
        """Delete every maneuver node of the active vessel."""

    @abstractmethod
    def pointing_error(self) -> float:
        """Angle between where the autopilot aims and where the nose points.

        Returns:
            Degrees.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the adapter."""


class Direction(Enum):
    """Where the autopilot points, relative to the orbit of the vessel."""

    PROGRADE = "prograde"
    RETROGRADE = "retrograde"
    NORMAL = "normal"


@dataclass(frozen=True)
class VesselOrbit:
    """Where a vessel is and how it orbits.

    Attributes:
        name: Vessel name.
        body: Name of the body it orbits.
        situation: KSP situation (``orbiting``, ``escaping``,
            ``sub_orbital``, ``landed``...).
        ut: Universal time of the reading, in seconds.
        periapsis: Periapsis altitude, in metres.
        apoapsis: Apoapsis altitude, in metres; ``math.inf`` on an escape
            trajectory.
        semi_major_axis: In metres (negative on an escape trajectory).
        period: Seconds per lap; ``math.inf`` on an escape trajectory.
        radius: Distance from the centre of the body now, in metres.
        speed: Orbital speed now, in m/s.
        time_to_periapsis: Seconds to the next periapsis.
        time_to_apoapsis: Seconds to the next apoapsis (``math.inf`` on an
            escape trajectory).
        elements: The Keplerian elements of a closed orbit, to predict
            positions; ``None`` on an escape trajectory.
    """

    name: str
    body: str
    situation: str
    ut: float
    periapsis: float
    apoapsis: float
    semi_major_axis: float
    period: float
    radius: float
    speed: float
    time_to_periapsis: float
    time_to_apoapsis: float
    elements: Orbit | None

    @property
    def closed(self) -> bool:
        """Whether the vessel is on an elliptical orbit (not escaping).

        Returns:
            True when it has elements and a finite apoapsis.
        """
        return self.elements is not None and math.isfinite(self.apoapsis)


class ConstellationGamePort(ABC):
    """What the relay constellation deployment needs from the game.

    Vessels are named by their (unique) names, since the deployment names
    every probe and the carrier itself. Commands (throttle, autopilot,
    engines) act on the active vessel; readings of orbits work for any
    vessel, loaded or not, and in any scene.
    """

    @abstractmethod
    def scene(self) -> GameScene:
        """Read the current game scene.

        Returns:
            The scene; ``UNKNOWN`` while a building is open in the space
            center or the game is loading.
        """

    @abstractmethod
    def ut(self) -> float:
        """Read the universal time.

        Returns:
            Seconds since the start of the game.
        """

    @abstractmethod
    def body(self, name: str) -> Body:
        """Read a celestial body.

        Args:
            name: Internal name of the body (``Mun``).

        Returns:
            Its figures.

        Raises:
            KeyError: When there is no such body.
        """

    @abstractmethod
    def active_vessel(self) -> str | None:
        """Name the vessel the player flies.

        Returns:
            Its name, or ``None`` outside the flight scene.
        """

    @abstractmethod
    def vessel_names(self) -> list[str]:
        """List every vessel of the game.

        Returns:
            Their names.
        """

    @abstractmethod
    def orbit(self, vessel: str) -> VesselOrbit | None:
        """Read the orbit of a vessel.

        Args:
            vessel: Its name.

        Returns:
            The orbit, or ``None`` when the vessel does not exist (any
            more).
        """

    @abstractmethod
    def period(self) -> float:
        """Read the orbital period of the active vessel, quickly.

        Called many times per second while a period is trimmed, so the
        adapter should make it cheap (a stream).

        Returns:
            Seconds per lap (``math.inf`` on an escape trajectory).
        """

    @abstractmethod
    def mounted_probes(self) -> int:
        """Count the relay probes still attached to the active vessel.

        A probe is a piece that a decoupler or a docking port would set
        free, with exactly one probe core on it.

        Returns:
            How many there are.
        """

    @abstractmethod
    def release_probe(self, name: str) -> bool:
        """Set one probe free from the active vessel and get it ready.

        The new vessel gets the name, the relay type, its probe core as the
        control point, and its antennas deployed (its solar panels stay
        retracted until it has lined up). The active vessel stays the
        carrier.

        Args:
            name: Name to give it.

        Returns:
            False when no probe is left to release.
        """

    @abstractmethod
    def rename(self, vessel: str, new_name: str) -> None:
        """Rename a vessel.

        Args:
            vessel: Its current name.
            new_name: Its new name.
        """

    @abstractmethod
    def switch_to(self, vessel: str) -> None:
        """Make a vessel the active one, from any scene.

        Blocks until the flight scene shows it, loaded and ready.

        Args:
            vessel: Its name.

        Raises:
            GameUnavailableError: When the game does not switch.
        """

    @abstractmethod
    def has_control(self) -> bool:
        """Tell whether the active vessel can be commanded.

        Returns:
            False without a pilot or a working (powered) probe core.
        """

    @abstractmethod
    def prepare_engines(self) -> int:
        """Ignite every engine of the active vessel that is still off.

        A probe set free by a decoupler has never been staged, so its
        engines would not respond to the throttle.

        Returns:
            How many engines are on and have fuel.
        """

    @abstractmethod
    def deploy_solar_panels(self) -> int:
        """Deploy the solar panels of the active vessel that are retracted.

        Returns:
            How many panels this call deployed (0 when all were out
            already, or when it has none).
        """

    @abstractmethod
    def deploy_carrier_solar_panels(self) -> int:
        """Deploy the active carrier's own solar panels, not its probes'.

        The panels of the probes still mounted stay folded until each
        probe has lined up (see ``deploy_solar_panels``).

        Returns:
            How many panels this call deployed.
        """

    @abstractmethod
    def propulsion(self) -> Propulsion:
        """Read what the active vessel can still do with its engines.

        Returns:
            Thrust, vacuum specific impulse, mass and vacuum delta-v.
        """

    @abstractmethod
    def point(self, direction: Direction) -> None:
        """Hold a direction of the orbit with the autopilot.

        Args:
            direction: Where to point.
        """

    @abstractmethod
    def relative_positions(self, origin: str, others: list[str]) -> dict[str, tuple[float, float]]:
        """Where other vessels are, seen along the orbit of one vessel.

        Measured in the same frame ``point_between`` aims in, so a side
        found here is the side the autopilot turns to.

        Args:
            origin: The vessel the positions are measured from.
            others: The vessels to locate.

        Returns:
            For each one found: its offset along the velocity of
            ``origin`` and along its orbit normal, in metres.
        """

    @abstractmethod
    def point_between(self, prograde: float, normal: float) -> None:
        """Hold a direction mixing prograde and normal, with the autopilot.

        Args:
            prograde: Component along the velocity (negative: retrograde).
            normal: Component along the orbit normal (negative: anti-normal).
        """

    @abstractmethod
    def pointing_error(self) -> float:
        """Angle between where the autopilot aims and where the nose points.

        Returns:
            Degrees.
        """

    @abstractmethod
    def set_throttle(self, value: float) -> None:
        """Set the main throttle of the active vessel.

        Args:
            value: Between 0 and 1.
        """

    @abstractmethod
    def release_controls(self) -> None:
        """Disengage the autopilot and leave the throttle at zero."""

    @abstractmethod
    def warp_to(self, ut: float) -> None:
        """Time warp until a universal time (blocks).

        Args:
            ut: Universal time to reach.
        """

    @abstractmethod
    def set_alarm(self, ut: float, vessel: str, title: str, description: str) -> None:
        """Create a game alarm (stock alarm clock) linked to a vessel.

        When it goes off the game pauses, plays the alarm sound and shows
        the message, so a player who is not watching does not miss it.

        Args:
            ut: Universal time when it goes off.
            vessel: Vessel it belongs to (the alarm offers to jump to it).
            title: Its title.
            description: What it is about.
        """

    @abstractmethod
    def remove_alarms(self, title_prefix: str) -> int:
        """Delete the game alarms whose titles start with a text.

        Args:
            title_prefix: Start of the titles.

        Returns:
            How many were deleted.
        """

    @abstractmethod
    def paused(self) -> bool:
        """Tell whether the game is paused (an alarm pauses it).

        Returns:
            True while paused.
        """

    @abstractmethod
    def show(self, notice: Notice) -> None:
        """Show a message on the game screen (never fails).

        Args:
            notice: The message.
        """

    @abstractmethod
    def comms_power(self, vessel: str) -> float:
        """Read the combined antenna power of a vessel.

        Two vessels reach each other up to ``sqrt(P1 * P2)`` metres.

        Args:
            vessel: Its name.

        Returns:
            The power, in metres; 0 when unknown.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the adapter."""


@dataclass(frozen=True)
class RelativeState:
    """Where another vessel is, and how it moves, seen from the active vessel.

    Attributes:
        position: Its position minus the active vessel's, in metres, in an
            inertial frame centred on the body (axes fixed in space).
        velocity: Its velocity minus the active vessel's, in m/s, in the
            same frame.
    """

    position: tuple[float, float, float]
    velocity: tuple[float, float, float]


@dataclass(frozen=True)
class EvaState:
    """A kerbal on EVA and the part it is heading for, in the kerbal's frame.

    Attributes:
        part_center: Position of the part with a free seat, relative to the
            kerbal, in metres.
        part_axis: Unit vector along that part's axis.
        part_radius: Distance from the part's axis to its side, in metres
            (its widest: a pod narrows towards its top).
        velocity: The kerbal's velocity relative to the vessel it boards,
            in m/s.
        at_hatch: Whether the game reports the kerbal at a hatch it can
            board through.
        on_ladder: Whether the kerbal holds a ladder or a handhold. Floating
            by a hatch, the game offered only to grab it, not to board (seen
            in game): the kerbal boards once it holds on.
        part_name: The part's internal name (e.g. "mk1pod.v2"), to look
            its hatch up; empty when unknown.
        part_x: The part's own x axis, in the kerbal's frame; with
            ``part_z`` it places a known hatch round ``part_axis``.
            ``None`` when unknown.
        part_z: The part's own z axis, in the kerbal's frame.
    """

    part_center: tuple[float, float, float]
    part_axis: tuple[float, float, float]
    part_radius: float
    velocity: tuple[float, float, float]
    at_hatch: bool
    on_ladder: bool = False
    part_name: str = ""
    part_x: tuple[float, float, float] | None = None
    part_z: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class HatchSighting:
    """A kerbal on EVA seen at the hatch of a part, of any vessel.

    Attributes:
        part: The part's internal name (e.g. "mk1pod.v2").
        position: The kerbal's position in the part's own frame (y along
            the part), in metres.
    """

    part: str
    position: tuple[float, float, float]


class DiscardOutcome(Enum):
    """What came of asking the game to discard an abandoned vessel.

    Discarding (KSP's "terminate" in the tracking station) removes the
    vessel for good, so the port refuses whenever the name does not lead
    to exactly one empty vessel that is not being flown.
    """

    DISCARDED = "discarded"
    NOT_FOUND = "no vessel by that name"
    AMBIGUOUS = "several vessels share that name"
    CREWED = "someone is still aboard"
    ACTIVE = "it is the vessel being flown"


class RescuePort(ABC):
    """What a tourist flight needs from the game to rescue a stranded kerbal.

    Rescue contracts and the stranded vessels, the launch window (the
    body's rotation and a countdown with time warp), maneuver nodes with
    all three components, the relative motion of the pod, and a kerbal on
    EVA: its jetpack, the hatches and boarding. Commands act on the active
    vessel, which during the EVA is the kerbal.
    """

    @abstractmethod
    def read_rescue_contracts(self) -> list[RescueContract]:
        """Read the rescue contracts on offer and accepted.

        Returns:
            The contracts whose stranded kerbal could be named.
        """

    @abstractmethod
    def rescue_vessel(self, kerbal: str) -> str | None:
        """Name the vessel a kerbal is in.

        Args:
            kerbal: Full name.

        Returns:
            The vessel's name, or ``None`` when no vessel holds the kerbal
            (the pod appears when the contract is accepted).
        """

    @abstractmethod
    def vessel_orbit(self, vessel: str) -> Orbit | None:
        """Read the orbit of any vessel, loaded or not.

        Args:
            vessel: Its name.

        Returns:
            The orbit, or ``None`` when there is no such vessel or it is not
            on a closed orbit.
        """

    @abstractmethod
    def crew(self, vessel: str) -> list[str]:
        """Read who is aboard a vessel.

        Args:
            vessel: Its name.

        Returns:
            The names of the kerbals aboard (empty when there is no such
            vessel).
        """

    @abstractmethod
    def discard_abandoned_vessel(self, vessel: str) -> DiscardOutcome:
        """Remove an empty vessel from the game, as the tracking station does.

        Meant for the pod a rescue leaves behind once its contract is
        completed. Nothing is recovered (no funds, no science). The game
        is only asked to remove it when exactly one vessel has that name,
        nobody is aboard and it is not the vessel being flown.

        Args:
            vessel: Its name.

        Returns:
            ``DiscardOutcome.DISCARDED`` when the game was asked to remove
            it (it does so a moment later), else why it was left alone.
        """

    @abstractmethod
    def ut(self) -> float:
        """Read the universal time.

        Returns:
            Seconds since the start of the game.
        """

    @abstractmethod
    def body_rotation(self, body: str) -> BodyRotation:
        """Read how a body turns now (works in any scene).

        Args:
            body: Its name.

        Returns:
            Its rotation, radius and gravitational parameter.
        """

    @abstractmethod
    def launch_site(self) -> tuple[float, float]:
        """Read where the active vessel stands.

        Returns:
            Its latitude and longitude, in degrees.
        """

    @abstractmethod
    def max_rails_warp(self) -> int:
        """Highest time warp factor the game allows right now.

        Returns:
            An index into ``RAILS_WARP_RATES``.
        """

    @abstractmethod
    def set_rails_warp(self, factor: int) -> None:
        """Set the time warp factor (returns at once).

        Args:
            factor: An index into ``RAILS_WARP_RATES`` (0: normal time).
        """

    @abstractmethod
    def show_countdown(self, text: str | None) -> None:
        """Show a line on a panel of the game screen (never fails).

        Args:
            text: The line, or ``None`` to remove the panel.
        """

    @abstractmethod
    def orbit_elements(self) -> Orbit | None:
        """Read the orbit of the active vessel.

        Returns:
            The orbit, or ``None`` when it is not closed.
        """

    @abstractmethod
    def add_maneuver(self, burn: PlannedBurn) -> None:
        """Add a maneuver node after the existing ones.

        Args:
            burn: When and what to burn.
        """

    @abstractmethod
    def read_propulsion(self) -> Propulsion:
        """Read what the active vessel can still do with its engines.

        Returns:
            Thrust, vacuum specific impulse, mass and vacuum delta-v.
        """

    @abstractmethod
    def relative_state(self, vessel: str) -> RelativeState | None:
        """Where another vessel is and how it moves, from the active vessel.

        Args:
            vessel: Its name.

        Returns:
            The relative state, or ``None`` when there is no such vessel.
        """

    @abstractmethod
    def point_along(self, direction: tuple[float, float, float]) -> None:
        """Point the active vessel along a direction, with the autopilot.

        Args:
            direction: In the inertial frame of ``RelativeState``.
        """

    @abstractmethod
    def set_throttle(self, value: float) -> None:
        """Set the main throttle of the active vessel.

        Args:
            value: Between 0 and 1.
        """

    @abstractmethod
    def pointing_error(self) -> float:
        """Angle between where the autopilot aims and where the nose points.

        Returns:
            Degrees.
        """

    @abstractmethod
    def release_controls(self) -> None:
        """Disengage the autopilot and leave the throttle at zero."""

    @abstractmethod
    def go_eva(self, kerbal: str) -> str:
        """Send a kerbal out of its vessel on EVA; the game switches to it.

        Args:
            kerbal: Full name.

        Returns:
            The name of the EVA vessel (the kerbal).

        Raises:
            GameUnavailableError: When the game refuses (no free hatch...).
        """

    @abstractmethod
    def eva_state(self, vessel: str) -> EvaState | None:
        """Read the active kerbal on EVA and the vessel it is to board.

        Args:
            vessel: The vessel to board.

        Returns:
            The state, or ``None`` when the active vessel is not a kerbal on
            EVA or the vessel has no free seat.
        """

    @abstractmethod
    def hatch_sighting(self) -> HatchSighting | None:
        """Read which part's hatch the active kerbal on EVA is at, and where.

        Returns:
            The sighting, or ``None`` when the active vessel is not a
            kerbal at a hatch.
        """

    @abstractmethod
    def hatch_part(self, vessel: str) -> str | None:
        """Name the part a kerbal boarding the vessel would head for.

        The same part ``eva_state`` describes: one with a free seat, a
        command pod first.

        Args:
            vessel: The vessel to board (loaded).

        Returns:
            The part's internal name, or ``None`` without a free seat.
        """

    @abstractmethod
    def face_hatch(self, vessel: str, spot: HatchSpot, target: str) -> float | None:
        """Roll the vessel about its nose until its hatch faces a target.

        Engages the vessel's autopilot (the caller switches the SAS off
        first and releases the controls afterwards); called again and
        again while the vessel turns, each call aims anew from where the
        vessel and the target are.

        Args:
            vessel: The vessel to turn (the active one).
            spot: Where the hatch of its boarding part (``hatch_part``) is.
            target: Name of the vessel the hatch is to face (a pod or a
                kerbal on EVA).

        Returns:
            Degrees the vessel still has to roll, or ``None`` when the
            vessel, its boarding part or the target is not found.
        """

    @abstractmethod
    def set_jetpack(self, on: bool) -> None:
        """Deploy or stow the jetpack of the active kerbal on EVA.

        Args:
            on: True to deploy it.
        """

    @abstractmethod
    def release_ladder(self) -> None:
        """Let the active kerbal on EVA go of the ladder it holds, if any.

        A kerbal leaving a pod climbs out onto its ladder, where the jetpack
        cannot be deployed.
        """

    @abstractmethod
    def grab_ladder(self) -> bool:
        """Make the active kerbal on EVA take hold of the ladder beside it.

        Returns:
            True when it holds a ladder afterwards; False when there was
            none within reach (or the game refused), which is no error.
        """

    @abstractmethod
    def set_sas(self, on: bool) -> None:
        """Switch the SAS of the active vessel on (stability assist) or off.

        Args:
            on: True to switch it on.
        """

    @abstractmethod
    def angular_speed(self) -> float:
        """Read how fast the active vessel turns.

        Returns:
            Its angular speed, in radians per second.
        """

    @abstractmethod
    def free_command_seat(self, vessel: str) -> str | None:
        """Make room in the vessel's command pod for a kerbal to board.

        A command pod has a hatch; a crew cabin may not. When the pod is
        full and another part has a free seat, one of the pod's crew moves
        there.

        Args:
            vessel: The vessel (loaded).

        Returns:
            The title of the command pod with a free seat, or ``None`` when
            none could be freed.
        """

    @abstractmethod
    def set_alarm(self, ut: float, title: str, description: str) -> None:
        """Create a game alarm linked to the active vessel.

        It pauses the game, rings and shows its message.

        Args:
            ut: Universal time when it goes off.
            title: Its title.
            description: Its text.
        """

    @abstractmethod
    def remove_alarms(self, title_prefix: str) -> int:
        """Remove the game alarms whose title starts with a prefix.

        Args:
            title_prefix: The prefix.

        Returns:
            How many were removed.
        """

    @abstractmethod
    def move_to_cabin(self, vessel: str, kerbal: str) -> str | None:
        """Move a crew member into a part that is not a command pod.

        Used between two rescues of one flight: the first kerbal rescued
        leaves the command pod's seat (by a hatch) for the second.

        Args:
            vessel: The vessel (loaded).
            kerbal: Full name of a crew member on board.

        Returns:
            The title of the part the kerbal is now in (also when they
            already were in such a part), or ``None`` when no such part
            has a free seat or the kerbal is not on board.
        """

    @abstractmethod
    def set_rcs(self, on: bool) -> None:
        """Switch the RCS of the active vessel on or off.

        Args:
            on: True to switch it on.
        """

    @abstractmethod
    def translate(self, right: float, forward: float, up: float) -> None:
        """Set the translation controls of the active vessel (or kerbal).

        Args:
            right: -1 to 1.
            forward: -1 to 1.
            up: -1 to 1.
        """

    @abstractmethod
    def board(self) -> None:
        """Climb the active kerbal into the part whose hatch it is at.

        Raises:
            GameUnavailableError: When it is not at a hatch or there is no
                free seat.
        """

    @abstractmethod
    def active_vessel(self) -> str | None:
        """Name the active vessel.

        Returns:
            Its name, or ``None`` outside the flight scene.
        """

    @abstractmethod
    def switch_to(self, vessel: str) -> None:
        """Make a vessel the active one and wait for it.

        Args:
            vessel: Its name.
        """

    @abstractmethod
    def show(self, notice: Notice) -> None:
        """Show a message on the game screen (never fails).

        Args:
            notice: The message.
        """


@dataclass(frozen=True)
class KerbalHold:
    """How the active kerbal on EVA is holding on.

    Attributes:
        situation: The kerbal's own KSP situation in lower case
            (``landed``, ``splashed``, ``flying``...).
        at_hatch: Whether it is at a hatch it could board through.
        on_ladder: Whether it is holding a ladder (a pod's handholds
            count).
    """

    situation: str
    at_hatch: bool
    on_ladder: bool


class SciencePort(ABC):
    """What gathering science during a flight needs from the game.

    Experiments are read and run on a named vessel: the flown one, or the
    kerbal it sent out on EVA. The EVA steps (out, board, switch back) are
    the ones the rescue uses too, so one adapter can serve both ports.
    """

    @abstractmethod
    def science_spot(self) -> ScienceSpot | None:
        """Read where the active vessel is, for science.

        Returns:
            The spot, or ``None`` outside the flight scene.
        """

    @abstractmethod
    def experiments(self, vessel: str) -> list[ExperimentState]:
        """Read every science experiment of a vessel.

        Args:
            vessel: Its name (the flown vessel, or a kerbal on EVA).

        Returns:
            The experiments, in a stable order; empty when the vessel is
            gone.
        """

    @abstractmethod
    def run_experiment(self, vessel: str, key: str) -> None:
        """Run one experiment of a vessel (the game may show its results).

        Args:
            vessel: Its name.
            key: ``ExperimentState.key`` from a reading just made.

        Raises:
            GameUnavailableError: When the game refuses.
        """

    @abstractmethod
    def close_covers(self, vessel: str, key: str) -> int:
        """Close the doors or cover an experiment opened when it ran.

        The SC-9001 Science Jr. opens its doors, the Mystery Goo its
        cover; left open they face the air and the heat.

        Args:
            vessel: Its name.
            key: ``ExperimentState.key`` of the experiment.

        Returns:
            How many doors or covers were closed.
        """

    @abstractmethod
    def store_experiments(self, vessel: str) -> int:
        """Collect every result of the vessel into one experiment storage unit.

        What the player does with "Collect All" on an Experiment Storage
        Unit: the experiments are emptied, so the ones that can run again
        (the crew report) are free for another place.

        Args:
            vessel: Its name.

        Returns:
            1 when a storage unit collected, 0 without any.
        """

    @abstractmethod
    def eva_crew(self, vessel: str) -> list[str]:
        """Name the crew of a vessel that may go out on EVA.

        Tourists never can; a rescued kerbal can. Crew first, in the
        vessel's seat order, then the others.

        Args:
            vessel: Its name.

        Returns:
            Full names of its crew members that are not tourists.
        """

    @abstractmethod
    def crew(self, vessel: str) -> list[str]:
        """Name everyone aboard a vessel.

        Args:
            vessel: Its name.

        Returns:
            Full names; empty when the vessel is gone.
        """

    @abstractmethod
    def go_eva(self, kerbal: str) -> str:
        """Send a kerbal out of its vessel on EVA; the game switches to it.

        Args:
            kerbal: Full name.

        Returns:
            The name of the EVA vessel (the kerbal).

        Raises:
            GameUnavailableError: When the game refuses (time warp, no
                hatch...).
        """

    @abstractmethod
    def kerbal_hold(self) -> KerbalHold | None:
        """Read how the active kerbal on EVA holds on.

        Returns:
            The state, or ``None`` when the active vessel is not a kerbal
            on EVA.
        """

    @abstractmethod
    def board(self) -> None:
        """Climb the active kerbal into the part whose hatch it is at.

        Raises:
            GameUnavailableError: When it is not at a hatch or there is no
                free seat.
        """

    @abstractmethod
    def deploy_kerbal_chute(self) -> bool:
        """Open the personal parachute of the active kerbal on EVA.

        Returns:
            Whether the game took the order.
        """

    @abstractmethod
    def vessel_situation(self, vessel: str) -> str | None:
        """Read the situation of any vessel, a kerbal left outside included.

        Args:
            vessel: Its name.

        Returns:
            The KSP situation in lower case, or ``None`` when it is gone
            (boarded, recovered, destroyed).
        """

    @abstractmethod
    def active_vessel(self) -> str | None:
        """Name the active vessel.

        Returns:
            Its name, or ``None`` outside the flight scene.
        """

    @abstractmethod
    def switch_to(self, vessel: str) -> None:
        """Make a vessel the active one and wait for it.

        Args:
            vessel: Its name.
        """

    @abstractmethod
    def show(self, notice: Notice) -> None:
        """Show a message on the game screen (never fails).

        Args:
            notice: The message.
        """


class SatelliteMissionsPort(ABC):
    """Remembers which probe was launched for which satellite contract.

    Contracts are identified by a key made from the orbit they ask for
    (``satellite.contract_key``): kRPC gives them no identifier that
    survives a restart of the game.
    """

    @abstractmethod
    def vessel_for(self, key: str) -> str | None:
        """Read the probe launched for a contract.

        Args:
            key: The contract's key.

        Returns:
            The probe's name, or ``None``.
        """

    @abstractmethod
    def vessels(self) -> dict[str, str]:
        """Read every recorded contract and its probe.

        Returns:
            Contract key -> probe name.
        """

    @abstractmethod
    def record(self, key: str, vessel: str) -> None:
        """Remember the probe of a contract (never fails).

        Args:
            key: The contract's key.
            vessel: The probe's name.
        """

    @abstractmethod
    def forget(self, key: str) -> None:
        """Drop the record of a contract, if any (never fails).

        Args:
            key: The contract's key.
        """

    @abstractmethod
    def delta_v(self, vessel: str) -> float | None:
        """Read the delta-v a probe had the last time the script flew it.

        Args:
            vessel: The probe's name.

        Returns:
            The delta-v, in m/s, or ``None`` when unknown.
        """

    @abstractmethod
    def record_delta_v(self, vessel: str, delta_v: float) -> None:
        """Remember the delta-v a probe has left (never fails).

        Args:
            vessel: The probe's name.
            delta_v: Its vacuum delta-v, in m/s.
        """


class SatelliteGamePort(ABC):
    """What the satellite positioning mission needs from the game.

    Covers the space center side (satellite contracts, alarms, launching)
    and the flight side: the ascent controls shared with the tourist
    flights, the orbit of the active vessel and maneuver nodes with all
    three components. Commands act on the active vessel.
    """

    # ---------------------------------------------------------- space center

    @abstractmethod
    def funds(self) -> float:
        """Return the current funds balance.

        Returns:
            Funds.
        """

    @abstractmethod
    def read_satellite_contracts(self) -> list[SatelliteContract]:
        """Read the satellite positioning contracts on offer and accepted.

        Returns:
            The contracts, with their target orbits when they could be read.

        Raises:
            GameUnavailableError: When the game cannot be read.
        """

    @abstractmethod
    def accept_contract(self, contract_id: str) -> None:
        """Accept an offered contract (returns without checking).

        Args:
            contract_id: Identifier from ``read_satellite_contracts``.
        """

    @abstractmethod
    def decline_contract(self, contract_id: str) -> None:
        """Decline an offered contract (it costs reputation).

        Args:
            contract_id: Identifier from ``read_satellite_contracts``.
        """

    @abstractmethod
    def contract_status(self, contract_id: str) -> ContractStatus:
        """Read the status of a contract seen earlier.

        Args:
            contract_id: Identifier from ``read_satellite_contracts``.

        Returns:
            Its current status.
        """

    @abstractmethod
    def read_alarms(self) -> list[GameAlarm]:
        """Read the alarms of the game's alarm clock.

        Returns:
            Every alarm, with the game seconds until it goes off.
        """

    @abstractmethod
    def vessel_names(self) -> list[str]:
        """List every vessel of the game.

        Returns:
            Their names.
        """

    @abstractmethod
    def ut(self) -> float:
        """Read the universal time.

        Returns:
            Seconds since the start of the game.
        """

    @abstractmethod
    def body_rotation(self, body: str) -> BodyRotation:
        """Read how a body turns now (works in any scene).

        Args:
            body: Its name.

        Returns:
            Its rotation angle and speed, radius and gravitational
            parameter, with the universal time of the reading.
        """

    @abstractmethod
    def orbiting_vessels(self, body: str, prefix: str) -> dict[str, Orbit]:
        """The vessels in orbit around a body whose names start with a text.

        Args:
            body: The body.
            prefix: Start of the names (the probes' prefix and a space).

        Returns:
            Name -> orbit, for each one (in any scene).
        """

    @abstractmethod
    def launch(self, craft: str, crew: list[str], name: str | None = None) -> str:
        """Launch a VAB craft from the launch pad.

        Blocks until the flight scene is loaded and the vessel is on the pad.

        Args:
            craft: Craft name as shown in the VAB.
            crew: Kerbals to board (empty for a probe).
            name: Name to give the vessel on the pad.

        Returns:
            The name of the launched vessel.
        """

    @abstractmethod
    def launch_site(self) -> tuple[float, float]:
        """Read where the active vessel stands.

        Returns:
            Its latitude and longitude, in degrees.
        """

    # ---------------------------------------------------------------- flight

    @abstractmethod
    def read_flight(self) -> FlightTelemetry | None:
        """Read the active vessel.

        Returns:
            Its telemetry, or ``None`` when there is no active vessel.
        """

    @abstractmethod
    def read_engines(self) -> list[EngineState]:
        """Read the engines of the active vessel.

        Returns:
            One entry per engine.
        """

    @abstractmethod
    def last_engine_stage(self) -> int | None:
        """Lowest stage number that ignites an engine of the active vessel.

        Stages below it hold no engine (the probe's own separation, say)
        and are never activated automatically.

        Returns:
            The stage, or ``None`` when no engine is staged.
        """

    @abstractmethod
    def has_control(self) -> bool:
        """Tell whether the active vessel can be controlled.

        Returns:
            False when neither a pilot nor a probe core is in command.
        """

    @abstractmethod
    def stage(self) -> None:
        """Activate the next stage (like pressing space)."""

    @abstractmethod
    def set_throttle(self, value: float) -> None:
        """Set the main throttle.

        Args:
            value: Between 0 and 1.
        """

    @abstractmethod
    def point(self, pitch: float, heading: float) -> None:
        """Hold a pitch and heading with the autopilot.

        Args:
            pitch: Degrees above the horizon.
            heading: Compass degrees.
        """

    @abstractmethod
    def set_rcs(self, on: bool) -> None:
        """Switch the reaction control system on or off.

        Args:
            on: True to let the autopilot use the RCS thrusters.
        """

    @abstractmethod
    def release_controls(self) -> None:
        """Disengage the autopilot and leave the throttle at zero."""

    @abstractmethod
    def warp_to(self, ut: float) -> None:
        """Time warp until a universal time (blocks).

        Args:
            ut: Universal time to reach.
        """

    @abstractmethod
    def read_propulsion(self) -> Propulsion:
        """Read what the active vessel can still do with its engines.

        Returns:
            Thrust, vacuum specific impulse, mass and vacuum delta-v.
        """

    @abstractmethod
    def max_rails_warp(self) -> int:
        """Highest time warp factor the game allows right now.

        Returns:
            An index into ``RAILS_WARP_RATES`` (0: no warp).
        """

    @abstractmethod
    def set_rails_warp(self, factor: int) -> None:
        """Set the time warp factor (returns at once, unlike ``warp_to``).

        Args:
            factor: An index into ``RAILS_WARP_RATES`` (0: normal time).
        """

    @abstractmethod
    def show_countdown(self, text: str | None) -> None:
        """Show a line on a panel of the game screen, replacing the last one.

        Never fails: the panel is only a display.

        Args:
            text: The line, or ``None`` to remove the panel.
        """

    @abstractmethod
    def jettison_fairings(self) -> int:
        """Jettison the fairings of the active vessel that are still on.

        Returns:
            How many were jettisoned.
        """

    @abstractmethod
    def deploy_equipment(self) -> int:
        """Deploy the solar panels and antennas that are still retracted.

        Returns:
            How many parts were deployed.
        """

    @abstractmethod
    def read_solar(self) -> SolarState | None:
        """Read how the active vessel's solar panels stand towards the sun.

        Returns:
            The panels, the vessel's axis, the sun's direction and the
            charge, or ``None`` when the vessel has no solar panels.
        """

    @abstractmethod
    def point_along(self, direction: tuple[float, float, float]) -> None:
        """Point the vessel's roof along a direction with the autopilot.

        Args:
            direction: In the frame ``read_solar`` gives its directions in.
        """

    # ------------------------------------------------------------- orbital

    @abstractmethod
    def orbit_elements(self) -> Orbit | None:
        """Read the orbit of the active vessel as Keplerian elements.

        Returns:
            The orbit, or ``None`` when it is not a closed one.
        """

    @abstractmethod
    def add_maneuver(self, burn: PlannedBurn) -> None:
        """Add a maneuver node after the existing ones.

        Args:
            burn: When and what to burn.
        """

    @abstractmethod
    def node_orbit(self, index: int = 0) -> Orbit | None:
        """Read the orbit a maneuver node leads to.

        Args:
            index: Which node, in order.

        Returns:
            The orbit after the node, or ``None`` without such a node or
            when it is not a closed orbit.
        """

    @abstractmethod
    def node_soi_change(self, index: int = 0) -> tuple[float, str] | None:
        """Tell whether the path after a node leaves the body's influence.

        Args:
            index: Which node, in order.

        Returns:
            Universal time of the change and the name of the body whose
            influence comes next, or ``None`` when the path stays.
        """

    @abstractmethod
    def node_remaining_dv(self) -> float | None:
        """Read the delta-v still to burn for the first maneuver node.

        Returns:
            The remaining delta-v, in m/s, or ``None`` without a node.
        """

    @abstractmethod
    def aim_at_node(self) -> None:
        """Point the vessel along the burn of the first maneuver node."""

    @abstractmethod
    def remove_nodes(self) -> None:
        """Delete every maneuver node of the active vessel."""

    @abstractmethod
    def pointing_error(self) -> float:
        """Angle between where the autopilot aims and where the nose points.

        Returns:
            Degrees.
        """

    @abstractmethod
    def set_alarm(self, ut: float, title: str, description: str) -> None:
        """Create a game alarm linked to the active vessel (if any).

        When it goes off the game pauses, plays the alarm sound and shows
        the message, so a player who is not watching does not miss it.
        Outside the flight scene it is linked to no vessel.

        Args:
            ut: Universal time when it goes off.
            title: Its title.
            description: What it is about.
        """

    @abstractmethod
    def remove_alarms(self, title_prefix: str) -> int:
        """Delete the game alarms whose titles start with a text.

        Args:
            title_prefix: Start of the titles.

        Returns:
            How many were deleted.
        """

    # ------------------------------------------------------------- waiting

    @abstractmethod
    def scene(self) -> GameScene:
        """Read the current game scene.

        Returns:
            The scene; ``UNKNOWN`` while a building is open or the game is
            loading.
        """

    @abstractmethod
    def active_vessel(self) -> str | None:
        """Name the vessel the player flies.

        Returns:
            Its name, or ``None`` outside the flight scene.
        """

    @abstractmethod
    def switch_to(self, vessel: str) -> None:
        """Make a vessel the active one, from any scene, and wait for it.

        Args:
            vessel: Its name.

        Raises:
            GameUnavailableError: When the game does not switch.
        """

    @abstractmethod
    def paused(self) -> bool:
        """Tell whether the game is paused (an alarm pauses it).

        Returns:
            True while paused.
        """

    @abstractmethod
    def show(self, notice: Notice) -> None:
        """Show a message on the game screen (never fails).

        Args:
            notice: The message.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any connection held by the adapter."""


class FlightTurnPort(ABC):
    """The turn shared by the scripts that fly (see ``domain.flight_turn``).

    One instance per process: it stands for that script, and keeps the
    heartbeat of its entries going while they exist, so the other scripts
    know it is still alive.
    """

    @property
    @abstractmethod
    def script(self) -> str:
        """Name of the script this instance stands for."""

    @property
    @abstractmethod
    def token(self) -> str:
        """Identifier of this script's run (its entries carry it)."""

    @abstractmethod
    def take(self, doing: str) -> TurnEntry | None:
        """Try to take the turn, without waiting.

        Args:
            doing: What the script is about to do, for the others' messages.

        A script refused is queued: the turn goes to the scripts in the
        order they asked.

        Returns:
            ``None`` when the turn is this script's (also when it already
            was); otherwise the live entry of the script holding it, or of
            one queued earlier.
        """

    @abstractmethod
    def leave_queue(self) -> None:
        """Stop waiting for the turn (a wait given up)."""

    @abstractmethod
    def release(self) -> None:
        """Give the turn up, if this script holds it."""

    @abstractmethod
    def park(self, vessel: str, until_ut: float, alarm_prefix: str | None = None) -> None:
        """Record one of this script's vessels as waiting for its alarm.

        Args:
            vessel: The vessel, in a stable orbit.
            until_ut: Universal time of its alarm.
            alarm_prefix: Start of the titles of the script's alarms.
        """

    @abstractmethod
    def unpark(self, vessel: str) -> None:
        """Forget a parked vessel.

        Args:
            vessel: Its name.
        """

    @abstractmethod
    def leave(self, vessel: str) -> None:
        """Record a vessel this script is done with, left active in orbit.

        Args:
            vessel: Its name.
        """

    @abstractmethod
    def state(self) -> TurnState:
        """Read the turn, without the entries of dead scripts."""

    @abstractmethod
    def forget_left(self, active: str | None) -> None:
        """Forget the left vessels that are no longer the active one.

        Args:
            active: The active vessel now (``None`` outside the flight
                scene).
        """

    @abstractmethod
    def close(self) -> None:
        """Remove this script's entries (its left vessels stay) and stop."""


class TurnGamePort(ABC):
    """What waiting for a turn needs from the game.

    The scene, the active vessel and its situation, switching vessels, the
    pause (an alarm pauses the game; a script that comes for it unpauses),
    removing the script's alarms, time warp and messages on screen.
    """

    @abstractmethod
    def ut(self) -> float:
        """Universal time, in seconds."""

    @abstractmethod
    def scene(self) -> GameScene:
        """The game scene now."""

    @abstractmethod
    def active_vessel(self) -> str | None:
        """Name of the active vessel, ``None`` without one."""

    @abstractmethod
    def active_situation(self) -> str | None:
        """Situation of the active vessel ("orbiting", "landed"...).

        Returns:
            The situation in lower case, ``None`` outside the flight scene.
        """

    @abstractmethod
    def switch_to(self, vessel: str) -> None:
        """Make a vessel the active one (loading the flight scene).

        Args:
            vessel: Its name.
        """

    @abstractmethod
    def paused(self) -> bool:
        """Whether the game is paused."""

    @abstractmethod
    def set_paused(self, paused: bool) -> None:
        """Pause or unpause the game.

        Args:
            paused: True to pause.
        """

    @abstractmethod
    def remove_alarms(self, title_prefix: str) -> int:
        """Remove the game alarms whose title starts with a prefix.

        Args:
            title_prefix: The prefix.

        Returns:
            How many were removed.
        """

    @abstractmethod
    def max_rails_warp(self) -> int:
        """Highest time warp factor the game allows right now."""

    @abstractmethod
    def set_rails_warp(self, factor: int) -> None:
        """Set the time warp factor (0: normal time).

        Args:
            factor: The factor.
        """

    @abstractmethod
    def show(self, notice: Notice) -> None:
        """Show a message on the game screen; never fails.

        Args:
            notice: The message.
        """
