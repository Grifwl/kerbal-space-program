"""kRPC adapter for the satellite positioning mission.

It extends the tourism adapter, which already launches crafts and flies
them to orbit (throttle, staging, autopilot, warp, maneuver nodes), with
what a satellite needs on top. Notes on kRPC 0.8.0 and KSP 1.12 (checked
in game):

* Satellite contracts are ``FinePrint.Contracts.SatelliteContract``. The
  orbit is in the notes of one objective (see ``satellite_text``); nothing
  is read from the save files.
* ``Orbit.longitude_of_ascending_node`` is measured the same way as the
  contract's LAN (a former satellite of this career: contract 311.45°,
  vessel 311.57°), from ``Orbit.reference_plane_direction``.
* ``CelestialBody.rotation_angle`` is the celestial longitude of the prime
  meridian: a place on the surface lies at ``rotation_angle + longitude``.
* ``Control.add_node`` takes prograde, normal and radial delta-v; normal
  points along the angular momentum (north for an eastward orbit).
* ``AlarmManager.add_vessel_alarm`` takes the seconds from now, not a
  universal time. An alarm can pause the game (``AlarmWarpAction``),
  play its sound and show its message; ``KRPC.paused`` tells whether the
  game is paused.
* Setting ``SpaceCenter.active_vessel`` switches to a vessel from any
  scene (loading the flight scene); the vessel is ready once it is no
  longer packed.
* ``Orbit.time_to_soi_change`` is ``NaN`` when the path stays around the
  body.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from ksp_control.adapters.game.krpc_connection import (
    RECOVERABLE_ERRORS,
    KrpcEndpoint,
    is_connection_problem,
)
from ksp_control.adapters.game.krpc_tourism import (
    KrpcTourismGame,
    _enum_name,
    _to_orbit,
    _total_funds,
)
from ksp_control.adapters.game.satellite_text import parse_orbit_text
from ksp_control.application.ports import SatelliteGamePort
from ksp_control.domain.constellation import Orbit
from ksp_control.domain.constellation import Orbit
from ksp_control.domain.satellite import SATELLITE_CONTRACT_TYPE, SatelliteContract
from ksp_control.domain.tourism import ContractStatus

logger = logging.getLogger(__name__)

class KrpcSatelliteGame(KrpcTourismGame, SatelliteGamePort):
    """Reads satellite contracts and flies a probe to their orbit.

    Responsibilities: translate satellite contracts (their text) into
    domain values, read the body's rotation and the vessel's orbit,
    and plan maneuver nodes with all three components, on top of the
    launch and flight controls inherited from ``KrpcTourismGame``.

    Usage notes: not thread safe; one instance per mission. Every kRPC
    failure is turned into ``GameUnavailableError`` by the inherited
    ``_call``.
    """

    def __init__(self, endpoint: KrpcEndpoint, client_name: str = "KSP satellite") -> None:
        """Configure the adapter; the connection is opened on first use.

        Args:
            endpoint: kRPC server location.
            client_name: Name shown in the kRPC server window in KSP.
        """
        super().__init__(endpoint, client_name)

    # ---------------------------------------------------------- space center

    def read_satellite_contracts(self) -> list[SatelliteContract]:
        """Read the satellite contracts on offer and accepted.

        Returns:
            The contracts, with their orbits when the text gives them.
        """
        def read(conn: Any) -> list[SatelliteContract]:
            space_center = conn.space_center
            manager = space_center.contract_manager
            remotes = [c for c in [*manager.offered_contracts, *manager.active_contracts]
                       if str(c.type) == SATELLITE_CONTRACT_TYPE]
            if not remotes:
                return []
            bodies = list(space_center.bodies)
            vessels = [str(v.name) for v in space_center.vessels]
            result = []
            for remote in remotes:
                contract_id = str(getattr(remote, "_object_id", id(remote)))
                self._contracts[contract_id] = remote
                parameters = list(remote.parameters)
                objectives = tuple(str(p.title) for p in parameters)
                target = None
                body = None
                for parameter in parameters:
                    target = parse_orbit_text(_notes(parameter))
                    if target is not None:
                        body = _body_in(str(parameter.title), bodies)
                        break
                if body is None:
                    body = _body_in(str(remote.title), bodies)
                result.append(SatelliteContract(
                    contract_id=contract_id,
                    title=str(remote.title),
                    status=ContractStatus.from_name(_enum_name(remote.state)),
                    reward=(float(remote.funds_advance) + float(remote.funds_completion)
                            + _total_funds(parameters)),
                    body=body,
                    target=target,
                    objectives=objectives,
                    moves=_name_in(str(remote.title), vessels),
                ))
            return result

        return self._call(read)

    def orbiting_vessels(self, body: str, prefix: str) -> dict[str, Orbit]:
        """The vessels in orbit around a body whose names start with a text.

        Args:
            body: The body.
            prefix: Start of the names.

        Returns:
            Name -> orbit.
        """
        def read(conn: Any) -> dict[str, Orbit]:
            found = {}
            for vessel in conn.space_center.vessels:
                name = str(vessel.name)
                if not name.startswith(prefix) or _enum_name(vessel.situation) != "orbiting":
                    continue
                orbit = vessel.orbit
                if str(orbit.body.name) != body:
                    continue
                elements = _to_orbit(orbit)
                if elements is not None:
                    found[name] = elements
            return found

        return self._call(read)

    def last_engine_stage(self) -> int | None:
        """Lowest stage that ignites an engine of the active vessel.

        Returns:
            The stage, or ``None`` when no engine is staged.
        """
        def read(conn: Any) -> int | None:
            stages = [int(engine.part.stage)
                      for engine in conn.space_center.active_vessel.parts.engines]
            stages = [stage for stage in stages if stage >= 0]
            return min(stages) if stages else None

        return self._call(read)

    def jettison_fairings(self) -> int:
        """Jettison the fairings that are still on.

        Returns:
            How many were jettisoned.
        """
        def act(conn: Any) -> int:
            done = 0
            for fairing in conn.space_center.active_vessel.parts.fairings:
                try:
                    if not fairing.jettisoned:
                        fairing.jettison()
                        done += 1
                except RECOVERABLE_ERRORS as error:
                    if is_connection_problem(error):
                        raise
            return done

        return int(self._call(act))

    def deploy_equipment(self) -> int:
        """Deploy the solar panels and antennas still retracted.

        Returns:
            How many parts were deployed.
        """
        def act(conn: Any) -> int:
            parts = conn.space_center.active_vessel.parts
            done = 0
            for part in (*parts.solar_panels, *parts.antennas):
                try:
                    if part.deployable and not part.deployed:
                        part.deployed = True
                        done += 1
                except RECOVERABLE_ERRORS as error:
                    # One stuck part (broken, under a fairing) must not stop
                    # the others.
                    if is_connection_problem(error):
                        raise
            return done

        return int(self._call(act))

    # ------------------------------------------------------------- orbital

    def node_orbit(self, index: int = 0) -> Orbit | None:
        """Read the orbit after a maneuver node.

        Args:
            index: Which node.

        Returns:
            The orbit, or ``None``.
        """
        def read(conn: Any) -> Orbit | None:
            nodes = list(conn.space_center.active_vessel.control.nodes)
            return _to_orbit(nodes[index].orbit) if index < len(nodes) else None

        return self._call(read)

    def node_soi_change(self, index: int = 0) -> tuple[float, str] | None:
        """Tell whether the path after a node leaves the body's influence.

        Args:
            index: Which node.

        Returns:
            Universal time of the change and the next body, or ``None``.
        """
        def read(conn: Any) -> tuple[float, str] | None:
            space_center = conn.space_center
            nodes = list(space_center.active_vessel.control.nodes)
            if index >= len(nodes):
                return None
            orbit = nodes[index].orbit
            seconds = float(orbit.time_to_soi_change)
            if math.isnan(seconds):
                return None
            following = orbit.next_orbit
            body = str(following.body.name) if following is not None else "?"
            return float(space_center.ut) + seconds, body

        return self._call(read)

    def set_alarm(self, ut: float, title: str, description: str) -> None:
        """Create a game alarm linked to the active vessel.

        Args:
            ut: Universal time when it goes off.
            title: Its title.
            description: Its text.
        """
        def act(conn: Any) -> None:
            space_center = conn.space_center
            seconds = max(1.0, float(ut) - float(space_center.ut))
            alarm = space_center.AlarmManager.add_vessel_alarm(
                seconds, space_center.active_vessel, title, description)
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


def _notes(parameter: Any) -> str | None:
    """Read the notes of a contract objective.

    kRPC raises instead of returning an empty value when there are none.

    Args:
        parameter: Remote ``ContractParameter``.

    Returns:
        The notes, or ``None``.
    """
    try:
        return str(parameter.notes)
    except RECOVERABLE_ERRORS as error:
        if is_connection_problem(error):
            raise
        return None


def _name_in(title: str, names: list[str]) -> str | None:
    """Find the vessel a contract title names ("Posiciona Sonda X en...").

    A new satellite's title says "el satélite"; a contract to move a vessel
    already in space names it. Whole words only, the longest name first.

    Args:
        title: The contract title.
        names: Names of the vessels of the game.

    Returns:
        The vessel's name, or ``None``.
    """
    found = [name for name in names if len(name) >= 3
             and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", title)]
    return max(found, key=len) if found else None


def _body_in(title: str, bodies: list[str]) -> str | None:
    """Find the body a contract text is about.

    Whole words only, so the Spanish "La Muna" is not taken for "Mun"
    (localized names that differ from the internal ones are not
    recognised, which leaves those contracts aside).

    Args:
        title: The text.
        bodies: Internal names of the bodies.

    Returns:
        The longest body name found, or ``None``.
    """
    found = [name for name in bodies
             if re.search(rf"\b{re.escape(name)}\b", title, flags=re.IGNORECASE)]
    return max(found, key=len) if found else None
