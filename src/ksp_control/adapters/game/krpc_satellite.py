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
import time
from typing import Any

from ksp_control.adapters.game.krpc_connection import (
    RECOVERABLE_ERRORS,
    KrpcEndpoint,
    is_connection_problem,
    read_scene,
    show_notice,
)
from ksp_control.adapters.game.krpc_tourism import KrpcTourismGame, _enum_name, _total_funds
from ksp_control.adapters.game.satellite_text import parse_orbit_text
from ksp_control.application.ports import GameUnavailableError, Notice, SatelliteGamePort
from ksp_control.domain.constellation import Orbit
from ksp_control.domain.model import GameScene
from ksp_control.domain.satellite import (
    SATELLITE_CONTRACT_TYPE,
    BodyRotation,
    PlannedBurn,
    SatelliteContract,
)
from ksp_control.domain.tourism import ContractStatus

logger = logging.getLogger(__name__)

# Real seconds a switch to another vessel may take (loading the flight
# scene), and to let the vessel settle once it is shown.
SWITCH_TIMEOUT = 180.0
SETTLE_AFTER_SWITCH = 3.0

# Size of the countdown panel, and how far its centre sits below the top
# edge of the screen, in pixels.
PANEL_WIDTH = 420.0
PANEL_HEIGHT = 44.0
PANEL_TOP = 110.0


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
        # The countdown panel on the game screen and its text, once made.
        self._panel: tuple[Any, Any] | None = None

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
                ))
            return result

        return self._call(read)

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

    def close(self) -> None:
        """Remove the countdown panel, if any, and close the connection."""
        if self._panel is not None and self._conn is not None:
            self.show_countdown(None)
        self._panel = None
        super().close()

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
            remote = next((v for v in space_center.vessels if str(v.name) == vessel), None)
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

    def show(self, notice: Notice) -> None:
        """Show a message on the game screen; never fails.

        Args:
            notice: The message.
        """
        try:
            self._call(lambda conn: show_notice(conn, notice))
        except GameUnavailableError as error:
            logger.debug("Message not shown: %s", error)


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
