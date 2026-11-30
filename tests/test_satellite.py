"""Tests of the satellite positioning rules, contract reading and mission."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import pytest

from ksp_control.adapters.game.satellite_text import parse_orbit_text
from ksp_control.adapters.persistence.json_flight_turn import MemoryFlightTurn, MemoryTurnBoard
from ksp_control.application.flight_turn import FlightTurn
from ksp_control.application.ports import Notice, SatelliteGamePort
from ksp_control.application.satellite_flight import LaunchCancelled, SatelliteFlightDirector
from ksp_control.application.satellite_mission import (
    MissionError,
    MissionOptions,
    SatelliteMission,
)
from ksp_control.domain.constellation import Orbit, orbit_from_state
from ksp_control.domain.model import GameScene
from ksp_control.domain.satellite import (
    PLANE_CHANGE,
    SolarState,
    in_planet_shadow,
    sideways_to_sun,
    RAILS_WARP_RATES,
    RAISE_APOAPSIS,
    RAISE_PERIAPSIS,
    STEP_DONE,
    STEP_PERIAPSIS,
    STEP_PLANE,
    STEP_TRANSFER,
    STEP_TRIM,
    TRIM_APOAPSIS,
    TRIM_PERIAPSIS,
    BodyRotation,
    PlannedBurn,
    SatelliteContract,
    TargetOrbit,
    choose_contract,
    countdown_warp_factor,
    estimate_mission,
    contract_key,
    find_probe,
    format_countdown,
    mission_step,
    move_offers,
    orbit_deviation,
    plan_trim,
    launch_heading,
    launch_window,
    orbit_after,
    plan_periapsis_burn,
    plan_plane_change,
    plan_transfer,
    relative_inclination,
    unique_vessel_name,
)
from ksp_control.domain.tourism import (
    ContractStatus,
    EngineState,
    FlightProfile,
    FlightTelemetry,
    GameAlarm,
    Propulsion,
)

MU = 3.5316e12
RADIUS = 600_000.0
SIDEREAL_DAY = 21_549.425
# The contract seen in game (exact LAN and inclination from the save file).
TARGET = TargetOrbit(apoapsis=10_568_990.0, periapsis=9_937_672.0, inclination=5.4292289,
                     longitude_of_ascending_node=107.0734022)


def circular(altitude: float, inclination: float, node: float, epoch: float = 0.0) -> Orbit:
    """A circular orbit around Kerbin.

    Args:
        altitude: In metres.
        inclination: In degrees.
        node: LAN, in degrees.
        epoch: Universal time where the vessel is at the ascending node.

    Returns:
        The orbit.
    """
    return Orbit(MU, RADIUS + altitude, 0.0, math.radians(inclination), math.radians(node),
                 0.0, 0.0, epoch)


def degrees_between(orbit: Orbit, target: TargetOrbit) -> float:
    """Angle between an orbit's plane and the target plane, in degrees."""
    return math.degrees(relative_inclination(orbit.normal, target.normal()))


# ---------------------------------------------------------------- geometry


@pytest.mark.parametrize("inclination,node", [(6.0, 200.0), (0.1, 315.0), (12.0, 90.0)])
def test_plane_change_turns_the_orbit_into_the_target_plane(inclination, node):
    orbit = circular(80_000.0, inclination, node)
    burn = plan_plane_change(orbit, 0.0, TARGET.normal())
    after = orbit_after(orbit, burn)
    assert degrees_between(after, TARGET) == pytest.approx(0.0, abs=1e-6)
    # Size and shape stay.
    assert after.semi_major_axis == pytest.approx(orbit.semi_major_axis, rel=1e-9)
    assert after.eccentricity == pytest.approx(0.0, abs=1e-9)


def test_plane_change_matches_the_hand_calculation():
    # Worked example: i 6°, LAN 200° at 100 km to i 25°, LAN 75°.
    orbit = circular(100_000.0, 6.0, 200.0)
    target = TargetOrbit(1e7, 1e7, 25.0, 75.0)
    burn = plan_plane_change(orbit, 0.0, target.normal())
    assert burn.delta_v == pytest.approx(1_118.5, abs=0.5)
    assert abs(burn.normal) == pytest.approx(1_083.3, abs=0.5)
    assert burn.prograde == pytest.approx(-278.5, abs=0.5)
    # Normal at the node 225.9° from the ascending node, anti-normal at 45.9°.
    latitude = math.degrees(orbit.true_anomaly(burn.ut)) % 360.0
    expected = 225.87 if burn.normal > 0 else 45.87
    assert latitude == pytest.approx(expected, abs=0.05)


def test_from_an_equatorial_orbit_the_burn_is_normal_at_the_target_node():
    orbit = circular(80_000.0, 0.001, 0.0)
    burn = plan_plane_change(orbit, 0.0, TARGET.normal())
    position = orbit.position(burn.ut)
    longitude = math.degrees(math.atan2(position[1], position[0])) % 360.0
    if burn.normal > 0:
        assert longitude == pytest.approx(TARGET.longitude_of_ascending_node, abs=0.1)
    else:
        assert longitude == pytest.approx(TARGET.longitude_of_ascending_node + 180.0, abs=0.1)
    speed = math.sqrt(MU / (RADIUS + 80_000.0))
    assert abs(burn.normal) == pytest.approx(speed * math.sin(math.radians(TARGET.inclination)),
                                             rel=1e-3)


def test_no_plane_change_when_the_planes_already_match():
    orbit = circular(80_000.0, TARGET.inclination, TARGET.longitude_of_ascending_node)
    assert plan_plane_change(orbit, 0.0, TARGET.normal()) is None


def test_transfer_reaches_the_contract_orbit():
    orbit = circular(80_000.0, TARGET.inclination, TARGET.longitude_of_ascending_node)
    first, second = plan_transfer(orbit, 100.0, TARGET, RADIUS)
    assert (first.label, second.label) == (RAISE_APOAPSIS, RAISE_PERIAPSIS)
    assert first.ut == 100.0
    transfer = orbit_after(orbit, first)
    assert transfer.apoapsis_radius - RADIUS == pytest.approx(TARGET.apoapsis, abs=1.0)
    # Planned again from the real orbit, the second burn is the same.
    again = plan_periapsis_burn(transfer, first.ut + 10.0, TARGET, RADIUS)
    assert again.ut == pytest.approx(second.ut, abs=1.0)
    assert again.prograde == pytest.approx(second.prograde, abs=0.1)
    final = orbit_after(transfer, again)
    assert final.periapsis_radius - RADIUS == pytest.approx(TARGET.periapsis, abs=1.0)
    assert final.apoapsis_radius - RADIUS == pytest.approx(TARGET.apoapsis, abs=1.0)
    assert degrees_between(final, TARGET) == pytest.approx(0.0, abs=1e-6)


def test_transfer_only_raises():
    orbit = circular(500_000.0, 5.0, 107.0)
    with pytest.raises(ValueError):
        plan_transfer(orbit, 0.0, TargetOrbit(200_000.0, 100_000.0, 5.0, 107.0), RADIUS)


def test_orbits_the_game_checks_the_periapsis_of_are_not_flyable():
    assert TARGET.eccentricity(RADIUS) == pytest.approx(0.0291, abs=1e-4)
    assert TARGET.flyable(RADIUS)
    eccentric = TargetOrbit(3_000_000.0, 1_000_000.0, 5.0, 107.0)
    assert eccentric.eccentricity(RADIUS) > 0.05
    assert not eccentric.flyable(RADIUS)


def test_estimate_of_the_contract_seen_in_game():
    estimate = estimate_mission(MU, RADIUS, 80_000.0, TARGET)
    assert estimate.raise_apoapsis == pytest.approx(850, abs=2)
    assert estimate.raise_periapsis == pytest.approx(364, abs=2)
    assert estimate.plane_change == pytest.approx(216, abs=2)


# ------------------------------------------------------------ launch window


def test_launch_window_puts_the_site_in_the_target_plane():
    rotation = BodyRotation(0.0, math.radians(247.29), 2 * math.pi / SIDEREAL_DAY, RADIUS, MU)
    latitude, longitude = -0.0972, -74.5577
    window = launch_window(rotation, latitude, longitude, TARGET, 80_000.0, 120.0)
    assert 120.0 <= window.ut <= 120.0 + SIDEREAL_DAY / 2 + 1
    # Where the site is, in the inertial frame, at the window.
    celestial = (rotation.rotation_angle + math.radians(longitude)
                 + rotation.rotational_speed * window.ut)
    phi = math.radians(latitude)
    site = (math.cos(phi) * math.cos(celestial), math.cos(phi) * math.sin(celestial),
            math.sin(phi))
    normal = TARGET.normal()
    assert abs(sum(a * b for a, b in zip(site, normal))) < 1e-9
    expected = 90.0 - TARGET.inclination if window.ascending else 90.0 + TARGET.inclination
    # The ground's own eastward speed tilts the heading a little further.
    assert window.heading == pytest.approx(expected, abs=1.0)
    assert abs(window.heading - 90.0) > TARGET.inclination


def test_launch_heading_without_rotation_is_the_azimuth():
    assert launch_heading(30.0, 0.0, True, 2_280.0, 0.0) == pytest.approx(60.0)
    assert launch_heading(30.0, 0.0, False, 2_280.0, 0.0) == pytest.approx(120.0)
    assert launch_heading(0.0, 0.0, True, 2_280.0, 174.9) == pytest.approx(90.0)


def test_no_window_below_the_latitude_of_the_site():
    rotation = BodyRotation(0.0, 0.0, 2 * math.pi / SIDEREAL_DAY, RADIUS, MU)
    flat = TargetOrbit(1e7, 1e7, 0.05, 10.0)
    assert launch_window(rotation, -0.0972, -74.5577, flat, 80_000.0, 0.0) is None


# --------------------------------------------------------------- contracts


def contract(cid: str, status: ContractStatus, reward: float, body: str | None = "Kerbin",
             target: TargetOrbit | None = TARGET) -> SatelliteContract:
    """Build a satellite contract for the tests."""
    return SatelliteContract(cid, f"Contract {cid}", status, reward, body, target)


def test_an_accepted_contract_is_flown_before_any_offer():
    contracts = [contract("offer", ContractStatus.OFFERED, 900_000),
                 contract("mine", ContractStatus.ACTIVE, 100_000)]
    assert choose_contract(contracts, RADIUS).contract_id == "mine"


def test_the_best_flyable_offer_around_the_body_is_chosen():
    eccentric = TargetOrbit(3_000_000.0, 1_000_000.0, 5.0, 10.0)
    contracts = [contract("mun", ContractStatus.OFFERED, 900_000, body="Mun"),
                 contract("eccentric", ContractStatus.OFFERED, 800_000, target=eccentric),
                 contract("unread", ContractStatus.OFFERED, 700_000, target=None),
                 contract("small", ContractStatus.OFFERED, 100_000),
                 contract("big", ContractStatus.OFFERED, 200_000)]
    assert choose_contract(contracts, RADIUS).contract_id == "big"
    assert choose_contract(contracts[:3], RADIUS) is None


def test_vessel_names_are_unique():
    names = iter(["John Doe", "John Doe", "Jane Roe"])
    assert unique_vessel_name("Sonda", ["Sonda John Doe"], lambda: next(names)) == "Sonda Jane Roe"
    assert unique_vessel_name("Sonda", ["sonda john doe"], lambda: "John Doe",
                              attempts=3) == "Sonda John Doe 2"


NOTES_ES = ("\nEspecificaciones de la Órbita:\nApoapsis: 10,568,990 metros\n"
            "Periapsis: 9,937,672 metros\nInclinación: 5.4 metros\n\n"
            "Longitud del Nodo Ascendente: 107.1 grados")
NOTES_EN = ("Orbit Specifics:\nApoapsis: 10,568,990 meters\nPeriapsis: 9,937,672 meters\n"
            "Inclination: 5.4 degrees\nLongitude of Ascending Node: 107.1 degrees")

@pytest.mark.parametrize("notes", [NOTES_ES, NOTES_EN])
def test_orbit_text_is_read_in_spanish_and_english(notes):
    text = parse_orbit_text(notes)
    assert text == TargetOrbit(10_568_990.0, 9_937_672.0, 5.4, 107.1)


def test_the_argument_of_periapsis_is_not_the_periapsis():
    """Seen in game on a contract to move "Sonda": the last line used to
    overwrite the periapsis with 333.9 m."""
    notes = ("\nEspecificaciones de la Órbita:\nApoapsis: 25,523,438 metros\n"
             "Periapsis: 22,912,421 metros\nInclinación: 22.7 metros\n\n"
             "Longitud del Nodo Ascendente: 311.6 grados\nArgumento del Periapsis: 333.9 grados")
    assert parse_orbit_text(notes) == TargetOrbit(25_523_438.0, 22_912_421.0, 22.7, 311.6,
                                                  333.9)
    english = NOTES_EN + "\nArgument of Periapsis: 90 degrees"
    assert parse_orbit_text(english).periapsis == 9_937_672.0
    assert parse_orbit_text(english).argument_of_periapsis == 90.0
    assert parse_orbit_text(NOTES_EN).argument_of_periapsis is None


# The polar contract seen in game on 2026-11-30 (eccentricity 0.68).
POLAR = TargetOrbit(52_976_460.0, 9_675_458.0, 90.0, 116.2, 227.1)


def test_the_polar_contract_is_read_with_its_argument_of_periapsis():
    notes = ("Especificaciones de la Órbita:\nApoapsis: 52,976,460 metros\n"
             "Periapsis: 9,675,458 metros\nInclinación: 90 metros\n\n"
             "Longitud del Nodo Ascendente: 116.2 grados\nArgumento del Periapsis: 227.1 grados")
    assert parse_orbit_text(notes) == POLAR


def test_an_eccentric_orbit_is_flyable_when_the_text_says_where_its_periapsis_is():
    assert POLAR.checks_periapsis(RADIUS) and POLAR.flyable(RADIUS)
    unknown = TargetOrbit(POLAR.apoapsis, POLAR.periapsis, 90.0, 116.2)
    assert not unknown.flyable(RADIUS)
    # The direction lies in the plane, argPe past the ascending node.
    direction = POLAR.periapsis_direction()
    node = (math.cos(math.radians(116.2)), math.sin(math.radians(116.2)), 0.0)
    assert sum(a * b for a, b in zip(direction, POLAR.normal())) == pytest.approx(0.0, abs=1e-12)
    assert math.degrees(math.acos(sum(a * b for a, b in zip(direction, node)))) == \
        pytest.approx(360.0 - 227.1)
    assert direction[2] < 0      # 227° past the ascending node: south of the equator


def test_the_transfer_puts_the_periapsis_where_the_contract_wants_it():
    parking = circular(80_000.0, 90.0, 116.2, epoch=0.0)
    raise_apoapsis, raise_periapsis = plan_transfer(parking, 100.0, POLAR, RADIUS)
    assert 100.0 <= raise_apoapsis.ut < 100.0 + parking.period
    final = orbit_after(orbit_after(parking, raise_apoapsis), raise_periapsis)
    deviation = orbit_deviation(final, POLAR, RADIUS)
    assert deviation.periapsis_direction is not None and deviation.periapsis_direction < 0.002
    assert deviation.periapsis < 0.001 and deviation.apoapsis < 0.001
    # Whole laps later the periapsis lands in the same place.
    later = [PlannedBurn(b.label, b.ut + 3 * parking.period, b.prograde)
             for b in (raise_apoapsis, raise_periapsis)]
    final = orbit_after(orbit_after(parking, later[0]), later[1])
    assert orbit_deviation(final, POLAR, RADIUS).periapsis_direction < 0.002


def test_a_near_circular_orbit_still_transfers_at_once():
    parking = circular(80_000.0, TARGET.inclination, TARGET.longitude_of_ascending_node)
    with_argument = TargetOrbit(TARGET.apoapsis, TARGET.periapsis, TARGET.inclination,
                                TARGET.longitude_of_ascending_node, 45.0)
    assert plan_transfer(parking, 100.0, with_argument, RADIUS)[0].ut == 100.0
    assert orbit_deviation(parking, with_argument, RADIUS).periapsis_direction is None


def test_no_move_to_an_orbit_whose_periapsis_the_game_checks():
    offer = SatelliteContract("m", "Move", ContractStatus.OFFERED, 50_000, "Kerbin", POLAR,
                              moves="Sonda Jane Roe")
    assert move_offers([offer], RADIUS, {"Sonda Jane Roe"}) == []


def test_text_without_an_orbit_is_not_an_orbit():
    assert parse_orbit_text("Construye sonda no tripulada que tenga antena") is None
    assert parse_orbit_text(None) is None


# ----------------------------------------------------------------- mission


@dataclass
class FakeGame(SatelliteGamePort):
    """A game where orbits follow Kepler and burns happen instantly."""

    contracts: list[SatelliteContract]
    now: float = 1_000.0
    orbit: Orbit | None = None
    alarms: list[GameAlarm] = field(default_factory=list)
    nodes: list[PlannedBurn] = field(default_factory=list)
    set_alarms: list[tuple[float, str]] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    launched: list[str] = field(default_factory=list)
    encounter_until: float = -math.inf
    # Final orbit: (until when the periapsis burn meets the Mun, seconds
    # after that burn at which it meets it).
    final_encounter: tuple[float, float] | None = None
    flip_normal: bool = False
    declined: list[str] = field(default_factory=list)
    # Where the player is while the mission waits for an alarm.
    current_scene: GameScene = GameScene.FLIGHT
    active: str | None = None
    pause_polls: int = 0
    switches: list[str] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)
    # Vessels already in orbit, by name (for a resumed mission).
    probes: dict[str, Orbit] = field(default_factory=dict)

    def funds(self) -> float: return 1e6
    def read_satellite_contracts(self) -> list[SatelliteContract]: return list(self.contracts)

    def accept_contract(self, contract_id: str) -> None:
        self.accepted.append(contract_id)

    def decline_contract(self, contract_id: str) -> None:
        self.declined.append(contract_id)

    def contract_status(self, contract_id: str) -> ContractStatus:
        return ContractStatus.ACTIVE if contract_id in self.accepted else ContractStatus.OFFERED

    def read_alarms(self) -> list[GameAlarm]: return list(self.alarms)
    def vessel_names(self) -> list[str]: return ["Sonda John Doe", *self.probes]
    def ut(self) -> float: return self.now

    def body_rotation(self, body: str) -> BodyRotation:
        # The planet turns: its angle at ``now``, from 1 rad at UT 1,000.
        speed = 2 * math.pi / SIDEREAL_DAY
        return BodyRotation(self.now, 1.0 + speed * (self.now - 1_000.0), speed, RADIUS, MU)

    def launch(self, craft: str, crew: list[str], name: str | None = None) -> str:
        self.launched.append(name)
        self.active = name
        return name

    def launch_site(self) -> tuple[float, float]: return (-0.0972, -74.5577)

    def orbiting_vessels(self, body: str, prefix: str) -> dict[str, Orbit]:
        return {name: orbit for name, orbit in self.probes.items() if name.startswith(prefix)}

    def orbit_elements(self) -> Orbit | None:
        if self.orbit is None and self.active in self.probes:
            return self.probes[self.active]
        return self.orbit
    def add_maneuver(self, burn: PlannedBurn) -> None: self.nodes.append(burn)
    def remove_nodes(self) -> None: self.nodes.clear()

    def node_orbit(self, index: int = 0) -> Orbit | None:
        burn = self.nodes[index]
        if self.flip_normal:
            burn = PlannedBurn(burn.label, burn.ut, burn.prograde, -burn.normal, burn.radial)
        return orbit_after(self.orbit_elements(), burn)

    def node_soi_change(self, index: int = 0) -> tuple[float, str] | None:
        burn = self.nodes[index]
        if burn.label == RAISE_PERIAPSIS:
            if self.final_encounter is not None and burn.ut < self.final_encounter[0]:
                return burn.ut + self.final_encounter[1], "Mun"
            return None
        return (burn.ut + 3_600.0, "Mun") if burn.ut < self.encounter_until else None

    def read_propulsion(self) -> Propulsion: return Propulsion(60_000.0, 320.0, 2_000.0, 2_500.0)

    def set_alarm(self, ut: float, title: str, description: str) -> None:
        self.set_alarms.append((ut, title))

    def remove_alarms(self, title_prefix: str) -> int:
        before = len(self.set_alarms)
        self.set_alarms = [a for a in self.set_alarms if not a[1].startswith(title_prefix)]
        return before - len(self.set_alarms)

    def scene(self) -> GameScene:
        # The flight scene always has a vessel: before any launch the
        # player is in the space center.
        if self.current_scene is GameScene.FLIGHT and self.active is None:
            return GameScene.SPACE_CENTER
        return self.current_scene

    def active_vessel(self) -> str | None:
        return self.active if self.current_scene is GameScene.FLIGHT else None

    def switch_to(self, vessel: str) -> None:
        self.switches.append(vessel)
        self.current_scene, self.active = GameScene.FLIGHT, vessel

    def paused(self) -> bool:
        if self.pause_polls > 0:
            self.pause_polls -= 1
            return True
        return False

    def show(self, notice: Notice) -> None: self.notices.append(notice)

    # What the shared flight turn needs besides.
    unpauses: int = 0

    def set_paused(self, paused: bool) -> None:
        if not paused and self.pause_polls > 0:
            self.unpauses += 1
            self.pause_polls = 0

    def active_situation(self) -> str | None:
        return "orbiting" if self.active_vessel() is not None else None

    def max_rails_warp(self) -> int: return 7
    def set_rails_warp(self, factor: int) -> None: pass

    # Flight controls the mission never uses directly (the director does).
    def read_flight(self): raise NotImplementedError
    def read_engines(self): raise NotImplementedError
    def last_engine_stage(self): raise NotImplementedError
    def has_control(self): raise NotImplementedError
    def stage(self): raise NotImplementedError
    def set_throttle(self, value): raise NotImplementedError
    def point(self, pitch, heading): raise NotImplementedError
    def set_rcs(self, on): raise NotImplementedError
    def release_controls(self): raise NotImplementedError
    def warp_to(self, ut): raise NotImplementedError
    def jettison_fairings(self): raise NotImplementedError
    def deploy_equipment(self): raise NotImplementedError
    def show_countdown(self, text): raise NotImplementedError
    def node_remaining_dv(self): raise NotImplementedError
    def aim_at_node(self): raise NotImplementedError
    def pointing_error(self): raise NotImplementedError
    def read_solar(self): raise NotImplementedError
    def point_along(self, direction): raise NotImplementedError
    def close(self) -> None: pass


class FakeDirector:
    """Puts the vessel in a parking orbit and executes burns instantly."""

    parking_altitude = 80_000.0

    def __init__(self, game: FakeGame, parking_inclination: float = 5.0,
                 parking_node: float = 105.0) -> None:
        self.game = game
        self.parking = (parking_inclination, parking_node)
        self.ascents: list[tuple[float, float | None]] = []
        self.burns: list[PlannedBurn] = []
        # The universal times waited for off the pad, and the time then.
        self.off_pad: list[tuple[float, float]] = []
        # Game time of each turn towards the sun, and what the panels make.
        self.sun_turns: list[float] = []
        self.solar: SolarState | None = None

    def face_the_sun(self) -> SolarState | None:
        self.sun_turns.append(self.game.now)
        return self.solar

    def wait_off_the_pad(self, launch_ut: float, cancelled=None) -> None:
        self.game.now = max(self.game.now, launch_ut - 300.0)
        self.off_pad.append((launch_ut, self.game.now))

    def ascend(self, heading: float, launch_ut: float | None = None, cancelled=None) -> None:
        self.ascents.append((heading, launch_ut))
        self.game.now = (launch_ut or self.game.now) + 600.0
        self.game.orbit = circular(80_000.0, *self.parking, epoch=self.game.now)

    def execute(self, burn: PlannedBurn, stop=None) -> None:
        self.burns.append(burn)
        self.game.orbit = orbit_after(self.game.orbit, burn)
        self.game.now = burn.ut + 30.0


class MemoryMissions:
    """The contract -> probe registry, in memory."""

    def __init__(self, records: dict[str, str] | None = None,
                 fuel: dict[str, float] | None = None) -> None:
        self.records = dict(records or {})
        self.fuel = dict(fuel or {})

    def vessel_for(self, key: str) -> str | None: return self.records.get(key)
    def vessels(self) -> dict[str, str]: return dict(self.records)
    def record(self, key: str, vessel: str) -> None: self.records[key] = vessel
    def forget(self, key: str) -> None: self.records.pop(key, None)
    def delta_v(self, vessel: str) -> float | None: return self.fuel.get(vessel)
    def record_delta_v(self, vessel: str, delta_v: float) -> None: self.fuel[vessel] = delta_v


def mission(game: FakeGame, director: FakeDirector | None = None, player=None,
            missions: MemoryMissions | None = None, board: MemoryTurnBoard | None = None,
            **options) -> tuple[SatelliteMission, FakeDirector]:
    """Build a mission over the fakes.

    While the mission waits for an alarm, each of its sleeps lets ten
    minutes of game time pass (the player plays, warping) and then calls
    ``player(game)``, which may move the player around. With a ``board``
    the mission shares a flight turn on it.
    """
    director = director or FakeDirector(game)
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        game.now += 600.0
        if player is not None:
            player(game)

    turn = None
    if board is not None:
        turn = FlightTurn(MemoryFlightTurn(board, "ksp-satellite"), game, sleep=sleep,
                          clock=lambda: clock["t"], poll=1.0)
    built = SatelliteMission(game, director, MissionOptions(craft="Sonda v1", **options),
                             person_name=lambda: "Jane Roe", sleep=sleep,
                             clock=lambda: clock["t"], missions=missions, turn=turn)
    return built, director


# ------------------------------------------------------- the shared turn


def _alarm_pauses(sim: FakeGame) -> None:
    """A stock alarm goes off once: the game stays paused until unpaused."""
    fired = sim.__dict__.setdefault("fired", set())
    for ut, title in sim.set_alarms:
        if sim.now >= ut and (ut, title) not in fired:
            fired.add((ut, title))
            sim.pause_polls = 10_000


def test_with_the_turn_the_mission_unpauses_its_own_alarm_and_burns():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    board = MemoryTurnBoard()
    run, director = mission(game, player=_alarm_pauses, board=board)
    result = run.run()
    assert result.executed[-1].label == RAISE_PERIAPSIS
    # Each alarm paused the game once; the mission unpaused each one.
    assert game.unpauses == len(game.fired) >= 1 and game.set_alarms == []
    # Done: the turn is free, the probe left active in orbit for the others.
    assert board.state.holder is None and board.state.left == ("Sonda Jane Roe",)


def test_while_another_script_flies_the_mission_waits_for_the_turn():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    board = MemoryTurnBoard()
    tourism = MemoryFlightTurn(board, "ksp-tourism")
    tourism.take("flight 7")
    flights = {"waited": 0, "during_alarm": False}

    def others(sim: FakeGame) -> None:
        # The tourist flight ends after a while; later, while the probe
        # waits for its alarm, another one starts and is still flying when
        # the alarm pauses the game.
        holder = board.state.holder
        if holder is not None and holder.script == "ksp-tourism":
            flights["waited"] += 1
            if flights["waited"] > 3 and not sim.set_alarms and not flights["during_alarm"]:
                tourism.release()
            elif sim.unpauses and flights["during_alarm"]:
                tourism.release()
                sim.current_scene, sim.active = GameScene.SPACE_CENTER, None
        elif sim.set_alarms and not flights["during_alarm"] and holder is None:
            assert tourism.take("flight 8") is None
            sim.active = "Cruise Bob"
            flights["during_alarm"] = True
        _alarm_pauses(sim)

    run, director = mission(game, player=others, board=board)
    result = run.run()
    assert flights["waited"] > 3 and flights["during_alarm"]
    assert game.switches == ["Sonda Jane Roe"]       # taken back from the space center
    assert result.executed[-1].label == RAISE_PERIAPSIS


def test_a_far_launch_window_is_waited_for_with_an_alarm_and_the_turn_free():
    game = FakeGame([contract("polar", ContractStatus.OFFERED, 208_869, target=POLAR)],
                    current_scene=GameScene.SPACE_CENTER)
    board = MemoryTurnBoard()
    seen = {"free": False, "alarm": None}

    def player(sim: FakeGame) -> None:
        state = board.state
        if not sim.launched and state.holder is None and any(
                p.doing == "Launch of Sonda v1" for p in state.parked):
            seen["free"] = True              # another script could fly now
        for ut, title in sim.set_alarms:
            if title == "Launch of Sonda v1: launch window":
                seen["alarm"] = ut
        _alarm_pauses(sim)

    run, director = mission(game, player=player, board=board)
    # More than an hour, plus the alarm's lead, away.
    assert run.preview().window.ut - game.now > 3600.0 + 900.0
    result = run.run()
    assert result.accepted and game.launched == ["Sonda Jane Roe"]
    assert seen["free"] and seen["alarm"] is not None
    (window_ut, _), = director.off_pad
    assert seen["alarm"] == pytest.approx(window_ut - 900.0, abs=1.0)
    assert not any(t.startswith("Launch of") for _, t in game.set_alarms)  # removed


def test_without_the_turn_a_far_window_is_waited_for_as_before():
    game = FakeGame([contract("polar", ContractStatus.OFFERED, 208_869, target=POLAR)])
    run, director = mission(game)
    run.run()
    assert not any(t.startswith("Launch of") for _, t in game.set_alarms)
    assert game.launched == ["Sonda Jane Roe"]


def test_with_the_turn_no_launch_while_the_player_flies_another_vessel():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)],
                    active="Some other rocket")
    run, director = mission(game, board=MemoryTurnBoard())
    with pytest.raises(MissionError, match="Some other rocket is in flight"):
        run.run()
    assert game.launched == []


def test_mission_accepts_launches_and_leaves_the_far_burn_with_an_alarm():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)])
    run, director = mission(game, wait=False)
    result = run.run()
    assert game.accepted == ["c1"] and result.accepted
    assert game.launched == ["Sonda Jane Roe"] and result.vessel == "Sonda Jane Roe"
    heading, launch_ut = director.ascents[0]
    assert launch_ut is not None and abs(heading - 90.0) > 5.0
    # The probe only went to the pad a few minutes before its window.
    (window_ut, launched_at), = director.off_pad
    assert window_ut == pytest.approx(launch_ut, abs=600.0)
    assert [b.label for b in result.executed] == [PLANE_CHANGE, RAISE_APOAPSIS]
    assert [b.label for b in result.scheduled] == [RAISE_PERIAPSIS]
    # The node stays in the game, with its alarm before the burn.
    assert [n.label for n in game.nodes] == [RAISE_PERIAPSIS]
    (alarm_ut, title), = game.set_alarms
    assert title == "Sonda Jane Roe: Raise periapsis"
    assert alarm_ut < game.nodes[0].ut - 300.0
    # After the planned burn, the orbit is the contract's.
    final = orbit_after(game.orbit, game.nodes[0])
    assert final.periapsis_radius - RADIUS == pytest.approx(TARGET.periapsis, rel=1e-3)
    assert final.apoapsis_radius - RADIUS == pytest.approx(TARGET.apoapsis, rel=1e-3)
    assert degrees_between(final, TARGET) < 0.01


def test_a_pending_contract_is_flown_without_accepting_another():
    game = FakeGame([contract("offer", ContractStatus.OFFERED, 900_000),
                     contract("mine", ContractStatus.ACTIVE, 100_000)])
    result = mission(game)[0].run()
    assert game.accepted == [] and not result.accepted
    assert result.contract.contract_id == "mine"


def test_the_mission_waits_for_the_alarm_and_burns_itself():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)])
    run, director = mission(game)
    result = run.run()
    assert [b.label for b in result.executed] == [PLANE_CHANGE, RAISE_APOAPSIS, RAISE_PERIAPSIS]
    assert result.scheduled == ()
    # Its alarm was set, then cleared once its time came.
    assert game.set_alarms == []
    periapsis_burn = director.burns[-1]
    final = game.orbit
    assert final.periapsis_radius - RADIUS == pytest.approx(TARGET.periapsis, rel=1e-3)
    assert final.apoapsis_radius - RADIUS == pytest.approx(TARGET.apoapsis, rel=1e-3)
    assert periapsis_burn.label == RAISE_PERIAPSIS


def test_at_the_alarm_the_probe_is_taken_from_the_space_center():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])

    def player(sim: FakeGame) -> None:
        if not sim.switches:
            sim.current_scene, sim.active = GameScene.SPACE_CENTER, None

    run, director = mission(game, player=player)
    result = run.run()
    assert game.switches == ["Sonda Jane Roe"]
    assert result.executed[-1].label == RAISE_PERIAPSIS


def test_on_another_vessel_the_player_is_warned_until_they_switch():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    state = {"polls": 0}

    def player(sim: FakeGame) -> None:
        state["polls"] += 1
        if sim.notices and state["polls"] > 40:
            sim.active = "Sonda Jane Roe"       # back on the probe
        elif sim.active == "Sonda Jane Roe" and not sim.notices:
            sim.active = "Some other rocket"    # off playing elsewhere

    run, director = mission(game, player=player)
    result = run.run()
    assert game.switches == []                  # nothing taken from the player
    assert game.notices and "has to burn" in game.notices[0].text
    assert result.executed[-1].label == RAISE_PERIAPSIS


def test_while_the_alarm_keeps_the_game_paused_nothing_burns(caplog):
    caplog.set_level("INFO")
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    state = {"paused": False}

    def player(sim: FakeGame) -> None:
        if not state["paused"] and sim.set_alarms and sim.now >= sim.set_alarms[0][0]:
            state["paused"] = True
            sim.pause_polls = 4

    run, director = mission(game, player=player)
    original = director.execute

    def execute(burn, stop=None):
        assert game.pause_polls == 0, "burned while the game was paused"
        original(burn, stop)

    director.execute = execute
    result = run.run()
    assert state["paused"] and "The game is paused" in caplog.text
    assert result.executed[-1].label == RAISE_PERIAPSIS


def test_a_stop_request_while_waiting_leaves_the_nodes_and_alarms():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    holder = {}

    def player(sim: FakeGame) -> None:
        holder["run"].request_stop()

    run, director = mission(game, player=player)
    holder["run"] = run
    result = run.run()
    assert result.stopped and result.scheduled
    assert [n.label for n in game.nodes] == [b.label for b in result.scheduled]
    assert len(game.set_alarms) == len(result.scheduled)


def test_the_probe_faces_the_sun_before_waiting_and_when_done():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)])
    run, director = mission(game)
    director.solar = SolarState(4, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.4, 150.0, 200.0)
    result = run.run()
    # Once before each wait for an alarm, and once more after the last burn.
    assert len(director.sun_turns) >= 2 and result.scheduled == ()
    assert director.sun_turns[-1] >= director.burns[-1].ut


def test_panels_in_the_dark_warn_the_player(caplog):
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)])
    run, director = mission(game, wait=False)
    director.solar = SolarState(4, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, 12.0, 200.0)
    run.run()
    assert "make nothing" in caplog.text and "12/200 EC" in caplog.text
    assert any("make nothing" in n.text for n in game.notices)


def test_no_sun_turn_while_the_player_flies_another_vessel():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)])
    run, director = mission(game, wait=False)
    original = director.execute

    def execute(burn, stop=None):
        original(burn, stop)
        if burn.label == RAISE_APOAPSIS:
            game.active = "Some other rocket"

    director.execute = execute
    run.run()
    assert director.sun_turns == []


def test_a_polar_eccentric_contract_is_flown_to_its_periapsis_direction():
    game = FakeGame([contract("polar", ContractStatus.OFFERED, 208_869, target=POLAR)])
    run, director = mission(game)
    result = run.run()
    assert result.scheduled == () and result.executed[-1].label == RAISE_PERIAPSIS
    heading, _ = director.ascents[0]
    assert heading == pytest.approx(355.6, abs=1.0) or heading == pytest.approx(184.4, abs=1.0)
    deviation = orbit_deviation(game.orbit, POLAR, RADIUS)
    assert deviation.worst < 0.01, deviation.describe()


def test_a_long_threshold_executes_every_burn():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    result = mission(game, alarm_threshold=86_400.0)[0].run()
    assert [b.label for b in result.executed] == [PLANE_CHANGE, RAISE_APOAPSIS, RAISE_PERIAPSIS]
    assert result.scheduled == () and game.set_alarms == []


def test_a_game_alarm_before_the_orbit_stops_the_mission_before_launching():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 1)],
                    alarms=[GameAlarm("Other mission", 600.0)])
    run, director = mission(game, use_launch_window=False)
    with pytest.raises(MissionError, match="Other mission"):
        run.run()
    assert game.accepted == [] and game.launched == [] and director.ascents == []


def test_a_stop_request_after_launch_leaves_every_burn_as_a_node():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    run, director = mission(game, wait=False)
    original = director.ascend

    def ascend_then_stop(heading, launch_ut=None, cancelled=None):
        original(heading, launch_ut)
        run.request_stop()

    director.ascend = ascend_then_stop
    result = run.run()
    assert result.stopped and result.executed == ()
    assert [b.label for b in result.scheduled] == [PLANE_CHANGE, RAISE_APOAPSIS, RAISE_PERIAPSIS]
    assert len(game.set_alarms) == 3


def test_a_stop_request_before_launch_launches_nothing():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 1)])
    run, director = mission(game)
    run.request_stop()
    with pytest.raises(MissionError, match="before the launch"):
        run.run()
    assert game.launched == [] and game.accepted == []


def test_the_transfer_waits_for_a_lap_clear_of_the_mun():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    run, director = mission(game, alarm_threshold=86_400.0)
    # Only the transfer burns after this time meet nothing.
    plain = mission(FakeGame([contract("c1", ContractStatus.ACTIVE, 1)]),
                    alarm_threshold=86_400.0)[0].run()
    first_try = next(b for b in plain.executed if b.label == RAISE_APOAPSIS).ut
    game.encounter_until = first_try + 1.0
    result = run.run()
    delayed = next(b for b in result.executed if b.label == RAISE_APOAPSIS).ut
    lap = 2 * math.pi * math.sqrt((RADIUS + 80_000.0) ** 3 / MU)
    assert delayed == pytest.approx(first_try + lap, abs=5.0)


def _first_transfer_ut() -> float:
    """When the apoapsis burn goes without any encounter."""
    plain = mission(FakeGame([contract("c1", ContractStatus.ACTIVE, 1)]),
                    alarm_threshold=86_400.0)[0].run()
    return next(b for b in plain.executed if b.label == RAISE_APOAPSIS).ut


def test_the_transfer_waits_for_a_final_orbit_clear_of_the_mun():
    first_try = _first_transfer_ut()
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    # The final orbit meets the Mun when the periapsis burn comes within
    # the next few hours.
    game.final_encounter = (first_try + 30_000.0, 7_200.0)
    result = mission(game, alarm_threshold=86_400.0)[0].run()
    delayed = next(b for b in result.executed if b.label == RAISE_APOAPSIS).ut
    lap = 2 * math.pi * math.sqrt((RADIUS + 80_000.0) ** 3 / MU)
    assert delayed > first_try + lap / 2
    periapsis_burn = next(b for b in result.executed if b.label == RAISE_PERIAPSIS)
    assert periapsis_burn.ut >= first_try + 30_000.0


def test_a_final_orbit_meeting_the_mun_late_is_accepted_with_a_warning(caplog):
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    game.final_encounter = (math.inf, 2 * 3_600.0)
    result = mission(game, alarm_threshold=86_400.0, max_encounter_laps=2)[0].run()
    assert [b.label for b in result.executed][-1] == RAISE_PERIAPSIS
    assert "pull the satellite away" in caplog.text


def test_a_final_orbit_meeting_the_mun_at_once_is_refused():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    game.final_encounter = (math.inf, 60.0)
    run, director = mission(game, alarm_threshold=86_400.0, max_encounter_laps=2)
    with pytest.raises(MissionError, match="too soon"):
        run.run()
    assert [b.label for b in director.burns] == [PLANE_CHANGE]
    assert game.nodes == []


def test_deviation_is_measured_as_the_game_does():
    target = TargetOrbit(10_000_000.0, 10_000_000.0, 5.4, 107.0)
    orbit = Orbit(MU, RADIUS + 10_500_000.0, 500_000.0 / (RADIUS + 10_500_000.0),
                  math.radians(6.4), math.radians(110.0), 0.0, 0.0, 0.0)
    deviation = orbit_deviation(orbit, target, RADIUS)
    assert deviation.periapsis == pytest.approx(0.0, abs=1e-6)
    assert deviation.apoapsis == pytest.approx(1_000_000.0 / 10_500_000.0)
    assert deviation.inclination == pytest.approx(1.0 / 90.0)
    assert deviation.node == pytest.approx(3.0 / 360.0)
    assert deviation.worst == deviation.apoapsis


def test_a_flipped_normal_in_the_game_is_detected():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)], flip_normal=True)
    run, director = mission(game, alarm_threshold=86_400.0)
    run.run()
    plane = director.burns[0]
    assert plane.label == PLANE_CHANGE
    # The planned normal was flipped, so the game's (flipped again) reading
    # reaches the plane.
    game.flip_normal = False
    natural = plan_plane_change(circular(80_000.0, 5.0, 105.0, epoch=plane.ut - 1),
                                plane.ut - 100, TARGET.normal())
    assert plane.normal == pytest.approx(-natural.normal, rel=1e-3)


def test_no_contract_is_explained():
    with pytest.raises(MissionError, match="no satellite contract"):
        mission(FakeGame([]))[0].run()
    eccentric = contract("c", ContractStatus.OFFERED, 1,
                         target=TargetOrbit(3_000_000.0, 1_000_000.0, 5.0, 10.0))
    with pytest.raises(MissionError, match="eccentric"):
        mission(FakeGame([eccentric]))[0].run()


def test_preview_changes_nothing():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 1)])
    preview = mission(game)[0].preview()
    assert preview.contract.contract_id == "c1"
    assert preview.window is not None and preview.estimate is not None
    assert game.accepted == [] and game.launched == [] and game.nodes == []


# ----------------------------------------------------------- node burns


class BurnSim(SatelliteGamePort):
    """A vessel in orbit whose node burn shrinks with the throttle."""

    def __init__(self) -> None:
        self.now = 0.0
        self.orbit = circular(80_000.0, 0.0, 0.0)
        self.node: PlannedBurn | None = None
        self.remaining = 0.0
        self.throttle = 0.0
        self.warped_to: list[float] = []
        self.stages = 0
        self.situation = "orbiting"
        self.factor = 0
        self.factors: list[int] = []
        self.panel: list[str | None] = []
        self.rcs: list[bool] = []
        self.roof = (0.0, 1.0, 0.0)
        self.aims: list[tuple[float, float, float]] = []
        self.released = 0
        self.tracking = False   # tracking panels: full light from any attitude
        self.shadow = False

    def advance(self, dt: float) -> None:
        if self.node is not None and self.throttle > 0:
            self.remaining -= 60_000.0 / 2_000.0 * self.throttle * dt
        self.now += dt * RAILS_WARP_RATES[self.factor]

    def max_rails_warp(self) -> int: return 7

    def set_rails_warp(self, factor: int) -> None:
        self.factor = factor
        self.factors.append(factor)

    def show_countdown(self, text: str | None) -> None: self.panel.append(text)

    def read_flight(self) -> FlightTelemetry:
        return FlightTelemetry("Sonda", self.situation, 80_000.0, 0.0, 2_000.0, 80_000.0, 900.0,
                               self.now, 1, None, 70_000.0, periapsis=80_000.0,
                               thrust=60_000.0, mass=2_000.0, mu=MU, body_radius=RADIUS)

    def read_engines(self) -> list[EngineState]: return [EngineState(True, True, -1)]
    def last_engine_stage(self) -> int: return 1
    def read_propulsion(self) -> Propulsion: return Propulsion(60_000.0, 320.0, 2_000.0, 1_000.0)

    def add_maneuver(self, burn: PlannedBurn) -> None:
        self.node, self.remaining = burn, burn.delta_v

    def remove_nodes(self) -> None: self.node = None
    def node_remaining_dv(self) -> float | None: return None if self.node is None else abs(self.remaining)
    def aim_at_node(self) -> None: pass
    def pointing_error(self) -> float: return 1.0
    def set_throttle(self, value: float) -> None: self.throttle = value
    def warp_to(self, ut: float) -> None: self.warped_to.append(ut); self.now = ut
    def stage(self) -> None: self.stages += 1
    def ut(self) -> float: return self.now
    def release_controls(self) -> None:
        self.throttle = 0.0
        self.released += 1

    def read_solar(self) -> SolarState:
        # Four panels round the long axis; the sun along +y.
        sideways = 1.0 if self.tracking else math.sqrt(max(0.0, 1.0 - self.roof[1] ** 2))
        light = 0.0 if self.shadow else sideways
        return SolarState(4, self.roof, (0.0, 1.0, 0.0), 2.0 * light, 50.0, 200.0,
                          exposure=light, in_shadow=self.shadow)

    def point_along(self, direction) -> None:
        self.aims.append(direction)
        self.roof = direction  # the autopilot gets there at once

    def funds(self): raise NotImplementedError
    def read_satellite_contracts(self): raise NotImplementedError
    def accept_contract(self, contract_id): raise NotImplementedError
    def decline_contract(self, contract_id): raise NotImplementedError
    def contract_status(self, contract_id): raise NotImplementedError
    def read_alarms(self): raise NotImplementedError
    def vessel_names(self): raise NotImplementedError
    def body_rotation(self, body): raise NotImplementedError
    def launch(self, craft, crew, name=None): raise NotImplementedError
    def launch_site(self): raise NotImplementedError
    def has_control(self): return True
    def point(self, pitch, heading): pass
    def set_rcs(self, on): self.rcs.append(on)
    def jettison_fairings(self): return 0
    def deploy_equipment(self): return 0
    def orbit_elements(self): return self.orbit
    def node_orbit(self, index=0): return None
    def node_soi_change(self, index=0): return None
    def orbiting_vessels(self, body, prefix): return {}
    def set_alarm(self, ut, title, description): pass
    def remove_alarms(self, title_prefix): return 0
    def scene(self): return GameScene.FLIGHT
    def active_vessel(self): return "Sonda"
    def switch_to(self, vessel): pass
    def paused(self): return False
    def show(self, notice): pass
    def close(self): pass


def test_a_node_burn_warps_close_and_stops_on_the_node():
    sim = BurnSim()
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        sim.advance(seconds)

    director = SatelliteFlightDirector(sim, FlightProfile(), sleep=sleep, clock=lambda: clock["t"])
    burn = PlannedBurn("Raise apoapsis", 2_000.0, 300.0)
    director.execute(burn)
    assert sim.node is None and sim.throttle == 0.0
    assert sim.remaining == pytest.approx(0.0, abs=0.5)
    # Warped to a little before the burn start (centred on the node).
    assert len(sim.warped_to) == 1 and sim.warped_to[0] < 2_000.0 - 5.0
    assert sim.stages == 0
    # The RCS is switched off before turning, and never on again.
    assert sim.rcs == [False]


def test_the_sun_on_the_roof_turns_the_probe_sideways():
    sim = BurnSim()          # roof along +y, the sun along +y: panels in the dark
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        sim.advance(seconds)

    director = SatelliteFlightDirector(sim, FlightProfile(), sleep=sleep, clock=lambda: clock["t"])
    state = director.face_the_sun()
    (aim,), = [sim.aims]
    assert abs(aim[1]) < 1e-9 and math.hypot(*aim) == pytest.approx(1.0)
    assert sim.rcs == [False] and sim.released == 1
    assert state.power == pytest.approx(2.0)
    # Already sideways: left alone.
    assert director.face_the_sun().power == pytest.approx(2.0) and len(sim.aims) == 1


def _sun_director(sim):
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        sim.advance(seconds)

    return SatelliteFlightDirector(sim, FlightProfile(), sleep=sleep, clock=lambda: clock["t"])


def test_tracking_panels_in_the_light_leave_the_probe_alone():
    sim = BurnSim()
    sim.tracking = True      # the sun on the roof, yet the panels turn to it
    assert _sun_director(sim).face_the_sun().power == pytest.approx(2.0)
    assert sim.aims == [] and sim.released == 0


def test_in_the_shadow_the_probe_is_not_turned():
    sim = BurnSim()
    sim.shadow = True
    state = _sun_director(sim).face_the_sun()
    assert state.in_shadow and sim.aims == []


def test_the_planet_shadow_is_behind_it():
    sun = (1.0, 0.0, 0.0)
    assert in_planet_shadow((-700_000.0, 100_000.0, 0.0), sun, 600_000.0)
    assert not in_planet_shadow((-700_000.0, 650_000.0, 0.0), sun, 600_000.0)
    assert not in_planet_shadow((700_000.0, 0.0, 0.0), sun, 600_000.0)


def test_sideways_to_sun_takes_the_smallest_turn():
    sun = (0.0, 0.0, 1.0)
    assert sideways_to_sun((1.0, 0.0, 0.0), sun) is None
    assert sideways_to_sun((math.cos(0.4), 0.0, math.sin(0.4)), sun) is None  # 23° off
    tilted = sideways_to_sun((0.6, 0.0, 0.8), sun)
    assert tilted == pytest.approx((1.0, 0.0, 0.0))
    straight = sideways_to_sun((0.0, 0.0, -1.0), sun)
    assert straight[2] == pytest.approx(0.0) and math.hypot(*straight) == pytest.approx(1.0)


def test_the_last_engine_is_never_staged_away():
    sim = BurnSim()
    sim.read_engines = lambda: [EngineState(True, False, -1)]  # out of fuel
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        sim.advance(seconds)

    director = SatelliteFlightDirector(sim, FlightProfile(), sleep=sleep, clock=lambda: clock["t"])
    director.execute(PlannedBurn("Raise apoapsis", 100.0, 300.0))
    # Stage 1 holds the last engine: stage 0 (the probe's separation) stays.
    assert sim.stages == 0
    assert sim.node is None and sim.throttle == 0.0


def test_orbit_after_matches_a_state_vector_rebuild():
    orbit = circular(80_000.0, 10.0, 50.0)
    burn = PlannedBurn("x", 300.0, 100.0, 20.0, -5.0)
    after = orbit_after(orbit, burn)
    rebuilt = orbit_from_state(MU, after.position(300.0), after.velocity(300.0), 300.0)
    assert rebuilt.semi_major_axis == pytest.approx(after.semi_major_axis)


# ---------------------------------------------------------------- countdown


def test_countdown_warp_slows_down_near_the_moment():
    assert countdown_warp_factor(5_400.0, 7) == 5        # 1,000x: 5.4 s real
    assert countdown_warp_factor(250.0, 7) == 4          # 100x: 2.5 s real
    assert countdown_warp_factor(150.0, 7) == 3          # 50x
    assert countdown_warp_factor(25.0, 7) == 2           # 10x
    assert countdown_warp_factor(1.0, 7) == 0
    assert countdown_warp_factor(1e9, 3) == 3            # never past the game's limit


def test_countdown_format():
    assert format_countdown(5_465.2) == "T-1:31:06"
    assert format_countdown(299.0) == "T-04:59"
    assert format_countdown(-3.0) == "T-00:00"


def _countdown_director(sim: BurnSim, calls: list[tuple[float, int]]) -> SatelliteFlightDirector:
    """A director over the simulation whose sleep advances game time."""
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        sim.advance(seconds)

    return SatelliteFlightDirector(sim, FlightProfile(), sleep=sleep, clock=lambda: clock["t"],
                                   on_countdown=lambda left, rate: calls.append((left, rate)))


def test_countdown_runs_to_the_window_and_cleans_up():
    sim = BurnSim()
    calls: list[tuple[float, int]] = []
    director = _countdown_director(sim, calls)
    director._count_down(3_600.0, None)
    assert 3_600.0 <= sim.now < 3_601.0
    # Fast at first, slower and slower, normal time at the end.
    assert sim.factors[0] >= 4 and sim.factors[-1] == 0
    assert sim.factors[:-1] == sorted(sim.factors[:-1], reverse=True)
    assert sim.panel[0].startswith("Launch window: T-") and sim.panel[-1] is None
    lefts = [left for left, _ in calls]
    assert lefts[-1] == 0.0 and lefts[:-1] == sorted(lefts[:-1], reverse=True)
    # The last ten seconds run in normal time.
    assert all(rate == 1 for left, rate in calls if 0 < left <= 10.0)


def test_cancelling_the_countdown_leaves_the_vessel_on_the_pad():
    sim = BurnSim()
    sim.situation = "pre_launch"
    calls: list[tuple[float, int]] = []
    director = _countdown_director(sim, calls)
    with pytest.raises(LaunchCancelled):
        director.ascend(90.0, 3_600.0, cancelled=lambda: len(calls) >= 5)
    assert sim.factor == 0 and sim.panel[-1] is None and calls[-1] == (0.0, 1)
    assert sim.stages == 0 and sim.throttle == 0.0


# ------------------------------------------------------------------ resume


def transfer_orbit(apoapsis: float, periapsis: float, inclination: float = TARGET.inclination,
                   node: float = TARGET.longitude_of_ascending_node) -> Orbit:
    """An elliptical orbit around Kerbin, apsides given as altitudes."""
    ap, pe = RADIUS + apoapsis, RADIUS + periapsis
    return Orbit(MU, (ap + pe) / 2, (ap - pe) / (ap + pe), math.radians(inclination),
                 math.radians(node), 0.3, 0.0, 0.0)


def test_mission_step_follows_the_orbit():
    assert mission_step(circular(80_000.0, 0.5, 300.0), TARGET, RADIUS) == STEP_PLANE
    in_plane = circular(80_000.0, TARGET.inclination, TARGET.longitude_of_ascending_node)
    assert mission_step(in_plane, TARGET, RADIUS) == STEP_TRANSFER
    raised = transfer_orbit(TARGET.apoapsis * 1.03, 80_000.0)
    assert mission_step(raised, TARGET, RADIUS) == STEP_PERIAPSIS
    almost = transfer_orbit(TARGET.apoapsis * 1.03, TARGET.periapsis)
    assert mission_step(almost, TARGET, RADIUS) == STEP_TRIM
    right = transfer_orbit(TARGET.apoapsis * 1.004, TARGET.periapsis * 0.996)
    assert mission_step(right, TARGET, RADIUS) == STEP_DONE


def test_a_trim_brings_a_high_apoapsis_down_for_a_few_m_s():
    almost = transfer_orbit(TARGET.apoapsis * 1.03, TARGET.periapsis)
    trim = plan_trim(almost, 0.0, TARGET, RADIUS, 75_000.0)
    assert trim.label == TRIM_APOAPSIS and -10.0 < trim.prograde < 0
    after = orbit_after(almost, trim)
    assert mission_step(after, TARGET, RADIUS) == STEP_DONE
    assert plan_trim(after, trim.ut, TARGET, RADIUS, 75_000.0) is None


MOVE_TARGET = TargetOrbit(apoapsis=147_161.0, periapsis=83_286.0, inclination=15.5,
                          longitude_of_ascending_node=107.1)


def test_a_big_apsis_burn_is_not_put_off_for_a_tiny_one():
    # Sonda Jennifer Pena, 2026-11-30: the periapsis was 2.5% low and the
    # apoapsis 10 Mm too high. The cheapest pair started with 0.3 m/s at
    # the apoapsis, 13 h away, and the probe never got to the big burn.
    probe = transfer_orbit(10_622_410.0, 81_200.0, 15.5, 107.1)
    trim = plan_trim(probe, 0.0, MOVE_TARGET, RADIUS, 75_000.0)
    assert trim.label == TRIM_APOAPSIS and trim.prograde < -700.0
    after = orbit_after(probe, trim)
    assert after.apoapsis_radius - RADIUS == pytest.approx(MOVE_TARGET.apoapsis, rel=1e-3)


def test_the_small_trim_comes_after_the_big_burn():
    probe = transfer_orbit(10_622_410.0, 81_200.0, 15.5, 107.1)
    big = plan_trim(probe, 0.0, MOVE_TARGET, RADIUS, 75_000.0)
    after = orbit_after(probe, big)
    small = plan_trim(after, big.ut + 60.0, MOVE_TARGET, RADIUS, 75_000.0)
    assert small.label == TRIM_PERIAPSIS and 0.0 < small.prograde < 2.0
    assert small.ut - big.ut < 3600.0  # half a lap of the low orbit, not 13 h


def test_the_contracts_probe_is_found_by_its_plane():
    candidates = {"Sonda": circular(24_500_000.0, 32.2, 311.6),
                  "Sonda 02": circular(14_900_000.0, 0.1, 315.1),
                  "Sonda Jennifer Pena": transfer_orbit(10_568_900.0, 79_000.0, 5.399, 107.111)}
    assert find_probe(candidates, TARGET) == "Sonda Jennifer Pena"
    assert find_probe({"Sonda": candidates["Sonda"]}, TARGET) is None


def test_an_accepted_contract_with_its_probe_in_orbit_is_resumed():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    # The apoapsis burn was flown by hand, 3% too high.
    game.probes = {"Sonda Jennifer Pena": transfer_orbit(TARGET.apoapsis * 1.03, 80_000.0),
                   "Sonda": circular(24_500_000.0, 32.2, 311.6)}
    run, director = mission(game, alarm_threshold=86_400.0)

    def execute(burn, stop=None):
        director.burns.append(burn)
        game.probes["Sonda Jennifer Pena"] = orbit_after(
            game.probes["Sonda Jennifer Pena"], burn)
        game.now = burn.ut + 30.0

    director.execute = execute
    result = run.run()
    assert game.launched == [] and director.ascents == []        # no new probe
    assert game.switches == ["Sonda Jennifer Pena"]
    assert result.vessel == "Sonda Jennifer Pena"
    assert [b.label for b in result.executed] == [RAISE_PERIAPSIS, TRIM_APOAPSIS]
    final = game.probes["Sonda Jennifer Pena"]
    assert mission_step(final, TARGET, RADIUS) == STEP_DONE


def test_the_dry_run_says_the_probe_would_be_resumed():
    game = FakeGame([contract("c1", ContractStatus.ACTIVE, 1)])
    game.probes = {"Sonda Jennifer Pena": transfer_orbit(TARGET.apoapsis, 80_000.0)}
    preview = mission(game)[0].preview()
    assert preview.probe == "Sonda Jennifer Pena" and preview.window is None


def test_an_offered_contract_never_resumes_a_probe():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 1)])
    game.probes = {"Sonda Jennifer Pena": transfer_orbit(TARGET.apoapsis, 80_000.0)}
    run, director = mission(game, wait=False)
    run.run()
    assert game.launched == ["Sonda Jane Roe"]


def test_contracts_to_move_a_vessel_are_never_taken_for_a_new_satellite():
    from ksp_control.adapters.game.satellite_text import moved_vessel

    names = ["Sonda", "Sonda Jennifer Pena", "Cruise Shannon Hill"]
    # Without the "take command" objective: the vessels of the game.
    assert moved_vessel("Posiciona Sonda Jennifer Pena en una órbita ajustada sobre Kerbin.",
                        [], names) == "Sonda Jennifer Pena"
    assert moved_vessel("Posiciona el satélite en una órbita específica sobre Kerbin.",
                        ["Construye sonda no tripulada que tenga antena"], names) is None
    # The objective names the vessel even once it is renamed or gone (seen
    # in game: "Sonda" renamed "Sonda Nicole Byrd"), and wins over a
    # shorter name in the title.
    assert moved_vessel("Posiciona Sonda en una órbita ajustada sobre Kerbin.",
                        ["Estate al mando de Sonda", "Asegúrate de que sonda tenga antena"],
                        ["Sonda Nicole Byrd"]) == "Sonda"
    named = moved_vessel("Posiciona Sonda Jennifer Pena en una órbita ajustada sobre Kerbin.",
                         ["Estate al mando de Sonda Jennifer Pena"], names)
    assert named == "Sonda Jennifer Pena"
    moving = replace(contract("move", ContractStatus.OFFERED, 900_000),
                     moves="Sonda Jennifer Pena")
    plain = contract("new", ContractStatus.OFFERED, 100_000)
    assert choose_contract([moving, plain], RADIUS).contract_id == "new"
    assert choose_contract([moving], RADIUS) is None


# ---------------------------------------------------------------- registry

KEY = "Kerbin|10568990|9937672|5.4|107.1"


def test_the_contract_key_comes_from_the_orbit_it_asks_for():
    rounded = TargetOrbit(10_568_990.0, 9_937_672.0, 5.4, 107.1)
    assert contract_key(contract("c", ContractStatus.ACTIVE, 1, target=rounded)) == KEY


def test_the_registry_file_remembers_and_forgets(tmp_path):
    from ksp_control.adapters.persistence.json_satellite_missions import JsonSatelliteMissions

    path = tmp_path / "missions.json"
    registry = JsonSatelliteMissions(path)
    assert registry.vessel_for(KEY) is None
    registry.record(KEY, "Sonda Jennifer Pena")
    assert JsonSatelliteMissions(path).vessel_for(KEY) == "Sonda Jennifer Pena"
    registry.forget(KEY)
    assert JsonSatelliteMissions(path).vessels() == {}
    path.write_text("not json", encoding="utf-8")
    assert JsonSatelliteMissions(path).vessels() == {}


def test_a_launched_probe_is_recorded_against_its_contract():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 1)])
    registry = MemoryMissions()
    mission(game, wait=False, missions=registry)[0].run()
    assert registry.records == {contract_key(game.contracts[0]): "Sonda Jane Roe"}


def test_the_recorded_probe_is_resumed_even_for_an_equatorial_orbit():
    flat = TargetOrbit(1_000_000.0, 990_000.0, 0.3, 50.0)
    accepted = contract("c1", ContractStatus.ACTIVE, 1, target=flat)
    game = FakeGame([accepted])
    # Two probes near the equator: only the record tells them apart.
    game.probes = {"Sonda 02": circular(14_900_000.0, 0.1, 315.0),
                   "Sonda Mine": circular(80_000.0, 0.2, 40.0)}
    registry = MemoryMissions({contract_key(accepted): "Sonda Mine"})
    preview = mission(game, missions=registry)[0].preview()
    assert preview.probe == "Sonda Mine"
    # Without a record the plane is not trusted: a new probe is launched.
    assert mission(game, missions=MemoryMissions())[0].preview().probe is None


def test_a_recorded_probe_that_is_gone_means_a_new_probe():
    accepted = contract("c1", ContractStatus.ACTIVE, 1)
    game = FakeGame([accepted])
    registry = MemoryMissions({contract_key(accepted): "Sonda Lost"})
    assert mission(game, missions=registry)[0].preview().probe is None


def test_the_plane_fallback_skips_probes_recorded_for_other_contracts():
    accepted = contract("c1", ContractStatus.ACTIVE, 1)
    game = FakeGame([accepted])
    game.probes = {"Sonda Other": transfer_orbit(TARGET.apoapsis, 80_000.0),
                   "Sonda Jennifer Pena": transfer_orbit(TARGET.apoapsis, 80_000.0)}
    registry = MemoryMissions({"Kerbin|1|1|5.4|107.1": "Sonda Other"})
    preview = mission(game, missions=registry)[0].preview()
    assert preview.probe == "Sonda Jennifer Pena"


# ------------------------------------------------------------------- moves

MOVE_TARGET = TargetOrbit(147_161.0, 83_286.0, 15.5, 107.1)


def _move_offer(vessel: str, reward: float = 48_575.0, cid: str = "move") -> SatelliteContract:
    return replace(contract(cid, ContractStatus.OFFERED, reward, target=MOVE_TARGET),
                   moves=vessel, title=f"Posiciona {vessel} en una órbita ajustada sobre Kerbin.")


def _move_game(*offers: SatelliteContract) -> FakeGame:
    game = FakeGame([*offers, contract("new", ContractStatus.OFFERED, 100_000)])
    game.probes = {"Sonda Jennifer Pena": transfer_orbit(TARGET.apoapsis, TARGET.periapsis),
                   "Relay Mine": circular(150_000.0, 15.5, 107.1)}
    return game


def _fly_probes(game: FakeGame, director: FakeDirector) -> None:
    """Burns change the orbit of the active probe."""
    def execute(burn, stop=None):
        director.burns.append(burn)
        name = game.active
        game.probes[name] = orbit_after(game.probes[name], burn)
        game.now = burn.ut + 30.0
    director.execute = execute


def test_a_move_of_one_of_our_probes_comes_before_a_new_probe():
    game = _move_game(_move_offer("Sonda Jennifer Pena"))
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena"}, {"Sonda Jennifer Pena": 3_000.0})
    run, director = mission(game, alarm_threshold=10 * 86_400.0, missions=registry)
    _fly_probes(game, director)
    result = run.run()
    assert game.accepted == ["move"] and game.launched == []
    assert result.vessel == "Sonda Jennifer Pena" and result.accepted
    assert result.executed[0].label == PLANE_CHANGE
    final = game.probes["Sonda Jennifer Pena"]
    assert mission_step(final, MOVE_TARGET, RADIUS) == STEP_DONE
    # The probe is now recorded for the new contract, its fuel updated.
    assert registry.records[contract_key(_move_offer("x"))] == "Sonda Jennifer Pena"
    assert registry.fuel["Sonda Jennifer Pena"] == 2_500.0


def test_a_probe_without_the_fuel_gets_its_move_declined():
    game = _move_game(_move_offer("Sonda Jennifer Pena"))
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena"}, {"Sonda Jennifer Pena": 100.0})
    mission(game, wait=False, missions=registry)[0].run()
    assert game.declined == ["move"]
    assert game.accepted == ["new"] and game.launched == ["Sonda Jane Roe"]


def test_vessels_that_are_not_contract_probes_get_their_moves_declined():
    game = _move_game(_move_offer("Relay Mine"))
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena"}, {"Sonda Jennifer Pena": 3_000.0})
    mission(game, wait=False, missions=registry)[0].run()
    assert game.declined == ["move"] and game.accepted == ["new"]


def test_moves_of_vanished_vessels_are_declined():
    """Renamed by hand ("Sonda") or gone though recorded ("Sonda Brian Watson")."""
    game = _move_game(_move_offer("Sonda", cid="renamed"),
                      _move_offer("Sonda Brian Watson", cid="gone"))
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena", "other": "Sonda Brian Watson"},
                              {"Sonda Jennifer Pena": 3_000.0})
    mission(game, wait=False, missions=registry)[0].run()
    assert game.declined == ["renamed", "gone"] and game.accepted == ["new"]


def test_without_a_registry_no_move_is_declined():
    game = _move_game(_move_offer("Relay Mine"))
    mission(game, wait=False)[0].run()
    assert game.declined == [] and game.accepted == ["new"]


def test_unknown_fuel_is_measured_by_switching_to_the_probe():
    game = _move_game(_move_offer("Sonda Jennifer Pena"))
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena"})
    run, director = mission(game, alarm_threshold=10 * 86_400.0, missions=registry)
    _fly_probes(game, director)
    run.run()
    assert game.switches[0] == "Sonda Jennifer Pena"
    assert game.accepted == ["move"]


def test_an_accepted_move_is_resumed_with_the_probe_it_names():
    accepted = replace(_move_offer("Sonda Jennifer Pena"), status=ContractStatus.ACTIVE)
    game = _move_game(accepted)
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena"}, {"Sonda Jennifer Pena": 3_000.0})
    preview = mission(game, missions=registry)[0].preview()
    assert preview.probe == "Sonda Jennifer Pena"


def test_the_dry_run_judges_the_moves_without_acting():
    game = _move_game(_move_offer("Sonda Jennifer Pena"), _move_offer("Relay Mine", cid="m2"))
    registry = MemoryMissions({KEY: "Sonda Jennifer Pena"}, {"Sonda Jennifer Pena": 100.0})
    preview = mission(game, missions=registry)[0].preview()
    assert any("declined" in line for line in preview.moves)
    assert any("Relay Mine is not one of the contract probes: would be declined" in line
               for line in preview.moves)
    assert game.declined == [] and game.accepted == [] and game.switches == []


# --------------------------------------------------------- offer cleanup


def test_offer_cleanup_judges_types_and_moves():
    from ksp_control.domain.contract_offers import (
        PART_TEST_TYPE,
        OfferCleanup,
        OfferedContract,
        movable_probes,
    )

    movable = movable_probes(["Sonda A", "Sonda Gone"], ["Sonda A", "Relay"])
    assert movable == {"Sonda A"}
    sat = "FinePrint.Contracts.SatelliteContract"
    offers = [OfferedContract("pt", "Probar X", PART_TEST_TYPE, True),
              OfferedContract("fixed", "Probar Y", PART_TEST_TYPE, False),
              OfferedContract("ours", "Posiciona Sonda A", sat, True, moves="Sonda A"),
              OfferedContract("relay", "Posiciona Relay", sat, True, moves="Relay"),
              OfferedContract("gone", "Posiciona Sonda Gone", sat, True, moves="Sonda Gone"),
              OfferedContract("new", "Posiciona el satélite", sat, True)]
    both = OfferCleanup((PART_TEST_TYPE,), movable)
    assert [o.contract_id for o in both.to_decline(offers)] == ["pt", "relay", "gone"]
    assert [o.contract_id for o in OfferCleanup(movable=movable).to_decline(offers)] == [
        "relay", "gone"]
    assert OfferCleanup((PART_TEST_TYPE,)).to_decline(offers)[0].contract_id == "pt"
    assert not OfferCleanup().active and OfferCleanup().to_decline(offers) == []


def test_with_the_turn_a_launch_waits_for_a_parked_maneuver_due_before_the_probe_parks():
    game = FakeGame([contract("c1", ContractStatus.OFFERED, 300_000)],
                    current_scene=GameScene.SPACE_CENTER)
    board = MemoryTurnBoard()
    other = MemoryFlightTurn(board, "ksp-constellation")
    other.park("CA-40-Muna-01", game.now + 1_200.0, "CA-40-Muna: ")

    def constellation(sim: FakeGame) -> None:
        if board.state.parked and sim.now >= board.state.parked[0].until_ut:
            other.unpark("CA-40-Muna-01")            # its maneuver, flown

    run, director = mission(game, player=constellation, board=board, wait=False)
    result = run.run()
    assert game.launched == ["Sonda Jane Roe"] and result.executed
    # It only went to the pad (and only then the window was worked out)
    # after the constellation's maneuver.
    (window_ut, went_at), = director.off_pad
    assert went_at > 1_000.0 + 1_200.0
