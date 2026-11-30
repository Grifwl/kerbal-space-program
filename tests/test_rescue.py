"""Tests of the rescue of a stranded kerbal: rules, operation and campaign."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ksp_control.application import tourism_campaign

from ksp_control.application.ports import (
    DiscardOutcome,
    EvaState,
    GameUnavailableError,
    HatchSighting,
    Notice,
    RelativeState,
)
from ksp_control.adapters.persistence.json_flight_turn import MemoryFlightTurn, MemoryTurnBoard
from ksp_control.application.flight_turn import FlightTurn
from ksp_control.application.rescue_operation import (
    EVA_CLEARANCE,
    BurnMissed,
    MemoryHatchBook,
    RescueOperation,
    RescuePlan,
)
from ksp_control.application.tourism_campaign import (
    PROBE_CORE,
    CampaignError,
    StopReason,
    CampaignOptions,
    TourismCampaign,
)
from ksp_control.application.tourism_flight import (
    FlightReport,
    NoControlError,
    TourismFlightDirector,
)
from ksp_control.domain.constellation import Orbit
from ksp_control.domain.rescue import (
    INTERCEPT,
    MATCH_VELOCITY,
    HatchSpot,
    RescueContract,
    ASCENT_DOWNRANGE,
    ASCENT_TIME,
    WANTED_INTERCEPT_WAIT,
    LOWEST_PARKING,
    PHASING,
    PHASING_ORBIT,
    TRANSFER_INTERCEPT_WAIT,
    approach_velocity,
    choose_rescue,
    choose_rescues,
    closest_approach,
    estimate_rescue_time,
    facing_angle,
    hatch_direction,
    hatch_point,
    hatch_spot,
    is_low_orbit,
    intercept_wait,
    kerbal_in,
    match_velocity_burn,
    parking_altitude,
    phased_launch,
    plan_circularization,
    plan_intercept,
    plan_phasing,
    rescue_order,
    ring_target,
    roof_facing,
    solve_translation,
    synodic_period,
    true_longitude,
)
from ksp_control.domain.satellite import BodyRotation, PlannedBurn, orbit_after
from ksp_control.domain.tourism import (
    ContractStatus,
    FlightProfile,
    GameAlarm,
    Mission,
    Propulsion,
)
from ksp_control.domain.model import GameScene
from tests.test_flight_turn import TurnGame, turn_for
from tests.test_tourism import ORBIT, SUBORBITAL, FakeGame, FakeRecovery, contract

MU = 3.5316e12
RADIUS = 600_000.0


def circular(altitude: float, inclination: float = 3.0, node: float = 40.0,
             phase: float = 0.0, eccentricity: float = 0.0) -> Orbit:
    """An orbit around Kerbin, its vessel ``phase`` radians past the node at UT 0."""
    return Orbit(MU, RADIUS + altitude, eccentricity, math.radians(inclination),
                 math.radians(node), 0.0, phase, 0.0)


# ------------------------------------------------------------------- rules


def test_kerbal_names_and_low_orbits_are_read_from_the_texts():
    assert kerbal_in("Guardar Samlin Kerman") == "Samlin Kerman"
    assert kerbal_in("Rescata a Podtreyo Kerman, que está varado/a en la órbita baja de "
                     "Kerbin.") == "Podtreyo Kerman"
    assert kerbal_in("Recupera la parte de la nave") is None
    assert is_low_orbit("Rescata a Samlin Kerman, que está varado/a en la órbita baja de Kerbin.")
    assert not is_low_orbit("Rescata a Ranfredo Kerman, que está varado/a en la órbita "
                            "alrededor de Kerbin.")
    assert is_low_orbit("Rescue Bob Kerman, stranded in low orbit around Kerbin.")


def rescue(cid: str, status=ContractStatus.OFFERED, reward=80_000.0, low=True,
           kerbal="Samlin Kerman", picked_up=False) -> RescueContract:
    """A rescue contract for the tests."""
    return RescueContract(cid, f"Rescata a {kerbal.split()[0]}", status, reward, kerbal,
                          "Kerbin", low, picked_up, advance=20_000.0)


def test_the_accepted_rescue_comes_first_then_the_best_low_orbit_offer():
    offers = [rescue("a", reward=80_000), rescue("b", reward=100_000),
              rescue("high", reward=200_000, low=False)]
    assert choose_rescue(offers).contract_id == "b"
    assert choose_rescue(offers + [rescue("mine", ContractStatus.ACTIVE, 1)]).contract_id == "mine"
    assert choose_rescue([rescue("done", ContractStatus.ACTIVE, picked_up=True)]) is None
    assert choose_rescue([rescue("high", low=False)]) is None


def test_up_to_two_rescues_accepted_ones_first_then_the_best_offers():
    contracts = [rescue("a", reward=80_000), rescue("b", reward=100_000),
                 rescue("mine", ContractStatus.ACTIVE, 1), rescue("high", low=False)]
    assert [c.contract_id for c in choose_rescues(contracts, count=2)] == ["mine", "b"]
    assert [c.contract_id for c in choose_rescues(contracts, count=1)] == ["mine"]
    assert choose_rescues([], count=2) == []


def test_the_order_of_two_rescues_turns_the_plane_where_it_is_cheaper():
    low = circular(80_000.0, inclination=6.0)
    high = circular(200_000.0, inclination=1.5)
    # From the higher, slower orbit the plane change costs less.
    assert not rescue_order(low, high, RADIUS)
    assert rescue_order(high, low, RADIUS)
    # The same orbit both ways: the order given stays.
    assert rescue_order(circular(90_000.0), circular(90_000.0), RADIUS)


def test_a_phasing_orbit_brings_a_far_intercept_within_the_wait():
    # Pods at 80 and 88 km drift round each other in about 30 hours.
    first = circular(80_000.0, inclination=0.0, phase=0.0)
    lowest = RADIUS + LOWEST_PARKING
    for phase in (2.0, 3.0, 4.0, 5.0):
        second = circular(88_000.0, inclination=0.0, phase=phase)
        assert plan_intercept(first, second, 0.0, max_wait=TRANSFER_INTERCEPT_WAIT) is None
        phasing = plan_phasing(first, second, 0.0, TRANSFER_INTERCEPT_WAIT, lowest)
        assert phasing is not None and phasing.burn.label == PHASING
        assert phasing.radius >= lowest and phasing.wait <= TRANSFER_INTERCEPT_WAIT
        transfer = orbit_after(first, phasing.burn)
        circularize = plan_circularization(transfer, phasing.burn.ut + 1.0, phasing.raises)
        assert circularize.label == PHASING_ORBIT
        parked = orbit_after(transfer, circularize)
        assert parked.eccentricity < 0.001
        assert parked.semi_major_axis == pytest.approx(phasing.radius, rel=0.001)
        # From there the intercept comes when the plan said.
        burn, _ = plan_intercept(parked, second, circularize.ut + 1.0)
        assert burn.ut - phasing.burn.ut <= TRANSFER_INTERCEPT_WAIT + parked.period


def test_parking_orbit_below_the_pod_or_above_when_it_is_too_low():
    assert parking_altitude(200_000.0, 202_000.0) == pytest.approx(100_000.0)
    assert parking_altitude(80_000.0, 82_000.0) == pytest.approx(182_000.0)
    assert synodic_period(1_000.0, 1_000.0) == math.inf
    # 100 km apart in low orbit: under 3 hours for the phases to come round.
    worst = estimate_rescue_time(182_000.0, circular(81_000.0), RADIUS) / 3600.0
    timed = estimate_rescue_time(182_000.0, circular(81_000.0), RADIUS,
                                 timed_launch=True) / 3600.0
    assert 3.0 < worst < 5.0 and 2.0 < timed < 3.0


def test_the_intercept_meets_the_pod():
    pod = circular(112_000.0, phase=1.0, eccentricity=0.002)
    chaser = circular(85_000.0, phase=4.0, eccentricity=0.0005)
    burn, arrival = plan_intercept(chaser, pod, 100.0)
    assert burn.label == INTERCEPT and burn.prograde > 0 and burn.ut >= 100.0
    transfer = orbit_after(chaser, burn)
    when, distance = closest_approach(transfer, pod, arrival)
    assert distance < 1_000.0
    assert abs(when - arrival) < 120.0
    match = match_velocity_burn(transfer, pod, when)
    assert match.label == MATCH_VELOCITY
    after = orbit_after(transfer, match)
    assert math.dist(after.velocity(when + 1), pod.velocity(when + 1)) < 0.1


def test_the_intercept_from_above_burns_backwards():
    pod = circular(80_000.0, phase=0.5)
    chaser = circular(105_000.0, phase=2.0)
    burn, arrival = plan_intercept(chaser, pod, 0.0)
    assert burn.prograde < 0
    assert closest_approach(orbit_after(chaser, burn), pod, arrival)[1] < 1_000.0


def test_the_quick_intercept_wait_agrees_with_the_full_search():
    pod = circular(80_500.0, inclination=0.0, phase=2.0, eccentricity=0.0007)
    for start in (0.0, 1.0, 3.0, 5.5):
        chaser = circular(181_000.0, inclination=0.0, phase=start)
        longitude = true_longitude(chaser, 0.0)
        quick = intercept_wait(RADIUS + 181_000.0, longitude, pod, 0.0)
        burn, _ = plan_intercept(chaser, pod, 0.0)
        assert quick == pytest.approx(burn.ut, abs=90.0)


def test_a_timed_launch_aims_for_a_short_wait_for_the_intercept():
    pod = circular(80_500.0, inclination=0.05, phase=2.0)
    speed = 2 * math.pi / 21_549.425
    launch, wait = phased_launch(math.radians(247.0), speed, 0.0, -74.5577, pod,
                                 RADIUS + 181_000.0, after=120.0)
    assert 120.0 <= launch < 120.0 + 3_600.0
    assert wait == pytest.approx(WANTED_INTERCEPT_WAIT, abs=60.0)
    # Where the climb is assumed to end, the intercept is that far away.
    arrival = launch + ASCENT_TIME
    longitude = (math.radians(247.0 - 74.5577 + ASCENT_DOWNRANGE) + speed * launch)
    chaser = Orbit(MU, RADIUS + 181_000.0, 0.0, 0.0, 0.0, 0.0, longitude, arrival)
    burn, _ = plan_intercept(chaser, pod, arrival)
    assert burn.ut - arrival == pytest.approx(wait, abs=90.0)


def test_approach_slows_down_and_stops_at_the_hold_distance():
    far = approach_velocity((2_000.0, 0.0, 0.0), 40.0)
    near = approach_velocity((60.0, 0.0, 0.0), 40.0)
    assert far[0] == pytest.approx(10.0)
    assert 0 < near[0] < 3.0
    # Slow enough to stop gently (0.2 m/s^2) before the hold distance.
    assert near[0] ** 2 / (2 * 0.2) <= 20.0
    assert approach_velocity((30.0, 0.0, 0.0), 40.0) == (0.0, 0.0, 0.0)


def test_jetpack_inputs_follow_the_measured_controls():
    # Right pushes backwards, forward pushes right, up pushes up.
    columns = ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert solve_translation(columns, (0.5, 0.2, -0.3)) == pytest.approx((0.3, 0.5, 0.2))
    big = solve_translation(columns, (4.0, 0.0, 0.0))
    assert max(abs(x) for x in big) == pytest.approx(1.0)


def test_the_ring_target_leads_to_the_side_and_round_the_part():
    center = (0.0, 0.0, 5.0)  # the part is 5 m ahead of the kerbal
    side = ring_target(center, (0.0, 1.0, 0.0), 1.3, 0.0)
    assert side == pytest.approx((0.0, 0.0, 3.7))
    round_ = ring_target(center, (0.0, 1.0, 0.0), 1.3, math.pi / 2)
    assert math.dist(round_, center) == pytest.approx(1.3)
    assert round_[2] == pytest.approx(5.0)


# --------------------------------------------------------------- operation


class RescueSim:
    """The craft, the pod and a kerbal on EVA, simulated.

    Burns ordered through ``execute`` change the craft's orbit instantly.
    From the first relative reading on, the craft and the pod move in a
    straight line relative to each other (fine over a few kilometres for
    a few minutes); the engine pushes the craft where the autopilot aims.
    The kerbal on EVA moves the same way, pushed by the jetpack, whose
    controls are deliberately swapped around (see ``JETPACK``).
    """

    # Acceleration (m/s^2) each jetpack control (right, forward, up) gives.
    JETPACK = ((0.0, 0.0, -0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0))
    HATCH_ANGLE = math.radians(100.0)

    def __init__(self, chaser: Orbit, pod: Orbit, delta_v: float = 1_000.0) -> None:
        self.chaser = chaser
        self.pod = pod
        self.now = 0.0
        self.delta_v = delta_v
        self.burns: list[PlannedBurn] = []
        self.relative: tuple[list[float], list[float]] | None = None
        self.aim = (1.0, 0.0, 0.0)
        self.throttle = 0.0
        self.home_crew = ["Tourist Kerman"]
        self.eva = False
        self.eva_refused = False
        self.kerbal = [0.0, 0.0, -20.0]  # relative to the seat's part centre
        self.kerbal_speed = [0.0, 0.0, 0.0]
        self.inputs = (0.0, 0.0, 0.0)
        self.notices: list[Notice] = []
        self.manual_after: int | None = None
        self.polls = 0
        self.ladder_released = False
        self.rcs: list[bool] = []
        self.sas: list[bool] = []
        self.spin = 0.03                      # rad/s left by the close-in
        self.holding = False
        self.grabs = 0
        # The craft's roll about its axis (the part's y), in radians: it
        # turns the part, hence the hatch, round the axis.
        self.roll = 0.0
        self.face_calls = 0
        # What the kerbal climbing out of the pod shows of the pod's hatch
        # (as ``hatch_sighting`` reads it), until the jetpack moves it.
        self.exit_sighting: HatchSighting | None = None
        self.at_pod_hatch = False

    # The flight's burn routine.
    def execute(self, burn: PlannedBurn) -> None:
        self.burns.append(burn)
        self.chaser = orbit_after(self.chaser, burn)
        self.now = burn.ut + 1.0

    def sleep(self, seconds: float) -> None:
        if self.relative is not None:
            position, speed = self.relative
            push = 2.0 * self.throttle  # m/s^2 at full throttle
            for i in range(3):
                # ``speed`` is the pod's velocity relative to the craft.
                speed[i] -= self.aim[i] * push * seconds
                position[i] += speed[i] * seconds
        if self.eva and not self.holding:
            for i in range(3):
                self.kerbal_speed[i] += sum(self.JETPACK[k][i] * self.inputs[k]
                                            for k in range(3)) * seconds
                self.kerbal[i] += self.kerbal_speed[i] * seconds
        self.now += seconds

    # RescuePort -----------------------------------------------------------
    def ut(self) -> float: return self.now
    def orbit_elements(self) -> Orbit: return self.chaser
    def vessel_orbit(self, vessel: str) -> Orbit: return self.pod

    def read_propulsion(self) -> Propulsion:
        return Propulsion(thrust=20_000.0, isp=320.0, mass=10_000.0, delta_v=self.delta_v)

    relative_state_override: tuple[float, float, float] | None = None

    def relative_state(self, vessel: str) -> RelativeState:
        if self.relative_state_override is not None and vessel == "Samlin Kerman":
            return RelativeState(self.relative_state_override, (0.0, 0.0, 0.0))
        if self.relative is None:
            p = [b - a for a, b in zip(self.chaser.position(self.now), self.pod.position(self.now))]
            v = [b - a for a, b in zip(self.chaser.velocity(self.now), self.pod.velocity(self.now))]
            self.relative = (p, v)
        return RelativeState(tuple(self.relative[0]), tuple(self.relative[1]))

    def point_along(self, direction) -> None: self.aim = direction
    def pointing_error(self) -> float: return 0.0
    def set_throttle(self, value: float) -> None: self.throttle = value
    def release_controls(self) -> None: self.throttle = 0.0

    def go_eva(self, kerbal: str) -> str:
        if self.eva_refused:
            raise GameUnavailableError("every hatch is obstructed")
        self.eva = True
        self.at_pod_hatch = True
        return kerbal

    PART = "mk1pod.v2"

    def _part_axes(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        # The part's x and z axes in the sim's frame, turned by the roll.
        return ((math.cos(self.roll), 0.0, math.sin(self.roll)),
                (-math.sin(self.roll), 0.0, math.cos(self.roll)))

    def true_spot(self) -> HatchSpot:
        # The hatch where the game counts the kerbal, in the part's frame.
        x, y, z = self._hatch_at(0.0)
        return hatch_spot((x, y, z))

    def hatch_sighting(self) -> HatchSighting | None:
        if not self.eva:
            return None
        if self.at_pod_hatch:
            return self.exit_sighting
        if math.dist(self.kerbal, self._hatch()) >= self.HATCH_REACH:
            return None
        x_axis, z_axis = self._part_axes()
        k = self.kerbal
        return HatchSighting(self.PART, (sum(a * b for a, b in zip(k, x_axis)), k[1],
                                         sum(a * b for a, b in zip(k, z_axis))))

    def hatch_part(self, vessel: str) -> str: return self.PART

    def face_hatch(self, vessel: str, spot: HatchSpot, target: str) -> float:
        # Rolls the craft, at most 0.3 rad per order, until the hatch (as
        # the spot says it is) points at the kerbal (or its pod, where it
        # is before the EVA).
        self.face_calls += 1
        wanted = math.atan2(self.kerbal[2], self.kerbal[0])
        left = math.remainder(wanted - (spot.azimuth + self.roll), 2.0 * math.pi)
        step = max(-0.3, min(0.3, left))
        self.roll += step
        self.spin = 0.001 if abs(left - step) < 1e-9 else 0.05
        return math.degrees(abs(left - step))

    HATCH_HEIGHT = 0.0
    # How near the hatch the kerbal must get for the game to count it.
    HATCH_REACH = 0.5

    def _hatch_at(self, roll: float) -> tuple[float, float, float]:
        # On the ring the kerbal circles: the part's side plus the clearance.
        ring = 0.6 + EVA_CLEARANCE
        angle = self.HATCH_ANGLE - math.pi / 2.0 + roll
        return (ring * math.cos(angle), self.HATCH_HEIGHT, ring * math.sin(angle))

    def _hatch(self) -> tuple[float, float, float]:
        return self._hatch_at(self.roll)

    # Whether the game counts the kerbal at the hatch only while it holds on
    # (as seen in game: floating there, it offered to grab, not to board).
    HATCH_NEEDS_HOLD = False
    # How near a ladder (here only the hatch's) the kerbal can grab it.
    GRAB_RANGE = 0.8

    def eva_state(self, vessel: str) -> EvaState | None:
        if not self.eva:
            return None
        near = math.dist(self.kerbal, self._hatch()) < self.HATCH_REACH
        x_axis, z_axis = self._part_axes()
        return EvaState(part_center=tuple(-c for c in self.kerbal), part_axis=(0.0, 1.0, 0.0),
                        part_radius=0.6, velocity=tuple(self.kerbal_speed),
                        at_hatch=near and (self.holding or not self.HATCH_NEEDS_HOLD),
                        on_ladder=self.holding, part_name=self.PART, part_x=x_axis,
                        part_z=z_axis)

    def grab_ladder(self) -> bool:
        self.grabs += 1
        if math.dist(self.kerbal, self._hatch()) < self.GRAB_RANGE:
            # Holding on: the kerbal moves to the handhold and stops there.
            self.holding = True
            self.kerbal = list(self._hatch())
            self.kerbal_speed = [0.0, 0.0, 0.0]
        return self.holding

    def set_sas(self, on: bool) -> None: self.sas.append(on)

    def angular_speed(self) -> float:
        # The SAS slows the craft down over a few readings.
        if self.sas and self.sas[-1]:
            self.spin *= 0.5
        return self.spin

    def set_jetpack(self, on: bool) -> None: pass

    def release_ladder(self) -> None:
        self.ladder_released = True
        self.holding = False
    def free_command_seat(self, vessel: str) -> str | None: return "Mk1 Command Pod"
    def set_rcs(self, on: bool) -> None: self.rcs.append(on)
    def translate(self, right: float, forward: float, up: float) -> None:
        self.inputs = (right, forward, up)
        if any(self.inputs):
            self.at_pod_hatch = False

    def board(self) -> None:
        self.eva = False
        self.home_crew.append("Samlin Kerman")

    def crew(self, vessel: str) -> list[str]:
        self.polls += 1
        if self.polls > 100_000:
            raise AssertionError("waited forever for the kerbal to board")
        if self.manual_after is not None and self.polls > self.manual_after:
            if "Samlin Kerman" not in self.home_crew:
                self.home_crew.append("Samlin Kerman")
        return list(self.home_crew)

    def active_vessel(self) -> str: return "Cruise"
    def switch_to(self, vessel: str) -> None: pass
    def show(self, notice: Notice) -> None: self.notices.append(notice)


def _operation(sim: RescueSim, hatches: MemoryHatchBook | None = None) -> RescueOperation:
    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds
        sim.sleep(seconds)

    return RescueOperation(sim, sim.execute, sleep=sleep, clock=lambda: clock["t"],
                           interval=0.1, hatches=hatches)


PLAN = RescuePlan("r1", "Samlin Kerman", "Samlin's Pod", 60_000.0, 85_000.0, None, 40_000.0)


def _sim(**kwargs) -> RescueSim:
    # The craft's launch left it 0.4 degrees off the pod's plane.
    return RescueSim(circular(85_000.0, inclination=3.4, phase=4.0),
                     circular(112_000.0, phase=1.0, eccentricity=0.002), **kwargs)


def test_the_craft_meets_the_pod_and_the_kerbal_flies_aboard():
    sim = _sim()
    assert _operation(sim).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert [b.label for b in sim.burns] == ["Plane change", INTERCEPT, MATCH_VELOCITY]
    position, speed = sim.relative
    assert math.dist(position, (0, 0, 0)) < 40.0 + 15.0
    assert math.dist(speed, (0, 0, 0)) < 0.3
    assert "Samlin Kerman" in sim.home_crew
    assert not sim.notices                     # no help needed
    assert sim.ladder_released
    # RCS off for the whole rescue, back on afterwards.
    assert sim.rcs == [False, True]
    # The SAS steadied the craft for the EVA and was switched off after.
    assert sim.sas == [True, False]
    assert sim.spin < 0.002


def test_a_hatch_that_needs_holding_on_is_boarded_after_grabbing(caplog):
    caplog.set_level("INFO")
    sim = _sim()
    sim.HATCH_NEEDS_HOLD = True
    assert _operation(sim).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert "Samlin Kerman" in sim.home_crew and not sim.notices
    assert "grabbed a ladder" in caplog.text


def test_a_hatch_off_the_middle_is_found_by_circling_at_other_heights(caplog):
    caplog.set_level("INFO")
    sim = _sim()
    sim.HATCH_HEIGHT = 0.25                    # a little above the part's middle
    sim.HATCH_REACH = 0.15                     # and only counted right at it
    sim.GRAB_RANGE = 0.0                       # with no handhold to catch on the way
    assert _operation(sim).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert "Samlin Kerman" in sim.home_crew and not sim.notices
    assert "trying 0.25 m" in caplog.text


def test_without_enough_delta_v_the_rescue_is_given_up_before_any_burn():
    sim = _sim()
    assert not _operation(sim).pick_up(PLAN, "Cruise", spare_delta_v=20.0)
    assert sim.burns == []


def test_the_second_rescue_detours_by_a_phasing_orbit_when_the_intercept_is_far():
    # The craft holds by the first pod (80 km); the second is at 88 km.
    sim = RescueSim(circular(80_000.0, inclination=0.0, phase=0.0),
                    circular(88_000.0, inclination=0.0, phase=2.0))
    plan = replace(PLAN, max_intercept_wait=TRANSFER_INTERCEPT_WAIT,
                   lowest_radius=RADIUS + LOWEST_PARKING)
    assert _operation(sim).pick_up(plan, "Cruise", spare_delta_v=1_000.0)
    assert [b.label for b in sim.burns] == [PHASING, PHASING_ORBIT, INTERCEPT, MATCH_VELOCITY]
    assert sim.burns[2].ut - sim.burns[0].ut <= TRANSFER_INTERCEPT_WAIT + 7_200.0
    assert "Samlin Kerman" in sim.home_crew


def test_a_phasing_detour_beyond_the_spare_delta_v_burns_nothing():
    sim = RescueSim(circular(80_000.0, inclination=0.0, phase=0.0),
                    circular(88_000.0, inclination=0.0, phase=2.0))
    plan = replace(PLAN, max_intercept_wait=TRANSFER_INTERCEPT_WAIT,
                   lowest_radius=RADIUS + LOWEST_PARKING)
    assert not _operation(sim).pick_up(plan, "Cruise", spare_delta_v=60.0)
    assert sim.burns == []


def test_the_first_rescued_kerbal_moves_to_a_passenger_cabin(caplog):
    caplog.set_level("INFO")
    sim = _sim()
    moves = []
    sim.move_to_cabin = lambda vessel, kerbal: moves.append(kerbal) or "Mk1 Crew Cabin"
    _operation(sim).move_to_cabin("Samlin Kerman", "Cruise")
    assert moves == ["Samlin Kerman"]
    assert "moves to Mk1 Crew Cabin" in caplog.text
    # No room anywhere: only reported, the next EVA frees a seat as it can.
    sim.move_to_cabin = lambda vessel, kerbal: None
    _operation(sim).move_to_cabin("Samlin Kerman", "Cruise")
    assert "No passenger cabin" in caplog.text


def test_a_hatch_spot_leads_back_to_where_the_kerbal_was_seen():
    seen = (0.3, 0.2, -0.8)
    spot = hatch_spot(seen)
    direction = hatch_direction(spot, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert hatch_point((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), direction, spot) == pytest.approx(seen)
    # Further out, on the line straight out of the hatch.
    out = hatch_point((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), direction, spot, 1.5)
    assert math.hypot(out[0], out[2]) == pytest.approx(spot.distance + 1.5)


def test_rolling_about_the_nose_turns_the_hatch_to_the_target():
    nose, roof = (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)
    # The hatch on the right, the target on the belly side: a quarter turn.
    assert math.degrees(abs(facing_angle(nose, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))) == \
        pytest.approx(90.0)
    assert roof_facing(nose, roof, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)) == \
        pytest.approx((1.0, 0.0, 0.0))
    # Any case: the roll keeps the angle between roof and hatch, so the
    # new roof stands to the target as the roof stood to the hatch.
    hatch, target = (0.6, 0.1, 0.8), (-0.3, 4.0, -0.9)
    up = roof_facing(nose, roof, hatch, target)
    assert facing_angle(nose, up, target) == pytest.approx(facing_angle(nose, roof, hatch))
    assert up[1] == pytest.approx(0.0)


def _faces_the_pod(sim: RescueSim) -> bool:
    # The hatch's azimuth points where the pod was (the kerbal's start).
    hatch = sim.true_spot().azimuth + sim.roll
    return abs(math.remainder(hatch - math.atan2(-20.0, 0.0), 2.0 * math.pi)) < 0.1


def test_with_the_hatch_known_the_craft_turns_it_to_the_kerbal_who_flies_straight_in(caplog):
    caplog.set_level("INFO")
    sim = _sim()
    sim.GRAB_RANGE = 0.0                       # no handhold to catch on the way
    book = MemoryHatchBook({RescueSim.PART: sim.true_spot()})
    assert _operation(sim, book).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert "Samlin Kerman" in sim.home_crew and not sim.notices
    assert sim.face_calls > 0 and _faces_the_pod(sim)
    assert "turns its hatch towards Samlin's Pod" in caplog.text
    assert "in front of the hatch" in caplog.text
    assert "no hatch found round" not in caplog.text
    # Autopilot first with the SAS off, then the SAS holds the craft.
    assert sim.sas == [False, True, False]


def test_a_kerbal_out_of_a_pod_of_the_same_kind_shows_where_the_hatch_is(caplog):
    caplog.set_level("INFO")
    sim = _sim()
    sim.GRAB_RANGE = 0.0
    sim.exit_sighting = HatchSighting(RescueSim.PART, sim._hatch_at(0.0))
    book = MemoryHatchBook()
    assert _operation(sim, book).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert "Samlin Kerman" in sim.home_crew and not sim.notices
    assert book.spot(RescueSim.PART) == pytest.approx(sim.true_spot())
    # Learnt only once out: the craft turned then, to the kerbal.
    assert "is not known yet" in caplog.text
    assert "turns its hatch towards Samlin Kerman" in caplog.text
    assert sim.face_calls > 0 and _faces_the_pod(sim)


def test_a_hatch_found_by_circling_is_remembered():
    sim = _sim()
    book = MemoryHatchBook()
    assert _operation(sim, book).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    spot = book.spot(RescueSim.PART)
    assert spot is not None
    assert abs(math.remainder(spot.azimuth - sim.true_spot().azimuth, 2.0 * math.pi)) < 0.6
    assert sim.face_calls == 0


def test_a_hatch_not_where_expected_is_searched_for_and_corrected(caplog):
    caplog.set_level("INFO")
    sim = _sim()
    sim.GRAB_RANGE = 0.0
    true = sim.true_spot()
    wrong = HatchSpot(true.azimuth + 2.0, true.height, true.distance)
    book = MemoryHatchBook({RescueSim.PART: wrong})
    assert _operation(sim, book).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert "Samlin Kerman" in sim.home_crew and not sim.notices
    assert "no hatch where it was expected" in caplog.text
    corrected = book.spot(RescueSim.PART)
    # Seen where the game first counted the kerbal: at the edge of its reach.
    assert abs(math.remainder(corrected.azimuth - true.azimuth, 2.0 * math.pi)) < 0.7


def test_the_hatch_book_keeps_its_spots_in_a_file(tmp_path):
    from ksp_control.adapters.persistence.json_hatches import JsonHatchBook

    path = tmp_path / "data" / "hatches.json"
    spot = HatchSpot(azimuth=-1.2, height=0.15, distance=0.85)
    JsonHatchBook(path).remember("mk1pod.v2", spot)
    again = JsonHatchBook(path).spot("mk1pod.v2")
    assert again is not None
    assert (again.azimuth, again.height, again.distance) == pytest.approx(
        (spot.azimuth, spot.height, spot.distance), abs=1e-3)
    assert JsonHatchBook(path).spot("mk2LanderCabin") is None
    path.write_text("{broken", encoding="utf-8")
    assert JsonHatchBook(path).spot("mk1pod.v2") is None


def test_a_refused_eva_falls_back_to_the_player():
    sim = _sim()
    sim.eva_refused = True
    sim.relative_state_override = (0.0, 0.0, 10.0)   # the pod is near: nothing to fetch
    sim.manual_after = 5                       # the player boards the kerbal
    assert _operation(sim).pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    assert "Samlin Kerman" in sim.home_crew
    assert sim.notices and "by hand" in sim.notices[0].text


# ---------------------------------------------------------------- campaign


class RescueGame(FakeGame):
    """The tourism fake, with rescue contracts and their pods."""

    def __init__(self, tourists, rescues, **kwargs) -> None:
        super().__init__(tourists, **kwargs)
        self.rescues = {r.contract_id: r for r in rescues}
        self.pods: dict[str, str] = {}
        self.picked_up: list[str] = []
        self.discarded: list[str] = []
        # What the game answers when asked to discard a pod, if not done.
        self.refuse_discard: DiscardOutcome | None = None

    # Contracts of both kinds share accept and status.
    def accept_contract(self, contract_id: str) -> None:
        if contract_id in self.rescues:
            r = self.rescues[contract_id]
            self.rescues[contract_id] = replace(r, status=ContractStatus.ACTIVE)
            self.pods[r.kerbal] = f"{r.kerbal.split()[0]}'s Pod"
            return
        super().accept_contract(contract_id)

    def contract_status(self, contract_id: str) -> ContractStatus:
        if contract_id in self.rescues:
            return self.rescues[contract_id].status
        return super().contract_status(contract_id)

    def finish_flight(self) -> None:
        super().finish_flight()
        for cid, r in list(self.rescues.items()):
            if r.kerbal in self.picked_up:
                self.rescues[cid] = replace(r, status=ContractStatus.COMPLETED)

    # RescuePort, the part the campaign uses.
    def read_rescue_contracts(self) -> list[RescueContract]:
        return [r for r in self.rescues.values()
                if r.status in (ContractStatus.OFFERED, ContractStatus.ACTIVE)]

    def rescue_vessel(self, kerbal: str) -> str | None:
        return self.pods.get(kerbal)

    def discard_abandoned_vessel(self, vessel: str) -> DiscardOutcome:
        if self.refuse_discard is not None:
            return self.refuse_discard
        self.discarded.append(vessel)
        return DiscardOutcome.DISCARDED

    def vessel_orbit(self, vessel: str) -> Orbit:
        return circular(112_000.0)

    def body_rotation(self, body: str) -> BodyRotation:
        return BodyRotation(0.0, 1.0, 2 * math.pi / 21_549.425, RADIUS, MU)


class RescueFlight:
    """Stands in for the flight; picks the kerbal up when given a rescue."""

    def __init__(self, game: RescueGame, no_control: bool = False) -> None:
        self.game = game
        self.no_control = no_control
        self.rescues: list[tuple[RescuePlan, ...]] = []

    def __call__(self, mission, orbit_visited, hop_helps=True, rescues=()) -> FlightReport:
        self.rescues.append(tuple(rescues))
        if self.no_control:
            raise NoControlError("Cruise cannot be controlled")
        self.game.picked_up.extend(r.kerbal for r in rescues)
        return FlightReport("Passatgers v1.1", True, 112_000.0, "splashed", reached_orbit=True,
                            rescued=tuple(r.kerbal for r in rescues))


def _rescue_campaign(game: RescueGame, flight: RescueFlight | None = None,
                     turn: FlightTurn | None = None, **options):
    recovery = FakeRecovery(game, ["Passatgers v1.1"])
    fly = flight or RescueFlight(game)
    options.setdefault("max_flights", 1)
    campaign = TourismCampaign(game, fly, recovery,
                               CampaignOptions("Passatgers v1.1", math.inf, rescue=True,
                                               **options),
                               sleep=lambda s: None, rescue_port=game, turn=turn)
    return campaign, fly


def _orbit_tourists():
    return [contract("t1", ["Lanfala Kerman", "Seebreto Kerman"],
                     destinations=(SUBORBITAL, ORBIT))]


def _two_rescues():
    return [rescue("r1"), rescue("r2", reward=90_000, kerbal="Podtreyo Kerman"),
            rescue("r3", reward=50_000, kerbal="Bill Kerman")]


def test_a_rescue_flight_goes_without_pilot_and_completes_the_rescue():
    # Every passenger seat taken: one rescue, for the pilot's seat.
    game = RescueGame(_orbit_tourists(), _two_rescues(), capacity=3)
    campaign, fly = _rescue_campaign(game, seats=2)
    result = campaign.run()
    (craft, crew), = game.launches
    assert crew == ["Lanfala Kerman", "Seebreto Kerman"]     # no pilot aboard
    (plan,), = fly.rescues
    assert plan.kerbal == "Podtreyo Kerman" and plan.vessel == "Podtreyo's Pod"
    assert plan.parking_altitude == pytest.approx(212_000.0)
    assert plan.window is not None and plan.planned_intercept_wait is None
    assert plan.max_intercept_wait is None                    # bounded by the parking orbit
    flight, = result.flights
    assert flight.pilot == PROBE_CORE and flight.rescued == ("Podtreyo Kerman",)
    assert flight.mission is Mission.ORBITAL
    # Only what is paid on completion counts for the flight.
    assert flight.contract_rewards >= 70_000.0
    assert game.rescues["r2"].status is ContractStatus.COMPLETED
    assert game.rescues["r1"].status is ContractStatus.OFFERED   # one at a time


def test_by_default_one_rescue_even_with_empty_seats():
    game = RescueGame(_orbit_tourists(), _two_rescues())     # 2 tourists, 4 seats
    campaign, fly = _rescue_campaign(game)
    campaign.run()
    (only,), = fly.rescues
    assert only.kerbal == "Podtreyo Kerman"
    assert game.rescues["r1"].status is ContractStatus.OFFERED


def test_an_empty_passenger_seat_takes_two_rescues_never_more():
    game = RescueGame(_orbit_tourists(), _two_rescues())     # 2 tourists, 4 seats
    campaign, fly = _rescue_campaign(game, max_rescues=2)
    result = campaign.run()
    (first, second), = fly.rescues
    assert {first.kerbal, second.kerbal} == {"Podtreyo Kerman", "Samlin Kerman"}
    # The launch is for the first pod; the second is reached from it, with
    # a phasing orbit if the intercept would be too far away.
    assert first.window is not None and second.window is None
    assert first.max_intercept_wait is None
    assert second.max_intercept_wait == TRANSFER_INTERCEPT_WAIT
    assert second.lowest_radius == pytest.approx(RADIUS + 75_000.0)
    assert second.duration > first.duration
    flight, = result.flights
    assert set(flight.rescued) == {"Podtreyo Kerman", "Samlin Kerman"}
    assert flight.completed == 3                              # both rescues and the tourists
    assert flight.contract_rewards >= 130_000.0
    assert game.rescues["r3"].status is ContractStatus.OFFERED   # never a third


def test_two_rescues_go_in_the_cheaper_order():
    game = RescueGame([], [rescue("r1"), rescue("r2", reward=90_000, kerbal="Podtreyo Kerman")])
    # Podtreyo, the best paid, is chosen first, but Samlin's pod is the one
    # whose plane is cheaper to leave: it is higher, so slower.
    orbits = {"Podtreyo's Pod": circular(80_000.0, inclination=6.0),
              "Samlin's Pod": circular(200_000.0, inclination=1.5)}
    game.vessel_orbit = lambda vessel: orbits[vessel]
    campaign, fly = _rescue_campaign(game, max_rescues=2)
    campaign.run()
    (first, second), = fly.rescues
    assert (first.kerbal, second.kerbal) == ("Samlin Kerman", "Podtreyo Kerman")
    # The launch goes for Samlin's pod.
    assert first.parking_altitude == pytest.approx(100_000.0)


def test_a_craft_with_fewer_free_seats_than_planned_leaves_the_second_rescue():
    # Planned with the 4 seats assumed; the craft on the pad has only 2.
    game = RescueGame(_orbit_tourists(), _two_rescues(), capacity=3)
    campaign, fly = _rescue_campaign(game, max_rescues=2)
    result = campaign.run()
    (only,), = fly.rescues
    assert only.kerbal == "Podtreyo Kerman"
    assert result.flights[0].rescued == ("Podtreyo Kerman",)
    assert game.rescues["r1"].status is ContractStatus.ACTIVE   # kept for next time


def test_an_alarm_within_the_second_rescue_postpones_only_that_one():
    game = RescueGame(_orbit_tourists(), _two_rescues())
    probe, _ = _rescue_campaign(RescueGame(_orbit_tourists(), _two_rescues()), max_rescues=2)
    probe.run()
    (first, second), = probe._fly.rescues
    # Between the end of the first rescue and the end of the second.
    game.alarms = [GameAlarm("Other mission", (first.duration + second.duration) / 2.0)]
    campaign, fly = _rescue_campaign(game, max_rescues=2)
    campaign.run()
    (only,), = fly.rescues
    assert only.kerbal == first.kerbal
    assert game.rescues[second.contract_id].status is ContractStatus.ACTIVE


def test_the_empty_pod_of_a_completed_rescue_is_discarded():
    game = RescueGame([], [rescue("r1")])
    campaign, fly = _rescue_campaign(game)
    campaign.run()
    assert game.rescues["r1"].status is ContractStatus.COMPLETED
    assert game.discarded == ["Samlin's Pod"]


def test_the_pod_is_kept_when_the_player_asks_for_it():
    game = RescueGame([], [rescue("r1")])
    campaign, fly = _rescue_campaign(game, discard_rescue_pods=False)
    campaign.run()
    assert game.discarded == []


def test_the_pod_stays_while_the_rescue_is_not_completed():
    game = RescueGame([], [rescue("r1")])

    class GivenUp(RescueFlight):
        """Flies the rescue but never picks the kerbal up."""

        def __call__(self, mission, orbit_visited, hop_helps=True, rescues=()):
            self.rescues.append(tuple(rescues))
            return FlightReport("Passatgers v1.1", True, 112_000.0, "splashed",
                                reached_orbit=True, given_up=tuple(r.kerbal for r in rescues))

    campaign, fly = _rescue_campaign(game, GivenUp(game))
    campaign.run()
    assert game.rescues["r1"].status is ContractStatus.ACTIVE
    assert game.discarded == []


def test_a_pod_the_game_will_not_discard_is_only_reported(caplog):
    game = RescueGame([], [rescue("r1")])
    game.refuse_discard = DiscardOutcome.AMBIGUOUS
    campaign, fly = _rescue_campaign(game)
    result = campaign.run()
    assert result.flights[0].rescued == ("Samlin Kerman",)
    assert "several vessels share that name" in caplog.text


def test_an_equatorial_pod_gets_a_launch_timed_for_the_intercept():
    game = RescueGame(_orbit_tourists(), [rescue("r1")])
    game.vessel_orbit = lambda vessel: circular(80_500.0, inclination=0.05, phase=2.0)
    campaign, fly = _rescue_campaign(game)
    campaign.run()
    (plan,), = fly.rescues
    assert plan.planned_intercept_wait == pytest.approx(WANTED_INTERCEPT_WAIT, abs=60.0)
    assert plan.window.heading == 90.0
    # Timed: the parking orbit stays nearer the pod (cheaper), 40 km above.
    assert plan.parking_altitude == pytest.approx(120_500.0)
    # Waiting on the pad, the timed intercept and an hour of flight.
    assert plan.duration < 5 * 3_600.0


def test_an_alarm_within_the_rescue_flight_postpones_the_rescue():
    game = RescueGame(_orbit_tourists(), [rescue("r1")])
    # Clear of a plain flight (60 min), not of a rescue flight (hours).
    game.alarms = [GameAlarm("Other mission", 5 * 3_600.0)]
    campaign, fly = _rescue_campaign(game)
    campaign.run()
    assert fly.rescues == [()]
    (craft, crew), = game.launches
    assert crew[0] in ("Jebediah Kerman", "Valentina Kerman")  # with a pilot
    assert game.rescues["r1"].status is ContractStatus.ACTIVE   # kept for next time


def test_a_launch_window_over_an_hour_away_postpones_the_rescue(monkeypatch, caplog):
    # No warp over an hour (the player's rule): every window counts as far.
    caplog.set_level("INFO")
    monkeypatch.setattr(tourism_campaign, "MAX_LAUNCH_WAIT", 1.0)
    game = RescueGame(_orbit_tourists(), [rescue("r1")])
    campaign, fly = _rescue_campaign(game)
    campaign.run()
    assert fly.rescues == [()]
    (craft, crew), = game.launches
    assert crew[0] in ("Jebediah Kerman", "Valentina Kerman")  # tourists with a pilot
    assert game.rescues["r1"].status is ContractStatus.ACTIVE   # kept for a later round
    assert "launch window is" in caplog.text


def test_a_rescue_flies_even_without_tourists():
    game = RescueGame([], [rescue("r1")])
    campaign, fly = _rescue_campaign(game)
    result = campaign.run()
    assert game.launches == [("Passatgers v1.1", [])]
    assert result.flights[0].rescued == ("Samlin Kerman",)


def test_offers_outside_low_orbit_are_left_alone():
    game = RescueGame(_orbit_tourists(), [rescue("high", low=False)])
    campaign, fly = _rescue_campaign(game)
    campaign.run()
    assert fly.rescues == [()]
    assert game.rescues["high"].status is ContractStatus.OFFERED


def test_a_craft_without_probe_core_is_recovered_from_the_pad():
    game = RescueGame(_orbit_tourists(), [rescue("r1")])
    campaign, fly = _rescue_campaign(game, RescueFlight(game, no_control=True))
    with pytest.raises(CampaignError, match="probe core"):
        campaign.run()


# ------------------------------------------------------------------ director


class _Rescuer:
    """Stands in for the rescue operation inside the flight director."""

    def __init__(self, picks: dict[str, bool]) -> None:
        self.picks = picks
        self.calls: list[tuple] = []

    def pick_up(self, plan, home, spare):
        self.calls.append(("pick_up", plan.kerbal, round(spare)))
        return self.picks[plan.kerbal]

    def move_to_cabin(self, kerbal, home):
        self.calls.append(("move_to_cabin", kerbal))


class _DirectorPort:
    """The few game reads ``_pick_up_all`` makes."""

    def read_propulsion(self) -> Propulsion:
        return Propulsion(thrust=20_000.0, isp=320.0, mass=10_000.0, delta_v=600.0)

    def vessel_orbit(self, vessel: str) -> Orbit:
        return circular(80_000.0)


def _director_with(picks: dict[str, bool]):
    port = _DirectorPort()
    director = TourismFlightDirector(port, FlightProfile(), rescue_port=port)
    director._rescuer = _Rescuer(picks)
    director._vessel = "Cruise"
    second = replace(PLAN, contract_id="r2", kerbal="Podtreyo Kerman", vessel="Podtreyo's Pod")
    director._rescues = (PLAN, second)
    telemetry = SimpleNamespace(mu=MU, body_radius=RADIUS)
    director._pick_up_all(telemetry, deorbit=100.0)
    return director


def test_between_two_rescues_the_first_kerbal_moves_to_a_cabin():
    director = _director_with({"Samlin Kerman": True, "Podtreyo Kerman": True})
    assert [c[:2] for c in director._rescuer.calls] == [
        ("pick_up", "Samlin Kerman"), ("move_to_cabin", "Samlin Kerman"),
        ("pick_up", "Podtreyo Kerman")]
    # What each rescue may spend: beyond the way home, the reserve and margin.
    assert director._rescuer.calls[0][2] == 600 - 100 - 100 - 30
    assert director._rescued == ["Samlin Kerman", "Podtreyo Kerman"]


def test_a_rescue_given_up_does_not_stop_the_next_one():
    director = _director_with({"Samlin Kerman": False, "Podtreyo Kerman": True})
    assert [c[:2] for c in director._rescuer.calls] == [
        ("pick_up", "Samlin Kerman"), ("pick_up", "Podtreyo Kerman")]
    assert director._rescued == ["Podtreyo Kerman"]
    assert director._given_up == ["Samlin Kerman"]


# --------------------------------------------------------- the shared turn


def _campaign_turn(board: MemoryTurnBoard, game: TurnGame | None = None) -> FlightTurn:
    """The campaign's side of the turn, over a game seen as the turn sees it."""
    return turn_for(game or TurnGame(current_scene=GameScene.SPACE_CENTER, active=None), board,
                    "ksp-tourism")


class TurnWatchingFlight(RescueFlight):
    """Records who held the turn during each flight."""

    def __init__(self, game: RescueGame, board: MemoryTurnBoard) -> None:
        super().__init__(game)
        self.board = board
        self.holders: list[str | None] = []

    def __call__(self, mission, orbit_visited, hop_helps=True, rescues=()) -> FlightReport:
        holder = self.board.state.holder
        self.holders.append(None if holder is None else holder.script)
        return super().__call__(mission, orbit_visited, hop_helps, rescues)


def test_each_round_waits_for_the_turn_and_gives_it_up_once_recovered():
    # One passenger seat: the two tourists fly one round each.
    game = RescueGame(_orbit_tourists(), [], capacity=2)
    board = MemoryTurnBoard()
    satellite = MemoryFlightTurn(board, "ksp-satellite")
    satellite.take("contract")
    turn_game = TurnGame(current_scene=GameScene.SPACE_CENTER, active=None)
    sleeps = {"n": 0}

    def satellite_finishes(sim: TurnGame) -> None:
        sleeps["n"] += 1
        if sleeps["n"] == 3:
            satellite.release()

    turn_game.on_sleep.append(satellite_finishes)
    flight = TurnWatchingFlight(game, board)
    campaign, _ = _rescue_campaign(game, flight, turn=_campaign_turn(board, turn_game),
                                   max_flights=2, seats=1)
    result = campaign.run()
    assert len(result.flights) == 2 and sleeps["n"] >= 3
    assert flight.holders == ["ksp-tourism", "ksp-tourism"]
    assert board.state.holder is None


def test_alarms_of_scripts_waiting_for_them_do_not_ground_the_campaign():
    game = RescueGame(_orbit_tourists(), [])
    game.alarms = [GameAlarm("Sonda Bob: Raise apoapsis", 600.0)]
    board = MemoryTurnBoard()
    MemoryFlightTurn(board, "ksp-satellite").park("Sonda Bob", 5_000.0, "Sonda Bob: ")
    campaign, _ = _rescue_campaign(game, turn=_campaign_turn(board))
    result = campaign.run()
    assert len(result.flights) == 1
    # The same alarm, with nobody waiting for it, is the player's.
    alone, _ = _rescue_campaign(RescueGame(_orbit_tourists(), []))
    alone._game.alarms = game.alarms
    assert alone.run().reason is StopReason.ALARM


def test_with_the_turn_an_alarm_does_not_postpone_the_second_rescue():
    game = RescueGame(_orbit_tourists(), _two_rescues())
    probe, _ = _rescue_campaign(RescueGame(_orbit_tourists(), _two_rescues()), max_rescues=2)
    probe.run()
    (first, second), = probe._fly.rescues
    game.alarms = [GameAlarm("Other mission", (first.duration + second.duration) / 2.0)]
    campaign, fly = _rescue_campaign(game, max_rescues=2, turn=_campaign_turn(MemoryTurnBoard()))
    campaign.run()
    (one, two), = fly.rescues
    assert {one.kerbal, two.kerbal} == {first.kerbal, second.kerbal}


def test_with_the_turn_a_vessel_the_player_flies_keeps_the_campaign_on_the_ground():
    game = RescueGame(_orbit_tourists(), [])
    board = MemoryTurnBoard()
    turn = _campaign_turn(board, TurnGame(active="Rover", situation="flying"))
    campaign, fly = _rescue_campaign(game, turn=turn)
    with pytest.raises(CampaignError, match="Rover is in flight"):
        campaign.run()
    assert fly.rescues == [] and board.state.holder is None
    # A vessel a script parked in orbit is no obstacle.
    parked = TurnGame(active="Sonda Bob", situation="orbiting")
    MemoryFlightTurn(board, "ksp-satellite").park("Sonda Bob", 9_000.0)
    campaign, fly = _rescue_campaign(RescueGame(_orbit_tourists(), []),
                                     turn=_campaign_turn(board, parked))
    assert len(campaign.run().flights) == 1


def test_a_burn_missed_while_parked_is_planned_again():
    sim = _sim()
    original = sim.execute
    missed = {"n": 0}

    def execute(burn: PlannedBurn) -> None:
        if burn.label == INTERCEPT and not missed["n"]:
            # The turn came back too late: nothing burnt, time went by.
            missed["n"] += 1
            sim.now = burn.ut + 600.0
            raise BurnMissed("Intercept was due 600 s ago")
        original(burn)

    sim.execute = execute
    operation = RescueOperation(sim, execute, sleep=sim.sleep, clock=lambda: sim.now,
                                interval=0.1)
    assert operation.pick_up(PLAN, "Cruise", spare_delta_v=500.0)
    labels = [b.label for b in sim.burns]
    # The plane change flew; the missed intercept was planned again.
    assert missed["n"] == 1 and labels.count(INTERCEPT) == 1 and labels[-1] == MATCH_VELOCITY
    assert "Samlin Kerman" in sim.home_crew


class _ParkingGame:
    """The tourist craft's game, as the director's parking sees it."""

    def __init__(self, turn_game: TurnGame) -> None:
        self.turn_game = turn_game
        self.nodes: list[PlannedBurn] = []
        self.alarms: list[tuple[float, str]] = []
        self.calls: list[str] = []

    # The director's game.
    def read_flight(self):
        return SimpleNamespace(vessel=self.turn_game.active, ut=self.turn_game.now, altitude=0.0)

    def remove_nodes(self) -> None: self.nodes.clear()
    def release_controls(self) -> None: self.calls.append("release")
    def aim_at_node(self) -> None: self.calls.append("aim")

    # The rescue port's alarms and nodes.
    def add_maneuver(self, burn: PlannedBurn) -> None: self.nodes.append(burn)

    def set_alarm(self, ut: float, title: str, description: str) -> None:
        self.alarms.append((ut, title))
        self.turn_game.alarms.append((ut, title))

    def remove_alarms(self, title_prefix: str) -> int:
        self.alarms = [a for a in self.alarms if not a[1].startswith(title_prefix)]
        return self.turn_game.remove_alarms(title_prefix)


def _parking_director(turn_game: TurnGame, board: MemoryTurnBoard):
    game = _ParkingGame(turn_game)
    turn = turn_for(turn_game, board, "ksp-tourism")
    director = TourismFlightDirector(game, FlightProfile(), rescue_port=game, turn=turn,
                                     sleep=lambda s: turn_game.tick(s))
    director._vessel = "Cruise Ann"
    return director, game


def test_a_far_rescue_burn_parks_the_craft_and_takes_it_back_at_its_alarm():
    turn_game = TurnGame(active="Cruise Ann")
    board = MemoryTurnBoard()
    director, game = _parking_director(turn_game, board)
    burn = PlannedBurn(PHASING, 20_000.0, 12.0)
    seen = {"parked": False}
    turn_game.on_sleep.append(
        lambda sim: seen.update(parked=seen["parked"] or bool(board.state.parked)))
    director._park_until(burn, 20_000.0)
    # Parked meanwhile, back at the alarm (a few minutes before the burn),
    # the node set again and aimed at.
    assert seen["parked"] and board.state.parked == ()
    assert board.state.holder.script == "ksp-tourism"
    assert 19_000.0 < turn_game.now < 20_000.0
    assert game.nodes == [burn] and game.calls == ["release", "aim"]
    assert turn_game.alarms == [] and turn_game.unpauses == 1


def test_a_far_rescue_burn_whose_moment_went_by_is_missed():
    turn_game = TurnGame(active="Cruise Ann")
    board = MemoryTurnBoard()
    director, game = _parking_director(turn_game, board)
    satellite = MemoryFlightTurn(board, "ksp-satellite")
    flying = {"started": False}

    def satellite_flight(sim: TurnGame) -> None:
        # Another script flies through the craft's alarm and well past
        # its burn.
        if board.state.parked and board.state.holder is None and not flying["started"]:
            flying["started"] = True
            satellite.take("contract")
            sim.warp = 0
        if sim.now > 21_000.0:
            satellite.release()
            sim.current_scene, sim.active = GameScene.SPACE_CENTER, None
        elif board.state.holder is not None and board.state.holder.script == "ksp-satellite":
            sim.now += 50.0

    turn_game.on_sleep.append(satellite_flight)
    with pytest.raises(BurnMissed):
        director._park_until(PlannedBurn(PHASING, 20_000.0, 12.0), 20_000.0)
    assert game.nodes == []


def test_a_rescue_craft_waits_for_its_window_off_the_pad():
    game = RescueGame([], [rescue("r1")])
    events: list[tuple[str, float | None]] = []
    game_launch = game.launch

    def launch(craft, crew, name=None):
        events.append(("launch", None))
        return game_launch(craft, crew, name)

    game.launch = launch
    recovery = FakeRecovery(game, ["Passatgers v1.1"])
    fly = RescueFlight(game)
    campaign = TourismCampaign(game, fly, recovery,
                               CampaignOptions("Passatgers v1.1", math.inf, rescue=True,
                                               max_flights=1),
                               sleep=lambda s: None, rescue_port=game,
                               wait_to_launch=lambda ut: events.append(("wait", ut)))
    campaign.run()
    (plan,), = fly.rescues
    assert events == [("wait", plan.window.ut), ("launch", None)]


def test_a_tourist_round_waits_for_a_parked_probe_due_during_the_flight():
    game = RescueGame(_orbit_tourists(), [])
    board = MemoryTurnBoard()
    turn_game = TurnGame(current_scene=GameScene.SPACE_CENTER, active=None)
    satellite = MemoryFlightTurn(board, "ksp-satellite")
    satellite.park("Sonda Bob", 1_800.0, "Sonda Bob: ")

    def probe_maneuvers(sim: TurnGame) -> None:
        if sim.now >= 1_800.0 and board.state.parked:
            satellite.unpark("Sonda Bob")             # flown, and done

    turn_game.on_sleep.append(probe_maneuvers)
    flight = TurnWatchingFlight(game, board)
    campaign, _ = _rescue_campaign(game, flight, turn=_campaign_turn(board, turn_game))
    assert len(campaign.run().flights) == 1
    assert turn_game.now >= 1_800.0                    # it flew only afterwards


def test_rescues_wait_when_a_parked_probe_is_due_before_the_rescue_flight_is_back():
    game = RescueGame(_orbit_tourists(), [rescue("r1")])
    board = MemoryTurnBoard()
    # Later than a plain flight (75 min), before the rescue would be back.
    MemoryFlightTurn(board, "ksp-satellite").park("Sonda Bob", 3 * 3_600.0, "Sonda Bob: ")
    campaign, fly = _rescue_campaign(game, turn=_campaign_turn(board))
    campaign.run()
    assert fly.rescues == [()]                         # tourists only, with a pilot
    assert game.rescues["r1"].status is ContractStatus.ACTIVE
