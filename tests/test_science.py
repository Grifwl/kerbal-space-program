"""Tests of the science rules, the science collector and its use by the tourist flights."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ksp_control.application.ports import KerbalHold, Notice, SciencePort
from ksp_control.adapters.persistence.json_science_spots import JsonScienceSpots
from ksp_control.application.science_collection import Moment, ScienceCollector
from ksp_control.application.tourism_campaign import CampaignOptions, TourismCampaign
from ksp_control.domain.science import (
    ExperimentState,
    ScienceResult,
    ScienceSpot,
    ScienceSubject,
    SpotMemory,
    eva_experiments_at,
    science_situation,
    spot_key,
    worth_running,
)
from ksp_control.domain.tourism import Mission
from ksp_control.application.tourism_flight import FlightReport
from tests.test_tourism import (
    FakeGame,
    FakeRecovery,
    SimulatedHop,
    SimulatedOrbit,
    _director,
    contract,
)

HOME = "Cruise John Doe"
PILOT = "Jebediah Kerman"


def subject(sid: str, science: float = 0.0, cap: float = 8.0) -> ScienceSubject:
    """A subject with the given points earned out of its cap."""
    return ScienceSubject(sid, f"Title of {sid}", science, cap)


# ----------------------------------------------------------------- domain


def test_vessel_situations_map_to_subject_situations():
    """Pad and land are SrfLanded; the air and space split at the thresholds."""
    def situation(name: str, altitude: float) -> str:
        return science_situation(name, altitude, 70_000.0, 18_000.0, 250_000.0)

    assert situation("pre_launch", 70.0) == "SrfLanded"
    assert situation("landed", 300.0) == "SrfLanded"
    assert situation("splashed", 0.0) == "SrfSplashed"
    assert situation("flying", 2_000.0) == "FlyingLow"
    assert situation("flying", 30_000.0) == "FlyingHigh"
    assert situation("sub_orbital", 75_000.0) == "InSpaceLow"
    assert situation("orbiting", 300_000.0) == "InSpaceHigh"
    # A body without air: straight from the ground to space.
    assert science_situation("orbiting", 20_000.0, 0.0, 0.0, 60_000.0) == "InSpaceLow"


def test_kerbal_experiments_follow_the_game_masks():
    """The surface sample only on the surface; the biome only where it counts."""
    assert eva_experiments_at("SrfLanded") == ["evaReport", "surfaceSample"]
    assert eva_experiments_at("FlyingLow") == ["evaReport"]
    shores = ScienceSpot("Kerbin", "FlyingLow", "Shores")
    assert spot_key("evaReport", shores) == "evaReport@KerbinFlyingLowShores"
    high = ScienceSpot("Kerbin", "FlyingHigh", "Shores")
    assert spot_key("evaReport", high) == "evaReport@KerbinFlyingHigh"
    pad = ScienceSpot("Kerbin", "SrfLanded", "Launch Pad")
    assert spot_key("surfaceSample", pad) == "surfaceSample@KerbinSrfLandedLaunchPad"


def test_worth_running_needs_points_left_and_no_result_on_the_way():
    """Done subjects, collected ones, full experiments and unavailable ones are skipped."""
    fresh = ExperimentState("0", "crewReport", "Crew Report", True, subject=subject("a"))
    assert worth_running(fresh, set())
    assert not worth_running(fresh, {"a"})
    assert not worth_running(replace(fresh, has_data=True), set())
    assert not worth_running(replace(fresh, inoperable=True), set())
    assert not worth_running(replace(fresh, available=False), set())
    assert not worth_running(replace(fresh, subject=subject("a", science=7.5)), set())
    assert worth_running(replace(fresh, subject=subject("a", science=7.5)), set(),
                         min_science=0.4)


def test_spot_memory_tries_each_spot_once():
    """After a visit nothing is pending there; another biome still is."""
    memory = SpotMemory()
    grass = ScienceSpot("Kerbin", "SrfLanded", "Grasslands")
    assert memory.pending(grass) == ["evaReport", "surfaceSample"]
    memory.tried(grass)
    assert memory.pending(grass) == []
    assert memory.pending(replace(grass, biome="Highlands")) == ["evaReport", "surfaceSample"]


# --------------------------------------------------------------- collector


@dataclass
class FakeSciencePort(SciencePort):
    """The game as the collector sees it: a capsule, its crew and one kerbal outside.

    The kerbal's experiments follow its situation like in the game: the
    EVA report anywhere, the surface sample only on the ground.
    """

    spot: ScienceSpot = field(default_factory=lambda: ScienceSpot("Kerbin", "InSpaceLow",
                                                                  "Shores", 80_000.0))
    crew_aboard: list[str] = field(default_factory=lambda: [PILOT, "Tourist Kerman"])
    pod: dict[str, ExperimentState] = field(default_factory=dict)
    # How the kerbal holds on right after stepping out.
    hold_after_exit: KerbalHold = field(
        default_factory=lambda: KerbalHold("flying", at_hatch=True, on_ladder=True))
    active: str = HOME
    hold: KerbalHold | None = None
    kerbal_data: dict[str, float] = field(default_factory=dict)
    situations: dict[str, str] = field(default_factory=dict)
    chutes: int = 0
    runs: list[tuple[str, str]] = field(default_factory=list)
    exits: int = 0
    notices: list[Notice] = field(default_factory=list)
    boarding_refused: bool = False
    # Doors opened by the craft's experiments, and storage unit collections.
    open_doors: set[str] = field(default_factory=set)
    storage_unit: bool = False
    stored: int = 0
    # Readings of the experiments before a run's result shows (0: at once).
    data_delay: int = 0
    _delayed: dict[str, int] = field(default_factory=dict)

    def science_spot(self) -> ScienceSpot | None:
        return self.spot

    def experiments(self, vessel: str) -> list[ExperimentState]:
        if vessel == HOME:
            for key in list(self._delayed):
                self._delayed[key] -= 1
                if self._delayed[key] <= 0:
                    del self._delayed[key]
                    self.pod[key] = replace(self.pod[key], has_data=True, data_value=5.0)
            return list(self.pod.values())
        if vessel != PILOT or self.hold is None:
            return []
        out = []
        for key, name in (("0", "evaReport"), ("1", "surfaceSample")):
            available = name == "evaReport" or self.hold.situation in ("landed", "splashed")
            where = "SrfLanded" if self.hold.situation == "landed" else self.spot.situation
            out.append(ExperimentState(
                key, name, name, available, has_data=key in self.kerbal_data,
                subject=subject(f"{name}@Kerbin{where}{self.spot.biome}") if available else None,
                data_value=self.kerbal_data.get(key, 0.0)))
        return out

    def run_experiment(self, vessel: str, key: str) -> None:
        self.runs.append((vessel, key))
        if vessel == HOME:
            assert not self.pod[key].has_data, "an experiment holding a result cannot run"
            assert key not in self._delayed, "an experiment already running cannot run"
            if self.data_delay:
                self._delayed[key] = self.data_delay
            else:
                self.pod[key] = replace(self.pod[key], has_data=True, data_value=5.0)
            if self.pod[key].name == "mobileMaterialsLab":
                self.open_doors.add(key)
        else:
            self.kerbal_data[key] = 8.0

    def close_covers(self, vessel: str, key: str) -> int:
        if key in self.open_doors:
            self.open_doors.remove(key)
            return 1
        return 0

    def store_experiments(self, vessel: str) -> int:
        if not self.storage_unit:
            return 0
        self.stored += 1
        # Collected: the experiments are empty again, but the ones that
        # can only run once are used up (seen in game: the Science Jr.).
        self.pod = {k: replace(e, has_data=False, data_value=0.0,
                               inoperable=e.inoperable or (e.has_data
                                                           and e.name == "mobileMaterialsLab"))
                    for k, e in self.pod.items()}
        return 1

    def eva_crew(self, vessel: str) -> list[str]:
        return [k for k in self.crew_aboard if "Tourist" not in k]

    def crew(self, vessel: str) -> list[str]:
        return list(self.crew_aboard)

    def go_eva(self, kerbal: str) -> str:
        self.exits += 1
        self.crew_aboard.remove(kerbal)
        self.active = kerbal
        self.hold = self.hold_after_exit
        self.situations[kerbal] = self.hold.situation
        return kerbal

    def kerbal_hold(self) -> KerbalHold | None:
        return self.hold if self.active == PILOT else None

    def board(self) -> None:
        assert self.hold is not None and self.hold.at_hatch
        if self.boarding_refused:
            return
        self.crew_aboard.insert(0, PILOT)
        self.hold = None
        self.active = HOME

    def deploy_kerbal_chute(self) -> bool:
        self.chutes += 1
        return True

    def vessel_situation(self, vessel: str) -> str | None:
        return None if vessel in self.crew_aboard else self.situations.get(vessel)

    def active_vessel(self) -> str | None:
        return self.active

    def switch_to(self, vessel: str) -> None:
        self.active = vessel

    def show(self, notice: Notice) -> None:
        self.notices.append(notice)


def _collector(port: FakeSciencePort, on_sleep=None, **kwargs) -> ScienceCollector:
    """A collector on the fake port whose waits only move a fake clock."""
    clock = {"now": 0.0}

    def sleep(seconds: float) -> None:
        clock["now"] += seconds
        if on_sleep is not None:
            on_sleep()

    collector = ScienceCollector(port, sleep=sleep, clock=lambda: clock["now"], **kwargs)
    collector.start_flight(HOME)
    return collector


def test_the_craft_experiments_run_without_anyone_going_out():
    """A crew report that pays runs; a spot already tried sends nobody out."""
    port = FakeSciencePort(pod={"0": ExperimentState("0", "crewReport", "Crew Report", True,
                                                     subject=subject("crew@shores", cap=5.0))})
    memory = SpotMemory()
    memory.tried(port.spot)
    collector = _collector(port, memory=memory)
    assert collector.worth_stopping(Moment.SPACE)
    collector.collect(Moment.SPACE)
    assert port.runs == [(HOME, "0")] and port.exits == 0
    assert collector.results == (ScienceResult("Title of crew@shores", 5.0, False),)
    # The report is now aboard: nothing left to do here.
    assert not collector.worth_stopping(Moment.SPACE)


def test_in_space_the_kerbal_reports_at_the_hatch_and_boards():
    """EVA report from the hatch, back aboard, and the spot is not tried again."""
    port = FakeSciencePort()
    collector = _collector(port)
    collector.collect(Moment.SPACE)
    assert port.runs == [(PILOT, "0")]
    assert PILOT in port.crew_aboard and port.active == HOME
    assert collector.results == (
        ScienceResult("Title of evaReport@KerbinInSpaceLowShores", 8.0, True),)
    assert collector.left_out == ()
    assert not collector.worth_stopping(Moment.SPACE)
    collector.collect(Moment.SPACE)
    assert port.exits == 1


def test_spots_tried_in_an_earlier_run_send_nobody_out(tmp_path):
    """Kept in the file, a spot is not tried again by the next run."""
    spots = JsonScienceSpots(tmp_path / "spots.json")
    first = FakeSciencePort()
    _collector(first, spots=spots).collect(Moment.SPACE)
    assert first.exits == 1
    assert spots.done() == {"evaReport@KerbinInSpaceLowShores"}
    # A new run, another flight over the same spot: nobody goes out.
    second = FakeSciencePort()
    collector = _collector(second, spots=JsonScienceSpots(tmp_path / "spots.json"))
    assert not collector.worth_stopping(Moment.SPACE)
    collector.collect(Moment.SPACE)
    assert second.exits == 0


def test_a_broken_spots_file_reads_as_empty(tmp_path, caplog):
    path = tmp_path / "spots.json"
    path.write_text("{not json", encoding="utf-8")
    spots = JsonScienceSpots(path)
    assert spots.done() == set()
    spots.remember({"evaReport@KerbinFlyingLowWater"})
    assert JsonScienceSpots(path).done() == {"evaReport@KerbinFlyingLowWater"}


def test_on_the_ground_the_kerbal_samples_from_the_hatch_and_boards():
    """Never letting go: EVA report and sample from the pod's side, then back in."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "SrfLanded", "Grasslands", 1.0),
                           hold_after_exit=KerbalHold("landed", at_hatch=True, on_ladder=True))
    collector = _collector(port)
    collector.collect(Moment.SURFACE)
    assert sorted(key for _, key in port.runs) == ["0", "1"]
    assert collector.left_out == () and PILOT in port.crew_aboard
    assert port.active == HOME
    assert all(r.by_kerbal for r in collector.results) and len(collector.results) == 2


def test_on_the_ground_what_the_hatch_does_not_allow_is_left():
    """On the ladder but not on the surface: only the EVA report, no drop."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "SrfLanded", "Grasslands", 1.0))
    collector = _collector(port)
    collector.collect(Moment.SURFACE)
    assert port.runs == [(PILOT, "0")]
    assert PILOT in port.crew_aboard and collector.left_out == ()


def test_under_the_parachutes_a_falling_kerbal_opens_its_own():
    """Not holding on: parachute first, the report on the way down."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "FlyingLow", "Shores", 800.0),
                           hold_after_exit=KerbalHold("flying", at_hatch=False, on_ladder=False))
    collector = _collector(port)
    collector.collect(Moment.AIR)
    assert port.chutes == 1
    assert port.runs == [(PILOT, "0")]
    assert collector.left_out == (PILOT,) and port.active == HOME


def test_a_failed_reading_outside_still_brings_the_kerbal_back_and_the_flight_goes_on():
    """Seen in game: kRPC threw reading the kerbal's experiments under the chutes."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "FlyingLow", "Grasslands", 400.0))
    readings = port.experiments

    def failing(vessel: str) -> list[ExperimentState]:
        if vessel == PILOT:
            raise TypeError("Object reference not set to an instance of an object")
        return readings(vessel)

    port.experiments = failing
    collector = _collector(port)
    collector.collect(Moment.AIR)              # no exception: the flight goes on
    assert PILOT in port.crew_aboard and port.active == HOME
    assert collector.left_out == ()


def test_under_the_parachutes_a_kerbal_that_cannot_board_holds_on_for_the_player():
    """Boarding refused: it never lets go; the player is asked to board it."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "FlyingLow", "Shores", 800.0),
                           boarding_refused=True)

    def player() -> None:
        if port.notices and PILOT not in port.crew_aboard:
            port.crew_aboard.insert(0, PILOT)
            port.active = HOME

    collector = _collector(port, on_sleep=player)
    collector.collect(Moment.AIR)
    assert port.chutes == 0 and collector.left_out == ()
    assert port.notices and PILOT in port.crew_aboard


def test_nobody_goes_out_too_close_to_the_ground():
    """Under the parachutes below the minimum height, the kerbal stays in."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "FlyingLow", "Shores", 100.0))
    collector = _collector(port)
    assert not collector.worth_stopping(Moment.AIR)
    collector.collect(Moment.AIR)
    assert port.exits == 0


def test_tourists_never_go_out():
    """Only tourists aboard (a rescue flight before the pick-up): nobody steps out."""
    port = FakeSciencePort(crew_aboard=["Tourist Kerman", "Tourist Two Kerman"])
    collector = _collector(port)
    assert not collector.worth_stopping(Moment.SPACE)
    collector.collect(Moment.SPACE)
    assert port.exits == 0


def test_the_craft_experiments_are_stored_and_closed():
    """Science Jr. doors closed; the storage unit frees the crew report for elsewhere."""
    port = FakeSciencePort(
        storage_unit=True,
        pod={"0": ExperimentState("0", "crewReport", "Crew Report", True,
                                  subject=subject("crew@shores", cap=5.0)),
             "1": ExperimentState("1", "mobileMaterialsLab", "Materials Study", True,
                                  subject=subject("mat@shores", cap=40.0))})
    memory = SpotMemory()
    memory.tried(port.spot)
    collector = _collector(port, memory=memory)
    collector.collect(Moment.SPACE)
    assert sorted(key for _, key in port.runs) == ["0", "1"]
    assert not port.open_doors and port.stored == 1
    # Same place: each subject once per flight, even with empty experiments.
    assert not collector.worth_stopping(Moment.SPACE)
    # Another place: the emptied crew report runs again.
    port.spot = replace(port.spot, biome="Water")
    port.pod = {k: replace(e, subject=subject(e.subject.subject_id.replace("shores", "water"),
                                                cap=e.subject.cap))
                for k, e in port.pod.items()}
    memory.tried(port.spot)
    collector.collect(Moment.SPACE)
    assert [key for _, key in port.runs].count("0") == 2


def test_during_the_ascent_experiments_start_without_waiting():
    """Started at the first place that pays, settled at a later look: results
    booked, doors closed, stored; the materials study used up for the flight."""
    port = FakeSciencePort(
        spot=ScienceSpot("Kerbin", "FlyingLow", "Shores", 3_000.0),
        storage_unit=True, data_delay=2,
        pod={"0": ExperimentState("0", "crewReport", "Crew Report", True,
                                  subject=subject("crew@low", cap=5.0)),
             "1": ExperimentState("1", "crewReport", "Crew Report", True,
                                  subject=subject("crew@low", cap=5.0)),
             "2": ExperimentState("2", "mobileMaterialsLab", "Materials Study", True,
                                  subject=subject("mat@low", cap=40.0))})
    waits: list[float] = []
    collector = _collector(port, on_sleep=lambda: waits.append(1.0))
    collector.climb()
    # One crew report per subject (two cabins share it); nobody went out.
    assert port.runs == [(HOME, "0"), (HOME, "2")] and port.exits == 0
    assert collector.results == () and not waits
    collector.climb()                       # results not in yet
    assert collector.results == () and port.stored == 0
    collector.climb()                       # in: booked, closed, stored
    assert sorted(r.title for r in collector.results) == ["Title of crew@low",
                                                          "Title of mat@low"]
    assert not port.open_doors and port.stored == 1
    # Higher up: the crew report runs again; the materials study is used up.
    port.pod = {k: replace(e, subject=subject(e.subject.subject_id.replace("low", "high"),
                                                cap=e.subject.cap))
                for k, e in port.pod.items()}
    collector.climb()
    assert port.runs[-1] == (HOME, "0") and len(port.runs) == 3
    collector.end_climb()                   # not seen yet: counted anyway
    assert len(collector.results) == 3 and port.stored == 2
    assert not waits and port.active == HOME


def test_the_materials_study_waits_for_space_once_the_ascent_pays_nothing():
    """Subjects of the air used up: nothing starts on the way up."""
    port = FakeSciencePort(
        spot=ScienceSpot("Kerbin", "FlyingHigh", "Shores", 30_000.0),
        pod={"2": ExperimentState("2", "mobileMaterialsLab", "Materials Study", True,
                                  subject=subject("mat@high", science=28.7, cap=28.8))})
    collector = _collector(port)
    collector.climb()
    collector.end_climb()
    assert port.runs == [] and collector.results == ()


def test_a_failure_during_the_ascent_never_reaches_the_flight():
    port = FakeSciencePort()

    def failing(vessel: str) -> list[ExperimentState]:
        raise TypeError("Object reference not set to an instance of an object")

    port.experiments = failing
    collector = _collector(port)
    collector.climb()
    collector.end_climb()
    assert collector.results == ()


def test_without_a_storage_unit_the_crew_report_runs_once():
    """The result stays in the pod's experiment: it cannot run elsewhere."""
    port = FakeSciencePort(pod={"0": ExperimentState("0", "crewReport", "Crew Report", True,
                                                     subject=subject("crew@shores", cap=5.0))})
    memory = SpotMemory()
    memory.tried(port.spot)
    collector = _collector(port, memory=memory)
    collector.collect(Moment.SPACE)
    port.spot = replace(port.spot, biome="Water")
    port.pod["0"] = replace(port.pod["0"], subject=subject("crew@water", cap=5.0))
    memory.tried(port.spot)
    assert not collector.worth_stopping(Moment.SPACE)
    assert port.runs == [(HOME, "0")]


def test_a_rescued_kerbal_goes_out_when_there_is_no_pilot():
    """A rescue flight: the rescued kerbal does the EVA report and boards again."""
    port = FakeSciencePort(crew_aboard=["Tourist Kerman", PILOT])
    collector = _collector(port)
    collector.collect(Moment.SPACE)
    assert port.exits == 1 and PILOT in port.crew_aboard


def test_on_the_pad_a_kerbal_off_the_hatch_waits_for_the_player():
    """The flight cannot leave without its pilot: the player is asked to board them."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "SrfLanded", "LaunchPad", 20.0),
                           hold_after_exit=KerbalHold("flying", at_hatch=False, on_ladder=True))
    waits = {"n": 0}

    def player() -> None:
        # The player boards the kerbal a few waits after being asked.
        if port.notices:
            waits["n"] += 1
            if waits["n"] == 3 and PILOT not in port.crew_aboard:
                port.crew_aboard.insert(0, PILOT)
                port.active = HOME

    collector = _collector(port, on_sleep=player)
    collector.collect(Moment.PAD)
    assert port.notices and PILOT in port.crew_aboard and port.active == HOME
    assert collector.left_out == ()


def test_in_space_a_kerbal_off_the_hatch_is_flown_back():
    """The rescue's jetpack routine brings a drifting kerbal back."""
    port = FakeSciencePort(hold_after_exit=KerbalHold("flying", at_hatch=False, on_ladder=False))
    flown: list[tuple[str, str]] = []

    def bring_aboard(kerbal: str, home: str) -> None:
        flown.append((kerbal, home))
        port.crew_aboard.insert(0, kerbal)
        port.active = home

    collector = _collector(port, bring_aboard=bring_aboard)
    collector.collect(Moment.SPACE)
    assert flown == [(PILOT, HOME)] and not port.notices


def test_a_new_flight_forgets_what_the_last_one_gathered():
    """Results and kerbals left out belong to one flight; the spots to the run."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "FlyingLow", "Grasslands", 800.0),
                           hold_after_exit=KerbalHold("flying", at_hatch=False, on_ladder=False))
    collector = _collector(port)
    collector.collect(Moment.AIR)
    assert collector.results and collector.left_out
    port.crew_aboard.insert(0, PILOT)
    collector.start_flight(HOME)
    assert collector.results == () and collector.left_out == ()
    assert not collector.worth_stopping(Moment.AIR)


def test_waiting_for_kerbals_left_outside_to_land():
    """The wait ends once the kerbal under its own parachute is down."""
    port = FakeSciencePort(spot=ScienceSpot("Kerbin", "FlyingLow", "Shores", 800.0),
                           hold_after_exit=KerbalHold("flying", at_hatch=False, on_ladder=False))
    ticks = {"n": 0}

    def fall() -> None:
        ticks["n"] += 1
        if ticks["n"] > 40:
            port.situations[PILOT] = "landed"

    collector = _collector(port, on_sleep=fall)
    collector.collect(Moment.AIR)
    collector.wait_for_left_out()
    assert port.situations[PILOT] == "landed"


# ------------------------------------------------------- flight and campaign


class FakeCollector:
    """Stands in for ``ScienceCollector`` in the flight: records the moments."""

    def __init__(self, hop: SimulatedHop) -> None:
        self.hop = hop
        self.moments: list[tuple[Moment, int]] = []
        self.flights: list[tuple[str, tuple[str, ...]]] = []
        self.results: tuple[ScienceResult, ...] = ()
        self.left_out: tuple[str, ...] = ()
        self.waited = False
        # Altitude of each look during the ascent.
        self.climbs: list[float] = []

    def start_flight(self, vessel: str) -> None:
        self.flights.append(vessel)

    def worth_stopping(self, moment: Moment) -> bool:
        return moment is Moment.AIR and not any(m is Moment.AIR for m, _ in self.moments)

    def climb(self) -> None:
        self.climbs.append(self.hop.read_flight().altitude)

    def end_climb(self) -> None:
        self.moments.append((Moment.CLIMB, getattr(self.hop, "physics_warp", 0)))

    def collect(self, moment: Moment) -> None:
        # The physics warp in force while the collector works.
        self.moments.append((moment, getattr(self.hop, "physics_warp", 0)))
        if moment is Moment.AIR:
            self.results = (ScienceResult("EVA Report while flying over Water", 8.0, True),)
            self.left_out = ("Jebediah Kerman",)

    def wait_for_left_out(self) -> None:
        self.waited = True


def test_hop_gathers_science_on_the_pad_under_the_chutes_and_on_the_ground():
    """Pad, chutes (physics warp stopped, then back) and ground; reported."""
    hop = SimulatedHop()
    director = _director(hop, target_apoapsis=75_000, physics_warp=2)
    fake = FakeCollector(hop)
    director._science = fake
    report = director.fly()
    assert [m for m, _ in fake.moments] == [Moment.PAD, Moment.CLIMB, Moment.AIR,
                                            Moment.SURFACE]
    # Looked at every few seconds on the way up, never above the air.
    assert len(fake.climbs) > 5 and max(fake.climbs) < 70_000
    assert dict(fake.moments)[Moment.AIR] == 0
    assert hop.physics_warp == 0 and fake.waited
    assert fake.flights == ["Hopper"]
    assert report.science == fake.results and report.left_out == ("Jebediah Kerman",)


def test_orbital_flight_gathers_science_as_soon_as_it_is_in_orbit():
    """In orbit right after the circularization, again after the orbit is counted,
    and after the deorbit burn."""
    sim = SimulatedOrbit()
    director = _director(sim)
    fake = FakeCollector(sim)
    director._science = fake
    counted: list[int] = []

    def orbit_counted() -> bool:
        # Science was already looked at once in orbit before this wait.
        counted.append(sum(m is Moment.SPACE for m, _ in fake.moments))
        return True

    director.fly(Mission.ORBITAL, orbit_counted)
    assert counted and counted[0] == 1
    spaces = [m for m, _ in fake.moments if m is Moment.SPACE]
    assert len(spaces) >= 2
    assert fake.moments[0][0] is Moment.PAD and fake.moments[-1][0] is Moment.SURFACE
    # The ascent is settled before anything is done in space.
    assert [m for m, _ in fake.moments][1] is Moment.CLIMB and fake.climbs


def test_campaign_recovers_the_kerbal_left_outside():
    """The pilot left on the ground is recovered with the vessel."""

    class LeavesThePilotOut:
        """A flight that leaves its pilot outside after a surface sample."""

        def __call__(self, mission: Mission, orbit_visited, hop_helps: bool = True):
            return FlightReport("Passatgers v1.1", True, 75_000.0, "landed",
                                science=(ScienceResult("Surface sample", 30.0, True),),
                                left_out=("Jebediah Kerman",))

    game = FakeGame([contract("p1", ["Samroda Kerman"])])
    recovery = FakeRecovery(game, ["Passatgers v1.1", "Jebediah Kerman", "Rover"])
    campaign = TourismCampaign(game, LeavesThePilotOut(), recovery,
                               CampaignOptions("Passatgers v1.1", 1_000_000,
                                               max_mission=Mission.SUBORBITAL),
                               sleep=lambda s: None)
    result = campaign.run()
    assert "Jebediah Kerman" in recovery.recovered and "Rover" not in recovery.recovered
    assert result.flights[0].report.science[0].science == 30.0


# ------------------------------------------------------ kRPC adapter


def test_an_unreadable_experiment_is_reported_once_per_eva(monkeypatch, caplog):
    """Read twice a second during an EVA, the same failure filled the log
    (seen in game: about 25 lines in 10 s); a new EVA reports it again."""
    import logging
    from types import SimpleNamespace

    from ksp_control.adapters.game import krpc_tourism
    from ksp_control.adapters.game.krpc_connection import KrpcEndpoint

    from krpc.services.krpc import NullReferenceException

    class Broken:
        @property
        def available(self):
            raise NullReferenceException("Object reference not set to an instance of an object")

    outings = [SimpleNamespace(_object_id=1, parts=SimpleNamespace(experiments=[Broken()])),
               SimpleNamespace(_object_id=2, parts=SimpleNamespace(experiments=[Broken()]))]
    game = krpc_tourism.KrpcTourismGame(KrpcEndpoint("127.0.0.1", 50000))
    monkeypatch.setattr(game, "_call", lambda action: action(None))
    current = {"vessel": outings[0]}
    monkeypatch.setattr(krpc_tourism, "_find_vessel", lambda conn, name, seen: current["vessel"])
    with caplog.at_level(logging.INFO, logger=krpc_tourism.__name__):
        for _ in range(5):
            assert game.experiments("Jebediah Kerman") == []
        current["vessel"] = outings[1]
        game.experiments("Jebediah Kerman")
    lines = [r for r in caplog.records if "left out" in r.getMessage()]
    assert len(lines) == 2
