"""Use case: earn funds flying tourists to space and back, over and over.

Each round of the campaign:

1. stops when the funds reach the target;
2. picks the tourists of the next flight (tourists of accepted contracts
   first, then offers to fill the seats) and accepts the offers; a
   contract with more tourists than seats is split over several flights;
   suborbital and orbital tourists fly together, and the flight is orbital
   as soon as one of them wants an orbit;
3. launches the craft with a pilot (taking turns) and the tourists;
4. flies the mission (``TourismFlightDirector``), staying in orbit until
   the game counts it for the tourists;
5. recovers the vessel and whatever pieces of it landed (and any crew
   member the flight left outside after gathering science), which brings
   the tourists home, completes their itineraries and, once a contract
   has no tourist left waiting, the contract; the science gathered is
   paid by the same recovery;

and starts again, until the target is reached or no suitable contract is
left.

With ``rescue`` on (a craft with a probe core), each round may also take
on one rescue contract: the accepted one, or else the best low-orbit
offer, which is accepted. With ``max_rescues`` 2, when the tourists
leave a passenger seat empty, it takes on two (never more, whatever the
empty seats): accepted ones first, then the best offers. Each pod appears with the acceptance. With
two, the one reached first is the one that makes the whole route cheaper
in delta-v (``domain.rescue.rescue_order``). From the first pod's orbit
come the launch window, the parking orbit and how long the flight may
take at the worst, to which the second rescue adds the way from one pod
to the other. When a game alarm goes off within that time (plus the
alarm margin) the second rescue waits for a later round, and if the
first alone does not fit either, the flight carries the tourists only,
with a pilot as usual; the rescues stay accepted. Otherwise the craft
flies without a pilot (the probe core commands it), which leaves the
pilot's seat for the rescued kerbal, and the first kerbal moves to a
passenger cabin before the second is picked up; a round with rescues and
no tourists still flies. Should the craft on the pad have fewer free
seats than planned, the last rescues wait for a later round. Once the
game completes a rescue contract, the empty pod left in orbit is
discarded, as the tracking station's "terminate" does
(``discard_rescue_pods``).

With a shared flight turn (``FlightTurn``), each round waits for the turn
before anything is accepted or launched, and for the alarm of any other
script's parked vessel due within a tourist flight (``ORBITAL_FLIGHT_TIME``)
to be dealt with by that script; rescues whose flight would still be under
way at such an alarm wait for a later round. The round gives the turn up
once the vessel is recovered: the other scripts (``ksp-satellite``, ``ksp-constellation``)
fly between the rounds, and while a rescue craft waits for a far burn,
parked (see ``TourismFlightDirector``). The alarms set by a script waiting
for them neither stop the campaign nor postpone a rescue: that script
takes the game back once it is free. The check that no vessel is in
flight then lets a vessel parked or left in orbit by a script be.

When a flight would leave seats empty, unwanted offers may be declined one
at a time so that KSP offers others in their place (``OfferCleanup``):
contracts of the types given (part tests) and, with ``decline_moves``,
contracts to move a vessel that is not a probe ``ksp-satellite`` launched
for a satellite contract (or that no longer exists).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import TypeVar

from ksp_control.application.flight_turn import FlightTurn
from ksp_control.application.ports import (
    DiscardOutcome,
    GameUnavailableError,
    RescuePort,
    SatelliteMissionsPort,
    TourismGamePort,
    VesselDesignsPort,
)
from ksp_control.application.rescue_operation import RescuePlan
from ksp_control.application.tourism_flight import (
    FlightReport,
    NoControlError,
    NotEnoughDeltaVError,
)
from ksp_control.application.vessel_recovery import VesselRecoveryService
from ksp_control.domain.constellation import Orbit, format_duration
from ksp_control.domain.contract_offers import OfferCleanup, OfferedContract, movable_probes
from ksp_control.domain.ledger import owner_vessel
from ksp_control.domain.recovery import RecoveryDecision, RecoveryPolicy
from ksp_control.domain.rescue import (
    FREE_LAUNCH_INCLINATION,
    LOWEST_PARKING,
    MAX_RESCUES,
    TIMED_PHASING_GAP,
    TRANSFER_INTERCEPT_WAIT,
    RescueContract,
    choose_rescues,
    estimate_rescue_time,
    estimate_transfer_time,
    parking_altitude,
    phased_launch,
    rescue_order,
    target_orbit_of,
)
from ksp_control.domain.satellite import (
    KSC_LAUNCH_PAD,
    BodyRotation,
    LaunchWindow,
    launch_window,
)
from ksp_control.domain.tourism import (
    Boarding,
    ContractStatus,
    GameAlarm,
    Mission,
    PassengerPlan,
    alarm_in_the_way,
    choose_pilot,
    hop_helps,
    orbit_visited,
    plan_passengers,
    tourist_mission,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Passenger seats assumed until the craft is seen on the launch pad.
DEFAULT_SEATS = 4
# Game seconds of a tourist flight to orbit and back, without a rescue:
# the climb, the wait for the tourists' orbit, the deorbit (with a braked
# reentry, half an orbit between its two burns) and the descent.
ORBITAL_FLIGHT_TIME = 4_500.0
# Game seconds between planning a rescue and the earliest launch.
LAUNCH_PREPARATION = 120.0
# Game seconds a flight may wait for a rescue's launch window. Further
# away, the rescue waits for a later round and the tourists fly at once:
# the player's rule (2026-11-30) is no time warp over an hour, which is
# time for another flight, and the window comes back twice a day.
MAX_LAUNCH_WAIT = 3_600.0
# Real seconds to wait for the pod of a newly accepted rescue to appear.
POD_WAIT = 10.0
# Label of the "pilot" of a flight commanded by its probe core.
PROBE_CORE = "probe core"


class CampaignError(RuntimeError):
    """The campaign cannot go on without the player (see the message)."""


class StopReason(Enum):
    """Why the campaign ended normally."""

    TARGET_REACHED = "funds target reached"
    SCIENCE_REACHED = "science target reached"
    NO_CONTRACTS = "no tourism contracts left that the campaign can fly"
    FLIGHT_LIMIT = "flight limit reached"
    ALARM = "a game alarm goes off before the next flight would be back"
    STOP_REQUESTED = "stop requested"


@dataclass(frozen=True)
class CampaignOptions:
    """What the player wants from the campaign.

    Attributes:
        craft: Name of the VAB craft to launch.
        target_funds: Stop once the funds reach this amount
            (``math.inf``: never).
        seats: Passenger seats of the craft (the pilot's seat excluded)
            for the first flight; ``None`` assumes ``DEFAULT_SEATS``. Each
            launch reads the real number from the craft, which the next
            flights use.
        pilots: Pilots to take turns, in order; every hired pilot if empty.
        max_flights: Stop after this many flights (``None``: no limit).
        body: Body launched from.
        max_mission: Most demanding mission the craft may fly; tourists
            needing more are left alone.
        orbit_test: Fly every flight to orbit, but board only tourists
            that want a suborbital flight: a way to check that the craft
            reaches orbit and comes back without risking any contract
            (falling short still completes their suborbital flight).
        decline_types: Contract types to decline, one at a time, while
            the next flight would leave seats empty, so that KSP offers
            new contracts in their place (it costs reputation); empty to
            never decline.
        decline_moves: Also decline, in the same way, offers to move a
            vessel that is not a probe recorded in the satellite missions
            registry or that no longer exists in the game.
        offer_wait: Seconds to wait for a new offer after each decline.
        max_declines: Most offers declined before one flight, a guard
            against KSP offering unwanted contracts over and over.
        vessel_prefix: Each launched vessel is named this followed by an
            invented person's name ("Cruise John Doe"); ``None`` keeps the
            craft's name.
        alarm_margin: Game seconds ahead that must be free of game alarms
            for a flight to start (an orbital flight takes about 45
            minutes); ``None`` ignores the alarms.
        target_science: Stop once the science points reach this amount
            (to buy a technology, say); ``None``: never.
        rescue: The craft has a probe core: each flight may also rescue
            a kerbal stranded in low orbit, flying without a pilot.
        max_rescues: Most rescues per flight, 1 or 2 (``MAX_RESCUES``).
            A second one only goes when the tourists leave a passenger seat
            empty; it may add hours to the flight (the wait for its
            intercept), so it is off by default.
        discard_rescue_pods: Once a rescue contract is completed, remove
            the empty pod the kerbal was taken from (it would otherwise
            stay in orbit for good, cluttering the tracking station).
    """

    craft: str
    target_funds: float
    seats: int | None = None
    pilots: tuple[str, ...] = ()
    max_flights: int | None = None
    body: str = "Kerbin"
    max_mission: Mission = Mission.ORBITAL
    orbit_test: bool = False
    decline_types: tuple[str, ...] = ()
    decline_moves: bool = False
    offer_wait: float = 60.0
    max_declines: int = 10
    vessel_prefix: str | None = "Cruise"
    alarm_margin: float | None = 3600.0
    target_science: float | None = None
    rescue: bool = False
    max_rescues: int = 1
    discard_rescue_pods: bool = True

    @property
    def declines(self) -> bool:
        """Whether any offer may be declined to make room for tourists.

        Returns:
            ``True`` when some type or the unwanted moves are declined.
        """
        return bool(self.decline_types) or self.decline_moves

    @property
    def boarding_mission(self) -> Mission:
        """Most demanding mission a tourist may need to board.

        Returns:
            Suborbital in an orbit test, ``max_mission`` otherwise.
        """
        return Mission.SUBORBITAL if self.orbit_test else self.max_mission


@dataclass(frozen=True)
class FlightSummary:
    """The outcome of one round.

    Attributes:
        number: Flight number, from 1.
        pilot: Who flew.
        contracts: The contracts flown, described by their tourists.
        report: How the flight went.
        launch_cost: Funds charged for the vessel at launch.
        contract_rewards: Rewards earned by the tourists delivered (their
            itineraries) and by the contracts this flight completed.
        completed: Contracts completed after the recovery.
        funds_before: Balance just before the launch.
        funds: Balance at the end of the round.
        tourists: Tourists on board.
        delivered: Tourists whose itinerary was completed after the
            recovery.
        waiting: Tourists of the flown contracts left for later flights.
        mission: Suborbital hop or orbital flight.
        rescued: The kerbals whose rescue contracts the flight completed.
    """

    number: int
    pilot: str
    contracts: tuple[str, ...]
    report: FlightReport
    launch_cost: float
    contract_rewards: float
    completed: int
    funds_before: float
    funds: float
    tourists: int = 0
    delivered: int = 0
    waiting: int = 0
    mission: Mission = Mission.SUBORBITAL
    rescued: tuple[str, ...] = ()

    @property
    def net(self) -> float:
        """Funds earned by the round, everything included.

        Returns:
            Balance change from just before the launch to the end.
        """
        return self.funds - self.funds_before

    @property
    def vessel_recovery(self) -> float:
        """Funds paid for the recovered vessel and debris.

        Measuring the recovery payout directly is not possible: KSP pays
        the tourists' itineraries in the same instant. It is what remains
        of the net once the launch and the contracts are accounted for, so
        it also holds any other income of the round (milestones, other
        contracts completed meanwhile).

        Returns:
            Estimated recovery payout, plus other income.
        """
        return self.net + self.launch_cost - self.contract_rewards


@dataclass(frozen=True)
class CampaignResult:
    """The outcome of the whole campaign.

    Attributes:
        reason: Why it stopped.
        flights: One summary per flight.
        start_funds: Balance when it started.
        end_funds: Balance when it stopped.
        alarm: The game alarm that stopped it, for ``StopReason.ALARM``.
        start_science: Science points when it started.
        end_science: Science points when it stopped.
    """

    reason: StopReason
    flights: tuple[FlightSummary, ...]
    start_funds: float
    end_funds: float
    alarm: GameAlarm | None = None
    start_science: float = 0.0
    end_science: float = 0.0


class TourismCampaign:
    """Runs tourist flights to space until a funds target is reached.

    Responsibilities: choose and accept contracts, crew and launch the
    craft, delegate the flight, recover the vessel and its debris, and
    check that every tourist on board had their itinerary completed.
    Anything unexpected (a tourist not delivered, a flight that did not
    reach space, or orbit when it had to) stops the campaign with
    ``CampaignError`` instead of repeating the mistake.

    Contracts with more tourists than seats are accepted and flown over
    several flights: the tourists left behind board first on the next
    ones, since they belong to an accepted contract.

    The passenger seats come from the options for the first flight; every
    launch then reads the crew capacity of the craft on the pad and the
    next flights plan with it. Tourists that did not fit stay at the space
    center and fly next.

    Usage notes: the flight is injected as a callable taking the mission
    and the orbit check (normally ``TourismFlightDirector.fly``) and the
    recovery as a
    ``VesselRecoveryService``, so tests can replace both.
    """

    def __init__(
        self,
        game: TourismGamePort,
        fly: Callable[[Mission, Callable[[], bool] | None, bool], FlightReport],
        recovery: VesselRecoveryService,
        options: CampaignOptions,
        sleep: Callable[[float], None] = time.sleep,
        person_name: Callable[[], str] | None = None,
        designs: VesselDesignsPort | None = None,
        rescue_port: RescuePort | None = None,
        missions: SatelliteMissionsPort | None = None,
        turn: FlightTurn | None = None,
        wait_to_launch: Callable[[float], None] | None = None,
    ) -> None:
        """Create the campaign.

        Args:
            game: Port to the game.
            fly: Flies the launched vessel on a mission and back to the
                ground; the second argument tells whether the game counts
                the orbit for every tourist on board, the third whether a
                suborbital hop would still help someone on board (it may
                raise ``NotEnoughDeltaVError`` on the launch pad).
            recovery: Recovers the vessel and its debris.
            options: What the player wants.
            sleep: Function used to wait for the game to settle.
            person_name: Gives an invented person's name for each vessel
                (with ``options.vessel_prefix``); ``None`` keeps the craft's
                name.
            designs: Where to record the craft of each renamed vessel, so
                the economy monitor adds up the flights of one design.
            rescue_port: Port for the rescue contracts and pods, needed by
                ``options.rescue``; a flight with rescues then also takes
                their plans, in order, as a fourth argument.
            missions: Registry of the probes launched for satellite
                contracts, the only vessels a contract may ask to move
                (``options.decline_moves``); ``None`` counts as an empty
                registry.
            turn: The flight turn shared with the other scripts; ``None``
                runs as if alone.
            wait_to_launch: Waits, before a craft with a launch window is
                launched, until a few minutes before the window (normally
                ``TourismFlightDirector.wait_off_the_pad``), so it does not
                drain its battery on the pad; ``None``: the craft waits on
                the pad.
        """
        self._turn = turn
        self._wait_to_launch = wait_to_launch
        self._game = game
        self._missions = missions
        self._rescue_port = rescue_port
        self._person_name = person_name
        self._designs = designs
        self._fly = fly
        self._recovery = recovery
        self._options = options
        self._sleep = sleep
        self._seats = options.seats if options.seats is not None else DEFAULT_SEATS
        self._on_flight: Callable[[FlightSummary], None] | None = None
        # Set from another thread or a signal handler (Ctrl+C).
        self._stop = threading.Event()

    def request_stop(self) -> None:
        """Ask the campaign to stop at the next safe point.

        A flight under way is finished first: landed, recovered and its
        tourists paid. No contract is accepted and nothing is launched
        afterwards. Safe to call from a signal handler or another thread.
        """
        self._stop.set()

    @property
    def stop_requested(self) -> bool:
        """Whether ``request_stop`` has been called."""
        return self._stop.is_set()

    @property
    def seats(self) -> int:
        """Passenger seats the next flight is planned with.

        Returns:
            The seats given in the options until a launch shows the craft's
            real number.
        """
        return self._seats

    def next_plan(self, allow_offers: bool = True) -> PassengerPlan:
        """Choose the contracts of the next flight, without acting.

        Args:
            allow_offers: Whether offers may be added.

        Returns:
            The plan (empty when nothing can be flown).
        """
        contracts = self._game.read_tourism_contracts()
        available = {k.name for k in self._game.roster() if k.available}
        return plan_passengers(contracts, self._seats, available,
                               self._options.body, allow_offers=allow_offers,
                               max_mission=self._options.boarding_mission)

    def run(self, on_flight: Callable[[FlightSummary], None] | None = None) -> CampaignResult:
        """Fly until a target (funds or science) is reached or no contract is left.

        Args:
            on_flight: Called after each flight, for progress output, also
                for a flight that stops the campaign.

        Returns:
            Why the campaign stopped and what it did.

        Raises:
            CampaignError: When something needs the player's attention.
            FlightError: When a flight goes wrong.
            GameUnavailableError: When the game stops answering.
        """
        options = self._options
        self._on_flight = on_flight
        start_funds = self._retry(self._game.funds)
        start_science = self._retry(self._game.science)
        flights: list[FlightSummary] = []

        def stop(reason: StopReason, alarm: GameAlarm | None = None) -> CampaignResult:
            return CampaignResult(reason, tuple(flights), start_funds, funds, alarm=alarm,
                                  start_science=start_science, end_science=science)

        try:
            while True:
                funds = self._retry(self._game.funds)
                science = self._retry(self._game.science)
                if self.stop_requested:
                    return stop(StopReason.STOP_REQUESTED)
                if funds >= options.target_funds:
                    return stop(StopReason.TARGET_REACHED)
                if options.target_science is not None and science >= options.target_science:
                    return stop(StopReason.SCIENCE_REACHED)
                if options.max_flights is not None and len(flights) >= options.max_flights:
                    return stop(StopReason.FLIGHT_LIMIT)
                # Nothing is accepted or launched while another script
                # flies, nor when the flight would still be under way at the
                # alarm of another script's parked vessel.
                if self._turn is not None and not self._turn.make_room(
                        f"{options.craft} flight {len(flights) + 1}", ORBITAL_FLIGHT_TIME,
                        cancelled=lambda: self.stop_requested):
                    return stop(StopReason.STOP_REQUESTED)
                # Before anything is accepted or launched: the player is about
                # to be needed elsewhere.
                alarm = self.alarm_in_the_way()
                if alarm is not None:
                    return stop(StopReason.ALARM, alarm)

                self._check_no_vessel_in_flight()
                # Before planning: the crew of a vessel on the pad is not
                # available until it is recovered.
                self._clear_launch_pad()
                plan = self._retry(self.next_plan)
                if plan.seats_used < self._seats and options.declines:
                    plan = self._make_room_for_offers(plan)
                if self.stop_requested:
                    # Asked while offers were being declined: accept nothing.
                    return stop(StopReason.STOP_REQUESTED)
                plan = self._accept(plan)
                # The rescued kerbal takes the pilot's seat; a second one needs
                # a passenger seat the tourists leave empty.
                rescues = self._prepare_rescues(
                    min(options.max_rescues, MAX_RESCUES) if plan.seats_used < self._seats else 1)
                if plan.is_empty and not rescues:
                    return stop(StopReason.NO_CONTRACTS)

                flights.append(self._flight(len(flights) + 1, plan, rescues))
                if self._turn is not None:
                    # Recovered: the other scripts may fly before the next round.
                    self._turn.release()
        finally:
            # Whatever ends the campaign, the other scripts may fly.
            if self._turn is not None:
                self._turn.release()

    def alarm_in_the_way(self) -> GameAlarm | None:
        """The game alarm that keeps the next flight on the ground, if any.

        Returns:
            The earliest alarm due within ``options.alarm_margin`` (or
            already gone off), or ``None``.
        """
        if self._options.alarm_margin is None:
            return None
        return alarm_in_the_way(self._alarms(), self._options.alarm_margin)

    def _alarms(self) -> list[GameAlarm]:
        """The game alarms that may keep a flight on the ground.

        Returns:
            Every alarm, except those of scripts parked waiting for them.
        """
        alarms = self._retry(self._game.read_alarms)
        return alarms if self._turn is None else self._turn.foreign_alarms(alarms)

    # ---------------------------------------------------------------- rescue

    def _prepare_rescues(self, count: int) -> tuple[RescuePlan, ...]:
        """Take on the rescues of the next flight, when they fit.

        Accepted rescues come first; offers fill the rest, and are accepted
        (their pods only appear then). With two, they are put in the order
        that costs the least delta-v. The first pod's orbit gives the
        launch window, the parking orbit and the longest the flight may
        take; the second adds the way from one pod to the other. Rescues
        that a game alarm would interrupt are postponed to a later round,
        the last one first, keeping their contracts accepted; so are all of
        them when the first one's launch window is more than
        ``MAX_LAUNCH_WAIT`` away (a later round comes nearer one).

        Args:
            count: Most rescues wanted (``max_rescues`` when the tourists
                leave a passenger seat empty, else one).

        Returns:
            The plans, in the order they are flown; empty for a flight
            without rescues.
        """
        options = self._options
        port = self._rescue_port
        if not options.rescue or port is None or options.orbit_test:
            return ()
        chosen = choose_rescues(self._retry(port.read_rescue_contracts), options.body, count)
        found: list[tuple[RescueContract, str, Orbit]] = []
        for contract in chosen:
            located = self._take_on(contract)
            if located is not None:
                found.append((contract, *located))
        if not found:
            return ()
        rotation = self._retry(lambda: port.body_rotation(options.body))
        if len(found) > 1 and not rescue_order(found[0][2], found[1][2], rotation.radius):
            found.reverse()
        if len(found) > 1:
            logger.info("Two rescues this flight: %s first, then %s (the cheaper order)",
                        found[0][0].kerbal, found[1][0].kerbal)
        plans = [self._first_rescue(*found[0], rotation)]
        for contract, pod, target in found[1:]:
            extra = estimate_transfer_time(found[0][2], target, TRANSFER_INTERCEPT_WAIT)
            previous = plans[-1]
            plans.append(RescuePlan(
                contract.contract_id, contract.kerbal, pod, contract.reward - contract.advance,
                previous.parking_altitude, None, previous.duration + extra,
                max_intercept_wait=TRANSFER_INTERCEPT_WAIT,
                lowest_radius=rotation.radius + LOWEST_PARKING))
            logger.info("Then the rescue of %s from %s (%.0f x %.0f km): flight back in %s at "
                        "the latest", contract.kerbal, pod,
                        (target.periapsis_radius - rotation.radius) / 1000.0,
                        (target.apoapsis_radius - rotation.radius) / 1000.0,
                        format_duration(plans[-1].duration))
        first = plans[0]
        if first.window is not None and first.window.ut - rotation.ut > MAX_LAUNCH_WAIT:
            logger.info("Rescue%s of %s postponed: the launch window is %s away, over %s; it "
                        "stays accepted for a later round, and this flight goes at once",
                        "s" if len(plans) > 1 else "", " and ".join(p.kerbal for p in plans),
                        format_duration(first.window.ut - rotation.ut),
                        format_duration(MAX_LAUNCH_WAIT))
            return ()
        if options.alarm_margin is not None:
            alarms = self._alarms()
            # With the turn, a second rescue waits for its intercept parked,
            # leaving the game to the others: only the first one is checked.
            checked = len(plans) if self._turn is None else min(1, len(plans))
            while checked:
                alarm = alarm_in_the_way(alarms, plans[checked - 1].duration)
                if alarm is None:
                    break
                for postponed in plans[checked - 1:]:
                    logger.warning("Rescue of %s postponed: game alarm \"%s\" goes off in %s, "
                                   "before the flight would be back. It stays accepted for a "
                                   "later flight", postponed.kerbal, alarm.title,
                                   format_duration(alarm.seconds_away))
                del plans[checked - 1:]
                checked -= 1
            if not plans:
                logger.warning("This flight carries the tourists only, with a pilot")
        if plans and self._turn is not None:
            # The first rescue holds the turn all along (the window wait,
            # the climb, the rendezvous): another script's parked vessel due
            # meanwhile comes first, and the rescues wait for a later round.
            due = self._turn.parked_before(rotation.ut + plans[0].duration)
            if due is not None:
                for postponed in plans:
                    logger.warning("Rescue of %s postponed: %s has to maneuver %s before the "
                                   "flight would be back. It stays accepted for a later flight",
                                   postponed.kerbal, due.script, due.doing)
                logger.warning("This flight carries the tourists only, with a pilot")
                plans = []
        return tuple(plans)

    def _take_on(self, contract: RescueContract) -> tuple[str, Orbit] | None:
        """Accept a rescue if it is only offered, and find its pod.

        Args:
            contract: The rescue.

        Returns:
            The pod's name and orbit, or ``None`` when the game refused
            the contract or the pod cannot be found.
        """
        port = self._rescue_port
        assert port is not None
        if contract.status is ContractStatus.OFFERED:
            logger.info("Accepting the rescue of %s (%s funds)", contract.kerbal,
                        f"{contract.reward:,.0f}")
            self._game.accept_contract(contract.contract_id)
            self._sleep(1.0)
            status = self._game.contract_status(contract.contract_id)
            if status is not ContractStatus.ACTIVE:
                logger.warning("The game did not accept the rescue of %s (%s)", contract.kerbal,
                               status.value)
                return None
        pod = self._find_pod(contract.kerbal)
        target = None if pod is None else self._retry(lambda: port.vessel_orbit(pod))
        if pod is None or target is None:
            logger.warning("No orbit found for %s: no rescue of them this flight",
                           contract.kerbal)
            return None
        return pod, target

    def _first_rescue(self, contract: RescueContract, pod: str, target: Orbit,
                      rotation: BodyRotation) -> RescuePlan:
        """Plan the launch for the first rescue of a flight.

        The pod's orbit gives the launch window (into its plane), or, for a
        (nearly) equatorial pod, a launch timed for the intercept from a
        parking orbit nearer the pod; and the longest the flight may take.

        Args:
            contract: The rescue.
            pod: Name of its pod.
            target: The pod's orbit.
            rotation: The body's rotation now.

        Returns:
            The plan.
        """
        radius = rotation.radius
        parking = parking_altitude(target.periapsis_radius - radius,
                                   target.apoapsis_radius - radius)
        earliest = rotation.ut + LAUNCH_PREPARATION
        window = launch_window(rotation, KSC_LAUNCH_PAD[0], KSC_LAUNCH_PAD[1],
                               target_orbit_of(target), parking, earliest)
        planned_wait = None
        if window is None or math.degrees(target.inclination) <= FREE_LAUNCH_INCLINATION:
            # Any moment puts the craft (nearly) in the pod's plane: time
            # the launch for a short wait for the intercept instead, from a
            # parking orbit nearer the pod (cheaper).
            parking = parking_altitude(target.periapsis_radius - radius,
                                       target.apoapsis_radius - radius, gap=TIMED_PHASING_GAP)
            launch_ut, planned_wait = phased_launch(
                rotation.rotation_angle, rotation.rotational_speed, rotation.ut,
                KSC_LAUNCH_PAD[1], target, radius + parking, earliest)
            window = LaunchWindow(launch_ut, True, 90.0)
        wait = window.ut - rotation.ut
        duration = (wait + estimate_rescue_time(parking, target, radius,
                                                timed_launch=planned_wait is not None)
                    + ORBITAL_FLIGHT_TIME)
        how = ("timed for an intercept about " + format_duration(planned_wait)
               + " after reaching orbit" if planned_wait is not None else "into the pod's plane")
        logger.info("Rescue of %s from %s (%.0f x %.0f km): launch in %s, %s; parking orbit "
                    "%.0f km; flight back in %s at the latest", contract.kerbal, pod,
                    (target.periapsis_radius - radius) / 1000.0,
                    (target.apoapsis_radius - radius) / 1000.0, format_duration(wait), how,
                    parking / 1000.0, format_duration(duration))
        return RescuePlan(contract.contract_id, contract.kerbal, pod,
                          contract.reward - contract.advance, parking, window, duration,
                          planned_wait)

    def _find_pod(self, kerbal: str) -> str | None:
        """Wait for the vessel of a stranded kerbal to appear.

        Args:
            kerbal: Full name.

        Returns:
            The vessel's name, or ``None`` when it does not appear.
        """
        port = self._rescue_port
        assert port is not None
        waited = 0.0
        while True:
            pod = self._retry(lambda: port.rescue_vessel(kerbal))
            if pod is not None or waited >= POD_WAIT:
                return pod
            self._sleep(1.0)
            waited += 1.0

    # ------------------------------------------------------------- one round

    def _check_no_vessel_in_flight(self) -> None:
        """Refuse to go on while the player is in the middle of a flight.

        With the turn, a vessel parked or left in orbit by a script does
        not count (see ``FlightTurn.busy_vessel``).

        Raises:
            CampaignError: When the active vessel is in the air or in space.
        """
        if self._turn is None:
            self._check_no_vessel_in_flight_alone()
            return
        busy = self._retry(self._turn.busy_vessel)
        if busy is not None:
            raise CampaignError(
                f"{busy} is in flight; land and recover it first (or go to the space center), "
                "then run the campaign again"
            )

    def _check_no_vessel_in_flight_alone(self) -> None:
        """Refuse to go on while a vessel is flying.

        Launching switches to a new vessel, and KSP deletes a vessel left
        behind in the atmosphere, with whoever is on board. A vessel
        waiting on the launch pad is recovered first (see
        ``_clear_launch_pad``).

        Raises:
            CampaignError: When the active vessel is in the air or in space.
        """
        flight = self._retry(self._game.read_flight)
        if flight is not None and flight.situation not in ("pre_launch", "landed", "splashed"):
            raise CampaignError(
                f"{flight.vessel} is in flight ({flight.situation}); land and recover it "
                "first, then run the campaign again"
            )

    def _clear_launch_pad(self) -> None:
        """Recover the active vessel when it is still waiting on the pad.

        That is where a flight reverted to launch leaves it, crew on board.
        Launching on top of it is not safe: the launch asks KSP to recover
        whatever stands on the pad, but KSP refuses to remove the *active*
        vessel ("is the active vessel. Cannot remove."). Its crew is then
        recovered only half way, and seen in game: the pilot ended up
        missing. Recovered here, the way a landed vessel is, the launch is
        refunded and the crew is back at the space center, the tourists
        with their contracts still open; they board again on this flight.

        Raises:
            CampaignError: When the vessel could not be recovered.
        """
        flight = self._retry(self._game.read_flight)
        if flight is None or flight.situation != "pre_launch":
            return
        logger.warning("%s is waiting on the launch pad with its crew (a reverted flight?): "
                       "recovering it before launching", flight.vessel)
        self._recover(flight.vessel)

    def _make_room_for_offers(self, plan: PassengerPlan) -> PassengerPlan:
        """Decline unwanted offers, one at a time, until tourists fill the seats.

        Only called when the next flight would leave seats empty. KSP keeps
        a limited number of offers and generates a new one in the place of
        one declined, which may be a tourism contract. Declining costs
        reputation, so offers go one at a time and only while seats are
        empty: decline one, wait for the game to offer something new, plan
        again. It stops when the seats are full, when nothing unwanted is
        left to decline (a new unwanted offer counts too), or after
        ``max_declines``. The flight then goes with whoever there is.
        What is unwanted is judged again before each decline
        (``offer_cleanup``).

        Args:
            plan: The plan with seats left empty.

        Returns:
            The plan after the last decline.
        """
        options = self._options
        before = plan.seats_used
        declined = 0
        while plan.seats_used < self._seats and not self.stop_requested:
            offers = self._retry(self._game.read_offers)
            unwanted = self._retry(self.offer_cleanup).to_decline(offers)
            if not unwanted:
                break
            if declined >= options.max_declines:
                logger.warning("Declined %d offer(s) already: no more before this flight",
                               declined)
                break
            offer = unwanted[0]
            logger.info("Only %d of %d seat(s) filled: declining '%s' so that a new offer can "
                        "appear (this costs reputation)", plan.seats_used, self._seats,
                        offer.title)
            self._game.decline_contract(offer.contract_id)
            declined += 1
            new = self._wait_for_new_offer({o.contract_id for o in offers})
            if new:
                logger.info("New offer: %s", "; ".join(o.title for o in new))
            plan = self._retry(self.next_plan)
        if declined:
            logger.info("After declining %d offer(s): %d of %d seat(s) filled (%d before)",
                        declined, plan.seats_used, self._seats, before)
        return plan

    def offer_cleanup(self) -> OfferCleanup:
        """What makes an offer unwanted right now.

        The movable probes are read afresh (the registry and the vessels
        of the game change between flights).

        Returns:
            The cleanup for the options; it judges no move unless
            ``decline_moves`` is on.
        """
        options = self._options
        movable = None
        if options.decline_moves:
            recorded = self._missions.vessels().values() if self._missions is not None else ()
            movable = movable_probes(recorded, self._game.vessel_names())
        return OfferCleanup(options.decline_types, movable)

    def _wait_for_new_offer(self, known: set[str]) -> list[OfferedContract]:
        """Wait until the game offers a contract that was not there before.

        Args:
            known: Identifiers of the offers before the decline.

        Returns:
            The new offers; empty when none came within ``offer_wait``.
        """
        waited = 0.0
        while waited < self._options.offer_wait and not self.stop_requested:
            self._sleep(5.0)
            waited += 5.0
            new = [o for o in self._retry(self._game.read_offers) if o.contract_id not in known]
            if new:
                return new
        logger.info("No new offer after %.0f s", waited)
        return []

    def _accept(self, plan: PassengerPlan) -> PassengerPlan:
        """Accept the offers of a plan and return what can really fly.

        KSP may refuse an acceptance (Mission Control limits how many
        contracts can be active), so the plan is rebuilt from the contracts
        that are actually active afterwards.

        Args:
            plan: The chosen contracts.

        Returns:
            The plan made only of accepted contracts.
        """
        if not plan.accept:
            return plan
        for boarding in plan.accept:
            contract = boarding.contract
            logger.info("Accepting: %s (%s; %s funds)", contract.title, contract.describe(),
                        f"{contract.reward:,.0f}")
            if boarding.waiting:
                logger.info("  %d of them fly now, %d on later flight(s)",
                            len(boarding.tourists), boarding.waiting)
            self._game.accept_contract(contract.contract_id)
        self._sleep(1.0)  # the roster is updated on the next frames
        for boarding in plan.accept:
            contract = boarding.contract
            status = self._game.contract_status(contract.contract_id)
            if status is not ContractStatus.ACTIVE:
                logger.warning("The game did not accept '%s' (%s; %s); is the active contract "
                               "limit of Mission Control reached?", contract.title,
                               contract.describe(), status.value)
        accepted = self._retry(lambda: self.next_plan(allow_offers=False))
        if accepted.is_empty:
            # Something accepted but nobody can board: flying empty would
            # only burn funds, and stopping as "no contracts" would hide it.
            raise CampaignError(
                "no accepted contract can fly: the game refused the offers or their "
                "tourists are not available at the space center"
            )
        return accepted

    def _flight(self, number: int, plan: PassengerPlan,
                rescues: tuple[RescuePlan, ...] = ()) -> FlightSummary:
        """Crew, launch, fly and recover one flight.

        Args:
            number: Flight number, from 1.
            plan: Contracts to fly, all already accepted.
            rescues: Kerbals to pick up on the way, in order (the flight
                then goes without a pilot); empty for none.

        Returns:
            What happened.

        Raises:
            CampaignError: When no pilot is available, the flight did not
                reach space or a tourist's itinerary was not completed.
        """
        options = self._options
        if not rescues:
            pilot = choose_pilot(self._game.roster(), number - 1, options.pilots)
            if pilot is None:
                raise CampaignError("no pilot is available at the space center")
            crew_pilot = [pilot]
        else:
            # The probe core commands; the pilot's seat is for the kerbal
            # picked up on the way.
            pilot, crew_pilot = PROBE_CORE, []
        # plan_passengers only boards tourists matched to the roster.
        tourists = [t.kerbal for t in plan.tourists if t.kerbal]
        mission = Mission.ORBITAL if options.orbit_test or rescues else plan.mission
        logger.info("Flight %d (%s%s): pilot %s, tourists %s%s", number, mission.label,
                    ", orbit test" if options.orbit_test else "", pilot,
                    ", ".join(tourists) or "none",
                    f", rescuing {' and '.join(r.kerbal for r in rescues)}" if rescues else "")
        for boarding in plan.boardings:
            if boarding.left_behind:
                logger.info("  Waiting for a later flight: %s",
                            ", ".join(t.kerbal or t.itinerary for t in boarding.left_behind))

        if rescues and rescues[0].window is not None and self._wait_to_launch is not None:
            # Off the pad: a probe core drains the battery while it waits.
            self._wait_to_launch(rescues[0].window.ut)
        funds_before = self._retry(self._game.funds)
        vessel = self._game.launch(options.craft, [*crew_pilot, *tourists], self._vessel_name())
        if self._designs is not None and vessel != options.craft:
            self._designs.record(vessel, options.craft)
        launch_cost = funds_before - self._retry(self._game.funds)
        plan, free_seats = self._check_crew(plan)
        if len(rescues) > free_seats:
            # Fewer free seats than planned (the craft's real seats are
            # only known on the pad): the last rescues wait.
            logger.warning("Only %d free seat(s) on board: the rescue of %s waits for a later "
                           "flight", free_seats,
                           " and ".join(r.kerbal for r in rescues[free_seats:]))
            rescues = rescues[:free_seats]
        if not options.orbit_test and not rescues:
            mission = plan.mission
        helps = any(hop_helps(t, options.body) for t in plan.tourists)
        try:
            if not rescues:
                report = self._fly(mission, lambda: self._orbit_counted(plan), helps)
            else:
                report = self._fly(mission, lambda: self._orbit_counted(plan), helps, rescues)
        except NoControlError as error:
            # Still on the pad: recovering it there refunds the launch.
            self._recover(vessel)
            raise CampaignError(
                f"{error}. The vessel was recovered from the launch pad (full refund)"
                + ("; does the craft have a probe core? Without one, run without --rescue"
                   if rescues else "")
            ) from error
        except NotEnoughDeltaVError as error:
            # Still on the pad, nothing burnt: recovering it there refunds
            # the whole launch and brings the tourists back to the space
            # center, where they keep their accepted contracts.
            self._recover(vessel)
            raise CampaignError(
                f"{error}. The vessel was recovered from the launch pad (full refund); the "
                "craft needs more delta-v for these tourists"
            ) from error
        self._recover(vessel, also=report.left_out)

        statuses, delivered = self._wait_for_delivery(plan)
        # Rewards paid between the launch and now: the itineraries of the
        # tourists delivered, and the contract's own completion reward
        # (``bonus``) when the contract was completed. The advance was paid
        # on acceptance, before the launch, but KSP tourism contracts have
        # none, so ``bonus`` is only the completion reward in practice.
        rewards = 0.0
        completed = 0
        for boarding in plan.boardings:
            contract = boarding.contract
            rewards += sum(t.reward for t in boarding.tourists
                           if (contract.contract_id, t.itinerary) in delivered)
            if statuses[contract.contract_id] is ContractStatus.COMPLETED:
                rewards += contract.bonus
                completed += 1
        rescued = tuple(r.kerbal for r in rescues if self._rescue_outcome(r, report))
        rewards += sum(r.reward for r in rescues if r.kerbal in rescued)
        completed += len(rescued)
        funds = self._retry(self._game.funds)
        summary = FlightSummary(
            number, pilot, tuple(c.describe() for c in plan.contracts), report,
            launch_cost=launch_cost,
            contract_rewards=rewards,
            completed=completed,
            funds_before=funds_before,
            funds=funds,
            tourists=plan.seats_used,
            delivered=len(delivered),
            waiting=sum(b.waiting for b in plan.boardings),
            mission=mission,
            rescued=rescued,
        )
        # Reported before any check below stops the campaign, so the
        # flight's outcome is always shown.
        if self._on_flight:
            self._on_flight(summary)
        if not report.reached_space:
            raise CampaignError(
                f"flight {number} only reached {report.max_altitude:,.0f} m: the craft "
                "cannot get the tourists to space as it is"
            )
        if mission is Mission.ORBITAL and not report.reached_orbit:
            if report.orbit_delta_v_needed is not None and report.delta_v_launch is not None:
                left = (f" (it had {report.delta_v_launch:,.0f} m/s of delta-v on the pad; an "
                        f"orbit needs about {report.orbit_delta_v_needed:,.0f}), so it flew a "
                        "suborbital hop")
            elif report.delta_v_orbit is not None:
                left = f" ({report.delta_v_orbit:,.0f} m/s of delta-v left above the atmosphere)"
            else:
                left = ""
            raise CampaignError(
                f"flight {number} did not reach orbit{left}: the craft needs more fuel or "
                "thrust; until then run the campaign with --suborbital-only"
            )
        if len(delivered) < plan.seats_used:
            raise CampaignError(
                f"only {len(delivered)} of {plan.seats_used} tourist(s) completed their "
                f"itinerary after flight {number}; check the contracts in Mission Control"
            )
        return summary

    def _rescue_outcome(self, rescue: RescuePlan, report: FlightReport) -> bool:
        """Tell whether the flight completed one of its rescue contracts.

        KSP completes it a moment after the rescued kerbal is recovered.

        Args:
            rescue: One of the flight's rescues.
            report: How the flight went.

        Returns:
            True when the contract is completed.
        """
        if rescue.kerbal not in report.rescued:
            logger.warning("%s was not picked up: the rescue stays accepted for another flight",
                           rescue.kerbal)
            return False
        for _ in range(15):
            status = self._retry(lambda: self._game.contract_status(rescue.contract_id))
            if status is ContractStatus.COMPLETED:
                logger.info("Rescue of %s completed", rescue.kerbal)
                if self._options.discard_rescue_pods:
                    self._discard_pod(rescue)
                return True
            if status is not ContractStatus.ACTIVE:
                break
            self._sleep(1.0)
        logger.warning("%s came home, but the rescue contract is not completed (%s); check it "
                       "in Mission Control", rescue.kerbal, status.value)
        return False

    def _discard_pod(self, rescue: RescuePlan) -> None:
        """Remove the empty pod of a completed rescue from the game.

        Only called once the contract is completed: before that the pod
        may still be needed (a rescue given up flies again later). The
        port leaves the vessel alone unless its name leads to exactly one
        empty vessel that is not being flown.

        Args:
            rescue: The completed rescue; ``rescue.vessel`` is the pod.
        """
        port = self._rescue_port
        assert port is not None
        outcome = self._retry(lambda: port.discard_abandoned_vessel(rescue.vessel))
        if outcome is DiscardOutcome.DISCARDED:
            logger.info("Discarded %s, the empty pod %s was rescued from", rescue.vessel,
                        rescue.kerbal)
        else:
            logger.warning("%s, the pod %s was rescued from, was not discarded (%s); discard "
                           "it by hand in the tracking station if you wish", rescue.vessel,
                           rescue.kerbal, outcome.value)

    def _check_crew(self, plan: PassengerPlan) -> tuple[PassengerPlan, int]:
        """Learn the craft's seats on the pad and see who really boarded.

        The craft is only known once it is on the pad: its crew capacity,
        minus the pilot's seat, is what the next flights plan with. If it
        holds fewer than were boarded, the tourists left out simply stay
        at the space center: the flight goes on with those on board, and
        the others fly next (their contract is already accepted).

        Args:
            plan: The tourists meant to fly.

        Returns:
            The plan reduced to the tourists actually on board, and the
            seats left free (for rescued kerbals).
        """
        capacity, aboard = self._retry(self._game.read_crew)
        free_seats = max(0, capacity - len(aboard))
        seats = max(0, capacity - 1)
        if seats != self._seats:
            logger.info("%s has %d passenger seat(s) (%d in all, pilot included): the next "
                        "flights plan with %d", self._options.craft, seats, capacity, seats)
            self._seats = seats
        on_board = set(aboard)
        missing = [t for t in plan.tourists if t.kerbal not in on_board]
        if not missing:
            return plan, free_seats
        logger.warning("No seat for %s: they wait for the next flight",
                       ", ".join(t.kerbal or t.itinerary for t in missing))

        def keep(boardings: tuple[Boarding, ...]) -> tuple[Boarding, ...]:
            """Boardings reduced to the tourists on board (empty ones dropped)."""
            kept = (Boarding(b.contract, tuple(t for t in b.tourists if t.kerbal in on_board))
                    for b in boardings)
            return tuple(b for b in kept if b.tourists)

        carry, accept = keep(plan.carry), keep(plan.accept)
        missions = [tourist_mission(t, self._options.body) for b in (*carry, *accept)
                    for t in b.tourists]
        mission = max((m for m in missions if m is not None), default=Mission.SUBORBITAL)
        return PassengerPlan(carry=carry, accept=accept, mission=mission), free_seats

    def _orbit_counted(self, plan: PassengerPlan) -> bool:
        """Tell whether the game counts the orbit for every tourist on board.

        Read during the flight, while the vessel is in orbit: the game
        marks each destination of an itinerary as soon as it is reached.

        Args:
            plan: The flight's tourists.

        Returns:
            True when every orbit destination of every tourist on board is
            marked as reached (also when nobody wants an orbit).
        """
        current = {c.contract_id: c for c in self._retry(self._game.read_tourism_contracts)}
        for boarding in plan.boardings:
            contract = current.get(boarding.contract.contract_id)
            if contract is None:
                continue  # no longer active: nothing left to wait for
            by_itinerary = {t.itinerary: t for t in contract.tourists}
            for tourist in boarding.tourists:
                now = by_itinerary.get(tourist.itinerary, tourist)
                if not orbit_visited(now, self._options.body):
                    return False
        return True

    def _vessel_name(self) -> str | None:
        """Invent the name of the next vessel.

        Returns:
            ``"<prefix> <person>"``, or ``None`` to keep the craft's name.
        """
        prefix = self._options.vessel_prefix
        if not prefix or self._person_name is None:
            return None
        return f"{prefix} {self._person_name()}"

    def _recover(self, vessel: str, also: tuple[str, ...] = ()) -> float:
        """Recover the landed vessel and the pieces that came off it.

        Only vessels of this flight are recovered: the vessel itself, its
        debris ("X Debris", "Escombros de X") and the crew members it left
        outside (``also``). Other landed vessels of the save are left
        alone.

        Args:
            vessel: Name of the flown vessel.
            also: Kerbals on EVA that belong to the flight: recovered
                whatever their value (they carry science, and the crew
                member comes home), when the game lets them be.

        Returns:
            Funds received.
        """
        def decide(d: RecoveryDecision) -> RecoveryDecision:
            """The campaign's decision for one vessel of the save."""
            if d.vessel.name in also:
                if d.vessel.recoverable:
                    return replace(d, recover=True, reason="crew member left outside for science")
                logger.warning("%s cannot be recovered (%s): recover them by hand",
                               d.vessel.name, d.vessel.situation)
                return d
            if owner_vessel(d.vessel.name) == vessel:
                return d
            return replace(d, recover=False, reason="not part of this flight")

        decisions = [decide(d) for d in self._recovery.plan(RecoveryPolicy(include_active=True))]
        outcomes = self._recovery.execute(decisions)
        for outcome in outcomes:
            logger.info("Recovery of %s: %s%s", outcome.decision.vessel.name, outcome.message,
                        "" if outcome.payout is None else f" (+{outcome.payout:,.0f})")
        if not any(o.recovered and o.decision.vessel.is_active for o in outcomes):
            raise CampaignError(f"{vessel} could not be recovered; recover it by hand")
        return sum(o.payout or 0.0 for o in outcomes if o.recovered)

    def _wait_for_delivery(
        self, plan: PassengerPlan, timeout: float = 15.0
    ) -> tuple[dict[str, ContractStatus], set[tuple[str, str]]]:
        """Wait until the game completes the itineraries of the flight.

        KSP completes a tourist's itinerary when the tourist is recovered,
        a moment after the recovery, and the contract once every tourist of
        it is delivered. A contract split over several flights stays active
        after this one, so the tourists are checked one by one: a
        completed contract delivered all of them; for one still active, its
        itinerary objectives are read again.

        Args:
            plan: The flight's tourists.
            timeout: Seconds to wait.

        Returns:
            The status of each contract flown, by id, and the tourists
            delivered, as ``(contract id, itinerary title)`` pairs.
        """
        on_board = {(b.contract.contract_id, t.itinerary) for b in plan.boardings
                    for t in b.tourists}
        finishing = [b.contract for b in plan.boardings if b.completes_contract]
        statuses: dict[str, ContractStatus] = {}
        delivered: set[tuple[str, str]] = set()
        waited = 0.0
        while True:
            statuses = {c.contract_id: self._retry(
                lambda c=c: self._game.contract_status(c.contract_id)) for c in plan.contracts}
            delivered = {(cid, itinerary) for cid, itinerary in on_board
                         if statuses[cid] is ContractStatus.COMPLETED}
            if any(s is ContractStatus.ACTIVE for s in statuses.values()):
                current = {c.contract_id: c for c in self._retry(self._game.read_tourism_contracts)}
                for cid, status in statuses.items():
                    if status is ContractStatus.ACTIVE and cid in current:
                        done = {t.itinerary for t in current[cid].tourists if t.completed}
                        delivered |= {(c, i) for c, i in on_board if c == cid and i in done}
            # Done when everyone is delivered and the contracts this flight
            # finishes are closed (KSP completes the contract a moment after
            # the last itinerary), or when nothing can change any more
            # (every contract completed, failed or cancelled).
            closing = all(statuses[c.contract_id] is not ContractStatus.ACTIVE
                          for c in finishing)
            settled = all(s is not ContractStatus.ACTIVE for s in statuses.values())
            if (delivered >= on_board and closing) or settled or waited >= timeout:
                return statuses, delivered
            self._sleep(1.0)
            waited += 1.0

    def _retry(self, read: Callable[[], T], attempts: int = 30) -> T:
        """Run a read that may fail while the game loads a scene.

        After a recovery the game moves to the space center, and for a few
        seconds kRPC refuses most calls.

        Args:
            read: The read to run.
            attempts: Tries, one second apart.

        Returns:
            What the read returns.

        Raises:
            GameUnavailableError: When it still fails after every attempt.
        """
        for attempt in range(attempts):
            try:
                return read()
            except GameUnavailableError:
                if attempt == attempts - 1:
                    raise
                self._sleep(1.0)
        raise AssertionError("unreachable")
