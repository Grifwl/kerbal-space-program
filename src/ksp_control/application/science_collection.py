"""Use case: gather the science a flight can reach, as it goes.

The tourist flight calls the collector at the moments when the vessel is
calm enough for it (``Moment``):

* **On the launch pad**, before the ignition.
* **During the ascent** (``climb``), the vessel's own experiments only,
  without ever waiting: the flight is steering the rocket meanwhile. Each
  look starts the experiments that pay where the rocket is (the materials
  study included, which can only run once per flight: it goes at the
  first place where it pays, and once the ascent pays no more the next
  flights keep it for space); a later look takes their results, closes
  their doors and stores them, which frees the crew report, the
  thermometer and the barometer for the next layer of air. ``end_climb``
  settles whatever is still pending when the climb is over.
* **In space**, in orbit once the tourists' orbit is counted, and again
  after the deorbit burn when the reentry is still minutes away.
* **Under the parachutes**, every few seconds while the canopies hold the
  capsule slow and high enough above the ground. The flight stops the
  physics warp before the collector acts and starts it again afterwards.
* **On the ground** (or the sea), once the vessel rests.

Each time, the experiments of the vessel's own parts (the crew report, a
Science Jr....) that would gather science worth having run first: nobody
has to go out, and nobody needs to be aboard for them (the probe core of
a rescue flight runs them too), apart from the crew report, which the game
only allows with crew in the part. Each result is gathered once per flight, since the game
only adds it to the subject when it is recovered. Once an experiment has
its result, the doors or cover it opened (the SC-9001 Science Jr.'s doors,
the Mystery Goo's cover) are closed again, and an Experiment Storage Unit
on board collects every result ("Collect All"): the experiments that can
run again, like the crew report, are then free for the next place.

Then, when a kerbal's experiment (the EVA report, the surface sample) may
still pay at that spot (``SpotMemory``), a crew member who is not a
tourist steps out of the hatch: one of the vessel's crew, whatever their
trade (pilot, scientist, engineer), or else a rescued kerbal on the way
home (tourists cannot go out). It holds on to the pod at the
hatch while it runs what pays there, and climbs back in: the data it
carries goes into the pod with it, and it is recovered with the vessel.
It never lets go on purpose, not even on the ground, where a capsule left
standing upright would leave it no way back to the hatch.

If it cannot get back in:

* under the parachutes, a kerbal that is not holding on at all opens its
  own parachute and lands next to the capsule; it is recovered with it;
* in space, a kerbal that drifted away is flown back with the rescue's
  jetpack routine, when there is one;
* otherwise (still holding on but refused by the hatch, on the pad, on
  the ground) the player is asked to board it by hand, and the flight
  waits.

A kerbal's experiments only exist outside, so whether going out pays is
only known by doing it: the first visit to a spot sends the kerbal out,
and the spot is then remembered, whatever came of it. With a
``ScienceSpotsPort`` it is remembered between runs too (the launch pad,
a biome under the parachutes: tried once for good); without it, for the
rest of the run.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from enum import Enum

from ksp_control.application.ports import (
    GameUnavailableError,
    Notice,
    NoticeLevel,
    NoticePlacement,
    SciencePort,
    ScienceSpotsPort,
)
from ksp_control.domain.science import (
    MIN_SCIENCE,
    SURFACE_SITUATIONS,
    ExperimentState,
    ScienceResult,
    ScienceSpot,
    ScienceSubject,
    SpotMemory,
    worth_running,
)

logger = logging.getLogger(__name__)

# Real seconds for a kerbal to appear outside after stepping out.
EXIT_SETTLE = 2.0
# Real seconds a run experiment is given to show its result (a surface
# sample takes the kerbal a few seconds, a Science Jr. opens its doors).
DATA_WAIT = 10.0
# Real seconds the game is given to seat a kerbal that boarded.
BOARD_WAIT = 2.0
# Boarding attempts before the player is asked (or, falling, the kerbal's
# own parachute opens).
BOARD_ATTEMPTS = 3
# A kerbal goes out under the parachutes only this high above the ground
# or more, in metres: time to work and board, or to open its own
# parachute if it falls.
AIR_MIN_HEIGHT = 250.0
# Real seconds to wait for kerbals left outside to come down.
LEFT_OUT_TIMEOUT = 600.0
# Real seconds between two warnings while the player boards by hand.
MANUAL_WARNING_INTERVAL = 60.0


class Moment(Enum):
    """The calm moments of a flight when science is gathered."""

    PAD = "on the launch pad"
    CLIMB = "during the ascent"
    SPACE = "in space"
    AIR = "under the parachutes"
    SURFACE = "on the ground"


class ScienceCollector:
    """Runs the experiments that pay, with an EVA when one is needed.

    Responsibilities: decide, from the game's own science subjects, which
    experiments are worth running at each moment of a flight; close what
    they opened and store their results; send a crew member out and back
    for the kerbal's experiments; remember, for the whole run, the spots
    already tried; keep the results of the current flight and the kerbals
    left outside (to be recovered with the vessel).

    Usage notes: one collector serves a whole run. Call ``start_flight``
    at the start of every flight, then ``collect`` (or ``worth_stopping``
    first, to know whether to stop the time warp) at the calm moments, and
    ``climb`` every few seconds of the ascent followed by ``end_climb``.
    ``collect`` leaves the flown vessel active again. Nothing here raises
    for a step the game refuses: science is never worth losing a flight
    for, so a failure is logged and the flight goes on.
    """

    def __init__(self, port: SciencePort, min_science: float = MIN_SCIENCE,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 bring_aboard: Callable[[str, str], None] | None = None,
                 memory: SpotMemory | None = None,
                 spots: ScienceSpotsPort | None = None) -> None:
        """Create the collector.

        Args:
            port: Port to the game.
            min_science: Points a subject must still pay to be worth a run.
            sleep: Function used to wait (real time).
            clock: Monotonic clock, in seconds.
            bring_aboard: Flies a kerbal in orbit back aboard the craft
                (``RescueOperation.bring_aboard``); ``None``: the player is
                asked to.
            memory: Spots already tried (a fresh one by default).
            spots: Where the spots tried are kept between runs; those it
                holds are added to ``memory`` at once. ``None``: only for
                this run.
        """
        self._port = port
        self._min_science = min_science
        self._sleep = sleep
        self._clock = clock
        self._bring_aboard = bring_aboard
        self._memory = memory if memory is not None else SpotMemory()
        self._spots = spots
        if spots is not None:
            self._memory.done.update(spots.done())
        # Set by ``start_flight``.
        self._home = ""
        self._collected: set[str] = set()
        self._results: list[ScienceResult] = []
        self._left_out: list[str] = []
        # Experiments started during the ascent and not settled yet:
        # key -> (subject, clock reading when started).
        self._climbing: dict[str, tuple[ScienceSubject, float]] = {}

    def start_flight(self, vessel: str) -> None:
        """Forget the previous flight and get ready for a new one.

        Args:
            vessel: Name of the flown vessel.
        """
        self._home = vessel
        self._collected = set()
        self._results = []
        self._left_out = []
        self._climbing = {}

    @property
    def results(self) -> tuple[ScienceResult, ...]:
        """The results gathered on this flight so far."""
        return tuple(self._results)

    @property
    def left_out(self) -> tuple[str, ...]:
        """Kerbals of this flight left outside, to recover with the vessel."""
        return tuple(self._left_out)

    def worth_stopping(self, moment: Moment) -> bool:
        """Tell whether ``collect`` would do anything now.

        Args:
            moment: The moment of the flight.

        Returns:
            True when an experiment of the vessel pays here, or a kerbal
            should go out.
        """
        try:
            spot = self._port.science_spot()
            if spot is None:
                return False
            return bool(self._worth_on_board()) or self._eva_candidate(moment, spot) is not None
        except GameUnavailableError as error:
            logger.warning("Could not read the science here: %s", error)
            return False

    def collect(self, moment: Moment) -> None:
        """Gather whatever pays here, with an EVA if needed.

        Args:
            moment: The moment of the flight, which decides how a kerbal
                that cannot board is dealt with.
        """
        gathered = len(self._results)
        try:
            spot = self._port.science_spot()
            if spot is None:
                return
            # The vessel's own experiments first: nobody has to go out.
            for experiment in self._worth_on_board():
                self._run(self._home, experiment, by_kerbal=False)
                # Once the result is in (or the wait is over): doors left
                # open face the air and the heat.
                if self._port.close_covers(self._home, experiment.key):
                    logger.info("%s: doors closed again", experiment.title)
            kerbal = self._eva_candidate(moment, spot)
            if kerbal is not None:
                self._eva(kerbal, spot, moment)
        except GameUnavailableError as error:
            logger.warning("Science %s interrupted: %s", moment.value, error)
        except Exception:  # noqa: BLE001 - science must never end a flight
            # Gathering science is a bonus: an unforeseen failure here once
            # stopped the whole flight under the parachutes (seen in game).
            # It is logged in full and the flight goes on.
            logger.exception("Science %s interrupted by an unexpected error", moment.value)
        finally:
            self._back_home()
        if len(self._results) > gathered:
            self._store()

    def climb(self) -> None:
        """Take one look at the science during the ascent, never waiting.

        Settles the experiments started earlier whose result is in (or
        whose wait is over), then starts every experiment of the vessel
        that pays where it is now. Nobody goes out. Like ``collect``, it
        never raises.
        """
        try:
            experiments = self._port.experiments(self._home)
            self._settle_climb(experiments, final=False)
            for experiment in experiments:
                # Checked one by one: two cabins' crew reports share a
                # subject, and only the first is worth it.
                if not worth_running(experiment, self._collected, self._min_science):
                    continue
                subject = experiment.subject
                assert subject is not None
                self._port.run_experiment(self._home, experiment.key)
                self._collected.add(subject.subject_id)
                self._climbing[experiment.key] = (subject, self._clock())
        except GameUnavailableError as error:
            logger.warning("Science %s interrupted: %s", Moment.CLIMB.value, error)
        except Exception:  # noqa: BLE001 - science must never end a flight
            logger.exception("Science %s interrupted by an unexpected error", Moment.CLIMB.value)

    def end_climb(self) -> None:
        """Settle what the ascent started: results, doors and storage.

        A result not seen yet is counted at its subject's remaining
        points, as ``collect`` does. Never raises.
        """
        if not self._climbing:
            return
        try:
            self._settle_climb(self._port.experiments(self._home), final=True)
        except GameUnavailableError as error:
            logger.warning("Science %s not settled: %s", Moment.CLIMB.value, error)
        except Exception:  # noqa: BLE001 - science must never end a flight
            logger.exception("Science %s not settled after an unexpected error",
                             Moment.CLIMB.value)
        self._climbing = {}

    def wait_for_left_out(self, timeout: float = LEFT_OUT_TIMEOUT) -> None:
        """Wait until every kerbal left outside rests on the ground or the sea.

        A kerbal still in the air when the flight ends would be lost: the
        game removes vessels left flying when the scene changes.

        Args:
            timeout: Real seconds to wait at most.
        """
        end = self._clock() + timeout
        last_report = -math.inf
        while True:
            try:
                falling = [(name, situation) for name in self._left_out
                           if (situation := self._port.vessel_situation(name)) is not None
                           and situation not in ("landed", "splashed")]
            except GameUnavailableError as error:
                logger.warning("Could not check the kerbals left outside: %s", error)
                return
            if not falling:
                return
            if self._clock() > end:
                logger.warning("%s still not down after %.0f s: check on them before the "
                               "recovery", ", ".join(n for n, _ in falling), timeout)
                return
            if self._clock() - last_report >= 30.0:
                logger.info("Waiting for %s to come down", ", ".join(n for n, _ in falling))
                last_report = self._clock()
            self._sleep(2.0)

    # ----------------------------------------------------------- deciding

    def _worth_on_board(self) -> list[ExperimentState]:
        """The experiments of the flown vessel that pay here.

        Returns:
            Those worth running, read just now.
        """
        return [e for e in self._port.experiments(self._home)
                if worth_running(e, self._collected, self._min_science)]

    def _eva_candidate(self, moment: Moment, spot: ScienceSpot) -> str | None:
        """Who should go out here, if anyone.

        Args:
            moment: The moment of the flight.
            spot: Where the vessel is.

        Returns:
            The crew member to send out, or ``None``.
        """
        if not self._memory.pending(spot) or not self._eva_safe(moment, spot):
            return None
        crew = self._port.eva_crew(self._home)
        return crew[0] if crew else None

    @staticmethod
    def _eva_safe(moment: Moment, spot: ScienceSpot) -> bool:
        """Whether a kerbal may step out at this moment and spot.

        Args:
            moment: The moment of the flight.
            spot: Where the vessel is.

        Returns:
            True when going out is safe (the caller already checked the
            speed and the time left, where they matter).
        """
        if moment is Moment.CLIMB:
            return False  # a rocket under thrust: nobody goes out
        if moment is Moment.AIR:
            return spot.situation.startswith("Flying") and spot.height >= AIR_MIN_HEIGHT
        if moment is Moment.SPACE:
            return spot.situation.startswith("InSpace")
        if moment is Moment.SURFACE:
            return spot.situation in SURFACE_SITUATIONS
        return True  # the launch pad

    # ---------------------------------------------------------------- doing

    def _settle_climb(self, experiments: list[ExperimentState], final: bool) -> None:
        """Take the results of the experiments started during the ascent.

        Args:
            experiments: The vessel's experiments, read just now.
            final: Settle every one, seen or not (the climb is over);
                otherwise one not seen yet waits up to ``DATA_WAIT``.
        """
        now = {e.key: e for e in experiments}
        settled = False
        for key, (subject, started) in list(self._climbing.items()):
            experiment = now.get(key)
            if experiment is not None and experiment.has_data:
                self._record(subject, experiment.data_value, by_kerbal=False)
            elif final or self._clock() - started >= DATA_WAIT:
                self._record(subject, None, by_kerbal=False)
            else:
                continue
            del self._climbing[key]
            settled = True
            # Doors left open face the air and the heat of the climb.
            if self._port.close_covers(self._home, key):
                logger.info("%s: doors closed again", subject.title)
        if settled:
            # Emptied, the experiments that can run again are ready for
            # the next layer of air.
            self._store()

    def _record(self, subject: ScienceSubject, value: float | None, by_kerbal: bool) -> None:
        """Book a result of this flight.

        Args:
            subject: What the result is filed under.
            value: The points its result shows; ``None`` when it was not
                seen, which counts the subject's remaining points.
            by_kerbal: Whether a kerbal outside gathered it.
        """
        if value is None:
            # The result may have gone straight into a container; the
            # subject's remaining points are the best estimate left.
            logger.info("Science: %s (about +%.1f; result not seen)", subject.title,
                        subject.remaining)
            self._results.append(ScienceResult(subject.title, subject.remaining, by_kerbal))
        else:
            logger.info("Science: %s (+%.1f)", subject.title, value)
            self._results.append(ScienceResult(subject.title, value, by_kerbal))

    def _run(self, vessel: str, experiment: ExperimentState, by_kerbal: bool) -> bool:
        """Run one experiment and wait for its result.

        Its subject counts as gathered on this flight from then on, so it
        is never run twice: the game would still show it as unexplored
        until the recovery.

        Args:
            vessel: The vessel it belongs to (the flown one or the kerbal).
            experiment: The experiment, read just now (it has a subject).
            by_kerbal: Whether a kerbal outside runs it.

        Returns:
            Whether its result was seen in the experiment.
        """
        subject = experiment.subject
        assert subject is not None
        self._port.run_experiment(vessel, experiment.key)
        self._collected.add(subject.subject_id)
        value: float | None = None
        end = self._clock() + DATA_WAIT
        while self._clock() < end:
            self._sleep(0.5)
            now = next((e for e in self._port.experiments(vessel) if e.key == experiment.key),
                       None)
            if now is not None and now.has_data:
                value = now.data_value
                break
        self._record(subject, value, by_kerbal)
        return value is not None

    def _store(self) -> None:
        """Have the vessel's experiment storage units collect every result."""
        try:
            if self._port.store_experiments(self._home):
                logger.info("Results collected into the experiment storage unit")
        except GameUnavailableError as error:
            logger.warning("The experiment storage unit did not collect the results: %s", error)

    def _eva(self, kerbal: str, spot: ScienceSpot, moment: Moment) -> None:
        """Send a kerbal out, run its experiments that pay, bring it back.

        Args:
            kerbal: The crew member.
            spot: Where the vessel is.
            moment: The moment of the flight.
        """
        # Remembered first: whatever happens, this spot is not tried again,
        # in this run or the next ones.
        keys = self._memory.tried(spot)
        if self._spots is not None:
            self._spots.remember(keys)
        logger.info("EVA for science %s (%s, %s): %s goes out", moment.value, spot.situation,
                    spot.biome, kerbal)
        try:
            eva = self._port.go_eva(kerbal)
        except GameUnavailableError as error:
            logger.warning("%s cannot go out: %s", kerbal, error)
            return
        self._sleep(EXIT_SETTLE)
        hold = self._port.kerbal_hold()
        if hold is None:
            logger.warning("%s is not outside after all", kerbal)
            return
        if moment is Moment.AIR and not (hold.on_ladder or hold.at_hatch):
            # Falling: the parachute first, the experiments on the way down.
            logger.warning("%s did not catch the pod: opening the personal parachute", kerbal)
            self._port.deploy_kerbal_chute()
            self._left_out.append(eva)
            self._run_kerbal(eva)
            return
        # At the hatch, holding on: whatever the game allows from there (a
        # surface sample too, beside a landed pod). The kerbal comes back
        # in whatever happens to the experiments: a failed reading once
        # left it outside, holding the hatch under the parachutes, with
        # nobody to bring it in (seen in game).
        try:
            self._run_kerbal(eva)
        finally:
            self._return(kerbal, moment)

    def _run_kerbal(self, eva: str) -> None:
        """Run the kerbal's experiments that pay.

        Args:
            eva: The kerbal's vessel.
        """
        ran = False
        for experiment in self._port.experiments(eva):
            if worth_running(experiment, self._collected, self._min_science):
                self._run(eva, experiment, by_kerbal=True)
                ran = True
        if not ran:
            logger.info("Nothing worth gathering outside here")

    def _return(self, kerbal: str, moment: Moment) -> None:
        """Bring the kerbal back aboard.

        Args:
            kerbal: The crew member.
            moment: The moment of the flight.
        """
        for _ in range(BOARD_ATTEMPTS):
            hold = self._port.kerbal_hold()
            if hold is None or not hold.at_hatch:
                break
            try:
                self._port.board()
            except GameUnavailableError as error:
                logger.warning("%s could not board: %s", kerbal, error)
            self._sleep(BOARD_WAIT)
            if kerbal in self._port.crew(self._home):
                logger.info("%s is back aboard %s", kerbal, self._home)
                return
        if kerbal in self._port.crew(self._home):
            return
        if moment is Moment.SPACE and self._bring_aboard is not None:
            self._bring_aboard(kerbal, self._home)
            return
        self._wait_for_player(kerbal)

    def _wait_for_player(self, kerbal: str) -> None:
        """Wait until the player has brought the kerbal aboard.

        Args:
            kerbal: The crew member.
        """
        last_warning = -math.inf
        while kerbal not in self._port.crew(self._home):
            if self._clock() - last_warning >= MANUAL_WARNING_INTERVAL:
                message = (f"Bring {kerbal} aboard {self._home} by hand (board at the hatch): "
                           "the script waits and goes on afterwards")
                logger.warning(message)
                self._port.show(Notice(message, NoticeLevel.ACTION, NoticePlacement.BANNER,
                                       15.0))
                last_warning = self._clock()
            self._sleep(2.0)
        logger.info("%s is back aboard %s", kerbal, self._home)

    def _back_home(self) -> None:
        """Make the flown vessel the active one again, if it is not."""
        try:
            if self._home and self._port.active_vessel() != self._home:
                self._port.switch_to(self._home)
        except GameUnavailableError as error:
            logger.warning("Could not switch back to %s: %s", self._home, error)
