"""Use case: share the game between the scripts that fly, one turn at a time.

The rules are in ``domain.flight_turn``; this service applies them for one
script, against the game and the shared turn:

* ``take``: wait until no other script commands the game, then hold the
  turn (before a launch, a resumed mission...);
* ``make_room``: take the turn for a job of a known length (a tourist
  flight, a launch, a deployment) only when it will be over before the
  alarm of any other script's parked vessel: the parked scripts' maneuvers
  come first. Otherwise the turn is given up and the script waits until
  that script has flown its maneuver (it takes the turn at its alarm, then
  parks again for a later one, or finishes); meanwhile, while nobody plays
  (the space center, the tracking station, or a vessel left by a script),
  it warps time towards that alarm;
* ``check_no_flight``: before launching or switching vessels, make sure the
  player is not in the middle of a flight with another vessel;
* ``wait_for``: wait for a game alarm hours away without blocking the
  others. The vessel is recorded as parked and the turn is given up, so
  another script may launch, switch vessels and burn meanwhile. While
  nobody holds the turn and the vessel is still the active one, this
  script warps time towards its alarm (the game's own alarms stop the
  warp, whoever set them). When the alarm time comes:

  - the alarm paused the game, in case the player was not watching. This
    script is watching, so it unpauses the game, removes its alarm and
    takes command, provided it may: the turn is free, and the player is
    in the space center or the tracking station, or on a vessel of the
    script's own, parked or left (``may_command``). Then it switches to
    its vessel and goes on;
  - if another script holds the turn (it is in the middle of a flight),
    the game is unpaused too, since that script needs it running, and
    this one waits until the turn is free;
  - if the player is busy with another vessel, the pause stays (it is for
    the player), the turn is given up and a warning repeats on screen and
    in the log until the player switches to the vessel or goes to the
    space center.

  The caller then plans its maneuver again from the real orbit: waiting
  for the turn may have taken it past the moment it planned for.

  With ``on_ground`` there is no vessel yet (a launch window hours away):
  the entry parked is only a label, time is warped while nobody plays (the
  space center, the tracking station or a vessel left by a script), and
  the script gets the turn back without switching anywhere.
* ``release``: give the turn up, optionally leaving the script's vessel
  active in orbit for others to switch away from.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

from ksp_control.application.ports import (
    FlightTurnPort,
    GameUnavailableError,
    Notice,
    NoticeLevel,
    NoticePlacement,
    TurnGamePort,
)
from ksp_control.domain.constellation import format_duration
from ksp_control.domain.flight_turn import TurnEntry, in_flight, may_command
from ksp_control.domain.model import GameScene
from ksp_control.domain.satellite import countdown_warp_factor
from ksp_control.domain.tourism import GameAlarm

logger = logging.getLogger(__name__)

# Real seconds between two readings while waiting.
POLL = 2.0
# Real seconds between two repeats of a warning to the player.
WARNING_INTERVAL = 60.0


class FlightTurn:
    """One script's side of the shared flight turn.

    Responsibilities: take and give up the turn, park the script's vessel
    while it waits for an alarm, warp towards it when nobody else needs
    the game, and take command back when the alarm comes (unpausing the
    game the alarm paused), as the module explains.

    Usage notes: ``sleep`` and ``clock`` are injectable so tests run
    instantly. The turn is held from ``take`` (or a ``wait_for`` that
    returned True) until ``release`` or the next ``wait_for``.
    """

    def __init__(self, port: FlightTurnPort, game: TurnGamePort,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, poll: float = POLL,
                 warning_interval: float = WARNING_INTERVAL) -> None:
        """Create the script's side of the turn.

        Args:
            port: The shared turn.
            game: Port to the game.
            sleep: Function used to wait (real time).
            clock: Monotonic clock, in seconds.
            poll: Real seconds between two readings while waiting.
            warning_interval: Real seconds between two repeats of a warning.
        """
        self._port = port
        self._game = game
        self._sleep = sleep
        self._clock = clock
        self._poll = poll
        self._warning_interval = warning_interval
        self._last_warning = -math.inf

    @property
    def script(self) -> str:
        """Name of the script."""
        return self._port.script

    # ---------------------------------------------------------------- turn

    def take(self, doing: str, cancelled: Callable[[], bool] | None = None) -> bool:
        """Wait until the turn is free, and hold it.

        Args:
            doing: What the script is about to do, for the others.
            cancelled: Gives up the wait when it returns True.

        Returns:
            True holding the turn; False when cancelled first.
        """
        waiting_for: str | None = None
        while True:
            holder = self._port.take(doing)
            if holder is None:
                if waiting_for is not None:
                    logger.info("The turn is ours again: %s", doing)
                return True
            described = _describe(holder)
            if described != waiting_for:
                logger.info("Waiting for the turn: %s", described)
                waiting_for = described
            if cancelled is not None and cancelled():
                self._port.leave_queue()
                return False
            self._sleep(self._poll)

    def make_room(self, doing: str, duration: float,
                  cancelled: Callable[[], bool] | None = None) -> bool:
        """Hold the turn for a job, once it fits before every parked alarm.

        Args:
            doing: What the script is about to do, for the others.
            duration: Game seconds the job holds the turn, at the worst.
            cancelled: Gives up the wait when it returns True.

        Returns:
            True holding the turn, with no other script's parked vessel due
            within ``duration``; False when cancelled first.
        """
        noted: str | None = None
        while True:
            if not self.take(doing, cancelled):
                return False
            try:
                due = self.parked_before(self._game.ut() + duration)
            except GameUnavailableError:
                due = None  # nothing to go by: the job goes ahead
            if due is None:
                return True
            # The parked script's maneuver comes first.
            self._port.release()
            text = (f"{doing} would still be under way when {due.script} has to maneuver "
                    f"{due.doing}: waiting for it")
            if text != noted:
                logger.info(text)
                noted = text
            if not self._wait_out(due, duration, cancelled):
                return False

    def parked_before(self, ut: float) -> TurnEntry | None:
        """The first alarm of another script's parked vessel before a time.

        Args:
            ut: Universal time, in seconds.

        Returns:
            Its parked entry, or ``None``.
        """
        return self._port.state().parked_before(ut, self._port.token)

    def _wait_out(self, due: TurnEntry, duration: float,
                  cancelled: Callable[[], bool] | None) -> bool:
        """Wait, without the turn, until no parked alarm is in the way.

        While nobody holds the turn and nobody plays (the space center or
        the tracking station, or a vessel left by a script, is on screen),
        time is warped towards the first alarm in the way; the alarm
        itself stops the warp.

        Args:
            due: The parked entry in the way.
            duration: Game seconds the job holds the turn.
            cancelled: Gives up the wait when it returns True.

        Returns:
            True once nothing is in the way; False when cancelled.
        """
        warping = False
        while True:
            if cancelled is not None and cancelled():
                return False
            try:
                now = self._game.ut()
                scene = self._game.scene()
                active = self._game.active_vessel() if scene is GameScene.FLIGHT else None
                paused = self._game.paused()
                state = self._port.state()
                in_way = state.parked_before(now + duration, self._port.token)
                if in_way is None:
                    if warping:
                        self._game.set_rails_warp(0)
                    return True
                idle = (scene in (GameScene.SPACE_CENTER, GameScene.TRACKING_STATION)
                        or (active is not None and active in state.left))
                if state.holder is None and not paused and idle and in_way.until_ut is not None:
                    rate = countdown_warp_factor(in_way.until_ut - now,
                                                 self._game.max_rails_warp(),
                                                 reaction=2.0 * self._poll)
                    self._game.set_rails_warp(rate)
                    warping = rate > 0
                else:
                    warping = False
            except GameUnavailableError:
                pass
            self._sleep(self._poll)

    def release(self, leave: str | None = None) -> None:
        """Give the turn up.

        Args:
            leave: A vessel of the script, done with, that stays in orbit:
                recorded as left when it is the active vessel, so the other
                scripts may switch away from it.
        """
        if leave is not None:
            try:
                if (self._game.active_vessel() == leave
                        and in_flight(self._game.active_situation())):
                    self._port.leave(leave)
            except GameUnavailableError:
                pass
        self._port.release()

    def busy_vessel(self, own: set[str] | None = None) -> str | None:
        """The vessel the player is in the middle of a flight with, if any.

        A vessel in the air or in space is busy unless it is the script's
        own, parked by a script or left by one: launching another vessel,
        or switching to one, would take it from the player (and KSP deletes
        a vessel left behind in the atmosphere).

        Args:
            own: The script's own vessels.

        Returns:
            The busy vessel's name, or ``None``.
        """
        if self._game.scene() is not GameScene.FLIGHT:
            return None
        active = self._game.active_vessel()
        if active is None or not in_flight(self._game.active_situation()):
            return None
        self._port.forget_left(active)
        state = self._port.state()
        if active in (own or set()) or active in state.parked_vessels() or active in state.left:
            return None
        return active

    def foreign_alarms(self, alarms: list[GameAlarm]) -> list[GameAlarm]:
        """The game alarms that do not belong to a script waiting for them.

        An alarm a parked script set is that script's business: when it
        goes off, the script takes the turn as soon as it is free. Only the
        other alarms (the player's, or those of a script no longer running)
        may keep a script on the ground.

        Args:
            alarms: The game's alarms.

        Returns:
            Those not set by a live parked script.
        """
        state = self._port.state()
        return [a for a in alarms if not state.parked_alarm(a.title)]

    # ---------------------------------------------------------------- wait

    def wait_for(self, vessel: str, alarm_ut: float, alarm_prefix: str, *,
                 is_own: Callable[[str], bool] | None = None,
                 cancelled: Callable[[], bool] | None = None, warp: bool = True,
                 on_ground: bool = False) -> bool:
        """Wait for an alarm without holding the turn, then take command back.

        The caller sets the alarm (its title starting with
        ``alarm_prefix``); this removes it when the time comes.

        Args:
            vessel: The vessel to command afterwards, in a stable orbit;
                with ``on_ground``, only a label for the wait (``Launch of
                Sonda``), never switched to.
            alarm_ut: Universal time of the alarm.
            alarm_prefix: Start of the titles of the script's alarms.
            is_own: Tells whether a vessel belongs to the script (the
                vessel itself always does).
            cancelled: Gives the wait up when it returns True: the vessel
                is no longer parked, the alarms stay for the player.
            warp: Warp time towards the alarm while the vessel is active
                (on the ground: while nobody plays) and nobody holds the
                turn.
            on_ground: Nothing in flight yet: no vessel to switch to.

        Returns:
            True holding the turn with ``vessel`` active (on the ground:
            with the player where a launch may start) and the game
            running; False when cancelled.
        """
        def own(name: str | None) -> bool:
            """Whether a vessel is the script's."""
            if on_ground:
                return False
            return name is not None and (name == vessel or (is_own is not None and is_own(name)))

        self._port.park(vessel, alarm_ut, alarm_prefix)
        self._port.release()
        try:
            left = format_duration(max(0.0, alarm_ut - self._game.ut()))
        except GameUnavailableError:
            left = "a while"
        logger.info("%s waits for its alarm in %s of game time; other scripts may fly meanwhile",
                    vessel, left)
        warping = False
        unpaused = False
        offline = False
        noted: str | None = None
        try:
            while True:
                if cancelled is not None and cancelled():
                    return False
                try:
                    now = self._game.ut()
                    scene = self._game.scene()
                    active = self._game.active_vessel() if scene is GameScene.FLIGHT else None
                    paused = self._game.paused()
                except GameUnavailableError as error:
                    if not offline:
                        logger.warning("The game does not answer (%s): waiting for it", error)
                        offline = True
                    self._sleep(self._poll)
                    continue
                offline = False
                self._port.forget_left(active)
                state = self._port.state()
                holder = state.holder
                if now < alarm_ut:
                    # On the ground the warp goes on while nobody plays.
                    idle = on_ground and (
                        scene in (GameScene.SPACE_CENTER, GameScene.TRACKING_STATION)
                        or (active is not None and active in state.left))
                    if warp and not paused and holder is None and (own(active) or idle):
                        rate = countdown_warp_factor(alarm_ut - now, self._game.max_rails_warp(),
                                                     reaction=2.0 * self._poll)
                        self._game.set_rails_warp(rate)
                        warping = rate > 0
                    elif warping:
                        # Someone else took over, or the player switched:
                        # the warp is theirs from now on.
                        warping = False
                    self._sleep(self._poll)
                    continue
                # The alarm time has come: ask for the turn (joining the
                # queue when another script has it or asked first).
                ahead = self._port.take(vessel)
                if ahead is not None:
                    if paused and not unpaused:
                        # The pause is this script's alarm: the others need
                        # the game running.
                        logger.info("Unpausing the game for %s; %s waits for its turn",
                                    ahead.script, vessel)
                        self._unpause()
                        unpaused = True
                    noted = self._note(noted, f"Waiting for the turn: {_describe(ahead)}")
                    self._sleep(self._poll)
                    continue
                mine = set() if on_ground else {vessel} | ({active} if own(active) else set())
                if not may_command(scene, active, mine, state.parked_vessels(), set(state.left)):
                    # The player is busy: the turn goes back to the others.
                    self._port.release()
                    self._warn(vessel, paused)
                    self._sleep(self._poll)
                    continue
                if paused:
                    if unpaused:
                        # Paused again after we unpaused it: the player's
                        # doing (or another alarm). Their call.
                        self._port.release()
                        noted = self._note(noted, "The game is paused: unpause it to let "
                                                  f"{vessel} go on")
                        self._sleep(self._poll)
                        continue
                    logger.info("The alarm for %s paused the game: the script takes over",
                                vessel)
                    unpaused = True
                    if not self._unpause():
                        # Left to the player: once they unpause, the
                        # branch below takes over.
                        self._port.release()
                        self._sleep(self._poll)
                        continue
                    self._game.remove_alarms(alarm_prefix)
                else:
                    self._game.remove_alarms(alarm_prefix)
                if not on_ground and active != vessel:
                    logger.info("Taking command of %s", vessel)
                    self._game.switch_to(vessel)
                self._port.unpark(vessel)
                return True
        finally:
            if cancelled is not None and cancelled():
                self._port.unpark(vessel)
                self._port.leave_queue()

    # ------------------------------------------------------------- helpers

    def _unpause(self) -> bool:
        """Unpause the game, or ask the player to when the game refuses.

        Returns:
            True when the game was unpaused.
        """
        try:
            self._game.set_paused(False)
            return True
        except GameUnavailableError as error:
            message = f"Could not unpause the game ({error}): unpause it by hand"
            logger.warning(message)
            self._game.show(Notice(message, NoticeLevel.WARNING, NoticePlacement.BANNER, 10.0))
            return False

    def _note(self, noted: str | None, text: str) -> str:
        """Log a waiting reason once (until it changes).

        Args:
            noted: The reason logged last.
            text: The reason now.

        Returns:
            The reason now.
        """
        if text != noted:
            logger.info(text)
        return text

    def _warn(self, vessel: str, paused: bool) -> None:
        """Ask the player, now and then, to let the script have its vessel.

        Args:
            vessel: The vessel waiting.
            paused: Whether the game is paused (the alarm's pause stays).
        """
        if self._clock() - self._last_warning < self._warning_interval:
            return
        self._last_warning = self._clock()
        message = (f"{vessel} has to go on: switch to it, or go to the space center and the "
                   f"{self.script} script will take over"
                   + (" (the game stays paused for you)" if paused else ""))
        logger.warning(message)
        self._game.show(Notice(message, NoticeLevel.WARNING, NoticePlacement.BANNER, 10.0))


def _describe(holder: TurnEntry) -> str:
    """Say who holds the turn.

    Args:
        holder: The holder's entry.

    Returns:
        A short text ("ksp-satellite: Sonda John Doe").
    """
    return f"{holder.script}: {holder.doing}" if holder.doing else holder.script
