"""The shared flight turn, kept in a JSON file that every script reads and writes.

Each script runs in its own process, so the file is the only thing they
share (``data/flight-lock.json`` by default). Every read-modify-write
happens under a mutex: a second file created with ``O_CREAT | O_EXCL``,
which only one process can create at a time, and removed afterwards. A
mutex file older than ``MUTEX_STALE`` seconds was left by a process that
died while holding it, and is removed.

The file is replaced whole (written to a temporary file, then
``os.replace``), so a reader never sees half a file; reads also happen
under the mutex, so on Windows the replace never meets an open file.

A background thread renews the heartbeat of this script's entries every
``HEARTBEAT_INTERVAL`` seconds while it has any (see
``domain.flight_turn``); ``close`` stops it and removes the entries.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from ksp_control.application.ports import FlightTurnPort
from ksp_control.domain.flight_turn import (
    HEARTBEAT_INTERVAL,
    TurnEntry,
    TurnState,
)

logger = logging.getLogger(__name__)

# Seconds after which a mutex file belongs to a dead process.
MUTEX_STALE = 10.0
# Seconds to keep trying to get the mutex before giving up.
MUTEX_TIMEOUT = 20.0


class JsonFlightTurn(FlightTurnPort):
    """The flight turn in a JSON file, for one script's process.

    Usage notes: create one per run (its token identifies the run), and
    ``close`` it at the end. The heartbeat thread is a daemon: should the
    process die without ``close``, its entries simply go stale.
    """

    def __init__(self, path: Path, script: str, clock: Callable[[], float] = time.time,
                 heartbeat: bool = True) -> None:
        """Create the turn for a script.

        Args:
            path: The shared file (created on first write; its folder too).
            script: Name of the script ("ksp-tourism").
            clock: Wall clock, in seconds (shared by every process).
            heartbeat: Run the heartbeat thread (tests turn it off and call
                ``beat`` themselves).
        """
        self._path = Path(path)
        self._mutex = self._path.with_name(self._path.name + ".mutex")
        self._script = script
        self._token = uuid.uuid4().hex
        self._clock = clock
        self._heartbeat = heartbeat
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()

    @property
    def script(self) -> str:
        """Name of the script this instance stands for."""
        return self._script

    @property
    def token(self) -> str:
        """Identifier of this run."""
        return self._token

    # ------------------------------------------------------------ the port

    def take(self, doing: str) -> TurnEntry | None:
        """Try to take the turn, without waiting.

        Args:
            doing: What the script is about to do.

        Returns:
            ``None`` when the turn is ours; else the live holder.
        """
        refused: list[TurnEntry | None] = [None]

        def change(state: TurnState) -> TurnState:
            """Take it if free."""
            new, holder = state.take(self._entry(doing), self._clock())
            refused[0] = holder
            return new

        self._update(change)
        # Holding the turn or queued for it: either way, keep it alive.
        self._start_heartbeat()
        return refused[0]

    def leave_queue(self) -> None:
        """Stop waiting for the turn."""
        self._update(lambda state: state.leave_queue(self._token))

    def release(self) -> None:
        """Give the turn up, if ours."""
        self._update(lambda state: state.release(self._token))

    def park(self, vessel: str, until_ut: float, alarm_prefix: str | None = None) -> None:
        """Record one of our vessels as waiting for its alarm.

        Args:
            vessel: The vessel.
            until_ut: Universal time of its alarm.
            alarm_prefix: Start of the titles of our alarms.
        """
        entry = TurnEntry(self._script, self._token, vessel, self._clock(), until_ut,
                          alarm_prefix)
        self._update(lambda state: state.park(entry))
        self._start_heartbeat()

    def unpark(self, vessel: str) -> None:
        """Forget a parked vessel.

        Args:
            vessel: Its name.
        """
        self._update(lambda state: state.unpark(vessel))

    def leave(self, vessel: str) -> None:
        """Record a vessel we are done with, left active in orbit.

        Args:
            vessel: Its name.
        """
        self._update(lambda state: state.leave(vessel))

    def state(self) -> TurnState:
        """Read the turn, without dead entries (also removed from the file).

        Returns:
            The state.
        """
        result: list[TurnState] = [TurnState()]

        def change(state: TurnState) -> TurnState:
            """Clean the state, remembering it."""
            result[0] = state.alive(self._clock())
            return result[0]

        self._update(change)
        return result[0]

    def forget_left(self, active: str | None) -> None:
        """Forget the left vessels that are no longer active.

        Args:
            active: The active vessel now.
        """
        self._update(lambda state: state.forget_left(active))

    def close(self) -> None:
        """Remove our entries and stop the heartbeat."""
        self._stopped.set()
        try:
            self._update(lambda state: state.drop(self._token))
        except OSError as error:
            logger.warning("Could not clear the flight turn in %s: %s", self._path, error)

    def beat(self) -> None:
        """Renew the heartbeat of our entries now."""
        self._update(lambda state: state.beat(self._token, self._clock()))

    # ------------------------------------------------------------- helpers

    def _entry(self, doing: str) -> TurnEntry:
        """Our entry as holder, with a fresh heartbeat."""
        return TurnEntry(self._script, self._token, doing, self._clock())

    def _start_heartbeat(self) -> None:
        """Start the heartbeat thread, once."""
        if not self._heartbeat or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._beat_forever, daemon=True,
                                        name=f"{self._script} flight turn")
        self._thread.start()

    def _beat_forever(self) -> None:
        """Renew our entries until ``close``; a failed write is retried later."""
        while not self._stopped.wait(HEARTBEAT_INTERVAL):
            try:
                self.beat()
            except OSError as error:
                logger.warning("Could not renew the flight turn in %s: %s", self._path, error)

    def _update(self, change: Callable[[TurnState], TurnState]) -> None:
        """Read, change and write the shared file under the mutex.

        Args:
            change: What to do with the state read.
        """
        self._lock()
        try:
            state = self._read()
            new = change(state)
            if new != state:
                self._write(new)
        finally:
            self._unlock()

    def _read(self) -> TurnState:
        """The state in the file (empty when missing or unreadable)."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return TurnState()
        except (OSError, ValueError) as error:
            logger.warning("Unreadable flight turn file %s (%s): starting afresh", self._path,
                           error)
            return TurnState()
        try:
            return TurnState.from_json(data)
        except (KeyError, TypeError, ValueError) as error:
            logger.warning("Malformed flight turn file %s (%s): starting afresh", self._path,
                           error)
            return TurnState()

    def _write(self, state: TurnState) -> None:
        """Replace the file with a state.

        Args:
            state: What to write.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(f"{self._path.name}.{self._token}.tmp")
        temporary.write_text(json.dumps(state.to_json(), indent=2), encoding="utf-8")
        os.replace(temporary, self._path)

    def _lock(self) -> None:
        """Get the mutex, removing one left by a dead process.

        Raises:
            OSError: When it cannot be had within ``MUTEX_TIMEOUT``.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + MUTEX_TIMEOUT
        while True:
            try:
                handle = os.open(self._mutex, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(handle)
                return
            except FileExistsError:
                try:
                    age = time.time() - self._mutex.stat().st_mtime
                    if age > MUTEX_STALE:
                        self._mutex.unlink()
                        continue
                except FileNotFoundError:
                    continue
            except PermissionError:
                pass  # Windows: the file is being removed by another process
            if time.monotonic() > deadline:
                raise OSError(f"could not lock {self._path} (is {self._mutex} stuck?)")
            time.sleep(0.02)

    def _unlock(self) -> None:
        """Release the mutex."""
        try:
            self._mutex.unlink()
        except FileNotFoundError:
            pass


class MemoryTurnBoard:
    """The shared turn of several in-memory scripts (tests, single runs).

    Attributes:
        state: The shared state.
    """

    def __init__(self) -> None:
        """Start with nobody holding the turn."""
        self.state = TurnState()


class MemoryFlightTurn(FlightTurnPort):
    """The flight turn in memory, shared by the instances on one board.

    Usage notes: what the JSON file is to processes, a ``MemoryTurnBoard``
    is to instances in one process. Without heartbeats nothing goes stale
    unless the test moves the clock.
    """

    def __init__(self, board: MemoryTurnBoard, script: str,
                 clock: Callable[[], float] = lambda: 0.0) -> None:
        """Create a script's view of the board.

        Args:
            board: The shared board.
            script: Name of the script.
            clock: Wall clock, in seconds.
        """
        self._board = board
        self._script = script
        self._token = uuid.uuid4().hex
        self._clock = clock

    @property
    def script(self) -> str:
        """Name of the script this instance stands for."""
        return self._script

    @property
    def token(self) -> str:
        """Identifier of this instance."""
        return self._token

    def take(self, doing: str) -> TurnEntry | None:
        """Try to take the turn (see ``FlightTurnPort``)."""
        new, holder = self._board.state.take(
            TurnEntry(self._script, self._token, doing, self._clock()), self._clock())
        self._board.state = new
        return holder

    def leave_queue(self) -> None:
        """Stop waiting for the turn."""
        self._board.state = self._board.state.leave_queue(self._token)

    def release(self) -> None:
        """Give the turn up, if ours."""
        self._board.state = self._board.state.release(self._token)

    def park(self, vessel: str, until_ut: float, alarm_prefix: str | None = None) -> None:
        """Record a parked vessel (see ``FlightTurnPort``)."""
        self._board.state = self._board.state.park(
            TurnEntry(self._script, self._token, vessel, self._clock(), until_ut, alarm_prefix))

    def unpark(self, vessel: str) -> None:
        """Forget a parked vessel."""
        self._board.state = self._board.state.unpark(vessel)

    def leave(self, vessel: str) -> None:
        """Record a vessel left active in orbit."""
        self._board.state = self._board.state.leave(vessel)

    def state(self) -> TurnState:
        """Read the turn (see ``FlightTurnPort``)."""
        self._board.state = self._board.state.alive(self._clock())
        return self._board.state

    def forget_left(self, active: str | None) -> None:
        """Forget the left vessels no longer active."""
        self._board.state = self._board.state.forget_left(active)

    def close(self) -> None:
        """Remove our entries."""
        self._board.state = self._board.state.drop(self._token)
