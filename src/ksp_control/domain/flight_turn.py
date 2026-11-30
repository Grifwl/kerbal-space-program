"""The turn several scripts share to command the game (pure, no I/O).

KSP has one active vessel and one set of controls, so only one script may
fly at a time. The scripts (``ksp-tourism``, ``ksp-satellite``,
``ksp-constellation``), each in its own process, share a small record,
the **turn**:

* the **holder**: the script commanding the game right now (launching,
  climbing, burning, on EVA...). Nobody else launches, switches vessels or
  burns meanwhile;
* the **parked** vessels: vessels in a stable orbit whose script waits for
  a game alarm (hours away, say) without holding the turn, so other scripts
  can fly meanwhile. When its alarm comes the script takes the turn again
  and switches back to its vessel;
* the **alarms of the parked vessels come first**: a script does not start
  a job (a tourist flight, a launch, a deployment) that would still hold
  the turn when another script's parked vessel is due, but waits for that
  script to fly its maneuver (``parked_before``);
* the **queue**: the scripts waiting for the turn, in the order they
  asked. When the holder gives the turn up, the first in the queue gets it,
  not whoever asks next: a campaign that gives the turn up between rounds
  and asks again at once would otherwise keep it for ever;
* the **left** vessels: vessels a script finished with in a stable orbit
  and left active (a probe in its final orbit). Like a parked one, a
  script may switch away from it; unlike a parked one, nobody comes back
  for it. It only counts while it stays the active vessel (once the
  player switches to something else and back, the player may be flying
  it).

Each entry of the holder, the queue and the parked vessels carries a heartbeat (wall
clock seconds) its process renews every few seconds: an entry not renewed
for ``STALE_AFTER`` belongs to a script that stopped (a crash, the window
closed) and is ignored, so a dead script never blocks the others for good.

Whether a script may take command of the game also depends on what the
player is doing (``may_command``): from the space center or the tracking
station, or from a vessel that is its own, parked or left, it may; from
any other vessel, an editor or a building, it waits, since the player is
busy there.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ksp_control.domain.model import GameScene

# Wall clock seconds without a heartbeat after which an entry is dead.
STALE_AFTER = 30.0
# Seconds between two heartbeats of a live script.
HEARTBEAT_INTERVAL = 5.0
# Situations of an active vessel that is not in flight: switching away
# from it, or launching another one, cannot lose it.
ON_THE_GROUND = ("pre_launch", "landed", "splashed")


@dataclass(frozen=True)
class TurnEntry:
    """A script's entry in the shared turn.

    Attributes:
        script: Name of the script ("ksp-tourism").
        token: Identifier of the script's process (unique per run).
        doing: What it does, for the messages of the others (a vessel's
            name, "launching Passatgers v1.5").
        heartbeat: Wall clock time of the last heartbeat, in seconds.
        until_ut: For a parked vessel, the universal time of its alarm.
        alarm_prefix: For a parked vessel, the start of its script's alarm
            titles: those alarms are the script's business, and no reason
            for another script to stay on the ground.
    """

    script: str
    token: str
    doing: str
    heartbeat: float
    until_ut: float | None = None
    alarm_prefix: str | None = None

    def alive(self, now: float, stale_after: float = STALE_AFTER) -> bool:
        """Whether its script still renews it.

        Args:
            now: Wall clock time, in seconds.
            stale_after: Seconds without a heartbeat that make it dead.

        Returns:
            True when the last heartbeat is recent enough.
        """
        return now - self.heartbeat <= stale_after

    def to_json(self) -> dict[str, Any]:
        """Render the entry for the shared file.

        Returns:
            A JSON-compatible mapping.
        """
        data: dict[str, Any] = {"script": self.script, "token": self.token,
                                "doing": self.doing, "heartbeat": self.heartbeat}
        if self.until_ut is not None:
            data["until_ut"] = self.until_ut
        if self.alarm_prefix is not None:
            data["alarm_prefix"] = self.alarm_prefix
        return data

    @staticmethod
    def from_json(data: dict[str, Any]) -> TurnEntry:
        """Read an entry back from the shared file.

        Args:
            data: What ``to_json`` wrote.

        Returns:
            The entry.
        """
        until = data.get("until_ut")
        prefix = data.get("alarm_prefix")
        return TurnEntry(str(data["script"]), str(data["token"]), str(data.get("doing", "")),
                         float(data["heartbeat"]), None if until is None else float(until),
                         None if prefix is None else str(prefix))


@dataclass(frozen=True)
class TurnState:
    """Who holds the turn, which vessels are parked and which were left.

    For a parked entry, ``doing`` is the vessel's name.

    Attributes:
        holder: The script commanding the game, if any.
        parked: Vessels waiting for their script's alarm.
        left: Vessels a script finished with, left active in orbit.
        queue: Scripts waiting for the turn, first come first.
    """

    holder: TurnEntry | None = None
    parked: tuple[TurnEntry, ...] = ()
    left: tuple[str, ...] = ()
    queue: tuple[TurnEntry, ...] = ()

    def alive(self, now: float, stale_after: float = STALE_AFTER) -> TurnState:
        """The state without the entries of dead scripts.

        Args:
            now: Wall clock time, in seconds.
            stale_after: Seconds without a heartbeat that make an entry
                dead.

        Returns:
            The cleaned state.
        """
        holder = self.holder if self.holder and self.holder.alive(now, stale_after) else None
        return TurnState(holder, tuple(p for p in self.parked if p.alive(now, stale_after)),
                         self.left, tuple(q for q in self.queue if q.alive(now, stale_after)))

    def take(self, me: TurnEntry, now: float) -> tuple[TurnState, TurnEntry | None]:
        """Try to take the turn.

        Args:
            me: The entry of the script asking (its heartbeat ``now``).
            now: Wall clock time, in seconds.

        A script refused joins the queue (keeping its place when it was
        already in it); the turn only goes to the first in the queue.

        Returns:
            The new state, and the live entry that refused it: the holder,
            or a script queued earlier (``None`` when the turn is now
            ``me``'s).
        """
        state = self.alive(now)
        tokens = [q.token for q in state.queue]
        # Those queued before this script (everybody, if it is not queued).
        earlier = state.queue[:tokens.index(me.token)] if me.token in tokens else state.queue
        if state.holder is not None and state.holder.token != me.token:
            ahead: TurnEntry | None = state.holder
        else:
            ahead = earlier[0] if earlier else None
        if ahead is None:
            return replace(state, holder=me,
                           queue=tuple(q for q in state.queue if q.token != me.token)), None
        if me.token in tokens:
            # Keeps its place; the request renews its heartbeat.
            queue = tuple(me if q.token == me.token else q for q in state.queue)
        else:
            queue = state.queue + (me,)
        return replace(state, queue=queue), ahead

    def leave_queue(self, token: str) -> TurnState:
        """Stop waiting for the turn.

        Args:
            token: The script's token.

        Returns:
            The new state.
        """
        return replace(self, queue=tuple(q for q in self.queue if q.token != token))

    def release(self, token: str) -> TurnState:
        """Give the turn up, if this script holds it.

        Args:
            token: The script's token.

        Returns:
            The new state.
        """
        if self.holder is not None and self.holder.token == token:
            return replace(self, holder=None)
        return self

    def park(self, entry: TurnEntry) -> TurnState:
        """Record a vessel waiting for its alarm (replacing an older record).

        Args:
            entry: The script's entry, ``doing`` the vessel's name and
                ``until_ut`` the alarm's time.

        Returns:
            The new state.
        """
        others = tuple(p for p in self.parked if p.doing != entry.doing)
        return replace(self, parked=others + (entry,),
                       left=tuple(v for v in self.left if v != entry.doing))

    def unpark(self, vessel: str) -> TurnState:
        """Forget a parked vessel.

        Args:
            vessel: Its name.

        Returns:
            The new state.
        """
        return replace(self, parked=tuple(p for p in self.parked if p.doing != vessel))

    def leave(self, vessel: str) -> TurnState:
        """Record a vessel left active in orbit by a script that is done with it.

        Args:
            vessel: Its name.

        Returns:
            The new state.
        """
        return replace(self, left=tuple(v for v in self.left if v != vessel) + (vessel,),
                       parked=tuple(p for p in self.parked if p.doing != vessel))

    def forget_left(self, active: str | None) -> TurnState:
        """Drop the left vessels that are no longer the active one.

        Once the player has switched elsewhere, a vessel left by a script
        means nothing any more: switching back to it, they may be flying
        it.

        Args:
            active: The active vessel now (``None`` outside the flight
                scene).

        Returns:
            The new state.
        """
        return replace(self, left=tuple(v for v in self.left if v == active))

    def beat(self, token: str, now: float) -> TurnState:
        """Renew the heartbeat of every entry of one script.

        Args:
            token: The script's token.
            now: Wall clock time, in seconds.

        Returns:
            The new state.
        """
        holder = self.holder
        if holder is not None and holder.token == token:
            holder = replace(holder, heartbeat=now)
        parked = tuple(replace(p, heartbeat=now) if p.token == token else p for p in self.parked)
        queue = tuple(replace(q, heartbeat=now) if q.token == token else q for q in self.queue)
        return TurnState(holder, parked, self.left, queue)

    def drop(self, token: str) -> TurnState:
        """Remove every entry of one script (it is closing).

        Args:
            token: The script's token.

        Returns:
            The new state (its left vessels stay).
        """
        return TurnState(None if self.holder and self.holder.token == token else self.holder,
                         tuple(p for p in self.parked if p.token != token), self.left,
                         tuple(q for q in self.queue if q.token != token))

    def parked_vessels(self) -> set[str]:
        """Names of the parked vessels."""
        return {p.doing for p in self.parked}

    def parked_before(self, ut: float, token: str) -> TurnEntry | None:
        """The earliest alarm of another script's parked vessel before a time.

        Args:
            ut: Universal time a job would end, in seconds.
            token: The token of the script asking (its own vessels do not
                count).

        Returns:
            The parked entry whose alarm comes first, if it comes before
            ``ut``; ``None`` otherwise.
        """
        due = [p for p in self.parked
               if p.token != token and p.until_ut is not None and p.until_ut < ut]
        return min(due, key=lambda p: p.until_ut or 0.0, default=None)

    def parked_alarm(self, title: str) -> bool:
        """Whether a game alarm belongs to a parked vessel's script.

        Args:
            title: The alarm's title.

        Returns:
            True when it starts with a parked entry's alarm prefix.
        """
        return any(p.alarm_prefix and title.startswith(p.alarm_prefix) for p in self.parked)

    def to_json(self) -> dict[str, Any]:
        """Render the state for the shared file.

        Returns:
            A JSON-compatible mapping.
        """
        return {"holder": None if self.holder is None else self.holder.to_json(),
                "parked": [p.to_json() for p in self.parked],
                "left": list(self.left),
                "queue": [q.to_json() for q in self.queue]}

    @staticmethod
    def from_json(data: dict[str, Any]) -> TurnState:
        """Read the state back from the shared file.

        Args:
            data: What ``to_json`` wrote (missing keys count as empty).

        Returns:
            The state.
        """
        holder = data.get("holder")
        return TurnState(None if holder is None else TurnEntry.from_json(holder),
                         tuple(TurnEntry.from_json(p) for p in data.get("parked", ())),
                         tuple(str(v) for v in data.get("left", ())),
                         tuple(TurnEntry.from_json(q) for q in data.get("queue", ())))


def may_command(scene: GameScene, active: str | None, own: set[str], parked: set[str],
                left: set[str]) -> bool:
    """Whether a script may take command of the game from where the player is.

    Args:
        scene: The game scene.
        active: The active vessel (in the flight scene).
        own: Vessels of the script asking.
        parked: Vessels parked by any live script.
        left: Vessels left in orbit by scripts.

    Returns:
        True from the space center or the tracking station, and from a
        vessel that is the script's own, parked or left; False from any
        other vessel (the player may be flying or driving it), an editor
        or a building.
    """
    if scene in (GameScene.SPACE_CENTER, GameScene.TRACKING_STATION):
        return True
    if scene is not GameScene.FLIGHT or active is None:
        return False
    return active in own or active in parked or active in left


def in_flight(situation: str | None) -> bool:
    """Whether an active vessel is flying (not on the ground or the pad).

    Args:
        situation: Its situation ("orbiting", "landed"...); ``None`` when
            there is no active vessel.

    Returns:
        True for a vessel in the air or in space.
    """
    return situation is not None and situation not in ON_THE_GROUND
