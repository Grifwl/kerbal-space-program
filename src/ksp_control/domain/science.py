"""Science experiments: where they pay and whether running one is worth it.

KSP files every result under a *subject*: the experiment, the body, the
situation and, for some situations, the biome
(``evaReport@KerbinSrfLandedGrasslands``). Each subject pays at most its
cap; what was already earned from it (``science``) only grows when a
result is recovered or transmitted. So a result is worth gathering while
the subject still has a good part of its cap left and no result of it is
already on its way home on this flight.

The experiments of a vessel's parts (a crew report, say) can be read at
any time: the game says, through each one's subject, what it would pay
here and now. A kerbal's own experiments (the EVA report and the surface
sample) only exist while the kerbal is outside, so whether an EVA is worth
it is not known before stepping out. A per-run memory of the places
already tried (``SpotMemory``) keeps a flight from sending the kerbal out
twice for nothing.

The situations and biome rules of the kerbal's experiments come from the
game's ``ScienceDefs.cfg`` (stock KSP 1.12).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Bits of a KSP situation mask, by the situation names used in subject ids.
SITUATION_BITS = {
    "SrfLanded": 1,
    "SrfSplashed": 2,
    "FlyingLow": 4,
    "FlyingHigh": 8,
    "InSpaceLow": 16,
    "InSpaceHigh": 32,
}
# Situations on the ground or the sea.
SURFACE_SITUATIONS = ("SrfLanded", "SrfSplashed")
# The experiments a kerbal carries outside, with the situations where each
# can run and the situations where its result depends on the biome
# (``situationMask`` and ``biomeMask`` in ScienceDefs.cfg). The EVA report
# runs anywhere and is biome-specific on the ground, the sea, low in the
# air and low in space; the surface sample only on the ground or the sea.
EVA_EXPERIMENTS = {
    "evaReport": (63, 23),
    "surfaceSample": (3, 3),
}
# A subject is worth a result while at least this much of it is left, in
# science points.
MIN_SCIENCE = 1.0


@dataclass(frozen=True)
class ScienceSubject:
    """What a result of an experiment, here and now, is filed under.

    Attributes:
        subject_id: Game id, e.g. ``crewReport@KerbinSrfLandedLaunchPad``.
        title: As shown in the science archives.
        science: Points already earned from it (recovered or transmitted).
        cap: Most points it can ever pay.
    """

    subject_id: str
    title: str
    science: float
    cap: float

    @property
    def remaining(self) -> float:
        """Points the subject can still pay.

        Returns:
            The cap minus what was earned, never negative.
        """
        return max(0.0, self.cap - self.science)


@dataclass(frozen=True)
class ExperimentState:
    """An experiment of a vessel (a part's, or a kerbal's on EVA).

    Attributes:
        key: Identifies the experiment within the vessel for the adapter
            (opaque to the application).
        name: Internal name (``crewReport``, ``evaReport``,
            ``surfaceSample``...).
        title: As shown in the game.
        available: Whether it can run in the current conditions.
        has_data: Whether it already holds a result (it cannot run again
            until that result is gone).
        inoperable: Whether it can no longer run at all (used up).
        subject: What it would gather here; ``None`` when unavailable.
        data_value: Science the result it holds would pay on recovery.
    """

    key: str
    name: str
    title: str
    available: bool
    has_data: bool = False
    inoperable: bool = False
    subject: ScienceSubject | None = None
    data_value: float = 0.0


@dataclass(frozen=True)
class ScienceSpot:
    """Where a vessel is, as far as science is concerned.

    Attributes:
        body: Name of the body (``Kerbin``).
        situation: Situation as in subject ids (``SrfLanded``,
            ``FlyingLow``, ``InSpaceLow``...).
        biome: Name of the biome below the vessel, as the game gives it.
        height: Height above the ground (or the sea floor's surface, the
            sea), in metres.
    """

    body: str
    situation: str
    biome: str
    height: float = 0.0


@dataclass(frozen=True)
class ScienceResult:
    """A result gathered during a flight.

    Attributes:
        title: The subject's title (``EVA Report while flying over
            Kerbin's Shores``...).
        science: Points it should pay once recovered.
        by_kerbal: Whether a kerbal gathered it outside.
    """

    title: str
    science: float
    by_kerbal: bool = False


def science_situation(situation: str, altitude: float, atmosphere_depth: float,
                      flying_high: float, space_high: float) -> str:
    """Translate a vessel situation into the situation of a science subject.

    Args:
        situation: KSP vessel situation in lower case (``pre_launch``,
            ``landed``, ``splashed``, ``flying``, ``sub_orbital``,
            ``orbiting``...).
        altitude: Altitude above sea level, in metres.
        atmosphere_depth: Height of the atmosphere (0 without one), in
            metres.
        flying_high: Altitude where "flying high" starts, in metres.
        space_high: Altitude where "in space high" starts, in metres.

    Returns:
        One of the keys of ``SITUATION_BITS``.
    """
    if situation in ("pre_launch", "landed"):
        return "SrfLanded"
    if situation == "splashed":
        return "SrfSplashed"
    if atmosphere_depth > 0 and altitude < atmosphere_depth:
        return "FlyingLow" if altitude < flying_high else "FlyingHigh"
    return "InSpaceLow" if altitude < space_high else "InSpaceHigh"


def eva_experiments_at(situation: str) -> list[str]:
    """The kerbal's experiments that can run in a situation.

    Args:
        situation: A key of ``SITUATION_BITS``.

    Returns:
        Their internal names (``evaReport``, ``surfaceSample``).
    """
    bit = SITUATION_BITS.get(situation, 0)
    return [name for name, (situations, _) in EVA_EXPERIMENTS.items() if situations & bit]


def spot_key(experiment: str, spot: ScienceSpot) -> str:
    """The subject an experiment would gather at a spot, as a memory key.

    It follows the game's subject ids (the biome only where the experiment
    depends on it there), but with the biome name the game gives for the
    vessel, which may be translated: it is only compared with other keys
    made by this function, never with the game's own ids.

    Args:
        experiment: Internal name of the experiment.
        spot: Where the vessel is.

    Returns:
        A key such as ``evaReport@KerbinFlyingLowShores``.
    """
    _, biomes = EVA_EXPERIMENTS.get(experiment, (0, 0))
    biome = spot.biome.replace(" ", "") if biomes & SITUATION_BITS.get(spot.situation, 0) else ""
    return f"{experiment}@{spot.body}{spot.situation}{biome}"


def worth_running(experiment: ExperimentState, collected: set[str],
                  min_science: float = MIN_SCIENCE) -> bool:
    """Whether running an experiment now would gather science worth having.

    Args:
        experiment: The experiment, read just now.
        collected: Ids of the subjects already gathered on this flight
            (their science only counts once recovered, so the game still
            shows them as unexplored).
        min_science: Points that must still be left in the subject.

    Returns:
        True when it can run and its subject still pays enough.
    """
    subject = experiment.subject
    return (experiment.available and not experiment.has_data and not experiment.inoperable
            and subject is not None and subject.subject_id not in collected
            and subject.remaining >= min_science)


@dataclass
class SpotMemory:
    """The places where a kerbal already went out, for the whole run.

    A kerbal's experiments cannot be read from inside, so the first visit
    to a spot means stepping out to see. Afterwards the spot is marked as
    done, whether the results were gathered (the recovery will bank them)
    or could not be (unavailable, worth too little), so the next flights
    over the same spot (the launch pad, every flight) stay inside.

    Attributes:
        done: Keys (``spot_key``) of the subjects already tried.
    """

    done: set[str] = field(default_factory=set)

    def pending(self, spot: ScienceSpot) -> list[str]:
        """The kerbal's experiments not yet tried at a spot.

        Args:
            spot: Where the vessel is.

        Returns:
            Names of the experiments that can run there and were not tried.
        """
        return [name for name in eva_experiments_at(spot.situation)
                if spot_key(name, spot) not in self.done]

    def tried(self, spot: ScienceSpot) -> set[str]:
        """Mark every kerbal's experiment of a spot as tried.

        Args:
            spot: Where the kerbal went out.

        Returns:
            The keys marked, to keep them beyond the run.
        """
        keys = {spot_key(name, spot) for name in eva_experiments_at(spot.situation)}
        self.done.update(keys)
        return keys
