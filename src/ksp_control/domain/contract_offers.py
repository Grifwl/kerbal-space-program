"""Which contracts on offer are unwanted and may be declined.

KSP keeps a limited number of offers in Mission Control and generates a new
one in the place of each declined, so the scripts "clean up" the offers
they will never fly to make room for others. Two kinds are unwanted:

* contracts of a type nobody wants (part tests, while tourists are
  wanted), when the player asks for it;
* contracts to move a vessel already in space ("Posiciona Sonda X en una
  órbita ajustada...") when that vessel is not a probe launched for a
  satellite contract, or no longer exists in the game. Only those probes
  may be moved: any other vessel (a relay, a satellite the player placed
  for their own needs) is never handed to a contract, and a vessel that is
  gone (destroyed, renamed) can never fulfil it.

Declining costs reputation, so only offers the game lets go are picked.
This module only decides; the scripts choose when to act.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

# KSP contract types.
PART_TEST_TYPE = "Contracts.Templates.PartTest"


@dataclass(frozen=True)
class OfferedContract:
    """Any contract on offer in Mission Control.

    Attributes:
        contract_id: Identifier valid for the adapter that read it.
        title: Contract title.
        kind: KSP contract type, e.g. ``"Contracts.Templates.PartTest"``.
        can_decline: Whether the game lets it be declined.
        moves: For a contract to move a vessel already in space, the name
            of that vessel, even when it no longer exists; ``None`` for any
            other contract.
    """

    contract_id: str
    title: str
    kind: str
    can_decline: bool
    moves: str | None = None


def movable_probes(recorded: Iterable[str], existing: Iterable[str]) -> frozenset[str]:
    """The vessels a contract may ask to move.

    Args:
        recorded: Probes ``ksp-satellite`` launched (or moved) for
            satellite contracts, from its registry.
        existing: Names of every vessel in the game now.

    Returns:
        The recorded probes that still exist.
    """
    return frozenset(recorded) & frozenset(existing)


@dataclass(frozen=True)
class OfferCleanup:
    """What makes an offer unwanted.

    Responsibilities: tell whether a contract to move a vessel is wanted,
    and pick the unwanted offers among those on offer. It holds a snapshot
    of the movable probes: build a new one each time the offers are
    judged, since vessels come and go.

    Attributes:
        kinds: Contract types that are unwanted (e.g. ``PART_TEST_TYPE``);
            empty to keep every type.
        movable: Vessels that contracts may ask to move (see
            ``movable_probes``); ``None`` to leave move contracts alone.
    """

    kinds: tuple[str, ...] = ()
    movable: frozenset[str] | None = None

    @property
    def active(self) -> bool:
        """Whether anything at all is unwanted.

        Returns:
            ``False`` when this cleanup would never decline an offer.
        """
        return bool(self.kinds) or self.movable is not None

    def unwanted_move(self, vessel: str | None) -> bool:
        """Whether a contract to move a vessel is unwanted.

        Args:
            vessel: The vessel the contract asks to move; ``None`` when it
                is not a move contract.

        Returns:
            ``True`` for a move of a vessel that is not a movable probe.
        """
        return self.movable is not None and vessel is not None and vessel not in self.movable

    def is_unwanted(self, offer: OfferedContract) -> bool:
        """Whether an offer is unwanted (whether or not it can be declined).

        Args:
            offer: The offer.

        Returns:
            ``True`` for an unwanted type or an unwanted move.
        """
        return offer.kind in self.kinds or self.unwanted_move(offer.moves)

    def to_decline(self, offers: list[OfferedContract]) -> list[OfferedContract]:
        """Pick the offers to decline.

        Args:
            offers: Every contract on offer.

        Returns:
            The unwanted offers the game lets go, in the order given.
        """
        return [o for o in offers if o.can_decline and self.is_unwanted(o)]
