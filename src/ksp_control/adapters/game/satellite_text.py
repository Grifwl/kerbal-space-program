"""Read the target orbit of a satellite contract from its text.

kRPC only exposes contract objectives as display text. The orbit objective
of a satellite contract carries the orbit in its notes (checked on a
Spanish KSP 1.12; the Spanish localization even labels the inclination in
"metros")::

    Especificaciones de la Órbita:
    Apoapsis: 10,568,990 metros
    Periapsis: 9,937,672 metros
    Inclinación: 5.4 metros

    Longitud del Nodo Ascendente: 107.1 grados

Angles are rounded to a tenth of a degree, far finer than what the game
tolerates (see ``domain.satellite``). Some contracts add a last line,
"Argumento del Periapsis: 333.9 grados" ("Argument of Periapsis"; seen on
a polar orbit of eccentricity 0.68 as well as on near-circular ones): the
game checks it on orbits more eccentric than 0.05. Its label also
contains "Periapsis", so it is told apart first.

A contract to move a vessel already in space names it in its title
("Posiciona Sonda Jennifer Pena en una órbita ajustada sobre Kerbin.",
while a new satellite's says "el satélite") and in its first objective,
"Estate al mando de Sonda Jennifer Pena" (KSP's ``#autoLOC_285073``,
"Estate al mando de <<1>>" in the Spanish dictionary). The title keeps the
name the vessel had when the contract was generated: after a rename, or
once the vessel is gone, no vessel of the game matches it any more, and
only the objective still says which vessel it was.
"""

from __future__ import annotations

import re

from ksp_control.adapters.game.contract_text import parse_number
from ksp_control.domain.satellite import TargetOrbit

# Objective of a contract to move a vessel, by language: "Estate al mando
# de <vessel>" (Spanish, checked in KSP 1.12's dictionary and in game).
# Other languages fall back on the vessels of the game (see
# ``moved_vessel``).
_COMMAND_OBJECTIVE = re.compile(r"^\s*Estate al mando de (?P<vessel>.+?)\s*$")

# The value of a "<label>: <number> <unit>" line.
_LINE = re.compile(r"^(?P<label>[^:]+):\s*(?P<value>-?\d[\d.,\s  ]*)")


def parse_orbit_text(notes: str | None) -> TargetOrbit | None:
    """Read the orbit out of the notes of a satellite contract objective.

    Labels are recognised in Spanish and English by a key word: apoapsis,
    periapsis, inclination ("inclin"), the ascending node ("nodo" /
    "node") and, when present, the argument of periapsis ("argum").

    Args:
        notes: Notes of the orbit objective.

    Returns:
        The orbit, or ``None`` when one of the four values is missing.
    """
    values: dict[str, float] = {}
    for raw in (notes or "").splitlines():
        match = _LINE.match(raw.strip())
        if match is None:
            continue
        label = match["label"].casefold()
        try:
            value = parse_number(match["value"].strip())
        except ValueError:
            continue
        if "argum" in label:
            # "Argumento del Periapsis": checked first, as its label also
            # says "Periapsis".
            values["argument"] = value
        elif "apoap" in label:
            values["apoapsis"] = value
        elif "periap" in label:
            values["periapsis"] = value
        elif "inclin" in label:
            values["inclination"] = value
        elif "nodo" in label or "node" in label:
            values["node"] = value
    if not {"apoapsis", "periapsis", "inclination", "node"} <= values.keys():
        return None
    return TargetOrbit(values["apoapsis"], values["periapsis"], values["inclination"],
                       values["node"], values.get("argument"))


def moved_vessel(title: str, objectives: list[str], vessels: list[str]) -> str | None:
    """Find the vessel a satellite contract asks to move, if any.

    The "take command of" objective gives the name exactly, even for a
    vessel that no longer exists. Without it (a language not recognised),
    the title is searched for the name of a vessel of the game: whole
    words only, the longest name first, so "Sonda" does not hide
    "Sonda Jennifer Pena".

    Args:
        title: The contract title.
        objectives: Titles of its objectives.
        vessels: Names of the vessels of the game.

    Returns:
        The vessel's name, or ``None`` for a contract to place a new
        satellite.
    """
    for objective in objectives:
        match = _COMMAND_OBJECTIVE.match(objective)
        if match is not None:
            return match["vessel"]
    found = [name for name in vessels if len(name) >= 3
             and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", title)]
    return max(found, key=len) if found else None
