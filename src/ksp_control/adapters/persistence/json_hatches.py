"""Where the hatch of each kind of part is, learnt in game, in JSON.

kRPC tells whether a kerbal on EVA is at a hatch but never where the hatch
is. The rescue learns it by watching kerbals at hatches (``HatchSpot``) and
keeps it in this small file for the next flights::

    {"mk1pod.v2": {"azimuth_degrees": -90.0, "height": 0.1, "distance": 0.9}}

The angle is stored in degrees so the file reads easily by hand.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from pathlib import Path

from ksp_control.application.ports import HatchBookPort
from ksp_control.domain.rescue import HatchSpot

logger = logging.getLogger(__name__)


class JsonHatchBook(HatchBookPort):
    """Part name -> hatch spot, stored in a JSON file.

    Responsibilities: read one part's spot, keep a new one, and never let a
    file problem stop the caller (a missing or broken file reads as empty,
    a broken entry is skipped, a failed write is logged).

    Usage notes: safe across threads of one process. Each write replaces
    the file atomically, so it never ends up half written.
    """

    def __init__(self, path: Path | str) -> None:
        """Point the book at a file (created on the first spot kept).

        Args:
            path: The JSON file.
        """
        self._path = Path(path)
        self._lock = threading.Lock()

    def spot(self, part: str) -> HatchSpot | None:
        """Read where the hatch of a kind of part is.

        Args:
            part: The part's internal name.

        Returns:
            The spot, or ``None`` when unknown (or unreadable).
        """
        with self._lock:
            entry = self._load().get(part)
        if not isinstance(entry, dict):
            return None
        try:
            return HatchSpot(azimuth=math.radians(float(entry["azimuth_degrees"])),
                             height=float(entry["height"]),
                             distance=float(entry["distance"]))
        except (KeyError, TypeError, ValueError):
            logger.warning("Ignoring the broken hatch entry of %s in %s", part, self._path)
            return None

    def remember(self, part: str, spot: HatchSpot) -> None:
        """Keep where the hatch of a kind of part is (never fails).

        Args:
            part: The part's internal name.
            spot: The spot.
        """
        with self._lock:
            book = self._load()
            book[part] = {"azimuth_degrees": round(math.degrees(spot.azimuth), 2),
                          "height": round(spot.height, 3),
                          "distance": round(spot.distance, 3)}
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                # Write a sibling file and swap it in: a reader never sees
                # a half-written file.
                handle, temporary = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
                with os.fdopen(handle, "w", encoding="utf-8") as file:
                    json.dump(book, file, ensure_ascii=False, indent=1, sort_keys=True)
                os.replace(temporary, self._path)
            except OSError as error:
                logger.warning("Could not keep the hatch of %s in %s: %s", part, self._path,
                               error)

    def _load(self) -> dict[str, object]:
        """Read the file without locking.

        Returns:
            The whole book; empty when the file is missing or unreadable.
        """
        try:
            with self._path.open(encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            logger.warning("Could not read the hatches in %s: %s", self._path, error)
            return {}
        return data if isinstance(data, dict) else {}
