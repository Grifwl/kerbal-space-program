"""The spots where a kerbal already stepped out for science, in JSON.

A kerbal's experiments (the EVA report, the surface sample) only exist
outside, so the first visit to a spot sends a crew member out to see
whether they pay (``domain.science.SpotMemory``). Kept only for a run, a
restart sent the pilot out again under the parachutes over every biome
already tried; this small file keeps them between runs::

    {"done": ["evaReport@KerbinFlyingLowShores", "evaReport@KerbinSrfSplashedWater"]}

Delete the file (or a line) to have a spot tried again.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from ksp_control.application.ports import ScienceSpotsPort

logger = logging.getLogger(__name__)


class JsonScienceSpots(ScienceSpotsPort):
    """Keys of the spots already tried, stored in a JSON file.

    Responsibilities: read the keys, add new ones, and never let a file
    problem stop the caller (a missing or broken file reads as empty, a
    failed write is logged).

    Usage notes: safe across threads of one process. Each write replaces
    the file atomically, so it never ends up half written.
    """

    def __init__(self, path: Path | str) -> None:
        """Point the store at a file (created on the first spot kept).

        Args:
            path: The JSON file.
        """
        self._path = Path(path)
        self._lock = threading.Lock()

    def done(self) -> set[str]:
        """Read the keys of the spots already tried.

        Returns:
            The keys (empty when the file is missing or unreadable).
        """
        with self._lock:
            return self._load()

    def remember(self, keys: set[str]) -> None:
        """Add spots to the ones already tried (never fails).

        Args:
            keys: Keys made by ``domain.science.spot_key``.
        """
        with self._lock:
            done = self._load()
            if keys <= done:
                return
            done |= keys
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                # Written beside the file, then swapped in at once.
                handle, temporary = tempfile.mkstemp(dir=self._path.parent,
                                                     prefix=self._path.name, suffix=".tmp")
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    json.dump({"done": sorted(done)}, stream, indent=1, ensure_ascii=False)
                os.replace(temporary, self._path)
            except OSError as error:
                logger.warning("Could not keep the science spots in %s: %s", self._path, error)

    def _load(self) -> set[str]:
        """Read the file.

        Returns:
            The keys in it; empty when it is missing or broken.
        """
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return set()
        except (OSError, ValueError) as error:
            logger.warning("Ignoring the unreadable science spots file %s: %s", self._path, error)
            return set()
        keys = data.get("done") if isinstance(data, dict) else None
        if not isinstance(keys, list):
            return set()
        return {key for key in keys if isinstance(key, str)}
