"""Registry of the probe launched for each satellite contract, in JSON.

kRPC gives contracts no identifier that survives a restart of the game,
and a probe carries nothing that ties it to its contract. When
``ksp-satellite`` launches (or moves) a probe it writes down here which
contract it is for, keyed by the orbit the contract asks for, so a later
run resumes exactly that probe; and the delta-v each probe had left the
last time the script flew it, to judge contracts that would move it::

    {"contracts": {"Kerbin|10568990|9937672|5.4|107.1": "Sonda Jennifer Pena"},
     "delta_v": {"Sonda Jennifer Pena": 412.0}}
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from ksp_control.application.ports import SatelliteMissionsPort

logger = logging.getLogger(__name__)


class JsonSatelliteMissions(SatelliteMissionsPort):
    """Contract key -> probe name, stored in a JSON file.

    Responsibilities: look a contract's probe up, record or forget one,
    remember each probe's delta-v, and never let a file problem stop the
    mission (a missing or broken file reads as empty, a failed write is
    logged).

    Usage notes: safe across threads of one process. Each write replaces
    the file atomically, so it is never left half written.
    """

    def __init__(self, path: Path | str) -> None:
        """Point the registry at a file (created on the first record).

        Args:
            path: The JSON file.
        """
        self._path = Path(path)
        self._lock = threading.Lock()

    def vessel_for(self, key: str) -> str | None:
        """Read the probe launched for a contract.

        Args:
            key: The contract's key (``satellite.contract_key``).

        Returns:
            The probe's name, or ``None`` when none is recorded.
        """
        with self._lock:
            return self._load()["contracts"].get(key)

    def vessels(self) -> dict[str, str]:
        """Read every recorded contract and its probe.

        Returns:
            Contract key -> probe name.
        """
        with self._lock:
            return dict(self._load()["contracts"])

    def record(self, key: str, vessel: str) -> None:
        """Remember the probe of a contract (never fails).

        Args:
            key: The contract's key.
            vessel: The probe's name.
        """
        with self._lock:
            data = self._load()
            data["contracts"][key] = vessel
            self._save(data)

    def forget(self, key: str) -> None:
        """Drop the record of a contract, if any (never fails).

        Args:
            key: The contract's key.
        """
        with self._lock:
            data = self._load()
            if data["contracts"].pop(key, None) is not None:
                self._save(data)

    def delta_v(self, vessel: str) -> float | None:
        """Read the delta-v a probe had the last time the script flew it.

        Args:
            vessel: The probe's name.

        Returns:
            The delta-v, in m/s, or ``None``.
        """
        with self._lock:
            return self._load()["delta_v"].get(vessel)

    def record_delta_v(self, vessel: str, delta_v: float) -> None:
        """Remember the delta-v a probe has left (never fails).

        Args:
            vessel: The probe's name.
            delta_v: Its vacuum delta-v, in m/s.
        """
        with self._lock:
            data = self._load()
            data["delta_v"][vessel] = round(float(delta_v), 1)
            self._save(data)

    def _save(self, mapping: dict) -> None:
        """Write the whole registry, swapping a complete file in.

        Args:
            mapping: ``{"contracts": {...}, "delta_v": {...}}``.
        """
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(mapping, file, ensure_ascii=False, indent=1, sort_keys=True)
            os.replace(temporary, self._path)
        except OSError as error:
            logger.warning("Could not write the satellite missions file %s: %s", self._path,
                           error)

    def _load(self) -> dict:
        """Read the file without locking.

        Returns:
            ``{"contracts": {key: vessel}, "delta_v": {vessel: m/s}}``,
            empty parts when the file is missing or unreadable.
        """
        empty: dict = {"contracts": {}, "delta_v": {}}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return empty
        except (OSError, ValueError) as error:
            logger.warning("Ignoring unreadable satellite missions file %s: %s", self._path,
                           error)
            return empty
        if not isinstance(data, dict):
            return empty
        contracts = data.get("contracts", {})
        delta_v = data.get("delta_v", {})
        result: dict = {"contracts": {}, "delta_v": {}}
        if isinstance(contracts, dict):
            result["contracts"] = {str(k): str(v) for k, v in contracts.items()}
        if isinstance(delta_v, dict):
            for name, value in delta_v.items():
                try:
                    result["delta_v"][str(name)] = float(value)
                except (TypeError, ValueError):
                    continue
        return result
