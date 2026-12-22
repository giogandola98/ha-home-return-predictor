"""Persistent storage of the learnt state.

Stored document (``.storage/home_return_predictor.<entry_id>``, ``Store`` major
version 2, document schema v3, spec §4.3)::

    {
      "schema": 3,
      "persons": {
        "person.alice": {
          "mode": "auto",
          "presence": {"is_home": false, "left_at": 1798000000, "event_left_at": null},
          "bootstrapped": true,
          # PersonModel.to_dict() (hrp_core/model.py documents each block):
          "episodes": {"v": 1, "l": [...], "r": [...], "k": "...", "dt": "...", "src": "..."},
          "absence": {"is_home": false, "since": 1798000000, "holiday": false,
                      "arrival": null},
          "scores": {"h": 90, "hl": 28, "th": 36, "i": [...], "n": [...], "hb": [...],
                     "bb": [...], "hp": [...], "p": [...]},
          "gps": {"lr": {...}, "pending": [...], "segments": {...}, "h": 90,
                  "warm": false},
          "open": {"t0": 1798000000, "p": "base64"}
        }
      }
    }

Differences from spec §4.3: ``absence`` holds the model's own presence state (the
absence start, its holiday flag and the arrival waiting for the home-blip rule);
``scores`` keeps only the last 60 scorable absences, with the habit replay bytes
``hp`` next to the served bytes ``p``, keyed by the horizon ``h``, half-life ``hl``
and trip clock ``th`` they were scored with; ``gps`` holds the 0.4.1 LR calibrator
until Phase 4 replaces it with ``cells`` (a person without it, as migrated from
v0.4, is bootstrapped from the recorder at setup to warm the counts). An
interim ``legacy`` block written by development builds is dropped on load.

Major version 1 (schema 1, v0.4: ``persons.<id>.model`` = the v0.4 model dict) is
migrated by ``hrp_core.migrate``. Before migrating, the original file is copied
once to ``<store file>.v1.bak``: to roll back to v0.4, stop Home Assistant,
replace the store file with that backup and reinstall v0.4 (v0.4 refuses to load
a major-2 store). A later upgrade keeps the first backup and never overwrites
it, so copy it away before rolling back a second time.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import SAVE_DELAY_SECONDS, STORAGE_KEY_PREFIX, STORAGE_VERSION
from .hrp_core.migrate import SCHEMA_V3, migrate_document

_LOGGER = logging.getLogger(__name__)

STORAGE_SCHEMA = SCHEMA_V3
BACKUP_SUFFIX = ".v1.bak"
LEGACY_KEY = "legacy"  # interim v0.4 bridge of development builds; dropped on load

type StoredData = dict[str, Any]


def _write_backup(path: str) -> bool:
    """Copy the store file byte for byte to ``<path>.v1.bak`` (executor).

    Never overwrites an existing backup. Returns whether a backup was written.
    """
    backup = path + BACKUP_SUFFIX
    if os.path.exists(backup):
        return False
    content = Path(path).read_bytes()
    tmp = backup + ".tmp"
    try:
        with open(tmp, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, backup)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return True


class HRPStore(Store[StoredData]):
    """Store with the schema migrations."""

    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: StoredData,
    ) -> StoredData:
        """Migrate stored data to the current version."""
        if old_major_version >= 2:
            return old_data
        # 1 -> 2: schema 1 (v0.4) -> schema v3. Back up first; a failed backup
        # must not leave the integration without its data.
        backup = self.path + BACKUP_SUFFIX
        try:
            if await self.hass.async_add_executor_job(_write_backup, self.path):
                _LOGGER.info("Backed up %s to %s", self.key, backup)
            else:
                _LOGGER.warning(
                    "Backup %s already exists (from an earlier upgrade); kept it and did "
                    "not back up the current %s",
                    backup,
                    self.key,
                )
        except OSError as err:
            _LOGGER.warning(
                "Could not back up %s before migrating it to schema v3: %s", self.path, err
            )
        document, warnings = await self.hass.async_add_executor_job(
            migrate_document, old_data, dt_util.get_default_time_zone()
        )
        for warning in warnings:
            _LOGGER.warning("Migrating %s: %s", self.key, warning)
        return document


class HRPStorage:
    """Thin wrapper around :class:`HRPStore`."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Initialize the storage for one config entry."""
        self._store = HRPStore(hass, STORAGE_VERSION, f"{STORAGE_KEY_PREFIX}.{entry_id}")

    async def async_load(self) -> StoredData:
        """Load stored data, returning an empty document when nothing is stored."""
        data = await self._store.async_load()
        if not isinstance(data, dict):
            return {"schema": STORAGE_SCHEMA, "persons": {}}
        if not isinstance(data.get("persons"), dict):
            data["persons"] = {}
        for person in data["persons"].values():
            if isinstance(person, dict):
                person.pop(LEGACY_KEY, None)
        return data

    def async_schedule_save(self, data_func: Callable[[], StoredData]) -> None:
        """Schedule a delayed save (coalesces bursts of changes).

        ``Store`` also writes a pending delayed save on Home Assistant's final
        write event, so nothing is lost on shutdown.
        """
        self._store.async_delay_save(data_func, SAVE_DELAY_SECONDS)

    async def async_save(self, data: StoredData) -> None:
        """Save immediately."""
        await self._store.async_save(data)

    async def async_remove(self) -> None:
        """Delete the stored file."""
        await self._store.async_remove()
