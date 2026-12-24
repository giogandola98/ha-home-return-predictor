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
          "scores": {"h": 90, "hv": 2, "th": 36, "i": [...], "n": [...], "hb": [...],
                     "bb": [...], "hp": [...], "p": [...], "qh": [...], "qn": [...]},
          "ensemble": {"w": [0.11, ...]},
          "gps": {"cells": {...}, "pending": [...], "segments": {...}, "h": 90,
                  "warm": false},
          "open": {"t0": 1798000000, "p": "base64", "q": [...]}
        }
      }
    }

Differences from spec §4.3: ``absence`` holds the model's own presence state (the
absence start, its holiday flag and the arrival waiting for the home-blip rule);
``scores`` keeps only the last 60 scorable absences, with the habit replay bytes
``hp`` next to the served bytes ``p``, keyed by the horizon ``h``, habit model
version ``hv`` and trip clock ``th`` they were scored with (0.5.0 wrote ``hl``, the
half-life, instead of ``hv``: its habit bytes are rebuilt), plus the q25 coverage
counts ``qh``/``qn`` (0.6.0); ``ensemble`` holds the learnt weights of the nine habit
experts (0.6.0; missing or invalid: learnt again from the stored absences); ``gps``
holds the per-cell GPS calibration ``cells`` (Phase 4; a 0.6.0 block of LR counts,
or a person without the block, as migrated from v0.4, is bootstrapped from the
recorder at setup to warm the cells). An interim ``legacy`` block written by
development builds is dropped on load. A person whose episode columns cannot be read
is kept verbatim under ``quarantine`` (preserved on every save) and starts over from the recorder.

Schema 3 is shared by 0.5.0 and 0.6.0: the blocks 0.6.0 adds are ignored by 0.5.0,
which rebuilds its own habit bytes (no ``hl`` key), so going back is a reinstall.

Major version 1 (schema 1, v0.4: ``persons.<id>.model`` = the v0.4 model dict) is
migrated by ``hrp_core.migrate``. Before migrating, the original file is copied to
``<store file>.v1.bak`` (``.v1.bak.2``, ``.v1.bak.3``, … on later upgrades: a
backup is never overwritten): to roll back to v0.4, stop Home Assistant, replace
the store file with the newest backup and reinstall v0.4 (v0.4 refuses to load a
major-2 store). A failed backup is logged as an error: the migration still runs,
but no rollback is possible.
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
# Raw person blocks whose episodes could not be read, kept so a save never destroys
# them: ``{"quarantine": {person_id: [raw block, ...]}}`` (newest last).
QUARANTINE_KEY = "quarantine"
QUARANTINE_MAX_BLOCKS = 3

type StoredData = dict[str, Any]


def backup_path(path: str, number: int) -> str:
    """``<path>.v1.bak`` for the first backup, ``<path>.v1.bak.<n>`` for the n-th."""
    return path + BACKUP_SUFFIX + ("" if number == 1 else f".{number}")


def _write_backup(path: str) -> str:
    """Copy the store file byte for byte to the first free backup name (executor).

    Never overwrites an existing backup: a later upgrade writes ``.v1.bak.2``,
    ``.v1.bak.3``, … Returns the path written.
    """
    number = 1
    while os.path.exists(backup_path(path, number)):
        number += 1
    backup = backup_path(path, number)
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
    return backup


def existing_backups(path: str) -> list[str]:
    """File names of the ``.v1.bak*`` backups next to the store file (executor)."""
    folder, name = os.path.split(path)
    try:
        files = os.listdir(folder or ".")
    except OSError:
        return []
    prefix = name + BACKUP_SUFFIX
    return sorted(f for f in files if f == prefix or f.startswith(prefix + "."))


class HRPStore(Store[StoredData]):
    """Store with the schema migrations.

    ``migration`` records the migration of this start (diagnostics): the major
    version migrated from and to, the backup written and the warnings; None when the
    store needed none.
    """

    migration: dict[str, Any] | None = None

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
        backup: str | None = None
        try:
            backup = await self.hass.async_add_executor_job(_write_backup, self.path)
            _LOGGER.info("Backed up %s to %s", self.key, backup)
        except OSError as err:
            _LOGGER.error(
                "Could not back up %s before migrating it to schema v3 (%s): rolling "
                "back to v0.4 will not be possible",
                self.path,
                err,
            )
        document, warnings = await self.hass.async_add_executor_job(
            migrate_document, old_data, dt_util.get_default_time_zone()
        )
        for warning in warnings:
            _LOGGER.warning("Migrating %s: %s", self.key, warning)
        self.migration = {
            "from_version": old_major_version,
            "to_version": STORAGE_VERSION,
            "backup": os.path.basename(backup) if backup else None,
            "warnings": list(warnings),
        }
        return document


class HRPStorage:
    """Thin wrapper around :class:`HRPStore`."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Initialize the storage for one config entry."""
        self._store = HRPStore(hass, STORAGE_VERSION, f"{STORAGE_KEY_PREFIX}.{entry_id}")

    @property
    def migration(self) -> dict[str, Any] | None:
        """The store migration of this start (``HRPStore.migration``)."""
        return self._store.migration

    async def async_backups(self) -> list[str]:
        """File names of the ``.v1.bak*`` backups of this store."""
        return await self._store.hass.async_add_executor_job(existing_backups, self._store.path)

    async def async_load(self) -> StoredData:
        """Load stored data, returning an empty document when nothing is stored."""
        data = await self._store.async_load()
        if not isinstance(data, dict):
            return {"schema": STORAGE_SCHEMA, "persons": {}}
        if not isinstance(data.get("persons"), dict):
            data["persons"] = {}
        if not isinstance(data.get(QUARANTINE_KEY), dict):
            data.pop(QUARANTINE_KEY, None)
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
