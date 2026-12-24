"""A JSON-safe dump of the device and entity registries of one config entry.

Used by the migration test (``test_subentries``) and by the generator of its frozen
fixture (``fixtures/registry_0_8_0.json``, written by 0.8.0 itself, synthetic persons
only). Volatile fields (internal ids, timestamps, caches) are left out; the entry id
is replaced by ``<ENTRY>`` so the dump does not depend on it.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

SKIP = {"id", "created_at", "modified_at", "_cache", "device_id", "via_device_id"}
SKIP |= {"_pending_move", "_composite_subentries", "_suggested_area", "compat_aliases"}


def _safe(value: Any, entry_id: str) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, str):
        return value.replace(entry_id, "<ENTRY>")
    if isinstance(value, Mapping):
        return {str(_safe(k, entry_id)): _safe(v, entry_id) for k, v in value.items()}
    if isinstance(value, set | frozenset):
        return sorted((_safe(v, entry_id) for v in value), key=repr)
    if isinstance(value, list | tuple):
        return [_safe(v, entry_id) for v in value]
    return value


def _fields(obj: Any, entry_id: str) -> dict[str, Any]:
    return {
        a.name: _safe(getattr(obj, a.name), entry_id)
        for a in type(obj).__attrs_attrs__
        if a.name not in SKIP
    }


def dump_registries(hass: HomeAssistant, entry_id: str) -> dict[str, Any]:
    """Devices and entities of ``entry_id``, sorted (entities name their device by
    its identifiers)."""
    dev_reg, ent_reg = dr.async_get(hass), er.async_get(hass)
    devices = dr.async_entries_for_config_entry(dev_reg, entry_id)
    by_id = {d.id: _safe(d.identifiers, entry_id) for d in devices}
    entities = []
    for entity in er.async_entries_for_config_entry(ent_reg, entry_id):
        fields = _fields(entity, entry_id)
        fields["device"] = by_id.get(entity.device_id) if entity.device_id else None
        entities.append(fields)
    return {
        "devices": sorted((_fields(d, entry_id) for d in devices), key=repr),
        "entities": sorted(entities, key=lambda e: e["unique_id"]),
    }


def diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Readable differences of two dumps (assertion messages)."""
    out = []
    for kind in ("devices", "entities"):
        xs, ys = a[kind], b[kind]
        if len(xs) != len(ys):
            out.append(f"{kind}: {len(xs)} != {len(ys)}")
        for x, y in zip(xs, ys, strict=False):
            for k in sorted(set(x) | set(y)):
                if x.get(k) != y.get(k):
                    name = x.get("unique_id") or x.get("identifiers")
                    out.append(f"{kind} {name}: {k} {x.get(k)!r} != {y.get(k)!r}")
    return out
