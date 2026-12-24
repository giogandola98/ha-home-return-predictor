#!/usr/bin/env python3
"""Check the translations and icons of the integration (spec §4.11).

- ``strings.json`` and ``translations/{en,it,fr,de}.json`` have identical key sets, and
  every string uses the same ``{placeholders}`` as in ``strings.json``;
- every entity translation key and every service has an icon in ``icons.json``, and
  ``icons.json`` names nothing that ``strings.json`` does not;
- every service of ``services.yaml`` has its strings, and no other service has any.

Usage: ``python scripts/check_translations.py [FOLDER]`` (default: the integration's
folder). Exit status 0 when everything matches, 1 otherwise (problems on stdout).
Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

LANGUAGES = ("en", "it", "fr", "de")
DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / "custom_components" / "home_return_predictor"
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
SERVICE = re.compile(r"^([a-z_][a-z0-9_]*):", re.MULTILINE)  # top-level keys only


def flatten(doc: Any, prefix: str = "") -> dict[str, str]:
    """``{"a.b.c": "text"}`` for every string leaf (non-string leaves as their JSON)."""
    out: dict[str, str] = {}
    if isinstance(doc, dict):
        for key, value in doc.items():
            out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    else:
        out[prefix] = doc if isinstance(doc, str) else json.dumps(doc)
    return out


def placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER.findall(text))


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _entity_keys(doc: dict[str, Any]) -> set[str]:
    """``platform.key`` of every entity translation key."""
    return {
        f"{platform}.{key}"
        for platform, block in (doc.get("entity") or {}).items()
        for key in block
    }


def check_languages(folder: Path, strings: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    base = flatten(strings)
    for lang in LANGUAGES:
        name = f"{lang}.json"
        try:
            doc = flatten(_load(folder / "translations" / name))
        except (OSError, ValueError) as err:
            problems.append(f"{name}: cannot read: {err}")
            continue
        problems += [f"{name}: missing key {k}" for k in sorted(base.keys() - doc.keys())]
        problems += [f"{name}: extra key {k}" for k in sorted(doc.keys() - base.keys())]
        for key in sorted(base.keys() & doc.keys()):
            want, got = placeholders(base[key]), placeholders(doc[key])
            if want != got:
                problems.append(
                    f"{name}: placeholder mismatch in {key}: "
                    f"expected {sorted(want)}, found {sorted(got)}"
                )
            if not doc[key].strip():
                problems.append(f"{name}: empty string {key}")
    return problems


def check_icons(folder: Path, strings: dict[str, Any]) -> list[str]:
    try:
        icons = _load(folder / "icons.json")
    except (OSError, ValueError) as err:
        return [f"icons.json: cannot read: {err}"]
    problems: list[str] = []
    want, got = _entity_keys(strings), _entity_keys(icons)
    problems += [f"icons.json: no icon for entity {k}" for k in sorted(want - got)]
    problems += [f"icons.json: unknown entity {k}" for k in sorted(got - want)]
    want_s, got_s = set(strings.get("services") or {}), set(icons.get("services") or {})
    problems += [f"icons.json: no icon for service {k}" for k in sorted(want_s - got_s)]
    problems += [f"icons.json: unknown service {k}" for k in sorted(got_s - want_s)]
    return problems


def check_services(folder: Path, strings: dict[str, Any]) -> list[str]:
    try:
        text = (folder / "services.yaml").read_text(encoding="utf-8")
    except OSError as err:
        return [f"services.yaml: cannot read: {err}"]
    declared = set(SERVICE.findall(text))
    named = set(strings.get("services") or {})
    problems = [f"strings.json: no strings for service {k}" for k in sorted(declared - named)]
    problems += [f"strings.json: strings for unknown service {k}" for k in sorted(named - declared)]
    return problems


def check(folder: Path) -> list[str]:
    """Problems found (empty = all good)."""
    try:
        strings = _load(folder / "strings.json")
    except (OSError, ValueError) as err:
        return [f"strings.json: cannot read: {err}"]
    return (
        check_languages(folder, strings)
        + check_icons(folder, strings)
        + check_services(folder, strings)
    )


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else DEFAULT_FOLDER
    problems = check(folder)
    for problem in problems:
        print(problem)
    if not problems:
        print(f"translations OK ({', '.join(LANGUAGES)}), icons OK, services OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
