"""Translations: key parity across the four languages, a description for every field."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2] / "custom_components" / "home_return_predictor"
LANGUAGES = ("en", "it", "fr", "de")


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            out.update(_flatten(value, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): node}


def _load(name: str) -> dict[str, Any]:
    path = ROOT / ("strings.json" if name == "strings" else f"translations/{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("language", LANGUAGES)
def test_key_parity(language: str) -> None:
    assert set(_flatten(_load(language))) == set(_flatten(_load("strings")))


def _forms(strings: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Every form step: config, options and the person subentry."""
    groups = [("config", strings["config"]), ("options", strings["options"])]
    groups += [(f"subentry.{k}", v) for k, v in strings["config_subentries"].items()]
    return [
        (f"{group}.{step_id}", step)
        for group, block in groups
        for step_id, step in block.get("step", {}).items()
    ]


@pytest.mark.parametrize("language", ("strings", *LANGUAGES))
def test_every_field_has_a_description(language: str) -> None:
    """Each field (sections too) has a non-empty description that says what changing
    it does (checked here only for presence; the wording is reviewed)."""
    strings = _load(language)
    for where, step in _forms(strings):
        blocks = [(where, step)] + [
            (f"{where}.{name}", sect) for name, sect in step.get("sections", {}).items()
        ]
        for place, block in blocks:
            data = block.get("data", {})
            descriptions = block.get("data_description", {})
            assert set(data) == set(descriptions), place
            assert all(isinstance(v, str) and v.strip() for v in descriptions.values()), place


def test_options_have_two_sections() -> None:
    init = _load("strings")["options"]["step"]["init"]
    assert set(init["sections"]) == {"basic", "advanced"}
    assert '"half_life_days"' not in json.dumps(_load("strings")["options"])
