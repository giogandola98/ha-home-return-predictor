"""``scripts/check_translations.py``: passes on the integration, fails on a broken copy."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
FOLDER = REPO / "custom_components" / "home_return_predictor"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_translations", REPO / "scripts" / "check_translations.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """The files the script reads, copied."""
    dest = tmp_path / "integration"
    (dest / "translations").mkdir(parents=True)
    for name in ("strings.json", "icons.json", "services.yaml"):
        shutil.copy(FOLDER / name, dest / name)
    for path in (FOLDER / "translations").glob("*.json"):
        shutil.copy(path, dest / "translations" / path.name)
    return dest


def _edit(path: Path, edit) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    edit(doc)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def test_the_integration_passes() -> None:
    assert _script().check(FOLDER) == []
    assert _script().main(["check_translations.py"]) == 0


def test_a_copy_passes(copy: Path) -> None:
    assert _script().check(copy) == []


def test_a_missing_key_fails(copy: Path) -> None:
    _edit(copy / "translations" / "it.json", lambda d: d["services"]["reset"].pop("name"))
    script = _script()
    assert script.check(copy) == ["it.json: missing key services.reset.name"]
    assert script.main(["check_translations.py", str(copy)]) == 1


def test_an_extra_key_and_a_placeholder_mismatch_fail(copy: Path) -> None:
    def edit(doc: dict) -> None:
        doc["services"]["reset"]["extra"] = "x"
        issues = doc["issues"]
        key = next(k for k, v in issues.items() if "{" in json.dumps(v))
        issues[key]["description"] = "no placeholder"

    _edit(copy / "translations" / "de.json", edit)
    problems = _script().check(copy)
    assert "de.json: extra key services.reset.extra" in problems
    assert any(p.startswith("de.json: placeholder mismatch in issues.") for p in problems)


def test_a_missing_icon_and_a_service_without_strings_fail(copy: Path) -> None:
    _edit(copy / "icons.json", lambda d: d["entity"]["sensor"].pop("return_eta"))
    with (copy / "services.yaml").open("a", encoding="utf-8") as f:
        f.write("\nnew_service:\n  fields: {}\n")
    problems = _script().check(copy)
    assert "icons.json: no icon for entity sensor.return_eta" in problems
    assert "strings.json: no strings for service new_service" in problems
