"""Blueprint metadata (spec §4.11): source URL, minimum Home Assistant version, and the
announced return documented in the VTherm blueprint."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

FOLDER = Path(__file__).resolve().parents[2] / "blueprints/automation/homeward"
REPO_URL = "https://github.com/giogandola98/ha-homeward/blob/main/"
BLUEPRINTS = sorted(FOLDER.glob("*.yaml"))


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!input", lambda loader, node: loader.construct_scalar(node))


def _meta(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)["blueprint"]  # noqa: S506


def test_there_are_blueprints() -> None:
    assert {p.name for p in BLUEPRINTS} == {"presence_bridge.yaml", "vtherm_zone_preheat.yaml"}


@pytest.mark.parametrize("path", BLUEPRINTS, ids=lambda p: p.name)
def test_source_url_points_at_the_file(path: Path) -> None:
    rel = path.relative_to(FOLDER.parents[2]).as_posix()
    assert _meta(path)["source_url"] == REPO_URL + rel


@pytest.mark.parametrize("path", BLUEPRINTS, ids=lambda p: p.name)
def test_min_version_is_declared(path: Path) -> None:
    version = str(_meta(path)["homeassistant"]["min_version"])
    year, month, patch = (int(x) for x in version.split("."))
    assert (year, month) >= (2024, 10)  # plural triggers/actions syntax
    assert patch >= 0
    assert _meta(path)["domain"] == "automation"


def test_vtherm_blueprint_documents_the_announced_return() -> None:
    description = _meta(FOLDER / "vtherm_zone_preheat.yaml")["description"]
    assert "datetime.house_expected_return" in description


LEGACY_FOLDER = FOLDER.parent / "home_return_predictor"


@pytest.mark.parametrize("path", BLUEPRINTS, ids=lambda p: p.name)
def test_old_folder_publishes_the_same_file(path: Path) -> None:
    """Blueprints imported before 1.0 point at the old folder (their source URL): it
    keeps serving the same files, whose source URL leads to the new folder."""
    assert (LEGACY_FOLDER / path.name).read_bytes() == path.read_bytes()
    assert sorted(p.name for p in LEGACY_FOLDER.glob("*.yaml")) == [p.name for p in BLUEPRINTS]
