"""Run the VTherm blueprint inside a real Home Assistant and compare with preset_logic.

The blueprint YAML is loaded, its ``!input`` tags are substituted with test values and
the resulting automation is set up in a test ``hass``. Each scenario sets fake
states, triggers the automation and checks the preset requested from the thermostat.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_mock_service

BLUEPRINT = (
    Path(__file__).resolve().parents[2]
    / "blueprints/automation/home_return_predictor/vtherm_zone_preheat.yaml"
)
CLIMATE = "climate.bedroom"


class _Input:
    def __init__(self, name: str) -> None:
        self.name = name


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!input", lambda loader, node: _Input(loader.construct_scalar(node)))


@pytest.fixture(autouse=True)
async def _stop_automations(hass: HomeAssistant) -> Any:
    """Turn the automation off after each test.

    The blueprint has a ``time_pattern`` trigger; left attached, its timer outlives the test
    and newer test harnesses fail it with "Lingering timer after test".
    """
    yield
    if hass.services.has_service("automation", "turn_off"):
        await hass.services.async_call(
            "automation", "turn_off", {"entity_id": "all"}, blocking=True
        )
        await hass.async_block_till_done()


def _load() -> dict[str, Any]:
    with BLUEPRINT.open(encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_Loader)  # noqa: S506 - restricted SafeLoader subclass


def _defaults(bp: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, spec in bp["blueprint"]["input"].items():
        if "input" in spec:  # section
            for sub_key, sub_spec in spec["input"].items():
                out[sub_key] = sub_spec.get("default")
        else:
            out[key] = spec.get("default")
    return out


def _substitute(node: Any, values: dict[str, Any]) -> Any:
    if isinstance(node, _Input):
        return values[node.name]
    if isinstance(node, dict):
        return {k: _substitute(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute(v, values) for v in node]
    return node


def test_blueprint_yaml_structure() -> None:
    bp = _load()
    defaults = _defaults(bp)
    assert defaults["absent_preset"] == "frost"
    assert defaults["act_only_live"] is True
    assert defaults["house_probability_sensor"] == "sensor.house_return_probability"
    assert defaults["house_eta_sensor"] == "sensor.house_next_return_eta"
    # every !input used is declared
    used: set[str] = set()

    def walk(n: Any) -> None:
        if isinstance(n, _Input):
            used.add(n.name)
        elif isinstance(n, dict):
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk({k: v for k, v in bp.items() if k != "blueprint"})
    assert used <= set(defaults), used - set(defaults)
    # never sets temperatures
    assert "set_temperature" not in BLUEPRINT.read_text(encoding="utf-8")


async def _setup(hass: HomeAssistant, **inputs: Any) -> list:
    bp = _load()
    values = _defaults(bp)
    values.update({"climates": [CLIMATE], **inputs})
    config = _substitute({k: v for k, v in bp.items() if k != "blueprint"}, values)
    config["id"] = "zone"
    config["alias"] = "zone"
    calls = async_mock_service(hass, "climate", "set_preset_mode")
    assert await async_setup_component(hass, "automation", {"automation": [config]})
    await hass.async_block_till_done()
    calls.clear()  # ignore runs fired by the setup-time state triggers
    return calls


def _climate(hass: HomeAssistant, preset: str = "eco", **attrs: Any) -> None:
    hass.states.async_set(
        CLIMATE,
        attrs.pop("state", "heat"),
        {
            "preset_mode": preset,
            "preset_modes": ["none", "frost", "eco", "comfort", "boost"],
            **attrs,
        },
    )


def _house(
    hass: HomeAssistant,
    *,
    home: int = 0,
    prob: float = 0,
    eta_min: float | None = None,
    live: bool = True,
) -> None:
    eta = None if eta_min is None else dt_util.now() + timedelta(minutes=eta_min)
    hass.states.async_set("zone.home", str(home))
    hass.states.async_set(
        "sensor.house_return_probability",
        "100" if home else str(prob),
        {"occupied": bool(home)},
    )
    hass.states.async_set("sensor.house_next_return_eta", eta.isoformat() if eta else "unknown")
    hass.states.async_set(
        "binary_sensor.house_someone_returning",
        "on" if eta else "off",
        {"mode": "live" if live else "learning", "advisory": not live},
    )


async def _run(hass: HomeAssistant, calls: list) -> str | None:
    calls.clear()
    await hass.services.async_call(
        "automation", "trigger", {"entity_id": "automation.zone"}, blocking=True
    )
    await hass.async_block_till_done()
    return calls[-1].data["preset_mode"] if calls else None


def _schedule(hass: HomeAssistant, on: bool, next_in_min: float | None) -> None:
    nxt = None if next_in_min is None else dt_util.now() + timedelta(minutes=next_in_min)
    hass.states.async_set("schedule.bedroom", "on" if on else "off", {"next_event": nxt})


@pytest.mark.parametrize(
    ("house", "current", "expected"),
    [
        ({"prob": 0, "eta_min": None}, "eco", "frost"),
        ({"prob": 90, "eta_min": 20}, "frost", "comfort"),
        ({"prob": 50, "eta_min": 20}, "frost", "eco"),
        ({"prob": 90, "eta_min": 45}, "frost", None),  # outside 30-min window, already frost
        ({"prob": 90, "eta_min": 45}, "eco", "frost"),
        ({"prob": 90, "eta_min": -10}, "frost", "comfort"),  # late ETA
        ({"prob": 67, "eta_min": 10}, "comfort", None),  # hysteresis keeps comfort
        ({"prob": 64, "eta_min": 10}, "comfort", "eco"),
        ({"prob": 90, "eta_min": 10, "live": False}, "frost", None),  # act only live
        ({"home": 1}, "frost", "comfort"),
        ({"home": 1}, "comfort", None),
    ],
)
async def test_basic_table(hass: HomeAssistant, house, current, expected) -> None:
    calls = await _setup(hass)
    _house(hass, **house)
    _climate(hass, current)
    assert await _run(hass, calls) == expected


async def test_protection_window_open(hass: HomeAssistant) -> None:
    calls = await _setup(hass)
    _house(hass, home=1)
    _climate(hass, "frost", window_manager={"window_state": "on", "is_window_bypass": False})
    assert await _run(hass, calls) is None
    _climate(hass, "frost", window_manager={"window_state": "on", "is_window_bypass": True})
    assert await _run(hass, calls) == "comfort"
    _climate(hass, "frost", safety_manager={"safety_state": "on"})
    assert await _run(hass, calls) is None
    _climate(hass, "frost", power_manager={"overpowering_state": "on"})
    assert await _run(hass, calls) is None
    _climate(hass, "frost", state="off")
    assert await _run(hass, calls) is None


async def test_schedule_and_bed(hass: HomeAssistant) -> None:
    hass.states.async_set("input_boolean.bed", "off")
    calls = await _setup(
        hass, schedule_entity="schedule.bedroom", bed_switch="input_boolean.bed", zone_type="day"
    )
    # someone home, outside schedule -> unused (eco)
    _house(hass, home=1)
    _schedule(hass, False, 120)
    _climate(hass, "comfort")
    assert await _run(hass, calls) == "eco"
    # schedule active -> comfort
    _schedule(hass, True, 60)
    _climate(hass, "eco")
    assert await _run(hass, calls) == "comfort"
    # bed on -> day zone night preset (eco) even inside schedule
    hass.states.async_set("input_boolean.bed", "on")
    _climate(hass, "comfort")
    assert await _run(hass, calls) == "eco"


async def test_return_at_eta_checks_schedule(hass: HomeAssistant) -> None:
    calls = await _setup(hass, schedule_entity="schedule.bedroom", zone_type="night")
    _climate(hass, "frost")
    # nobody home, ETA in 25 min, schedule on now but ends in 10 min -> no preheat
    _house(hass, prob=90, eta_min=25)
    _schedule(hass, True, 10)
    assert await _run(hass, calls) is None
    # schedule turns on in 10 min (before the ETA) -> preheat
    _schedule(hass, False, 10)
    assert await _run(hass, calls) == "comfort"


async def test_preheat_sensor_wins(hass: HomeAssistant) -> None:
    hass.states.async_set("sensor.zone_predicted_duration", "60")
    calls = await _setup(hass, preheat_sensor="sensor.zone_predicted_duration")
    _house(hass, prob=90, eta_min=50)
    _climate(hass, "frost")
    assert await _run(hass, calls) == "comfort"
    hass.states.async_set("sensor.zone_predicted_duration", "unavailable")
    assert await _run(hass, calls) is None  # falls back to 30 min, already frost


async def test_home_upgrade_and_occupancy(hass: HomeAssistant) -> None:
    hass.states.async_set("binary_sensor.bedroom_occupancy", "off")
    calls = await _setup(
        hass, schedule_entity="schedule.bedroom", occupancy_sensor="binary_sensor.bedroom_occupancy"
    )
    _schedule(hass, False, 120)
    _climate(hass, "eco")
    # someone home, zone unused; another person returning soon but schedule off at ETA
    hass.states.async_set("zone.home", "1")
    eta = (dt_util.now() + timedelta(minutes=10)).isoformat()
    hass.states.async_set("sensor.house_return_probability", "100", {"occupied": True})
    hass.states.async_set("sensor.house_next_return_eta", eta)
    hass.states.async_set("binary_sensor.house_someone_returning", "on", {"advisory": False})
    assert await _run(hass, calls) is None  # stays eco (unused), no downgrade
    # occupancy forces comfort
    hass.states.async_set("binary_sensor.bedroom_occupancy", "on")
    assert await _run(hass, calls) == "comfort"


async def test_act_only_live_disabled(hass: HomeAssistant) -> None:
    calls = await _setup(hass, act_only_live=False)
    _house(hass, prob=90, eta_min=10, live=False)
    _climate(hass, "frost")
    assert await _run(hass, calls) == "comfort"


async def test_presence_bridge(hass: HomeAssistant) -> None:
    path = BLUEPRINT.with_name("presence_bridge.yaml")
    with path.open(encoding="utf-8") as fh:
        bp = yaml.load(fh, Loader=_Loader)  # noqa: S506
    values = {k: v.get("default") for k, v in bp["blueprint"]["input"].items()}
    values["target"] = "input_boolean.hint"
    config = _substitute({k: v for k, v in bp.items() if k != "blueprint"}, values)
    config.update(id="bridge", alias="bridge")
    hass.states.async_set("input_boolean.hint", "off")
    hass.states.async_set("zone.home", "0")
    hass.states.async_set("binary_sensor.house_someone_returning", "on", {"advisory": True})
    on_calls = async_mock_service(hass, "input_boolean", "turn_on")
    assert await async_setup_component(hass, "automation", {"automation": [config]})
    await hass.async_block_till_done()
    trigger = {"entity_id": "automation.bridge", "skip_condition": False}
    await hass.services.async_call("automation", "trigger", trigger, blocking=True)
    await hass.async_block_till_done()
    assert not on_calls  # learning -> ignored
    hass.states.async_set("binary_sensor.house_someone_returning", "on", {"advisory": False})
    await hass.async_block_till_done()
    assert on_calls and on_calls[-1].data["entity_id"] == ["input_boolean.hint"]


async def test_custom_presets(hass: HomeAssistant) -> None:
    calls = await _setup(hass, comfort_preset="boost", medium_preset="comfort", absent_preset="eco")
    _climate(hass, "frost")
    _house(hass, prob=90, eta_min=10)
    assert await _run(hass, calls) == "boost"
    _house(hass, prob=50, eta_min=10)
    assert await _run(hass, calls) == "comfort"
    _house(hass, prob=10, eta_min=10)
    assert await _run(hass, calls) == "eco"


def _candidates(hass: HomeAssistant, house_prob: float, cands: list[tuple[str, float, float]]):
    """House sensors as published by the integration, with per-person candidates."""
    now = dt_util.now()
    attr = [
        {"person": p, "probability": prob, "eta": (now + timedelta(minutes=m)).isoformat()}
        for p, prob, m in cands
    ]
    first = min(cands, key=lambda c: c[2])
    hass.states.async_set("zone.home", "0")
    hass.states.async_set(
        "sensor.house_return_probability", str(house_prob), {"occupied": False, "candidates": attr}
    )
    hass.states.async_set(
        "sensor.house_next_return_eta",
        (now + timedelta(minutes=first[2])).isoformat(),
        {"eta_person": first[0], "candidates": attr},
    )
    hass.states.async_set(
        "binary_sensor.house_someone_returning", "on", {"mode": "live", "advisory": False}
    )


async def test_candidates_never_mix_probability_and_eta(hass: HomeAssistant) -> None:
    """Alice 30 % in 20 min, Bob 80 % in 4 h: house says 86 % with Alice's ETA."""
    calls = await _setup(hass)
    _climate(hass, "frost")
    _candidates(hass, 86, [("person.alice", 30, 20), ("person.bob", 80, 240)])
    assert await _run(hass, calls) is None  # stays frost: no comfort 4 h early
    # Bob is now the one arriving within the pre-heat window.
    _candidates(hass, 86, [("person.alice", 30, 240), ("person.bob", 80, 20)])
    assert await _run(hass, calls) == "comfort"
    # Without the attribute (older integration) the single house pair is used.
    _climate(hass, "frost")
    _house(hass, prob=86, eta_min=20)
    assert await _run(hass, calls) == "comfort"


async def test_two_low_candidates_do_not_sum(hass: HomeAssistant) -> None:
    """Two persons at 35 % each (house 58 %): neither return is likely -> no eco."""
    calls = await _setup(hass)
    _climate(hass, "frost")
    _candidates(hass, 57.8, [("person.alice", 35, 10), ("person.bob", 35, 15)])
    assert await _run(hass, calls) is None
    _house(hass, prob=57.8, eta_min=10)  # legacy pairing would pick eco
    assert await _run(hass, calls) == "eco"


async def test_candidates_each_checked_against_schedule(hass: HomeAssistant) -> None:
    """A likely return outside the zone schedule does not hide a medium one inside it."""
    calls = await _setup(hass, schedule_entity="schedule.bedroom")
    _schedule(hass, True, 15)  # zone schedule ends in 15 minutes
    _climate(hass, "frost")
    _candidates(hass, 97, [("person.alice", 50, 10), ("person.bob", 95, 25)])
    assert await _run(hass, calls) == "eco"


@pytest.mark.parametrize(("preheat", "expected"), [(330, "comfort"), (30, None)])
async def test_an_announced_return_beyond_the_horizon_pre_heats(
    hass: HomeAssistant, preheat: int, expected: str | None
) -> None:
    """Task 18 fix round 1 (I1): the house as the integration publishes it while
    ``datetime.house_expected_return`` is in force 5 h ahead: probability 0 within the
    horizon, mode live, one ``announced`` candidate at 100 % at that time. With the
    default "act only in live mode" a zone that needs 5.5 h pre-heats now; one that
    needs 30 min waits for its window (stays frost)."""
    now = dt_util.now()
    at = (now + timedelta(hours=5)).isoformat()
    attr = [
        {"person": None, "probability": 100.0, "eta": at, "advisory": False, "source": "announced"}
    ]
    calls = await _setup(hass, preheat_minutes=preheat)
    _climate(hass, "frost")
    hass.states.async_set("zone.home", "0")
    hass.states.async_set(
        "sensor.house_return_probability",
        "0",
        {"occupied": False, "candidates": attr, "mode": "live", "advisory": False},
    )
    hass.states.async_set(
        "sensor.house_next_return_eta", at, {"candidates": attr, "source": "announced"}
    )
    hass.states.async_set(
        "binary_sensor.house_someone_returning", "off", {"mode": "live", "advisory": False}
    )
    assert await _run(hass, calls) == expected


# ------------------------------------------- preheat_now sensor and short absences
# Same cases as tests/model/test_preset_logic.py.

PREHEAT_NOW = "binary_sensor.bedroom_preheat_now"
ABSENCE = "sensor.house_expected_absence"


def _preheat_now(hass: HomeAssistant, on: bool, arrival_min: float | None) -> None:
    attrs = {}
    if arrival_min is not None:
        attrs["arrival_at_latch"] = (dt_util.now() + timedelta(minutes=arrival_min)).isoformat()
    hass.states.async_set(PREHEAT_NOW, "on" if on else "off", attrs)


async def test_new_inputs_empty_keep_the_table(hass: HomeAssistant) -> None:
    defaults = _defaults(_load())
    assert defaults["preheat_now_sensor"] == ""
    assert defaults["expected_absence_sensor"] == ""
    assert defaults["short_absence_hours"] == 12
    assert defaults["short_absence_preset"] == "eco"
    calls = await _setup(hass)
    _house(hass, prob=90, eta_min=20)
    _climate(hass, "frost")
    assert await _run(hass, calls) == "comfort"
    _house(hass, prob=0, eta_min=None)
    _climate(hass, "eco")
    assert await _run(hass, calls) == "frost"


async def test_preheat_now_replaces_probability_and_window(hass: HomeAssistant) -> None:
    calls = await _setup(hass, preheat_now_sensor=PREHEAT_NOW)
    _climate(hass, "frost")
    _house(hass, prob=5, eta_min=None)
    _preheat_now(hass, True, 180)
    assert await _run(hass, calls) == "comfort"
    _climate(hass, "comfort")
    _house(hass, prob=95, eta_min=10)
    _preheat_now(hass, False, None)
    assert await _run(hass, calls) == "frost"  # the old rule is not used
    _climate(hass, "frost")
    _house(hass, prob=5, eta_min=None, live=False)
    _preheat_now(hass, True, 180)
    assert await _run(hass, calls) is None  # act only in live mode


async def test_preheat_now_on_but_schedule_inactive_at_arrival(hass: HomeAssistant) -> None:
    calls = await _setup(
        hass, preheat_now_sensor=PREHEAT_NOW, schedule_entity="schedule.bedroom", zone_type="night"
    )
    _climate(hass, "frost")
    _house(hass, prob=5, eta_min=None)
    _schedule(hass, False, 300)  # schedule starts in 5 h
    _preheat_now(hass, True, 180)  # arrival in 3 h
    assert await _run(hass, calls) is None  # stays frost
    _preheat_now(hass, True, 330)
    assert await _run(hass, calls) == "comfort"


@pytest.mark.parametrize(("q25", "expected"), [(5.0, "eco"), (30.0, None), (None, None)])
async def test_short_absence_preset(hass: HomeAssistant, q25, expected) -> None:
    calls = await _setup(hass, expected_absence_sensor=ABSENCE)
    attrs = {} if q25 is None else {"q25": q25, "absence_class": "day"}
    hass.states.async_set(ABSENCE, "unknown" if q25 is None else str(q25 + 1), attrs)
    _house(hass, prob=0, eta_min=None)
    _climate(hass, "frost")
    assert await _run(hass, calls) == expected  # None: stays frost


async def test_short_absence_custom_and_return_unlikely(hass: HomeAssistant) -> None:
    calls = await _setup(
        hass,
        expected_absence_sensor=ABSENCE,
        short_absence_hours=4,
        short_absence_preset="comfort",
    )
    hass.states.async_set(ABSENCE, "4", {"q25": 3.0})
    _house(hass, prob=10, eta_min=10)
    _climate(hass, "frost")
    assert await _run(hass, calls) == "comfort"
    _house(hass, home=1)
    _climate(hass, "comfort")
    assert await _run(hass, calls) is None
    hass.states.async_set(ABSENCE, "7", {"q25": 6.0})
    _house(hass, prob=10, eta_min=10)
    _climate(hass, "eco")
    assert await _run(hass, calls) == "frost"
