# Contributing to Homeward

Thanks for your interest! Homeward is a Home Assistant custom integration: who is coming home and when, from presence and GPS history.
Contributions of every size are welcome. Please read the [Code of Conduct](CODE_OF_CONDUCT.md) first.

## Ways to help

- **Report bugs** with the [bug report form](https://github.com/giogandola98/ha-homeward/issues/new/choose). Attach the redacted diagnostics file (see [Privacy](#privacy)) and debug logs.
- **Test betas and pre-releases** and tell us what worked or not.
- **Translate**: add or improve a language (see [Translations](#translations)).
- **Improve the docs**: README, examples, troubleshooting, typos.
- **Blueprints and presets**: the preset logic is in `hrp_core/preset_logic.py` and must stay in sync with the Jinja in the blueprint (`tests/blueprint`). `scripts/replay/` scores real exports offline.
- **Write code**: pick an open issue, or start a thread in [Discussions](https://github.com/giogandola98/ha-homeward/discussions) before a larger change.

Questions and ideas belong in [Discussions](https://github.com/giogandola98/ha-homeward/discussions); issues are for actionable bugs and feature requests.

## Development setup

Python 3.13 or newer (as in `pyproject.toml`). The test plugin releases for Home
Assistant 2026.3 and later need Python 3.14, which the main CI job uses; a second job
runs the integration tests on Python 3.13 with the minimum Home Assistant (2026.1.0,
`requirements_test_min_ha.txt`).

```bash
git clone https://github.com/giogandola98/ha-homeward.git
cd ha-homeward
python -m venv .venv
source .venv/bin/activate
pip install -r requirements_test.txt
```

## Architecture

- `custom_components/home_return_predictor/hrp_core/` is the **core package**: the model, with no Home Assistant imports. The core is pure standard-library Python (numpy is optional and detected at runtime). It is unit-tested on its own and must stay importable without HA.
- The rest of `custom_components/home_return_predictor/` is the **Home Assistant glue**: config flow, coordinator, entities, storage, diagnostics, services and `strings.json`. Keep logic out of it; call into the core.
- Put new modelling or decision logic in the core, with a pure test in `tests/model`. Do not add dependencies to the core without discussing it first.

## Tests, lint and the baseline gate

```bash
python -m pytest tests -q          # everything
python -m pytest tests/model -q                           # pure model tests, no Home Assistant
python -m pytest tests/integration tests/blueprint -q      # HA test harness
python scripts/simulate.py --days 45 --seed 1              # simulation smoke test, as in CI
python scripts/evaluate.py --scenario all --check baseline thresholds  # evaluation gates
ruff check .
ruff format --check .              # or `ruff format .` to fix
```

Tests live in `tests/model` (pure model tests, no Home Assistant), `tests/integration` (HA test harness) and `tests/blueprint` (the VTherm blueprint run in a test HA). CI runs `pytest tests/model`, `pytest tests/integration tests/blueprint`, `scripts/simulate.py --days 45 --seed 1`, `scripts/evaluate.py --scenario all --check baseline thresholds` (one run, both gates), `ruff check`, `ruff format --check`, hassfest and HACS validation.

### The baseline gate

`scripts/evaluate.py --scenario all --check baseline` runs the prequential evaluation on the
synthetic scenarios and exits non-zero unless the current model beats the climatology
baseline on the pooled Brier score; `--check thresholds` adds the acceptance criteria of the
v1 spec (A1, A2, A3, A5). CI runs both in one evaluation on every PR.

If a change legitimately moves the numbers (for example a new scenario or a change to the
synthetic generators), do not loosen the gate silently: show the before/after output in the
PR and explain why the new behaviour is better or acceptable.

## Coding style

- ruff with the settings in `pyproject.toml` (line length 100, rules E, F, W, I, UP, B, SIM). Run `ruff format .` before committing.
- Type hints on new code; docstrings for non-obvious logic; comments explain *why*.
- Entity names, services and options are user-facing: avoid breaking them. The integration domain (`home_return_predictor`) is planned to become `homeward` at 1.0, with a migration, so do not hard-code it in new places unnecessarily; use the constant in `const.py`.

## Commits and pull requests

- Small, focused PRs; one topic each. Open a draft early if you want feedback.
- Add or update tests for every behaviour change; fix bugs with a regression test first when practical.
- Explain *what* and *why* in the description. There is no CHANGELOG file yet; describe user-visible changes in the PR description (they go into the release notes).
- Fill in the PR template checklist. CI must be green.
- Use clear, imperative commit messages (for example `Fix preheat lead when outdoor sensor is missing`).

## Translations

User-facing text lives in `custom_components/home_return_predictor/strings.json` (English source) and `custom_components/home_return_predictor/translations/<lang>.json`. Currently: de, en, fr, it. Keys must match `strings.json` exactly in every file; only the values change. To add a language, copy `en.json` to `<lang>.json` and translate the values; keep placeholders such as `{name}` untouched.

## Privacy

Never post raw diagnostics, logs, screenshots or fixtures containing locations, addresses, device names that identify people, IP addresses or tokens. Attach only the redacted file from the integration's `export_diagnostics` service (coordinates are redacted). Even redacted exports describe when people are home; skim them before posting, and never post raw GPS tracks, `person.*` histories or addresses.
Test fixtures must be synthetic; no real personal data.

## AI-assisted contributions

AI tools are allowed for small, non-invasive changes that are tested on a real setup with logs attached to the pull request: see the [AI policy](AI_POLICY.md).

## Licence

By contributing you agree that your contribution is licensed under the repository's [MIT licence](LICENSE).
