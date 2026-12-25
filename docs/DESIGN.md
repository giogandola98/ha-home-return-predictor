# Homeward — design

This document describes how Homeward (integration domain `homeward`; until 0.10 the
integration was called Home Return Predictor, domain `home_return_predictor`)
predicts returns home, what it stores, how it scores itself and how it is validated.
It describes release 1.0.0. Where this document and the code disagree, the code is
right and this document is out of date.

Contents

1. [What the product is](#1-what-the-product-is)
2. [Principles](#2-principles)
3. [Modules](#3-modules)
4. [Data model and storage](#4-data-model-and-storage)
5. [Habit model](#5-habit-model)
6. [Evidence clock, trips, day types, announced return, exclusions](#6-evidence-clock-trips-day-types-announced-return-exclusions)
7. [GPS evidence](#7-gps-evidence)
8. [Timing calibration (shipped off)](#8-timing-calibration-shipped-off)
9. [Scoring and maturity](#9-scoring-and-maturity)
10. [House aggregation](#10-house-aggregation)
11. [Cold start](#11-cold-start)
12. [Configuration](#12-configuration)
13. [Entities, services, diagnostics, repairs, translations, blueprints](#13-entities-services-diagnostics-repairs-translations-blueprints)
14. [Dependencies](#14-dependencies)
15. [Validation](#15-validation)
16. [Design decisions](#16-design-decisions)
17. [Risks](#17-risks)
18. [Sources](#18-sources)

---

## 1. What the product is

A local Home Assistant integration with no dependencies outside the standard library,
installable from HACS. The user picks a home zone and `person` entities, and optionally
day-type calendars, workday sensors and GPS trackers. For each person and for the
house it publishes the probability of a return within a horizon (default 90 min), an
ETA, the arrival-time distribution, and a reliability score (maturity) that moves the
person from *learning* to *live*. It controls nothing. The bundled blueprint acts on
Versatile Thermostat presets; a thermal integration (for example Roomcast) can supply
the warm-up minutes.

Requirements:

1. **History keeps counting.** A holiday, an illness at home, a dead tracker or a Home
   Assistant outage must not age the habits, shrink the evidence or lower the maturity.
2. **Reusable.** Fixed schedules, shift workers (weekends included), people who are
   rarely away, people without GPS, sparse and dense GPS reporting, one to N persons.
3. **Honest and stable maturity.** It says what the outputs have demonstrably achieved,
   moves only when new evidence arrives, and can be reached by a household the model
   predicts well.
4. **No history lost on upgrade.**
5. Local only, standard library only (§14).

## 2. Principles

1. **One distribution.** Each person has one object: the CDF of the remaining time until
   arrival. The probability within the horizon, the ETA, the quantiles and the house
   aggregate are all read from it.
2. **The episode is the unit** of learning, scoring and storage. Nothing is stored per
   update tick.
3. **Evidence clock.** Age is counted in *observed days* (local days with at least one
   routine departure), not calendar days. Days without evidence do not tick.
4. **Learn the similarity, do not assume it.** A fixed set of simple estimators
   ("experts") is combined with weights learnt online from each person's own outcomes.
5. **Everything recomputable.** Scores are a deterministic function of the episode list
   and the configuration, so they survive upgrades, option changes and migrations by
   recomputation.

## 3. Modules

`hrp_core/` is pure Python: it imports nothing outside the standard library and
nothing from Home Assistant.

| File | Responsibility |
|---|---|
| `types.py` | `Episode` and the episode kinds, sources and day types |
| `base.py` | `ModelConfig`, `ModelInput`, `PositionFix`, `PresenceTransition`, `Prediction` |
| `episodes.py` | Presence transitions → episodes (noise filter, home-blip merge, trips); the episode store |
| `clock.py` | Evidence clock: observed-day index per episode |
| `daytype.py` | Local date → `w` (work) / `r` (rest) from the weekday and the day-type sources |
| `experts.py` | The nine estimators; each returns weighted residual durations |
| `survival.py` | Weighted residuals → CDF on a fixed grid; long-absence tail; GPS evidence on the distribution |
| `ensemble.py` | Fixed-share weights, updated when a routine absence closes |
| `habit.py` | The habit model over the store: experts + ensemble, expert losses, PITs |
| `calibration.py` | Per-person timing calibration of the habit distribution (shipped off, §8) |
| `evidence.py` | Fixes → motion class, distance, kinematic ETA, feasibility bound |
| `gps_calibration.py` | Per-cell offset-logistic calibration of the GPS evidence |
| `scoring.py` | Per-episode score records; landmarks; the habit re-scoring of the store |
| `alarms.py` | Alarm runs: hits, false alarms, lead |
| `maturity.py` | Trust and coverage from the score records; reliability table |
| `house.py` | First-arrival aggregation with learnt co-arrival; the announced return |
| `house_metric.py` | Decision-oriented evaluation of pre-heat policies (developer tool) |
| `model.py` | `PersonModel`, the façade the coordinator uses |
| `migrate.py` | Stored state of 0.4.x (schema 1) → schema 3 |
| `synthetic.py`, `evaluation.py` | Scenario generators; prequential evaluation and the acceptance checks |
| `preset_logic.py` | The VTherm blueprint's decision logic, mirrored in Python for tests |

The Home Assistant layer (`coordinator.py`, `history.py`, `storage.py`, the entity
platforms, `config_flow.py`, `repairs.py`, `diagnostics.py`) feeds transitions and
fixes to the models, persists the store and exposes entities.

## 4. Data model and storage

One `Store` file per config entry, `.storage/homeward.<entry_id>`, Store
major version 2, document `schema: 3`.

```jsonc
{
  "schema": 3,
  "house": {
    "co": {"j": 4, "n": 11},          // co-arrival counts: joint, total (§10)
    "u": 1798000000,                  // absences counted up to this time (epoch s)
    "x": {"person.a": [-1, -2]}       // per person: (joint, total) taken by exclusions;
                                      // a dict of two-element lists, only when non-zero
  },
  "persons": {
    "person.a": {
      "mode": "auto",
      "presence": {"is_home": false, "left_at": 1798000000, "event_left_at": 1798000000},
      "bootstrapped": true,
      "episodes": {...},              // column arrays, oldest first: departure, return,
                                      // kind (e routine, t trip, x excluded),
                                      // day type (w/r), source (m migrated, r recorder, l live)
      "absence": {"is_home": false, "since": 1798000000, "holiday": false, "arrival": null},
      "scores": {
        "h": 90,                      // horizon the records were scored for
        "hv": 2, "th": 36, "sm": 30,  // habit version, trip hours, short-memory half-life
        "i": [...], "n": [...],       // departure index, landmarks
        "hb": [...], "bb": [...],     // habit and baseline Brier sums
        "hp": ["base64", ...],        // habit probabilities per landmark
        "p":  ["base64" | null, ...], // served probabilities per landmark
        "qh": [...], "qn": [...],     // q25 coverage counts
        "u":  ["base64" | null, ...], // PIT of the arrival per landmark (§8)
        "x":  {...}                   // records set aside by exclusions (same columns)
      },
      "ensemble": {"w": [9 floats]},
      "gps": {"cells": {...}, "pending": [...], "segments": {...}, "h": 90, "warm": false},
      "open": {"t0": 1798000000, "p": "base64", "q": [...]}  // the absence in progress
    }
  }
}
```

Probabilities are stored as one byte per landmark, `round(p × 200)`. The score columns
hold the last 60 scorable records only; the episodes are **never pruned by age** (cap
5000 per person, oldest dropped first). An unreadable person block is kept aside in a
`quarantine` key and the other persons load normally.

`scores.sm` (0.9.0) is the short-memory half-life the habit side was scored with; a
store without it counts as the default 30 days. `scores.u` (0.8.0) holds the PIT
bytes; a record without them is re-scored for the PIT only. A different horizon at
load drops the records and rebuilds them; a different `hv`, `th` or `sm` rebuilds only
the habit side. Releases that do not know a key ignore it.

Writes happen at presence transitions, at episode close, on option and mode changes,
and at most every 30 min for the open-absence buffer.

**Migration from 0.4.x (schema 1 → 3).** Before anything is changed the old file is
copied to `<store key>.v1.bak` (`.v1.bak.2`, … on later
upgrades). Episodes and trips merge into one list; the kind is recomputed from the
duration and the day type from the stored holiday flag and the weekday. Mode, presence
and the bootstrap flag carry over; persons no longer configured are migrated too. The
prediction log and the GPS calibration counts of 0.4.x are dropped: the habit scores
are rebuilt from the episode list and the GPS calibration restarts from its defaults.

## 5. Habit model

**Experts.** Each expert turns the history into a weighted set of *residual durations*
for the current situation (left at `t0`, away `d` minutes, clock time `c`, day type `y`):

- **Departure view**: past absences longer than `d`; weight = circular Gaussian kernel
  on the departure time of day (σ = 75 min) × day weight; residual = `duration − d`.
- **Clock view**: past absences that were still running when the clock showed `c`, at
  offset `o = (c − departure time of day) mod 24 h` (also `o + 24 h`); weight =
  `exp(−½ (ln((d + 30)/(o + 30)) / 0.8)²)` × day weight; residual = `duration − o`.
  It matches on the departure early in an absence and almost only on the clock time
  late in it: errands are anchored to their duration, workdays to the clock.
- **Duration only**: past absences longer than `d`, weight 1. Also the scoring baseline.

The departure and clock views come in four variants each: day weight **aware** (same
weekday 1.0, same day type 0.5, other 0.15; a rest day on a weekday counts as another
day type) or **blind** (1.0), and memory **long** (no decay) or **short** (half-life
in observed days, default 30, option). Nine experts in total. Trips stay in every risk
set as long durations.

**Distribution.** `survival.py` smooths each expert's residuals (spread
`max(10 min, 10 %)`) into a CDF on a fixed grid (5-min steps for a day, 30-min steps to
14 days) and mixes in a long-absence tail with pseudo-weight 1.5: a daily return
hazard (0.9 for an outing, falling to 0.2 for an absence of a day or more) shaped by
the habitual arrival times of day. A thin or empty risk set falls back on the tail
smoothly; the tail is also the model of a new person.

**Ensemble.** `F = Σ w_k F_k`. The weights start equal. When a routine absence closes,
each expert's mean log loss `ℓ_k` over that absence's `n` landmarks updates
`w_k ← w_k · exp(−η ℓ_k √n / 3)`; the weights are normalised and then mixed with the
uniform share, `w ← (1 − α) w + α / 9`, with η = 2 and α = 0.03 (fixed share, Herbster
& Warmuth 1998). The floor α keeps every expert revivable after a change of life. A
store without learnt weights learns them from equal shares over its last 60 routine
absences.

Cost: nine experts × N episodes of arithmetic per prediction; the departure-view
weights depend only on the departure and are cached per absence.

## 6. Evidence clock, trips, day types, announced return, exclusions

- **Clock.** `age(episode)` = the number of observed days after the episode's day. A
  holiday, a sick week, a dead tracker and an outage all add zero. Used by the
  short-memory experts.
- **Episodes.** An absence shorter than 10 min is dropped as noise; a home stay shorter
  than 5 min does not end an absence (the two sides are merged).
- **Trip** = a closed absence longer than the trip hours (option, default 36 h,
  per-person override). While open, an absence is `on_trip` once it exceeds the trip
  hours **or** the feasibility bound at the last fix says home is more than 6 h away.
  On a trip no landmarks are recorded and no GPS calibration observation is taken.
  Trips stay in the history (risk sets, long-absence tail) but are never scored.
- **Day types.** House-level sources apply to everyone; a person can add their own,
  OR-ed with the house's. Sources: any number of `calendar.*` (an event on at the
  departure = rest) and `workday`-style `binary_sensor.*` (off = rest, invertible; an
  unknown state says nothing). Saturdays and Sundays are always rest. The flag is
  taken at the departure and stamped on the episode when it closes; recorder history
  is stamped at bootstrap and retrain. Because the day-blind experts are always in the
  ensemble, a household where the day type means nothing (shift work) loses nothing.
- **Announced return.** `datetime.house_expected_return`, one per entry, set by the
  user. While it lies in the future, the house is empty and someone is away with a
  distribution, the house distribution is replaced by a **step at the announced
  time**: all the mass at that instant, no tolerance band. Every house number follows
  it (the probability is 1 once it falls within the horizon; the ETA, every quantile
  and `sensor.house_next_arrival` equal it) and `source` is `announced`. Because it is
  the user's statement and not a model output, while it is in force the house is
  **live and non-advisory** whatever the persons' modes, the house ETA is published
  **without its 25 % gate and beyond the horizon**, and the house `candidates` hold
  the announced candidate `{person: null, probability: 100, eta: <time>,
  source: announced}` beside the candidates of the live persons, sorted by ETA. A
  learning person is left out (the forced house `live` must not let a learning
  prediction past "act only in live mode"), and so is a live person on a trip whose
  distribution has `source: habit`: that long-absence tail is the prediction the
  announcement overrides. A person approaching with GPS keeps their candidate. The VTherm blueprint therefore pre-heats from the announced
  time minus its pre-heat minutes, however long the lead, with "act only in live
  mode" on; with Roomcast, `preheat_now` fed by `sensor.house_next_arrival` turns on
  at the announced time minus the zone's warm-up. The person predictions are
  unchanged. When nothing is announced, the house outputs are exactly those of the
  model. It clears itself when someone arrives into the empty
  house (or, once past, as soon as someone is home); a past time is not used while the
  house stays empty. It is *armed* by the first update that sees it with the house
  empty (`armed_at`, restored with it); it survives a restart unless it went stale
  (past, or someone came home after it was armed). Never armed, it is kept, as the
  live rule keeps it while the house has not emptied. No habit
  model can predict the end of a holiday; this entity is the way to pre-heat for it.
- **Exclusions.** `exclude_absences(person, start, end)` marks the closed absences that
  departed in `[start, end)` as excluded (`k = x`): they are left out of the habits,
  the scores, the maturity and the co-arrival counts, but stay in storage, and their
  score records are set aside. An absence still in progress is not affected (it closes
  later as a normal absence and is learnt), so the service is called again once the
  person is back; the response's `changed` count shows what was marked.
  `include_absences` over the same range puts them back;
  scores, maturity and co-arrival share return exactly to their previous values.

## 7. GPS evidence

Kept from the first releases: the accuracy filter (fixes worse than 250 m are
discarded), the weighted regression speed, a fallback for sparse reporting, the
detection of a departure after a silence, and the straight-line feasibility bound at
90 km/h.

- **Cells.** Eight: motion {`approach`, `still`, `receding`, `silent`} × band {`near`
  ≤ 15 km, `far`}. The speed enters through the kinematic ETA, not through the cell.
- **Calibration** per cell is one number `b`, the intercept of a logistic model with the
  habit probability as offset: `P(return ≤ H) = σ(logit(p_habit) + b)`, fitted by 1-D
  Newton MAP on the last 200 observations `(logit p_habit, outcome)` of the cell, with
  prior `b ~ N(b₀, 0.3)` (`N(b₀, 1)` for the two silent cells, which carry no kinematic
  evidence), `b₀ = ln(default LR)` and `|b| ≤ ln 50`. One observation moves `b` by less
  than 0.3 in the moving cells. The offset is the habit probability actually in force,
  so the estimate is consistent with how it is used. One observation per cell per
  approach segment.
- **Fusion on the distribution.** `π = σ(logit F_habit(H) + b)`, clamped to
  [0.01, 0.99]. With a kinematic ETA, `F = π · F_kin + (1 − π) · F_habit` within the
  horizon, `F_kin` normal around the ETA with spread `max(5 min, 25 %)`; without one,
  the habit CDF inside the horizon is scaled to mass `π`. Then the distribution is
  truncated at the feasibility bound (the last known fix is used when the phone is
  quiet, minus its age). The published probability is `F(H)` by definition.
- **No GPS at all** (router-based presence, or GPS use *off* for a person): the cells
  never fire, the model is habits only, the reason says `gps: none`, and the maturity
  reflects what habits alone achieve.

## 8. Timing calibration (shipped off)

The habit distribution can run early, late, too wide or too narrow for a person.
`calibration.py` learns a monotone map `G` of the CDF, `F_cal(x) = G(F(x))`, from the
probability integral transform (PIT) of past arrivals: at each landmark `t` of a
scored absence, `u = F_t(arrival − t)` under the habit distribution as it stood then.
The knots are at the PIT quantiles of q25, q50 and q75, shrunk towards the identity
(the part of each coverage gap within two cluster-robust standard errors is dropped,
and the rest is weighted by `min(1, absences / 20)`), piecewise linear in logit-logit
coordinates, with bounded slopes.

`calibration.ENABLED` is **False**: the map is the identity in production. The PIT
bytes are still computed and stored (`scores.u`), so turning the map on needs no
re-scoring of the store; turning it on is its own change, because the GPS intercepts
were learnt against the uncalibrated habit offsets. Diagnostics show the map the PITs
would give (`timing_calibration`, with `enabled: false`). The evaluation criterion CAL
(§15) is informative while the map is off.

## 9. Scoring and maturity

**Landmarks.** While a person is away and not on a trip, the served probability is
sampled every 10 min into the open-absence buffer (one byte each, at most 216). When
the absence closes, `scoring.py` also computes the habit-only probabilities for the
same landmarks from the history as it stood at the departure. The episode gets one
score record: Brier sums for the habit model and for the duration-only baseline, the
habit bytes, the served bytes (when the absence ran live) and the PIT bytes. Records
of migrated or recorder-bootstrapped absences carry the habit side only.

**Alarm runs.** For an absence longer than the horizon ("scorable"), the return
threshold is applied with an off-hysteresis of 0.05 to the landmark probabilities
(served where present, else habit):

- **hit**: the signal was on at a landmark within the horizon before the arrival;
- **false alarm**: each run of "on" that ended before that window; a hit whose run
  started at least two horizons before the arrival costs one more (at most one such
  charge per absence);
- **lead**: minutes from the start of the hit run to the arrival.

**Maturity (trust)** = the 20th percentile of `Beta(1 + hits, 3 + false alarms)` over
the last 60 scorable absences: "when it says *returning*, how often is it right,
stated cautiously". The `Beta(1, 3)` prior is deliberately pessimistic: 11 hits and no
false alarm give 0.72; 10 give 0.699, just short of the default threshold 0.7.

**Coverage** = hits / scorable absences: how many returns it sees coming. Reported, not
gated. Also exposed: `median_lead_minutes`, `brier_skill` (habit and served, against the
duration baseline), `arrival_q25_coverage` (the share of landmarks whose arrival came
earlier than the published q25; near 0.25 when calibrated), `scored_absences`,
`observed_days`.

Properties:

- It changes only when a scorable absence closes, by a bounded step.
- The window is counted in absences, so holidays, illness and outages leave it unchanged.
- A person who leaves twice a week has 30 weeks of memory in the window.
- Changing the horizon, the threshold, the trip hours or the short-memory half-life
  recomputes it from the store instead of resetting it.
- `auto` goes live at maturity ≥ threshold (default 0.7) and back to learning below the
  threshold − 0.1.

## 10. House aggregation

Per-person distributions `F_i` for the persons away. Let `F_ind = 1 − Π(1 − F_i)` and
`F_max = max_i F_i`. The house distribution is `F = (1 − ρ) F_ind + ρ F_max`, where `ρ` is
the smoothed share of first arrivals into an empty house in which a second person
arrived within 5 min: `ρ = (joint + 1) / (total + 3)`. Arrivals of persons who left
within 5 min of each other, or were in the same vehicle shortly before, are not
counted. Two persons whose latest fixes (at most 10 min old, accuracy ≤ 250 m) are
within 300 m of each other while both move faster than 10 km/h are in the same vehicle
now and count as one. Coordinates are used in memory only; they are never stored,
logged or shown in diagnostics.

The counts start from the stored absences on the first start (departure rule only)
and are then refined live; an exclusion shifts them by what it removes (`house.x`).
With three or more persons one `ρ` is an approximation.

The house is live when every person away is live, or while an announced return is in force (§6); unknown persons are left out and
listed. `house_return_probability`, `house_next_return_eta`, `house_next_arrival` and
`house_expected_absence` are all read from `F`, or from the announced step (§6).

## 11. Cold start

- Bootstrap reads up to 120 days of recorder history; the recorder's retention limits
  it (10 days on a default install).
- Day 0: the distribution is the long-absence tail; the mode is learning; every output
  carries `advisory: true`.
- The ensemble is the equal-weight average until evidence moves it.
- With a regular schedule and GPS, live is typically reached after 11 clean hits. Without GPS, or with irregular hours, a person may never go live in `auto`;
  forcing `live` is documented.
- A repair issue (dismissible) is raised when a person has no tracker with coordinates
  (not for a person with GPS use *off*) and when the home zone has no coordinates.

## 12. Configuration

- **One config entry per home zone**; the unique ID is the zone entity ID. A second
  home is a second entry; the same zone twice is refused. **Reconfigure** moves an
  entry to another zone.
- **One subentry per person** (`subentry_type: person`): person entity, GPS use (auto /
  off), personal day-type calendars and workday sensors (with their own invert), trip
  threshold override. The person subentries are **not attached to devices**: the person
  devices and entities keep belonging to the entry, with unchanged identifiers and
  unique IDs, so a subentry change never recreates an entity. Adding, editing or
  removing a person is applied live, without reloading the other persons' models; a
  removed person's stored data is kept and comes back if they are added again.
- **Config entry version 2.** Version 1 entries (a person list) are migrated to one
  subentry per person on the first start; devices, entity IDs and unique IDs are
  unchanged. A version 2 entry cannot be loaded by 0.8.0 or older.
- **Options**, two sections:
  - Basic: horizon (90 min), return threshold (0.6), arrival quantile (0.25), house
    day-type calendars, workday sensors and their invert flag.
  - Advanced (collapsed): maturity threshold (0.7), trip hours (36), update interval
    (2 min), short-memory half-life (30 observed days).
  - `half_life_days` is retired; the migration drops a stored value.
- Every field has a description in all four languages stating what happens when it
  changes. Saving the options reloads the entry; a change of horizon, trip hours or
  short-memory half-life recomputes the scores.

## 13. Entities, services, diagnostics, repairs, translations, blueprints

Per person: `binary_sensor.<p>_returning`, `sensor.<p>_return_probability`,
`sensor.<p>_return_eta`, `sensor.<p>_model_maturity` (attributes: coverage, hits, false
alarms, scored absences, observed days, median lead, Brier skill and the 0.4 names),
`sensor.<p>_return_reason` (with the leading expert and `gps: none/…`),
`select.<p>_mode`, `binary_sensor.<p>_on_trip`, `sensor.<p>_arrival` (the person's
arrival at the configured arrival quantile, with `quantiles`, `cdf`, `quantile`,
`source`, `mode`, `advisory`, read from the same distribution as the probability and
the ETA, whose q50 it is; unknown at home).

House: `sensor.house_return_probability`, `sensor.house_next_return_eta`,
`binary_sensor.house_someone_returning`, `sensor.house_next_arrival` (quantile timestamp
with `quantiles`, `cdf`, `source` = `habit` / `gps` / `announced`),
`sensor.house_expected_absence`, `datetime.house_expected_return`.

Event `homeward_return_detected` (and, until 2.0, the same event under the old name
`home_return_predictor_return_detected`) on the rising edge of `returning`,
re-armed after 30 min below the threshold within the same absence.

Services: `retrain` (merge recorder history, rebuild scores), `reset`,
`export_diagnostics`, `exclude_absences`, `include_absences`.

**Diagnostics** contain: the entry's version, data and options; per person the mode,
presence, episode counts by kind, the maturity inputs, the **reliability table** of the
score window (7 equal-width bins, served and habit probabilities: count, mean
predicted, observed share), the ensemble weights, the GPS cell intercepts (`b`, its
odds factor, observations kept), the last score records (counts and Brier sums, no
bytes), the timing calibration state, the day types (stored absences by `w`/`r`, the
departure day type of the absence in progress, the rest flag now), `on_trip`, the
exclusions (excluded absences, records set aside, co-arrival shift), the person
subentry (its data and the parsed settings); for the house the house result, the
announced return (value, when set, whether in force), the day-type sources with their
state now, and the co-arrival counts; and a **migration log**: the store version and
schema, whether the store was migrated by this start (from and to which version, the
backup written, the warnings), whether `.v1.bak` backups are on disk, the config
entry version and whether its 1 → 2 migration is done (and was done by this start),
and the number of persons whose stored data was unreadable. Keys named `latitude` or
`longitude` are dropped wherever they occur, the subentry titles (the persons'
friendly names) are redacted, and trackers are counted rather than listed. The person
entity IDs are kept (they say whom each block is about); a user whose entity IDs
contain a name should edit the file before sharing it.

Repairs (dismissible warnings): person without a usable tracker; home zone missing or
without coordinates; stored data of a person unreadable (kept aside in the store's
`quarantine`, the person starts over from the recorder).

Translations: `strings.json` and `en`, `it`, `fr`, `de` for every entity, option,
service, repair and exception; `icons.json` for every entity and service.
`scripts/check_translations.py` (run in CI) checks key parity, placeholders, icons and
the services' strings.

Blueprints: the VTherm zone blueprint and the presence bridge declare `source_url` and
`homeassistant.min_version`. A learning-mode prediction carries `advisory: true`, which
the VTherm blueprint honours by default. The announced return reaches the blueprint
as a live house return with an `announced` candidate beside the live persons' own
(§6). The blueprint has no
arrival input of its own: the arrival distribution reaches it through Roomcast's
`preheat_now` sensor, fed by `sensor.house_next_arrival`.

## 14. Dependencies

`manifest.json` has `"requirements": []`. Home Assistant 2026.1 or later (`hacs.json`);
CI runs the integration and blueprint tests on 2026.1.0 as well as on the current
release.
numpy is not used.

## 15. Validation

**Protocol.** `hrp_core/evaluation.py` and `scripts/evaluate.py` run a prequential
evaluation: for each absence after a 15-absence warm-up, the model is built from the
absences that ended before it, predicts every 10 min and is scored. It uses the
production code path (`PersonModel` and its habit model), with no test-only shortcuts.

Metrics: Brier and log loss, per landmark and per episode; Brier skill against the
duration-only baseline and climatology; the Murphy reliability term; the reliability
table in 7 bins; alarm metrics at the configured threshold (hits, false alarms,
coverage, median lead); arrival quantile coverage; for the house, the deficit (K) and
early heating hours of pre-heat policies (`house_metric.py`) against never-setback,
fixed-schedule and oracle baselines; the maturity trajectory.

Reference predictors kept in the repository as code: climatology, duration-only, the
frozen 0.4 prior (`tests/model/legacy_prior.py`), and a PreHeat-style K-nearest-days
baseline.

**Synthetic scenarios** (seeded, `synthetic.py`): office worker, rotating shifts with
weekends, irregular hours, sparse (twice a week), retiree (short daytime errands),
couple with joint returns, 14-day holiday, two short trips, 14 days ill at home, 14-day
tracker outage, departure shift, return shift with unchanged departure, no GPS, sparse
(iOS-like) GPS, dense (Android-like) GPS, daily drive-by of home, holiday with daily
driving far away, DST change, absence across midnight, unpredictable.

**Real data.** `scripts/evaluate.py --storage <file>` reads an exported
`.storage/homeward.<entry_id>` of any release and prints the same report
for that household. The data stays on the user's machine; only aggregate tables
should be shared.

**Acceptance criteria.** CI runs `scripts/evaluate.py --scenario all --check baseline
thresholds` on seeds 1–3 and fails unless every enforced criterion holds:

| # | Criterion | Threshold |
|---|---|---|
| A1 | Per-landmark Brier, each synthetic scenario | ≤ max(1.02 × v0.4, v0.4 + 0.002) |
| A2 | Same, pooled over the scenarios | ≤ 0.95 × v0.4 |
| A3 | Return-shift scenario, weeks 7–12 after the change | ≤ 1.25 × v0.4 |
| A5 | Reliability, bins with ≥ 100 entries | \|predicted − observed\| ≤ max(0.10, v0.4's gap + 0.01) |
| A12 | Couple scenario: learnt ρ within 0.05 of the true rate per seed; house Brier with the learnt ρ no worse than with ρ = 0 or 1 | as stated |
| baseline | v0.4 beats climatology on the pooled Brier | — |

On a real store, A5 is checked on the Murphy reliability (no worse than v0.4).

Other properties are enforced by unit and scenario tests rather than by the gate:

| # | Property |
|---|---|
| A6 | Maturity across the holiday, illness and outage scenarios: \|after − before\| ≤ 0.02 and the mode does not flip |
| A7 | Largest maturity step from one absence, with ≥ 20 scored: ≤ 0.05 |
| A8 | Sparse scenario with clean alarms reaches live in `auto` |
| A9 | A person with unpredictable hours and no GPS never goes live (the "irregular" scenario turned out to be predictable from durations alone and is reported, not enforced) |
| A10 | One "did not return" on a moving or approach GPS cell moves its intercept by ≤ 0.3 |
| A11 | Holiday-driving scenario: no GPS calibration observation during the trip |
| A13 | Migration of a schema-1 fixture: episode count and timestamps identical; maturity defined |
| A14 | Storage at 2000 episodes ≤ 300 KB per person; ≤ 60 writes on a simulated day away |
| A15 | `predict` at 2000 episodes: median ≤ 20 ms (CPU time) |
| A16 | `F(H)` equals the published probability, exactly, in every scenario |

**CAL** (timing calibration, §8): per level q25/q50/q75, the calibrated coverage is no
further from the level than the uncalibrated one, pooled over the scenarios. It is
computed only with `--timing` (or `--calibration on`) and is **informative while
`calibration.ENABLED` is off**; it becomes a gate when the map is served.

## 16. Design decisions

- **Drop the 0.4 prediction log and GPS calibration counts at migration.** Episodes are
  all kept and the habit scores are rebuilt from them; the old log measured entries,
  not absences, and the old counts were distorted. Cost: GPS evidence restarts from the
  defaults.
- **Maturity is the cautious precision of the *returning* signal**, with coverage
  reported beside it rather than gated. A model that fires rarely but correctly is
  safe to act on; it just helps less often. Gating on coverage as well would keep most
  households in learning.
- **One subentry per person**, so per-person trackers, day-type sources and trip
  thresholds have a home; the subentries are not attached to devices, so entity IDs
  and unique IDs never change.
- **An announced return entity** (`datetime.house_expected_return`) rather than a
  documented helper automation: it is the only way to pre-heat for the end of a
  holiday, and since the user sets it, the integration still controls nothing. While
  in force it makes the house live and non-advisory and is published beyond the
  horizon: a household still learning, or without GPS, must be able to pre-heat for
  the end of its holiday.
- **No `sensor.<p>_model_coverage`.** Coverage stays an attribute of
  `sensor.<p>_model_maturity`; a separate sensor would repeat it.
- **No arrival input in the VTherm blueprint.** The arrival distribution reaches it
  through Roomcast (`preheat_now`, fed by `sensor.house_next_arrival`), which also
  supplies the zone's warm-up time.
- **The short-memory half-life replaces the old half-life option** under a new name, in
  observed days; the old value is ignored rather than silently reinterpreted.
- **Several homes** are several entries, one per zone.
- **No private data in the repository.** `scripts/evaluate.py --storage` works on any
  user's own export and needs no Home Assistant token. The developer tools in
  `scripts/replay/` are kept: they read only the files passed to them as arguments
  (Home Assistant exports) or generate synthetic data, and none is stored.
- **The timing calibration ships off** until it is shown not to make the per-person
  Brier worse anywhere; its data is collected meanwhile.
- **η = 2** for the ensemble (A1, A2, A3 and A8 were better than with 1), and a GPS
  intercept prior variance of 0.3 for the moving cells (so one observation cannot move
  an intercept by more than A10 allows).

## 17. Risks

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| Constants tuned to too few households | High | Wrong elsewhere | Criteria enforced on 20 synthetic scenarios; `evaluate.py --storage` lets users report aggregate tables; the constants are few and named |
| Migration loses or corrupts history | Low | Severe, irreversible | Backup written before migration; fixture-based tests; per-person failure isolation |
| Maturity reads lower after an upgrade; a live person drops to learning | Medium | Pre-heat stops acting | Release notes; a manual `live` is unaffected |
| Ensemble over-reacts to a few odd days | Medium | Worse predictions for a week | The √n/3 damping, the α floor, the equal-weight start; A1 and A3 |
| Pure-Python cost on slow hardware | Medium | Slow updates | Cached per-absence weights; A15 |
| Subentry migration breaks entity IDs | Low | Automations break | Registry-equality test; subentries not attached to devices |
| GPS calibration validated on little real data | High | Evidence too weak or too strong at first | Defaults equal the earlier default likelihood ratios; bounded intercepts; small prior variance |
| Households without GPS never go live | High | Perceived as broken | The README says so; coverage and trust shown separately; forcing `live` documented |

## 18. Sources

Research:

- PreHeat — Scott et al., UbiComp 2011: https://ics.uci.edu/~djpatter/classes/2012_09_INF241/papers/p281-scott.pdf
  (K-nearest past days on 15-min occupancy vectors; the 90-min evaluation horizon; used here as a baseline)
- The Smart Thermostat — Lu et al., SenSys 2010: https://www.cs.virginia.edu/~stankovic/psfiles/sensys10-final169.pdf
  (deep setback until the earliest observed arrival; pre-heat time from the empirical arrival distribution)
- Krumm & Brush, Learning Time-Based Presence Probabilities, Pervasive 2011: https://microsoft.com/en-us/research/wp-content/uploads/2011/06/Learning-Time-Based-Presence-Probabilities.pdf
  (clock-time presence schedules with shrinkage; "away if outside the drive-time zone" → the feasibility bound and the clock view)
- Gupta, Intille & Larson, Pervasive 2009: https://www.ccs.neu.edu/home/intille/papers-files/GuptaIntilleLarson09.pdf
  (travel time to home as the setback limit)
- Kleiminger, Mattern & Santini, Energy and Buildings 2014: https://www.vs.inf.ethz.ch/publ/papers/wilhelmk-predic-2014.pdf
  and dissertation: https://vs.inf.ethz.ch/publ/papers/wilhelmk-2015-dissertation.pdf
  (simple schedule predictors reach about 85 % against a predictability ceiling near 90 %; holidays cannot be
  predicted from schedules; hybrid with live location recommended)
- Song et al., Limits of Predictability in Human Mobility, Science 2010: https://barabasi.com/media/2010-Song_et_al-Limits_of_Predctiability-Science.pdf
- Mozer, The Neurothermostat, NIPS 1996: https://papers.nips.cc/paper_files/paper/1996/file/a0833c8a1817526ac555f8d67727caf6-Paper.pdf
  (expected energy cost against discomfort cost → the arrival-quantile rule)
- Beran estimator (conditional Kaplan–Meier with kernel weights): https://search.r-project.org/CRAN/refmans/npcure/html/beran.html
- Brier score and decomposition: https://en.wikipedia.org/wiki/Brier_score
- Beta calibration — Kull et al., AISTATS 2017: http://proceedings.mlr.press/v54/kull17a/kull17a.pdf
  (considered; the offset-logistic intercept is the one-parameter special case used per GPS cell)
- Venn–Abers predictors: https://arxiv.org/pdf/1511.00213 (considered, not adopted)
- ADWIN: https://riverml.xyz/latest/api/drift/ADWIN/ ; BOCPD: https://arxiv.org/pdf/0710.3742
  (considered for drift; the two-timescale ensemble was preferred as simpler)
- Fixed-share expert aggregation — Herbster & Warmuth, "Tracking the Best Expert",
  Machine Learning 32 (1998).

Products and Home Assistant:

- tado Preheat Before Arrival: https://help.tado.com/en/articles/12381323-what-is-preheat-before-arrival
- tado Holiday Mode (user-set dates): https://help.tado.com/en/articles/13759539-what-is-holiday-mode
- Nest Home/Away Assist: https://support.google.com/googlenest/answer/9257400 ; Early-On: https://support.google.com/googlenest/answer/9246532
- Ecronika/ha-preheat (closest prior art; house-level P25 first arrival, workday split): https://github.com/Ecronika/ha-preheat
- Area Occupancy Detection: https://github.com/Hankanman/Area-Occupancy-Detection
- Versatile Thermostat presence: https://github.com/jmcollin78/versatile_thermostat/blob/main/documentation/en/feature-presence.md
- Home Assistant `bayesian`: https://www.home-assistant.io/integrations/bayesian/ ; `proximity`: https://www.home-assistant.io/integrations/proximity/
- Recorder retention (10 days by default): https://www.home-assistant.io/integrations/recorder/
- Config subentries: https://contributors.home-assistant.io/blog/2025/02/16/config-subentries
- Quality-scale rules: https://contributors.home-assistant.io/core/quality-scale/rules/
- HACS publishing: https://www.hacs.xyz/docs/publish/integration/

No vendor documents a probabilistic arrival predictor; all are geofence- or
distance-driven with a learnt thermal lead time. No paper dedicated to vacation
handling was found; the literature's practice is a sliding window or a separate
long-absence process.

## Import of the old name (1.0)

1.0 renamed the domain `home_return_predictor` to `homeward`. Home Assistant sets up a
custom integration only when it has a config entry, so Homeward cannot pick the old
entries up on its own at start: the user flow offers the import while old entries
exist (`legacy.py`), and a repair issue points there when Homeward runs beside an old
entry of another zone. Per old entry: unload it; add a disabled Homeward entry with the
same data, options, versions, unique ID and subentries (same subentry IDs); copy the
store to the new key at its stored version (it is never rewritten under the old key);
move every device and entity of the old entry to the new one (entity IDs and registry
IDs unchanged, the entry ID inside unique IDs and device identifiers replaced); remove
the old entry; enable the new one, which runs the usual entry and store migrations.
An entry that cannot be unloaded is left as it was. A second repair issue asks to remove
the old integration's files once nothing is left to import.
