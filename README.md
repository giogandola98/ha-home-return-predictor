# Homeward

> Predicts when each person will get home, so automations such as pre-heating can start in time.

> Formerly *Home Return Predictor* (domain `home_return_predictor`). 1.0 renamed the domain to `homeward`: an existing setup is imported with its entities and everything learnt, see [Coming from Home Return Predictor](#coming-from-home-return-predictor).

A custom Home Assistant integration that **learns when each member of the household
comes home** and publishes, per person and for the whole house, the **probability of
returning** within a horizon (default 90 minutes), the **estimated time of arrival
(ETA)** and how **reliable** the model is (maturity). It is designed to pre-heat zones
with [Versatile Thermostat](https://github.com/jmcollin78/versatile_thermostat) (VTherm)
through the included blueprint, but the sensors can be used in any automation.

- Domain: `homeward`
- No external dependencies, no cloud services: everything runs locally.
- Install via HACS (custom repository) or by manual copy.
- Companion: [Roomcast](https://github.com/giogandola98/ha-roomcast). Roomcast learns how fast each room heats so the pre-heat starts at the right time, and feeds the blueprint's pre-heat minutes (see [Thermal plugins](#thermal-plugins-comparison-and-recommended-setup)).

---

## Contents

1. [What it does / does not do](#what-it-does--does-not-do)
2. [How it works](#how-it-works)
3. [What each number means](#what-each-number-means)
4. [Probability and maturity](#probability-and-maturity)
5. [Modes: learning, live, auto](#modes-learning-live-auto)
6. [How long until live](#how-long-until-live)
7. [Installation](#installation)
   - [Coming from Home Return Predictor](#coming-from-home-return-predictor)
8. [Upgrade and rollback](#upgrade-and-rollback)
9. [Configuration and options](#configuration-and-options)
10. [Holidays and the announced return](#holidays-and-the-announced-return)
11. [Households without GPS](#households-without-gps)
12. [Entities](#entities)
13. [Event and services](#event-and-services)
14. [Blueprints](#blueprints)
15. [Control hierarchy with VTherm](#control-hierarchy-with-vtherm)
16. [Decision priority](#decision-priority)
17. [Multi-zone and night examples](#multi-zone-and-night-examples)
18. [Thermal plugins: comparison and recommended setup](#thermal-plugins-comparison-and-recommended-setup)
19. [Automation examples](#automation-examples)
20. [The first days of learning](#the-first-days-of-learning)
21. [Running the evaluation on your own data](#running-the-evaluation-on-your-own-data)
22. [For developers: simulation and tests](#for-developers-simulation-and-tests)
23. [Known limitations](#known-limitations)
24. [Release notes](#release-notes)

The design, the storage format and the validation criteria are described in
[docs/DESIGN.md](docs/DESIGN.md).

---

## What it does / does not do

**Does**

- Rebuilds each `person`'s absences from recorder history (up to 120 days) and keeps
  learning in real time.
- While a person is away, estimates the probability that they return within the
  horizon and their ETA, combining **habits** with **GPS position** (when available).
- Measures its own reliability (how often its "returning" signal was right, over the
  last 60 absences) and switches from *learning* to *live* once it has earned it.
- Aggregates at house level: probability that someone returns, when the first person
  is home, "someone is returning". It learns how often the household comes back
  together, and two people driving in the same car count as one.
- Provides a blueprint that chooses the **preset** of each VTherm zone.

**Does not**

- **The integration does not control any entity.** It only publishes sensors and
  events. Only the blueprint (or your own automations) act on thermostats, and you
  choose which presets to use for each zone.
- Never sets temperatures: the blueprint only changes VTherm presets.
- Does not model room thermals (how long a room takes to heat up): see
  [Thermal plugins](#thermal-plugins-comparison-and-recommended-setup).
- Does not replace VTherm's window detection or safety features.

---

## How it works

Since 0.6.0 Homeward predicts **one distribution** per person: "how likely is it that
they are home within *t* minutes", for every *t* from 5 minutes to 14 days. Every
number it publishes is read from that distribution, so they always agree with each
other:

- the **return probability** is its value at the horizon (default 90 minutes);
- the **ETA** is its median (50 % chance of being home by then);
- the house has one distribution too, the **first arrival** of the persons away
  (step 4): the house probability, the house ETA, `sensor.house_next_arrival` (its
  configured quantile, default q25) and `sensor.house_expected_absence` are all read
  from it.

It is built in three steps.

1. **Habits: nine experts and an ensemble.** Every stored absence counts (< 10 min
   discarded as GPS noise, longer than the trip hours, default 36 h, kept as a trip,
   a home stay shorter than 5 min does not split an absence). Each expert looks at the past absences from a different
   angle and turns them into the minutes that were still to go in situations like the
   current one:
   - **departure view**: absences that started at a similar time of day (±75 min) and
     lasted longer than the current one so far. Good for errands and shift work: who
     leaves at 06:00 is told apart from who leaves at 14:00;
   - **clock view**: absences that were still running at the same clock time. Good
     for workdays, whose end is tied to the clock rather than to the departure;
   - each view in four variants: weekday-aware or not (same weekday, same day type:
     work or rest, where weekends and the days marked by your day-type calendars or
     workday sensors are rest), and long memory (everything) or short memory
     (half-life of 30 *observed* days by default, an option);
   - **duration only**: how long absences last, whatever the time.

   The experts are mixed with weights that start equal and are learnt (an upgrade
   learns them first from the last 60 stored absences): each time a
   routine absence ends, every expert is scored on what it would have said every 10
   minutes of it (log loss), and the weights move towards the experts that were right
   (fixed-share, with a floor so that a forgotten expert comes back after a change of
   life). A thin history falls back on a long-absence tail (a daily return chance
   shaped by the usual arrival times), which is also the model of a new person.

   The memory counts **observed days** (days with at least one departure), not calendar
   days: a holiday, a week ill at home or a tracker outage does not age the habits.
2. **GPS evidence.** From recent positions (accuracy worse than 250 m discarded) it
   computes the speed of approach to home and puts the person in one of eight
   **cells**: approaching, still, moving away or silent (the phone reports too rarely
   for a speed but its distance is known), each within 15 km of home or farther away.
   Each cell has a **self-calibrating weight** (an intercept `b`, shown in the
   diagnostics with its odds factor): it learns how much "approaching" (or "parked
   near home") really means "returning" for that person (someone who often passes near
   home without coming in lowers the weight of that signal). The evidence sets the
   chance of being home within the horizon (`logit = logit(habits at the horizon) +
   b`, between 1 % and 99 %). When the person is driving home, that chance sits around
   the distance/speed ETA; otherwise the habit shape is kept and only rescaled.
3. **Physical bound.** Nobody covers the straight-line distance home faster than
   90 km/h, so the distribution is zero before that time. 60 km away means at least
   40 minutes, whatever the habits say (the last known fix is used when the phone is
   quiet, minus the time since it).

4. **The house (0.7.0).** People who come back independently make the first arrival
   earlier than any one of them (`1 − Π(1 − F_i)`); a couple who always comes back
   together does not (`max F_i`). Homeward learns which by counting, every time
   someone comes home to an empty house, whether a second person arrived within 5
   minutes, and mixes the two by that share `ρ = (joint + 1) / (total + 3)` (a third
   at the start; counted from the stored absences on the first start of 0.7.0). Two
   people whose latest positions are within 300 m of each other while both are moving
   are in the same car right now: they count as one. An arrival of two people who
   left within 5 minutes of each other, or were in the same car in the 10 minutes
   before, is not counted for `ρ` (`ρ` is about people coming back on their own at
   the same time). The count from the stored absences applies the departure rule
   only (they keep no positions): a starting point that the live counting refines.
   Only confirmed absences count (a zone-edge flap or a drive-by is no absence), so
   an arrival is counted once everybody's absences around it have ended. With three
   or more people one `ρ` for the whole household is an
   approximation (it mixes "all independent" and "all together"); removing a person
   keeps the counts. The coordinates are used in memory only, never stored, logged
   or shown in diagnostics.

A person **at home** has probability 100% and `returning` off.

---

## What each number means

| Number | Entity | Meaning |
|---|---|---|
| Return probability | `sensor.<p>_return_probability` | Chance that the person is home within the horizon (default 90 min), right now. 100 % while at home |
| ETA | `sensor.<p>_return_eta` | The time by which the person is home with 50 % chance (the median of their distribution). Only while away |
| Returning | `binary_sensor.<p>_returning` | On while the probability is at or above the return threshold (default 60 %); stays on down to 5 points below it |
| Maturity | `sensor.<p>_model_maturity` | How far the "returning" signal can be trusted: a cautious estimate of how often it was right over the last 60 absences longer than the horizon (see below). The switch to live uses it |
| Coverage | attribute `coverage` of the maturity | How many of those returns it saw coming (hits / scored absences). Reported, not used for the switch |
| Arrival | `sensor.<p>_arrival` | The time by which the person is home with the configured chance (arrival quantile, default 25 %), with `quantiles` and `cdf` like the house's next arrival. Only while away |
| On trip | `binary_sensor.<p>_on_trip` | On while the absence is a trip: longer than the trip hours, or too far from home to be back within 6 h |
| House return probability | `sensor.house_return_probability` | Chance that at least one person away is home within the horizon. 100 % when someone is home |
| House next return ETA | `sensor.house_next_return_eta` | The median of the first arrival among the persons away, shown when the chance that someone away is home within the horizon is at least 25 % (an announced return is shown whatever its distance) |
| House next arrival | `sensor.house_next_arrival` | The time by which the first person away is home with the configured chance (arrival quantile, default 25 %), with no horizon and no probability gate. Built for pre-heating |
| House expected absence | `sensor.house_expected_absence` | Median remaining time with the house empty, in hours |

The person numbers and the house numbers each come from one distribution, so they
never contradict each other.

---

## Probability and maturity

These are two different numbers and should be read together.

| | Question it answers | Where |
|---|---|---|
| **Probability** | "How likely is it that they return within 90 minutes, right now?" | `sensor.<p>_return_probability` |
| **Maturity** | "How far can I trust these probabilities, in general?" | `sensor.<p>_model_maturity` |

Since 0.5.0 maturity is measured on the **stored absences themselves**, not on a log of
the predictions the model happened to make while Home Assistant was running:

- every absence that ends is **replayed**: the habit model, given only the absences
  that had ended before it started, predicts the return every 10 minutes after the
  departure (the *landmarks*); the probabilities actually shown live are kept next to
  it, and fill the score where they exist;
- the signal is "on" from the first landmark with `p ≥` return threshold (default
  60%) until `p` drops below the threshold minus 5 points. The absence is a **hit** if
  an "on" run reaches into the horizon before the arrival. **Every** "on" run that ends
  before that window counts as **one false alarm**, and a hit whose run started at
  least two horizons before the arrival (`returning` on for hours too early) costs one
  more false alarm (at most one such charge per absence);
- **maturity** = the 20th percentile of Beta(1 + hits, 3 + false alarms) over the
  **last 60 scorable absences** (routine absences that ended; trips and excluded
  absences do not count). It is a cautious lower bound: 11 clean returns give
  0.72 (10 give 0.699, just short of the default threshold 0.7), 30 give 0.88, 60 give 0.93 (0.92 with one false alarm), and one more absence
  moves it by a few points at most.

Nothing is counted twice and gaps do not hurt: a holiday, a week ill at home or a
tracker outage leaves maturity unchanged (no absences, nothing to score), and a restart
of Home Assistant in the middle of an absence keeps that single absence.

Attributes of `sensor.<p>_model_maturity` (the state is maturity × 100):

| Attribute | Meaning |
|---|---|
| `scored_absences`, `hits`, `false_alarms` | The window the maturity is computed on |
| `coverage` | `hits / scored_absences` (v0.4 name `return_recall` kept, same value) |
| `observed_days` | Local days with at least one routine departure (whole history) |
| `median_lead_minutes` | Median time between the signal coming on and the arrival, over the hits |
| `brier_skill` | Brier skill of the habit model against a duration-only baseline, per landmark (also as `brier_skill_score`; `brier_score`, `baseline_brier_score` are the two Brier scores) |
| `served_brier_skill` | The same for the probabilities actually shown (habits + GPS), over the absences where they were recorded (0.6.0) |
| `arrival_q25_coverage` | Share of the 10-minute landmarks whose arrival came earlier than the q25 published then: about 0.25 when the distribution is calibrated (0.6.0) |
| `episodes` | Routine absences stored |
| `effective_episodes`, `resolved_predictions`, `false_alarms_per_return` | v0.4 names, kept: scored absences, scored landmarks, false alarms per hit |

A 90% probability with 20% maturity is a guess; with 85% maturity it is a prediction
you can act on.

---

## Modes: learning, live, auto

Each person has a `select.<p>_mode`:

| Mode | Behaviour |
|---|---|
| `learning` | Everything is computed and published (including `returning`), but with attribute `advisory: true`. Meant for observing without acting. |
| `live` | Fully operational predictions, `advisory: false`. |
| `auto` (default) | Switches to live when maturity exceeds the threshold (default 70%) and back to learning if it drops below threshold − 10 points (**hysteresis**: no flip-flopping). Since 0.5.0 maturity is scored on the stored absences, so after an upgrade it may differ from before (see [the release notes](docs/release-0.5.0.md)): choose `learning` explicitly if you prefer to keep observing. |

The house sensors have `mode: live` only if every away person (they all feed
`away_probability`, `candidates` and the next ETA) is live; with nobody away, if at
least one of the relevant people (those returning, otherwise everyone) is live.
`advisory` follows the mode, and each entry of `candidates` has its own `advisory`.

> **`advisory` does not gate anything.** In learning mode `binary_sensor.<p>_returning`
> and `binary_sensor.house_someone_returning` still turn on and the
> `homeward_return_detected` event still fires. Blueprints and
> automations that should act only on live predictions must check the `advisory`
> attribute (or the `advisory` field of the event), as the bundled blueprints do.

The VTherm blueprint has the input **"Act on predictions only in live mode"**,
**enabled by default**. While the model is learning, the blueprint behaves like a
classic presence + schedule + bed automation (so it can replace a zone's existing
automations right away), but **ignores predicted returns**: no pre-heating on
immature predictions. When the person switches to live, pre-heating turns on by
itself. Disable the input if you want pre-heating from day one, accepting a few
unnecessary heating cycles in the first weeks.

If you prefer to keep your current automations while the model learns, don't create
the blueprint automations yet: watch `binary_sensor.<p>_returning` and the maturity,
and enable the blueprint once you are convinced.

---

## How long until live

Maturity starts from a pessimistic prior and only rises when absences longer than the
horizon end with the signal right. As a rule of thumb:

| Household | Typical time to live in `auto` |
|---|---|
| Regular hours, GPS tracker (Companion app) | About 11 clean returns: 2–3 weeks. After the first start the absences found in the recorder are scored too, so a long recorder history shortens this |
| Rotating shifts, irregular hours | Longer: the habits need more absences, and GPS does most of the work |
| No GPS (router or Wi-Fi presence) | Possibly never, see [Households without GPS](#households-without-gps) |
| Rarely away (a few absences a week) | Weeks to months: maturity counts absences, not days |

The recorder keeps 10 days of history by default (`purge_keep_days`); Homeward reads up
to 120 days on the first start, so a longer retention gives it more to learn from on
day one. Holidays, illness and tracker outages do not move maturity.

You can force `live` from `select.<p>_mode` at any time if you trust the predictions
earlier; `auto` is not needed for anything else.

---

## Installation

### Via HACS

1. HACS → ⋮ menu → **Custom repositories**.
2. URL: `https://github.com/giogandola98/ha-homeward`, category
   **Integration** → Add.
3. Search for "Homeward" → Download → **restart Home Assistant**.

### Manual

Copy `custom_components/homeward/` to
`<config>/custom_components/homeward/` and restart.

Requirements: Home Assistant 2026.1 or later, `recorder` enabled, `person` entities
with trackers (ideally the Companion app with GPS).

Before upgrading an existing installation read
[Upgrade and rollback](#upgrade-and-rollback).

### Coming from Home Return Predictor

Homeward 1.0 is Home Return Predictor (0.10 and older) under a new name and a new
integration domain, `homeward`. HACS sees it as a different integration, so the
upgrade is an import, done once:

1. **Take a backup** (Settings → System → Backups).
2. HACS → Homeward → Download (the repository is the same), then **restart Home
   Assistant**. Home Return Predictor keeps running meanwhile.
3. Settings → Devices & services → **Add integration → Homeward** → **Import my Home
   Return Predictor setup**. Every home is moved over: the settings and the persons,
   the devices and the entities (same entity IDs and registry IDs, so history,
   dashboards, automations and device triggers keep working; names, icons, areas and
   disabled entities as you set them) and everything learnt. A setup of version 1
   (0.8 and older) becomes one sub-entry per person as in 0.9.0, and a store of 0.4
   is migrated as in 0.5.0.
4. Remove Home Return Predictor from HACS and restart. A repair issue reminds you
   while its files are still installed.

What you may have to change yourself:

- **Service calls**: `home_return_predictor.<service>` is now `homeward.<service>`
  (`retrain`, `reset`, `export_diagnostics`, `exclude_absences`, `include_absences`).
- **Event**: automations triggered by `home_return_predictor_return_detected` keep
  working (Homeward fires it beside `homeward_return_detected` until 2.0); move them
  to the new name when convenient.
- **Blueprints**: automations made from the bundled blueprints keep working (they read
  the entities, which keep their IDs). The blueprints now live in
  `blueprints/automation/homeward/`; the old folder is still published with the same
  files, so *Re-import blueprint* keeps working.
- **Diagnostics files** are named `homeward_diagnostics_*.json`.

The old store files (`.storage/home_return_predictor.<entry id>` and their
`.v1.bak*` backups) are left in place, for a rollback; delete them once you are happy
with Homeward.

---

## Upgrade and rollback

**Take a backup before every upgrade** (Settings → System → Backups). An upgrade keeps
everything learnt: Homeward never deletes stored absences on an upgrade, and the scores
and the maturity are recomputed from them when a release changes how they are
computed.

What a rollback needs depends on where you go back to:

| Going back to | What happens | What you need |
|---|---|---|
| Home Return Predictor 0.10 (from Homeward 1.0) | The import removed the old entries; their store files are still there | **Restore the backup** taken before the import, or remove the Homeward entry, reinstall Home Return Predictor and add it again (new entities; the old store file is not picked up) |
| 0.9.x (from 0.10.0) | Nothing changes in the configuration or the store; `sensor.<p>_arrival` becomes unavailable | Install the older release and restart |
| 0.8.x or older (from 0.9.0 or later) | The configuration entry moved to **version 2** in 0.9.0 (one sub-entry per person). Home Assistant refuses to load a version 2 entry in a release that only knows version 1 | **Restore the backup** taken before upgrading to 0.9.0. Without one: delete the entry, install the older release and add the integration again (new entities, the learnt data of the deleted entry is not picked up) |
| 0.5.0 to 0.8.x, store only | The store (schema 3) is readable by every release since 0.5.0. Keys added later (`scores.u`, `scores.sm`, `scores.x`, `house.x`) are ignored by the releases that do not know them and dropped on their first save; the newer release recomputes them when you upgrade again | Nothing beyond the entry backup above |
| 0.4.x | 0.5.0 migrated the store to schema 3 and kept the original as `<config>/.storage/home_return_predictor.<entry id>.v1.bak` (the name before 1.0) (`.v1.bak.2`, … on later upgrades) | Restore the backup, or put the `.v1.bak` file back in place of the store file |

Entities added by a release (for example `binary_sensor.<p>_on_trip` and
`datetime.house_expected_return` in 0.8.0) become unavailable after a rollback; remove
them from the entity settings if you do not upgrade again.

The release notes describe each step in detail, including what an older release does
with data it does not know: see [Release notes](#release-notes).

---

## Configuration and options

Settings → Devices & services → Add integration → **Homeward**: choose the home zone
(default `zone.home`) and the people. History is imported from the recorder
immediately. Each home zone is its own entry (add the integration again for a second
home; the same zone twice is refused), and **Reconfigure** moves an entry to another
zone. Each person is a **sub-entry** of the entry: **Add person** adds one, the person's
⋮ menu edits or deletes it. Adding, editing or removing a person does not restart the
others; a removed person's learnt data stays stored and comes back if they are added
again. To forget it (someone who left the household), add the person again, call
`homeward.reset` for them, then remove them. The person devices are
listed under the entry, not under the sub-entries; a removed person's device stays
(unavailable) until you delete it from its device page.

Person settings (one sub-entry each):

| Setting | Default | Meaning |
|---|---|---|
| GPS use | auto | Auto: GPS fixes sharpen the prediction while away. Off: presence history only (no tracker issue is raised) |
| Personal day-type calendars | — | Extra `calendar.*` that make a day rest for this person only, on top of the home's |
| Personal workday sensors | — | Extra workday-style `binary_sensor.*` for this person only (off = rest; invertible) |
| Trip threshold override | — | Hours after which this person's absence is a trip; empty = the home's |

Options (Configure), in two sections:

| Section | Option | Default | Meaning |
|---|---|---|---|
| Basic | Horizon | 90 min | Window of the question "will they be back within…?" Changing it re-scores the stored absences by replay (maturity is recomputed, not reset); the learnt habits are kept |
| Basic | Return threshold | 0.6 | Probability above which `returning` turns on |
| Basic | Arrival quantile | 0.25 | Quantile of the first arrival published by `sensor.house_next_arrival`. Preheating `L` minutes before it = heating as soon as P(arrival within `L`) reaches this value: lower = warm more often, higher = save more |
| Basic | Day-type calendars | — | Any number of `calendar.*`: a day with an event at the departure is a rest day for everyone (0.7.0's *Holiday calendar* is the first of them) |
| Basic | Workday sensors | — | Any number of workday-style `binary_sensor.*`: off = rest day (OR-ed with the calendars; weekends stay rest days) |
| Basic | Invert workday sensors | off | Read the workday sensors as on = rest day |
| Advanced | Maturity threshold | 0.7 | Maturity for the automatic switch to live |
| Advanced | Trip hours | 36 h | Absences longer than this are trips (out of the habits, `on_trip` on); a change applies to the absences that end from then on and replays the scores |
| Advanced | Update interval | 2 min | Periodic recalculation (in addition to event-driven updates) |
| Advanced | Short-memory half-life | 30 observed days | Half-life of the short-memory habits (days with a departure; time away does not age them); changing it replays the scores |

Saving the options reloads the entry (nothing learnt is lost). Retired: *Half-life*
(`half_life_days`, shaped nothing since 0.6.0; dropped by the 0.9.0 migration) and
*Challenger model* (an optional numpy engine of releases before 0.5.0; no longer
shown, a stored value is ignored, numpy is never installed).

---

## Holidays and the announced return

Habits cannot tell when a holiday ends. Homeward handles holidays in three ways:

- **Nothing ages while you are away.** The memory counts observed days (days with a
  departure), so two weeks away do not make the habits older, and maturity does not
  move (no absence ends, nothing is scored). An absence longer than the trip hours
  (default 36 h) is a *trip*: `binary_sensor.<p>_on_trip` turns on, no maturity
  landmarks and no GPS calibration observations are recorded, and the trip is never
  scored.
- **Rest days.** Public holidays and days off can be marked with day-type calendars or
  workday sensors (options, or per person in their sub-entry). Departures on such days
  are compared with weekends, not with workdays.
- **The announced return.** Set `datetime.house_expected_return` to the time you
  expect to be back (from the dashboard, or an automation). While the house is empty
  and that time lies ahead, the house follows your announcement instead of the habits:
  - `sensor.house_next_arrival`, `sensor.house_next_return_eta` and the house
    expected absence show that time, however far ahead it is (the 25 % gate of the
    house ETA and the 90-minute horizon do not apply);
  - every house entity has `mode: live` and `advisory: false`, also while the
    persons are still learning: it is your statement, not a model's guess. The house
    entities also get `source: announced` and `announced` (the time);
  - the `candidates` attribute holds the announced return, `{person: null,
    probability: 100, eta: <the time>, advisory: false, source: announced}`, beside
    the candidates of the persons in live mode, sorted by ETA. Persons still learning
    are left out, and so is a person on a trip whose prediction comes from habits only
    (the prediction your announcement replaces); someone on a trip who is approaching
    with GPS keeps their candidate, so the blueprint can still pre-heat for an early
    return;
  - `sensor.house_return_probability` keeps its meaning (the chance within the
    horizon): 0 until the time is within the horizon, then 100.

  The per-person entities are not changed. The announcement clears itself when
  someone comes home into the empty house; a time that has passed is no longer used,
  and the house numbers go back to the habits exactly as before. Set while someone is
  still home, it waits for the house to empty, and a restart keeps it unless someone
  came home after the house had emptied with it set.

  Pre-heating for it:
  - **VTherm blueprint alone**: with the default "act only in live mode" it pre-heats
    the zone from the announced time minus its pre-heat minutes (fixed, or from the
    pre-heat minutes sensor), however long that lead is;
  - **with Roomcast**: give Roomcast `sensor.house_next_arrival` as its arrival
    sensor; its `binary_sensor.<zone>_preheat_now` turns on at the announced time
    minus the zone's learnt warm-up time, and the blueprint's *Pre-heat-now sensor*
    input follows it (the house is live, so "act only in live mode" lets it through).

If an absence should not count at all (a hospital stay, guests using a tracker), call
`exclude_absences` for it; `include_absences` over the same range undoes it exactly.
Only absences that have ended are affected: an absence still in progress is not
excluded, so call it again once the person is back.

---

## Households without GPS

Homeward works without GPS (presence from a router, Wi-Fi or Bluetooth): it then
predicts from habits alone, `sensor.<p>_return_reason` shows `gps: none`, and a
dismissible repair issue says that the person has no tracker with coordinates. Set
**GPS use** to *off* in the person's sub-entry to silence that issue on purpose.

Habits alone can see a return coming only when it happens at the usual time. Maturity
measures exactly that, so a household with regular hours can still reach live, and
one with irregular hours may never reach it in `auto`. That is the honest answer, not
a fault: coverage and maturity are shown separately so you can judge, and you can
force `live` from the mode select if the predictions are good enough for your use.

---

## Entities

For each person `<p>`:

| Entity | Type | Content |
|---|---|---|
| `binary_sensor.<p>_returning` | binary | On when the probability exceeds the threshold. Attributes: `probability`, `eta`, `mode`, `advisory`, `reason`, `active_model` |
| `sensor.<p>_return_probability` | % | Probability of returning within the horizon (100 when at home) |
| `sensor.<p>_return_eta` | timestamp | Estimated ETA (published while the person is away) |
| `sensor.<p>_model_maturity` | % | Maturity (see [Probability and maturity](#probability-and-maturity)). Attributes: `coverage`, `hits`, `false_alarms`, `scored_absences`, `observed_days`, `median_lead_minutes`, `brier_skill`, `episodes`, `active_model`, `selected_mode`, `effective_mode` and the v0.4 names `return_recall`, `false_alarms_per_return`, `effective_episodes`, `resolved_predictions`, `brier_score`, `baseline_brier_score`, `brier_skill_score` |
| `sensor.<p>_return_reason` | text | Human-readable explanation of the current estimate |
| `select.<p>_mode` | select | `auto` / `learning` / `live` |
| `binary_sensor.<p>_on_trip` | binary | On while the absence lasts more than the trip hours (default 36 h) or home is more than 6 h away at 90 km/h (0.8.0); no maturity landmarks and no GPS calibration observations are recorded then |
| `sensor.<p>_arrival` | timestamp | The person's arrival home at the configured arrival quantile (default q25), from the same distribution as the probability and the ETA (its `q50` is the ETA); `unknown` at home (0.10.0). Attributes `quantiles` (`q10` … `q90`), `cdf`, `quantile`, `source`, `mode`, `advisory` |

House:

| Entity | Content |
|---|---|
| `sensor.house_return_probability` | % that at least one away person is home within the horizon, read from the house distribution; **100 when someone is home** |
| `sensor.house_next_return_eta` | Median of the house distribution (the time by which the first person away is home with 50 %), shown when its probability within the horizon is ≥ 25% (attribute `eta_person`: the person most likely home by then), so the blueprint can also use the "medium probability" band. While an announced return is in force it shows the announced time, without the 25 % gate and however far ahead |
| `binary_sensor.house_someone_returning` | On when at least one person is returning |
| `sensor.house_next_arrival` | Timestamp of the first arrival home at the configured quantile (default q25), recomputed at every update and always in the future while the house is empty; `unknown` with someone home or without habits. No probability gate and no 90-min horizon: built for preheating (e.g. as `arrival_sensor` of Roomcast) |
| `sensor.house_expected_absence` | Median remaining time with the house empty (hours); `unknown` with someone home |
| `datetime.house_expected_return` | Set by you (0.8.0): when the house will be occupied again. While the house is empty and the time lies ahead, every house sensor follows it, as a live, non-advisory return (`source: announced`, see [Holidays and the announced return](#holidays-and-the-announced-return)); it clears itself when someone arrives |

All house entities have the attributes `occupied`, `persons_home`,
`returning_persons`, `mode`, `advisory`, `away_probability` (the house distribution
of the persons away at the horizon, also with someone home), `co_arrival` (the learnt
share `ρ` of joint returns; only with two or more persons), `together` (lists of persons in the same car now) and
`candidates` (the binary sensor also `returning_names`). `candidates` is the list of away people with
probability ≥ 25%, sorted by ETA: `[{person, probability, eta, advisory}]` with
`probability` in **%** (like the sensors), `eta` in ISO 8601 (or `null`) and
`advisory` of that person's prediction. While an announced return is in force the
list also holds the announced return (`person: null`, `probability: 100`,
`source: announced`, whatever its distance) and keeps only the people in live mode who
are not on a habit-only trip (see
[Holidays and the announced return](#holidays-and-the-announced-return)).

`sensor.house_next_arrival` has its own attributes: `quantiles` (`q10` … `q90`, ISO
timestamps), `cdf` (`[minutes, P(first arrival within minutes)]` at 15, 30, 60, 90, 120,
180, 240, 360, 480, 720 and 1440 min), `quantile` (the one used), `source` (`habit`, or
`gps` when a position moved or truncated the distribution), `persons` (per person `q25`
and `q50`), `mode`, `advisory`. `sensor.house_expected_absence` has `q25` and `q75`
(hours), `absence_class` (`short` < 4 h, `day` 4–14 h, `long` > 14 h, judged on `q25`)
and `empty_since`.

How the distribution is built (per person, then the first of the persons away, see
step 4 of [How it works](#how-it-works)): up to 12 h away, the residual durations of past absences longer
than the current one, weighted like the habit prior; beyond 12 h, a daily return hazard
spread over the habitual arrival times of day (a trip keeps a far arrival instead of
dropping to nothing); a GPS approach moves the mass the evidence adds onto the
kinematic ETA; nobody can arrive before `distance / 90 km/h` (straight line), whatever
the horizon. The same 90 km/h bound now also drives the feasibility cap of the return
probability (it was 200 km/h).

---

## Event and services

**Event** `homeward_return_detected`, fired when a person switches to
"returning" (until 2.0 also as `home_return_predictor_return_detected`, the name
before 1.0, with the same data):

```yaml
person: person.alice
name: Alice
probability: 0.82
eta: "2026-10-12T18:40:00+02:00"
mode: live
advisory: false
```

Once per absence, on the rising edge; it is **re-armed** when the probability stays
below the threshold for 30 minutes in the same absence, so an early false alarm no
longer swallows the event of the real return. Automations that assumed exactly one
event per absence may now see two (or more) on such days.

**Services**

| Service | Effect |
|---|---|
| `homeward.retrain` | Rebuilds the model from history (people optional) |
| `homeward.reset` | Clears the learnt model for the given people |
| `homeward.export_diagnostics` | Writes the diagnostics of each entry to a JSON file in the configuration folder (no coordinates, no friendly names; the person entity ids stay, so if they contain a name, edit the file before sharing it) |
| `homeward.exclude_absences` | Leaves the absences of `person` that started in `[start, end)` out of the learning (hospital stay, guests using a tracker); they stay stored. An absence still in progress is not affected: call it again once the person is back |
| `homeward.include_absences` | Undoes an exclusion over the same range: scores, maturity and co-arrival share come back exactly as before |

---

## Blueprints

| File | Purpose |
|---|---|
| `blueprints/automation/homeward/vtherm_zone_preheat.yaml` | Chooses the VTherm preset of **one zone** (one automation per zone) |
| `blueprints/automation/homeward/presence_bridge.yaml` | Mirrors "someone is returning" (and optionally "someone is home") into an `input_boolean`, for tools that only accept an on/off entity |

**Import.** Use Settings → Automations → Blueprints → **Import blueprint** with these
URLs:

- `https://github.com/giogandola98/ha-homeward/blob/main/blueprints/automation/homeward/vtherm_zone_preheat.yaml`
- `https://github.com/giogandola98/ha-homeward/blob/main/blueprints/automation/homeward/presence_bridge.yaml`

[![Import VTherm zone preheat](https://my.home-assistant.io/badges/blueprint_import.svg)](https://my.home-assistant.io/redirect/blueprint_import/?blueprint_url=https://github.com/giogandola98/ha-homeward/blob/main/blueprints/automation/homeward/vtherm_zone_preheat.yaml)

Alternatively copy the YAML files to `<config>/blueprints/automation/homeward/`.
Then create one automation per zone.

### VTherm blueprint inputs

| Input | Default | Notes |
|---|---|---|
| VTherm thermostats | — | One or more `climate` entities of the zone |
| Zone type | `day` | `day`, `night`, `always` (always used, e.g. bathroom) |
| Zone schedule | — | `schedule` helper: when the zone is used. Empty = always |
| Zone occupancy sensor | — | `binary_sensor`: when on, with someone home, forces comfort |
| Bed / night switch | — | `input_boolean`/`switch`/`binary_sensor` |
| House return probability | `sensor.house_return_probability` | |
| House next return ETA | `sensor.house_next_return_eta` | |
| House "someone returning" sensor | `binary_sensor.house_someone_returning` | `mode`/`advisory` attributes |
| Someone-home source | `zone.home` | Zone state = number of people; also person/group/binary_sensor |
| Act on predictions only in live mode | **on** | See [Modes](#modes-learning-live-auto) |
| Fixed pre-heat minutes | 30 | |
| Pre-heat minutes sensor | — | When numeric it overrides the fixed value (e.g. `sensor.<zone>_preheat_minutes` from [Roomcast](https://github.com/giogandola98/ha-roomcast), or `sensor.<zone>_predicted_duration` from ha-preheat) |
| **Comfort preset** | `comfort` | Zone in use, bed (night zones), return very likely |
| **Medium-probability preset** | `eco` | Return with medium probability |
| **Absent preset** | `frost` | Nobody home and no likely return |
| **Unused-zone preset** | `eco` | Someone home but zone outside its schedule |
| **Night preset for day zones** | `eco` | Day zones with the bed switch on |
| High probability threshold | 70% | ≥ threshold → comfort preset |
| Medium probability threshold | 40% | ≥ threshold → medium-probability preset |
| Hysteresis | 5% | Prevents ping-pong between presets |
| Write decisions to the logbook | off | Useful to understand why a preset was chosen |
| Pre-heat-now sensor | — | `binary_sensor.<zone>_preheat_now` from Roomcast: when set it decides *when* to pre-heat (`on` → comfort if the schedule is active at its `arrival_at_latch`/`arrival`), probability/ETA/window are not used. See [below](#with-roomcast) |
| Expected absence sensor | — | `sensor.house_expected_absence`: with nobody home and `q25` below the threshold, the short-absence preset replaces the absent one |
| Short absence threshold | 12 h | |
| **Short-absence preset** | `eco` | Nobody home, back within the threshold |

All presets are chosen **per zone** from `frost`/`eco`/`comfort`/`boost`, or by typing
another VTherm preset name. If the chosen preset does not exist on a thermostat, that
thermostat is left untouched.

> **Why `frost` and not `away`?** In VTherm the `away` preset is hidden and **not
> selectable** when VTherm's presence feature is disabled (as it should be, see
> below). That is why absence uses `frost` by default.

The blueprint runs every 2 minutes, at HA startup and on every change of its input
entities. Its Jinja logic is identical to
`custom_components/homeward/hrp_core/preset_logic.py`, which is covered
by tests.

---

## Control hierarchy with VTherm

Golden rule: **only one "brain" changes a zone's presets.**

```
Homeward  →  who returns, when, how certain (sensors only)
          │
VTherm zone blueprint  →  the ONLY caller of climate.set_preset_mode
          │
Versatile Thermostat   →  preset temperatures, regulation, windows, safety
```

- **Disable VTherm's presence feature** (thermostat *Features* menu:
  `use_presence_feature` off) and also **motion**. If they stay enabled, VTherm
  changes temperatures based on presence on its own and the two logics contradict
  each other (and `away` would become the only way to handle absence).
- **Keep enabled** VTherm's window detection and safety, and power management if you
  use it: the blueprint respects them and does not touch the thermostat while they
  are active.
- The blueprint **never sets temperatures**. Changing the temperature manually in
  VTherm sets the preset to `none`: on the next run the blueprint restores the
  computed preset. For extended manual control, disable the zone's automation.
- When you enable the blueprint, disable any old automations that change presets of
  the same zones: two automations on the same zone will fight each other.

---

## Decision priority

For each thermostat in the zone, from highest to lowest:

| # | Condition | Result |
|---|---|---|
| 1 | VTherm protections: window open (without bypass), safety, power overload, `safety`/`power` preset, HVAC off, thermostat locked | **Touches nothing** |
| 2 | Bed switch on **and** someone home | Day zones → night preset; night/always zones → comfort |
| 3 | Someone home | Zone in use (occupancy on, no schedule, or schedule active now) → comfort; otherwise → unused-zone preset |
| 4 | Predicted return (if allowed by the mode) | If now ≥ ETA − pre-heat minutes (or the ETA has already passed) **and** the zone schedule is active at the ETA: p ≥ high → comfort, p ≥ medium → medium-probability preset, otherwise → absent preset |

Additional rules:

- With someone home, another person's return can only **raise** the preset, never
  lower it (order: absent/frost < eco < comfort < boost).
- With nobody home, rule 4 applies, or the absent preset.
- **Hysteresis**: if the current preset is comfort, it stays comfort while
  p ≥ high − 5; if it is eco (or higher), it stays at least eco while p ≥ medium − 5.
- **Each return is judged on its own**: the blueprint reads the `candidates`
  attribute of the house ETA sensor and applies rule 4 to each person with *their*
  probability, *their* ETA and the schedule at *their* ETA; the highest preset wins.
  The combined house probability is never paired with another person's ETA (e.g.
  Alice 30% at 17:00 and Bob 80% at 21:00: comfort from 20:30, not 86% at 17:00), and
  two unlikely returns do not add up.
- Without the `candidates` attribute (older integration) or with an empty list, the
  blueprint uses the house probability / house ETA pair.
- With someone home the house probability is 100%; the blueprint then uses the
  `away_probability` attribute if the integration provides it, otherwise it assumes
  100% when an ETA exists (i.e. someone is already returning).
- The schedule is evaluated from the current state and the `next_event` of the
  `schedule` helper: if it is off and turns on before the ETA, it is assumed to still
  be on at arrival (a fair approximation for horizons of a few hours).

---

## Multi-zone and night examples

Typical setup, one automation per zone:

| Zone | Type | Schedule | Other |
|---|---|---|---|
| Living room + kitchen | `day` | 07:00–23:00 | bed switch |
| Bedroom | `night` | 20:00–07:00 | bed switch |
| Bathroom | `always` | 06:00–08:00, 19:00–23:30 | — |
| Office | `day` | 08:30–18:00 weekdays | occupancy sensor |

**Return predicted at 23:30, house empty, pre-heat 30 min, p = 85%.**

- At 22:30 all zones are on `frost` (outside the pre-heat window).
- At 23:00 the **bedroom** switches to `comfort`: we are inside the window and its
  schedule (20–07) is active at 23:30.
- The **living room** stays on `frost`: its schedule ends at 23:00, so it will not be
  in use at arrival.
- The **bathroom** stays on `frost`: its schedule ends at 23:30, so it is no longer
  active at arrival time. If its schedule ran until midnight, it would switch to
  `comfort` at 23:00 like the bedroom.

**Same evening, but someone is already home.** Bedroom on comfort (schedule active),
living room on comfort until 23:00 and then on the "unused zone" preset (eco): the
23:30 return does not bring it back to comfort because the zone is not scheduled at
arrival.

**Bed.** When you turn on the bed switch with someone home: living room and office
switch to the night preset (eco), bedroom and bathroom to comfort, regardless of
schedules and returns. If everyone leaves and the bed switch is accidentally left on,
it is ignored.

---

## Thermal plugins: comparison and recommended setup

Homeward knows **when** someone arrives; it does not know **how long a
room takes to heat up**. For the pre-heat minutes you can use a fixed value or a
thermal plugin.

| Project | What it does | Compatibility with preset-based VTherm |
|---|---|---|
| [Roomcast](https://github.com/giogandola98/ha-roomcast) (companion integration) | Generic per-zone learnt RC thermal model (time constant, heating rate, dead time), trained on all history, with outdoor temperature / weather forecast. **Does not control anything**: sensors only. Per zone `sensor.<zone>_preheat_minutes`, `sensor.<zone>_model_maturity`, and with an arrival sensor (`sensor.house_next_arrival`, see [below](#with-roomcast)) `sensor.<zone>_preheat_start`, `binary_sensor.<zone>_preheat_now` | **Recommended**: use `sensor.<zone>_preheat_minutes` as the blueprint's pre-heat minutes sensor. Designed to pair with this integration, no second controller |
| [Ecronika/ha-preheat](https://github.com/Ecronika/ha-preheat) (v2.11.x) | Learns per-zone thermal mass, heat loss and dead time (Radiator/Floor/AC profiles). **Does not write setpoints**: it is driven by its own blueprint (comfort/eco). Per-zone entities `binary_sensor.<zone>_preheat_active`, `sensor.<zone>_next_preheat_start`, `sensor.<zone>_predicted_duration` (minutes); house `sensor.preheat_house_next_arrival`, `binary_sensor.preheat_house_incoming`. Requires a per-zone occupancy `binary_sensor`; `schedule_entity` and `global_presence` optional. Has its own arrival predictor | **Good** alternative source of minutes: use `sensor.<zone>_predicted_duration` in our blueprint. **Do not** run its control blueprint at the same time (one controller only). Our ETA cannot be injected as its target; `binary_sensor.house_someone_returning` can be passed as a presence hint via the *presence bridge* blueprint (inferred usage, not documented by ha-preheat) |
| [nic6911/ha-predictive-heating](https://github.com/nic6911/ha-predictive-heating) | Aimed at underfloor heating; writes setpoints with `climate.set_temperature` (an advisory mode exists); entities `sensor.*_recommended_setpoint`, `*_predicted_temperature`; no presence/occupancy/schedule/arrival inputs | **Not recommended** with radiators + VTherm: a manual temperature change sets the VTherm preset to `none` and conflicts with preset-based control |
| [silkyclouds/ha-smart-preheat](https://github.com/silkyclouds/ha-smart-preheat) | YAML package for a single room; physical formula `minutes = 60·ΔT·C / (P − UA·(T_target − T_out))` with hand-tuned C, UA, P; exposes `sensor.preheat_minutes_needed`; writes setpoints itself via `script.preheat_apply` | Only as a **source of minutes**, removing the control script |

**Recommended setup for radiators + thermostatic valves + VTherm**

1. **Homeward**: who returns, when, how certain.
2. **VTherm zone blueprint**: the only controller, presets only.
3. **Pre-heat minutes**: `sensor.<zone>_preheat_minutes` from
   [Roomcast](https://github.com/giogandola98/ha-roomcast)
   (learnt per zone); alternatively `sensor.<zone>_predicted_duration` from Ecronika
   ha-preheat (radiator profile) without its control blueprint; or, to start with, a
   fixed number (30–45 min for radiators).
4. **VTherm**: presence and motion **disabled**; windows and safety **enabled**.

### With Roomcast

The 90-minute return probability can give at most ~90 minutes of lead, while a
living room after a night setback may need 3–4 hours. The recommended chain:

1. Roomcast, per zone: `arrival_sensor` = `sensor.house_next_arrival` (the
   q25 of the first arrival, default; option `arrival_quantile`). Its
   `binary_sensor.<zone>_preheat_now` turns on at `arrival - lead` (lead at its own
   quantile, e.g. p80 of the warm-up time).
2. This blueprint, per zone: **Pre-heat-now sensor** = `binary_sensor.<zone>_preheat_now`
   (the probability/ETA rule is then skipped; the zone schedule is still checked at
   the arrival), **Expected absence sensor** = `sensor.house_expected_absence`
   (no deep setback for absences expected shorter than 12 h: below ~14 h a setback
   saves only 6–10 % of the holding cost).
3. Leave the new inputs empty to keep the previous behaviour.

Blueprints imported earlier do **not** update by themselves: re-import
`vtherm_zone_preheat.yaml` (Settings → Automations → Blueprints → ⋮ → Re-import) to see
the new inputs. Existing automations keep working unchanged.

---

## Automation examples

**Notify when someone is returning (live predictions only)**

```yaml
alias: Notify predicted return
triggers:
  - trigger: event
    event_type: homeward_return_detected
conditions:
  - condition: template
    value_template: "{{ not trigger.event.data.advisory }}"
actions:
  - action: notify.mobile_app_phone
    data:
      title: On the way
      message: >
        {{ trigger.event.data.name }} should arrive at
        {{ as_timestamp(trigger.event.data.eta) | timestamp_custom('%H:%M') }}
        ({{ (trigger.event.data.probability * 100) | round }}%).
```

**Use the sensor in learning mode as a simple notice**

```yaml
alias: Return notice (also while learning)
triggers:
  - trigger: state
    entity_id: binary_sensor.alice_returning
    to: "on"
actions:
  - action: persistent_notification.create
    data:
      title: >
        {{ 'Prediction (learning)' if state_attr('binary_sensor.alice_returning', 'advisory') else 'Return predicted' }}
      message: >
        Probability {{ (state_attr('binary_sensor.alice_returning', 'probability') * 100) | round }}%,
        reason: {{ state_attr('binary_sensor.alice_returning', 'reason') }}
```

---

## The first days of learning

What to look at in `sensor.<p>_model_maturity` and the other sensors:

- **`episodes`**: number of absences used. After the history import it should already
  be > 0; if it is 0, check that the person has recorder history and that the home
  zone is correct.
- **`scored_absences`, `hits`, `false_alarms`**: what the maturity is computed on.
  After the history import the absences already found in the recorder are scored, so
  maturity is defined from the first day.
- **`brier_score` vs `baseline_brier_score`**: the first should be below the second
  (`brier_skill` > 0: the habits add information over "how long absences last").
- **`sensor.<p>_return_reason`**: explains the estimate compactly, e.g.
  `left 06:10 (morning); approaching 45 km/h, 12.3 km; habit P 0.42, GPS LR 4.0, P 0.74`.
  It is the quickest way to understand odd predictions.
- In the blueprint, temporarily enable **"Write decisions to the logbook"** to see why
  each zone picked a given preset.

With regular habits it usually takes 2–3 weeks to reach live; with variable shifts
(e.g. one person has fixed hours, the other works rotating shifts) it takes longer for
the shift worker. You can force `live` from the select if you trust it earlier.

---

## Running the evaluation on your own data

`scripts/evaluate.py` replays your own stored absences the way the integration learns
them (each absence predicted every 10 minutes from the absences that ended before it)
and prints the scores of Homeward's habit model next to simple baselines. It needs no
Home Assistant and no token, and your data stays on your machine.

1. Copy the store file `<config>/.storage/homeward.<entry id>` (the entry
   id is in the URL of the integration's page) to a computer with Python 3.13.
2. Download this repository (no installation needed; standard library only).
3. Run, with your time zone:

```bash
python scripts/evaluate.py --storage homeward.<entry id> --tz Europe/Rome
python scripts/evaluate.py --storage homeward.<entry id> --tz Europe/Rome --reliability
```

Options: `--horizon` and `--threshold` (your option values, default 90 and 0.6),
`--trip-hours` (default 36), `--warmup` (absences learnt before scoring starts, default
15). The report shows, per person, the Brier score and log loss, the alarm metrics
(hits, false alarms, coverage, lead) and, with `--reliability`, the predicted against
observed table. If you report a problem, the printed tables are aggregates and can be
shared; do not attach the store file itself.

---

## For developers: simulation and tests

The model core (`custom_components/homeward/hrp_core/`) is pure Python,
with no Home Assistant imports.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements_test.txt
.venv/bin/python scripts/simulate.py          # months of synthetic data, accuracy/maturity curve
.venv/bin/python -m pytest                    # all tests
.venv/bin/python -m pytest tests/model -q     # model and preset_logic only (no HA)
.venv/bin/python -m pytest tests/blueprint -q # VTherm blueprint run in a test HA
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python scripts/check_translations.py   # key parity of the four languages, icons
.venv/bin/python scripts/evaluate.py --scenario all --check baseline thresholds  # CI gate
```

The acceptance criteria the gate enforces, and those covered by tests, are listed in
[docs/DESIGN.md](docs/DESIGN.md#15-validation).

- `tests/model/test_preset_logic.py`: truth table of the preset logic (day/night/always
  zones, schedule evaluated at the ETA, bed, priorities, never downgrade, hysteresis
  without ping-pong, occupancy, protections).
- `tests/blueprint/`: loads the YAML blueprint, runs it in a test Home Assistant with
  fake states and checks the requested presets, to guarantee that the Jinja matches
  `preset_logic.py`.

### House-metric and GPS scripts (`scripts/replay/`)

Decision-oriented evaluation (`hrp_core/house_metric.py`): for every period with the
house empty, a policy "preheat when ..." is scored with a simple room model (default
0.55 K/h warm-up, 50 h cooling time constant, 12 K setback): degrees missing at the
arrival and hours heated before they were useful, against never-setback, fixed-schedule
and oracle baselines. Real data are passed as arguments (Home Assistant REST exports)
and never stored in the repository.

```bash
# recorded predictor outputs (GET /api/history/period/... with person.* and *_return_probability)
.venv/bin/python scripts/replay/house_eval.py --history history.json --threshold 0.4 0.68 -v
# GPS approach signal with / without the sparse-reporting fallback
.venv/bin/python scripts/replay/replay_gps.py --states states.json --history history.json \
    --start 2026-01-01T18:00:00+01:00 --end 2026-01-01T19:00:00+01:00
# house metric of "now >= q25 - L" with models rebuilt from a real presence history
.venv/bin/python scripts/replay/arrival_eval.py --states states.json --history history.json
# minutes from the start of the drive home to the first approach class (synthetic)
.venv/bin/python scripts/replay/approach_latency.py --days 60
```

`hrp_core/synthetic.py` also generates iPhone-like GPS (`iphone_fixes`), trips of
several days (`trip`), couples with shared outings (`couple`), drive-bys near home and a
known zone (`zone_passby`) and stays in a known zone (`workplace_zone`).

---

## Known limitations

- Without GPS the model uses habits only (the reason shows `gps: none`) and a repair
  issue says so (dismissible); see [Households without GPS](#households-without-gps).
  A home zone without coordinates raises a repair issue too.
- While an announced return is in force the house distribution, ETA and next arrival
  follow the announcement only. Someone coming home earlier than announced is seen in
  `candidates` only if they are in live mode and not on a trip predicted from habits
  only (for example, approaching with GPS); otherwise they are seen when they arrive
  (their own entities still show their prediction).
- The first returns after a radical change of habits (new job, new hours) are poorly
  predicted: the short-memory experts take over within a few weeks, and the ensemble
  lags them a little (in the synthetic "return time moves 2.5 h" scenario, weeks 7–12
  after the change score a Brier about 4 % worse than the frozen 0.4 habit model, within
  the gate's 25 % allowance).
- The house probability means "someone returns"; with several people away the ETA is
  the median of the first arrival, which mixes independent and joint returns by the
  learnt share. A household that changes from separate to joint returns needs a few
  dozen arrivals to move the share.
- Zone schedules are read with the approximation described above (a block starting
  before the ETA is assumed to still be active at arrival).
- Conditions on optional entities (schedule, bed, occupancy) are picked up
  immediately on on/off changes; everything else within 2 minutes at most.
- Guests and untracked people are invisible to the model: use the "someone home"
  source (e.g. an `input_boolean` or a group) to include them.
- Architecture: the Home Assistant code talks to one `hrp_core.model.PersonModel` per
  person (`load_history`, `observe_transition`, `predict`, `observe_gps`,
  `observe_landmark`, `resolve`, `to_dict`/`from_dict`); `hrp_core` is pure Python
  with no Home Assistant import. The habit side is the nine experts and their
  ensemble (`experts.py`, `habit.py`, `ensemble.py`) on the arrival distribution of
  `survival.py`; the GPS side is `evidence.py` and `gps_calibration.py`. Every
  prediction carries its distribution, from which the entities read the probability,
  the ETA and the house arrival.

---

## Release notes

- [1.0.0](docs/release-1.0.0.md): the new name and domain, `homeward`; the import of a
  Home Return Predictor setup
- [0.10.0](docs/release-0.10.0.md): the announced return acts while learning and
  beyond the horizon, `sensor.<p>_arrival`, a repair issue for unreadable stored data,
  diagnostics (reliability table, migration log), documentation
- [0.9.0](docs/release-0.9.0.md): one sub-entry per person, options in two sections,
  reconfigure, one entry per home zone (**take a backup first**)
- [0.8.0](docs/release-0.8.0.md): day-type calendars and workday sensors, the on-trip
  sensor, the announced return, `exclude_absences` / `include_absences`
- [0.7.0](docs/release-0.7.0.md): GPS calibration per cell, the house distribution,
  repair issues
- [0.6.0](docs/release-0.6.0.md): one distribution per person, the expert ensemble
- [0.5.0](docs/release-0.5.0.md): episode store, maturity from the stored absences
  (migration from 0.4.x)

---

## Contributing

Contributions of every size are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), ask questions or share ideas in [GitHub Discussions](https://github.com/giogandola98/ha-homeward/discussions), and please read the [Code of Conduct](CODE_OF_CONDUCT.md) and the [AI policy](AI_POLICY.md).
