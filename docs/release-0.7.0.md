# Homeward 0.7.0 — release notes

0.7.0 completes the GPS and house part of the redesign. The GPS evidence is calibrated
per **cell** (8 instead of 14 classes) on the habit probability it corrects, and the
house gets **one distribution** of its first arrival that knows whether the household
comes back together. Missing inputs (a person without a GPS tracker, a home zone
without coordinates) now show up as **repair issues**. Entity ids, unique ids, options,
services and blueprints are unchanged; the store keeps its format (schema 3), so the
upgrade needs nothing and going back to 0.6.0 or 0.5.0 is a reinstall.

**Coming from 0.5.0?** 0.6.0 was never published: read
[Coming from 0.5.0](#coming-from-050) first, then the rest of these notes.

## What changes for you

### GPS: 8 calibrated cells instead of 14 likelihood ratios

The GPS evidence is classified into 8 cells: the motion (`approach`, `still`,
`receding`, `silent`) × the band (`near`, within 15 km of home, or `far`). The speed
sub-classes are gone: the speed already enters through the GPS ETA. Each cell learns
one number, the intercept `b` of a logistic model that takes the habit probability as
its offset: `P(home within the horizon) = σ(logit(habits at the horizon) + b)`. The
start value of `b` is the log of the old default likelihood ratio, and one observation
moves a moving or approach cell by at most 0.3, so a single drive past home cannot flip
it. The two `silent` cells (no position change to read) start from a guess and learn
faster: one observation moves them by up to about 1, so a phone that is silent at work
every day corrects their default within a few days.

What you may notice:

- **The evidence names changed** (14 → 8). `parts.evidence` of the reason sensor and
  the diagnostics use the cell names:

  | 0.5.0 and 0.6.0 (14) | 0.7.0 (8) |
  |---|---|
  | `approach_slow`, `approach`, `approach_fast` | `approach_far` |
  | `approach_slow_near`, `approach_near`, `approach_fast_near` | `approach_near` |
  | `still` / `still_near` | `still_far` / `still_near` |
  | `away_fast`, `away` | `receding_far` |
  | `away_fast_near`, `away_near` | `receding_near` |
  | `silent` / `silent_near` | `silent_far` / `silent_near` |

  A template that compares `parts.evidence` with an old name needs updating.
  `parts.lr` (and "GPS LR" in the reason text) is now `exp(b)`, the cell's odds
  factor, so it keeps its meaning.
- A GPS observation is settled **when the absence ends** (at the confirmed arrival)
  instead of while the person is still away, and it is **dropped** when the absence
  turns out to be a trip (longer than the trip clock, 36 h): a holiday drive is not
  routine evidence. Nothing is observed while home is out of reach within the horizon
  at 90 km/h.
- The calibration starts again from the default values and is **learnt from the
  recorder** at the first start (the 0.6.0 counts cannot be converted): up to 120 days
  of fixes, in the background.
- New: `parts.gps` of the reason sensor is the motion of the cell, or `none` when the
  person has no position at all (router-based presence: habits only); the reason text
  then ends with `gps: none`.
- The diagnostics show, per cell, the intercept `b`, its odds factor and how many
  observations it keeps.
- On an off-schedule day (a public holiday, an unusual outing) the habits give low
  odds and an approach cell multiplies them (about ×8 near home), so the probability
  of an approach home can stay below the threshold; the distribution and its ETA
  still take the GPS into account.

### The house: one distribution, joint returns, same car

The house numbers are read from **one distribution**, the first arrival of the
persons away:

`F = (1 − ρ) · (1 − Π(1 − F_i)) + ρ · max F_i`

- `1 − Π(1 − F_i)` is the first of independent returns (0.6.0 used only this), `max F_i`
  the return of people who always come back together;
- `ρ` is learnt from the **recorded absences**: each time an absence ends with
  everybody else away, Homeward notes whether another absence ended within 5 minutes;
  `ρ = (joint + 1) / (total + 3)`. Only confirmed absences count, as in the stored
  history: a zone-edge flap or a drive-by of a minute is no absence, so it teaches
  nothing. An arrival is counted once everybody's absences around it have ended (an
  absence still open delays it). On the first start of 0.7.0 the stored absences are
  counted once (in the background); then the same rule runs live. An arrival of two
  people who left within 5 minutes of each other, or (live only) were in the same car
  in the 10 minutes before, is not counted; the stored absences keep no positions, so
  the first count uses the departures only: a prior that the live counting refines;
- with three or more people, one `ρ` for the household is an approximation; removing
  a person keeps the counts;
- two people whose latest positions are within **300 m** of each other while both
  move are in the same car: they count as one person until they part.

What changes in the entities:

- `sensor.house_return_probability` is this distribution at the horizon (with nobody
  home). With several people away it is lower than 0.6.0's when the household tends
  to come back together, and equal to it when nobody does.
- `sensor.house_next_return_eta` is the **median** of this distribution (0.6.0: the
  earliest of the persons' medians). It is still shown only when the house probability
  within the horizon is at least 25 %. `eta_person` is the person most likely home by
  then.
- `sensor.house_next_arrival` and `sensor.house_expected_absence` read the same
  distribution (quantile, median, q25/q75).
- The `away_probability` attribute is the same distribution at the horizon, also with
  someone home.
- New attributes on the house entities: `co_arrival` (the share `ρ`, with two or more
  persons) and `together`
  (lists of persons in the same car now). The diagnostics show the counts behind `ρ`.

Coordinates are used **in memory only**: they are never stored, logged or included in
the diagnostics.

### Repair issues for missing inputs

Settings → Repairs shows a warning (one per problem, dismissible) when:

- a person has **no tracker that reports coordinates** (no tracker at all, or only a
  router/Bluetooth one): the person is predicted from habits alone and may never reach
  `live` in `auto`;
- the **home zone** does not exist or has no coordinates.

The warning disappears by itself when the problem is fixed, when the person is removed
from Homeward, or when the integration is disabled or removed. It survives a restart
(a tracker not reporting yet keeps it) and a dismissed warning stays dismissed. A tracker that is unavailable at
start-up does not raise it.

### Numbers

`python scripts/evaluate.py --scenario all --check baseline thresholds` (seeds 1–3,
also the CI gate). The habit side is unchanged from 0.6.0 (A1–A5: same values; the gate is about 3 minutes longer for A12). The
house is new (A12, the couple scenario, both partners replayed as one house, 10-minute
landmarks of every empty period):

| A12 (couple scenario) | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| learnt `ρ` | 0.090 | 0.102 | 0.112 |
| true co-arrival rate (independent trips, the other within 5 min) | 0.081 | 0.105 | 0.105 |
| q25 coverage: independent (0.6.0) / 0.7.0 / persons (informative) | 0.090 / 0.097 / 0.134 | 0.092 / 0.099 / 0.150 | 0.078 / 0.083 / 0.125 |

Brier of the house probability within the horizon, pooled over 16 858 steps: 0.0458
with the learnt `ρ`, 0.0463 with `ρ = 0` (0.6.0's independence), 0.0476 with `ρ = 1`.
The gate requires the learnt `ρ` within 0.05 of the true rate on every seed (a fixed
`ρ = 0` or `ρ = 1` fails it) and its pooled Brier no worse than the better extreme, with
no margin.

Without the departure rule the learnt `ρ` was 0.37–0.43: the synthetic phones report
every few minutes, so the GPS co-location sees only about a third of the trips made
together, and the rest taught `ρ`. The q25 coverage stays below 0.25 because each
person's own q25 is early on the synthetic schedules (the effect A5 allows for).

## Coming from 0.5.0

0.6.0 was not released on its own, so 0.7.0 brings both steps at once. Read the
[0.6.0 release notes](release-0.6.0.md) for the habit side (one distribution behind
every number, nine experts with learnt weights, changed attribute values and new
maturity attributes). The upgrade from 0.5.0 needs nothing either: same store
(schema 3), no migration, no file to keep.

On the first start the integration starts at once, with the stored absences and equal
expert weights; then, in the background and once per person (rough CPU on a desktop
CPU, a few times longer on a Raspberry Pi):

| job | when | rough CPU |
|---|---|---|
| expert weights warmed over the last 60 stored absences, habit side of the maturity window replayed (0.6.0) | every person | under a minute per person at 2000 stored absences |
| GPS cells learnt from the recorder's fixes (0.7.0) | persons with fixes in the recorder | a few seconds per person per 120 days of an iPhone-like tracker; proportionally more for a tracker that reports every minute |
| co-arrival share counted from the stored absences (0.7.0) | two or more persons | well under a second |

The jobs work on copies: the entities keep updating meanwhile, and a job whose inputs
changed while it ran (an absence ended) runs once more.

## Upgrading

Nothing to do. On the first start, in the background after the integration has
started:

1. the GPS cells are learnt from the recorder's fixes (like a first install);
2. the co-arrival share is counted from the stored absences of all the persons;
3. from then on both learn live.

## Going back to 0.6.0 or 0.5.0

Both read a 0.7.0 store: install the older release (HACS → Redownload, or copy its
files) and restart Home Assistant. No file to restore.

- They ignore the house block (`house`, the co-arrival counts) and drop it on their
  first save; the episodes, the scores and the ensemble weights (0.6.0) are kept.
- They skip the 0.7.0 GPS rows and start their likelihood ratios from the defaults
  (the cells are dropped on save).
- Upgrading again re-learns the cells from the recorder and counts the co-arrival
  share again from the stored absences.
- After going back, run `home_return_predictor.retrain` once: the older release then
  rebuilds its own state from the recorder instead of starting from defaults.
