# Homeward 0.7.0 — release notes

0.7.0 completes the GPS and house part of the redesign. The GPS evidence is calibrated
per **cell** (8 instead of 14 classes) on the habit probability it corrects, and the
house gets **one distribution** of its first arrival that knows whether the household
comes back together. Missing inputs (a person without a GPS tracker, a home zone
without coordinates) now show up as **repair issues**. Entity ids, unique ids, options,
services and blueprints are unchanged; the store keeps its format (schema 3), so the
upgrade needs nothing and going back to 0.6.0 or 0.5.0 is a reinstall.

## What changes for you

### GPS: 8 calibrated cells instead of 14 likelihood ratios

The GPS evidence is classified into 8 cells: the motion (`approach`, `still`,
`receding`, `silent`) × the band (`near`, within 15 km of home, or `far`). The speed
sub-classes are gone: the speed already enters through the GPS ETA. Each cell learns
one number, the intercept `b` of a logistic model that takes the habit probability as
its offset: `P(home within the horizon) = σ(logit(habits at the horizon) + b)`. The
start value of `b` is the log of the old default likelihood ratio, and one observation
moves it by at most 0.3, so a single drive past home cannot flip a cell.

What you may notice:

- **The evidence names changed** (14 → 8). `parts.evidence` of the reason sensor and
  the diagnostics use the cell names:

  | 0.6.0 (14) | 0.7.0 (8) |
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

### The house: one distribution, joint returns, same car

The house numbers are read from **one distribution**, the first arrival of the
persons away:

`F = (1 − ρ) · (1 − Π(1 − F_i)) + ρ · max F_i`

- `1 − Π(1 − F_i)` is the first of independent returns (0.6.0 used only this), `max F_i`
  the return of people who always come back together;
- `ρ` is learnt: each time someone comes home to an empty house, Homeward notes
  whether a second person arrived within 5 minutes; `ρ = (joint + 1) / (total + 3)`. On
  the first start of 0.7.0 it is counted once from the stored absences (in the
  background), then it keeps learning at every arrival. A live arrival of two people
  who were in the same car in the 10 minutes before is not counted (the co-location
  handles it); the stored absences keep no positions, so the first count includes
  them: a prior that the live counting refines. A presence flap of the first person
  home within the 5 minutes is the same arrival;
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
also the CI gate). The habit side is unchanged from 0.6.0 (A1–A5: same values; the gate is about 2.5 minutes longer for A12). The
house is new (A12, the couple scenario, both partners replayed as one house, 10-minute
landmarks of every empty period):

| q25 coverage of the house's first arrival (target 0.25) | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| independent persons (0.6.0) | 0.090 | 0.092 | 0.078 |
| 0.7.0 (learnt `ρ`, same car) | 0.112 | 0.115 | 0.100 |
| each partner's own q25, same steps | 0.134 | 0.150 | 0.125 |

The house aggregation moves the coverage towards 0.25 and stays within 0.08 of the
coverage of its inputs. The absolute 0.25 is not reached on the synthetic schedules:
their returns are more regular than the habit kernels assume, so each person's own
q25 is early (the same effect the reliability check A5 allows for). On real data the
persons' own coverage was 0.24 (0.6.0 replay).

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
