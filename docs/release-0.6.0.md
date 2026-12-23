# Homeward 0.6.0 — release notes

0.6.0 replaces the habit model. Instead of one kernel estimate of "back within the
horizon", Homeward now learns **one distribution of the arrival time** per person and
reads every number it publishes from it. Entities, entity ids, unique ids, options,
services and blueprints are unchanged. The store keeps its format (schema 3), so the
upgrade needs nothing and going back to 0.5.0 is a reinstall.

## What changes for you

### One distribution behind every number

- `sensor.<p>_return_probability` is the distribution's value at the horizon: the
  chance of being home within 90 minutes (or your horizon).
- The ETA (`sensor.<p>_return_eta`, `sensor.house_next_return_eta`) is its **median**.
  In 0.5.0 it was an average of the habit ETA and the GPS ETA; now it is the time by
  which the person is home with 50 % probability, GPS included.
- `sensor.house_next_arrival` is the configured quantile (default q25) of the house's
  first arrival, combined from the persons' distributions as before.

So the three always agree: a probability of 0.7 at 90 minutes comes with a median
before 90 minutes.

### New habit model: nine experts and a learnt ensemble

The habits are now nine "experts", each reading the stored absences differently: by
**departure time** (good for errands and shift work), by **clock time** (good for
workdays), weekday-aware or not, with a **long** memory or a **short** one (half-life
of 30 observed days), and one by duration only. Their weights start equal and are
learnt: when a routine absence ends, each expert is scored on what it would have said
every 10 minutes of it, and the weights move towards the ones that were right. On the
synthetic scenarios this is 7 % better than 0.5.0 on the pooled Brier score and better
on 17 of the 20 scenarios; the other three (a retiree at home most of the time, and the
two sudden changes of hours below) stay within the per-scenario tolerance (2 %, or
0.002 on near-perfect scores). On a private replay of real households it is 10 %
better, and much better calibrated.

What you may notice:

- after the upgrade the **weights start equal**, whatever the history: they learn
  from the next absences (a few weeks to settle). The habits themselves use the whole
  stored history from the first minute;
- the **maturity is recomputed** once at the first start: the habit side of the last 60
  scored absences is replayed with the new model (the probabilities shown live are
  kept). It can move by a few points, and in `auto` mode a person can switch between
  `learning` and `live` at the first update. Select `learning` (or `live`) explicitly
  before upgrading if you do not want that;
- the **half-life option no longer changes the habits**: it is kept (and still shown)
  so nothing breaks, but the model now has its own two memories and picks between them.
  The memory counts observed days, so a holiday or a period away does not age it;
- a person **without history** now gets a defined distribution (a default daily
  return chance) instead of no arrival at all;
- a person far away is **never** shown home sooner than the straight-line distance at
  90 km/h allows: the probability is then exactly 0 % (0.5.0 showed 1 %).

### The GPS part is unchanged

The GPS evidence and its self-calibrating likelihood ratios are the same as in 0.5.0
(they are kept across the upgrade). What changes is where they apply: the evidence
sets the chance of being home within the horizon, and while the person is driving
home that chance sits around the GPS ETA, so the ETA follows the drive.

### Changed attribute values (update templates that use them)

These attributes keep their names but take new values. A template, automation or
dashboard card that compares them with the old values needs updating:

- `active_model` is `ensemble` instead of `kernel_bayes`, on the return sensors, the
  `returning` binary sensor and the maturity sensor;
- `parts.eta_source` (reason sensor) is `habit` or `gps` (`gps` when the position moved
  the ETA or bounded it by the travel time, the same rule as the house `source`); 0.5.0
  used `habit`, `position` and `fused`;
- `parts.probability_bayes` is `null` when there is no GPS evidence (no likelihood
  ratio applied); 0.5.0 always gave a number;
- `parts.leading_expert` is new: the habit expert with the largest weight (for
  example `departure_aware_short`).

The reason text changed too ("habit P …, GPS LR …, P …"; the GPS ratio only when
there is GPS evidence).

### New maturity attributes

`sensor.<p>_model_maturity` gains:

- `served_brier_skill`: the Brier skill of the probabilities actually shown (habits +
  GPS) against the duration-only baseline, over the absences where they were recorded;
- `arrival_q25_coverage`: the share of the 10-minute landmarks whose arrival came
  earlier than the q25 shown at that moment. About 0.25 means the arrival times are
  calibrated. It fills in as new absences end.

The diagnostics download also shows the ensemble weights and, for the last
prediction, a few quantiles of its distribution.

### Numbers (synthetic scenarios, habits only, prequential replay)

`python scripts/evaluate.py --scenario all --check thresholds` reproduces them (seeds
1–3 pooled; it is also the CI gate):

| Brier score (lower is better) | 0.5.0 (v0.4 prior) | 0.6.0 |
|---|---|---|
| all 20 scenarios pooled | 0.0501 | 0.0468 (−7 %) |
| office worker | 0.0364 | 0.0328 |
| rotating shifts | 0.0524 | 0.0451 |
| sparse (2 absences a week) | 0.2000 | 0.1878 |
| no pattern at all ("unpredictable") | 0.2535 | 0.2454 |
| departure and return move +3 h | 0.0412 | 0.0421 (+2 %) |
| return time moves +2.5 h, whole scenario | 0.0541 | 0.0559 (+3 %) |
| same, weeks 7–12 after the change | 0.0361 | 0.0375 |

The one weak spot: after a sudden change of hours the ensemble needs a few weeks to
move its weight to the short-memory experts, a little longer than 0.5.0 needed.

## Upgrading

Nothing to do. On the first start:

1. the stored absences are read as they are (same store, schema 3);
2. the habit side of the maturity window is replayed with the new model, once, in
   the background after the integration has started: about 15 s per person with
   2000 stored absences on a desktop CPU, a few times longer on a Raspberry Pi. The
   entities show the stored maturity meanwhile, and the person's updates wait for
   the replay;
3. the ensemble starts at equal weights and learns from the next absences.

## Going back to 0.5.0

0.5.0 reads a 0.6.0 store: install 0.5.0 (HACS → Redownload → 0.5.0, or copy the
0.5.0 files) and restart Home Assistant. No file to restore.

- 0.5.0 ignores the new blocks (the ensemble weights, the q25 counts) and replays its
  own habit side of the maturity window on the first start, so maturity moves back to
  the 0.5.0 value.
- When 0.5.0 saves, the ensemble weights are dropped: upgrading again starts them at
  equal shares (the episodes, the GPS counts and the scores are kept either way).
