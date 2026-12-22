# Home Return Predictor 0.5.0 — release notes

0.5.0 moves the learning state onto an **episode store**: every absence is stored once,
compactly, and maturity is computed from those absences. Entities, entity ids, unique
ids, options, services and blueprints are unchanged. The return probability is
computed exactly as in 0.4.1 (habit prior × calibrated GPS evidence).

## What changes for you

### Maturity has a new meaning (it may differ after the upgrade)

`sensor.<p>_model_maturity` no longer comes from a log of the predictions the model
made while Home Assistant was running. Each absence that ends is **replayed**: the habit
model, given only the absences that had ended before, predicts the return every 10
minutes after the departure. An absence is a *hit* when the signal (`p ≥` the return
threshold) came on within the horizon before the arrival, and it counts at most one
*false alarm* if the signal came on earlier and went off again. Maturity is the 20th
percentile of Beta(1 + hits, 3 + false alarms) over the last 60 scorable absences.

Consequences:

- after the upgrade **maturity is recomputed from the stored absences**, so it may be
  higher or lower than the value 0.4.1 showed, and in `auto` mode a person can switch
  between `learning` and `live` at the first update. Select `learning` (or `live`)
  explicitly before upgrading if you do not want that;
- people with a recorder history are scored from the first day (0.4.1 started from 0);
- a holiday, a period ill at home, a tracker outage or a restart of Home Assistant no
  longer moves maturity: nothing is scored twice and gaps add nothing;
- new attributes `coverage`, `hits`, `false_alarms`, `scored_absences`,
  `observed_days`, `median_lead_minutes`, `brier_skill`. The 0.4.1 names stay and are
  mapped onto the same window (`return_recall` = coverage, `effective_episodes` =
  scored absences, `resolved_predictions` = scored landmarks,
  `false_alarms_per_return` = false alarms / hits; `brier_score`,
  `baseline_brier_score`, `brier_skill_score` are per landmark);
- removed attributes: `candidate_brier`, `challenger_enabled`, `numpy_available`,
  `sklearn_available` (the challenger was retired in 0.4).

### The prediction log restarts, and so do the GPS calibration counts

- The 0.4.1 **prediction log is not migrated**: it is replaced by the replay above,
  which needs only the absences. Diagnostics show the last 60 score records instead.
- The **GPS calibration counts** (how often an approach, a still fix, … was followed
  by a return within the horizon) are **not carried over** either: they were counted
  on the 0.4.1 log entries. On the first start after the upgrade they are learnt
  again automatically from the GPS positions in the recorder (the same import a new
  installation runs, in the background, nothing to do), and then from every new
  absence. If the recorder keeps little GPS history, the GPS evidence weighs less for
  the first weeks and the probability leans more on the habits. The counts are saved
  in the store (`gps` block) and survive restarts as before.

### Fewer, smaller writes

The store file is written on transitions, when an absence closes, on option changes
and every 30 minutes while somebody is away (to keep the probabilities shown during
the absence across a restart) — at most a few dozen writes a day, instead of up to
144 of a file of about a megabyte. A person with 2000 stored absences takes about
120 KB.

## Upgrading

Nothing to do: on the first start the store (schema 1) is migrated to schema 3. Before
migrating, the original file is copied **once** to

```
<config>/.storage/home_return_predictor.<entry id>.v1.bak
```

Absences, trips and their timestamps are kept exactly; the absence in progress (if
any) goes on.

## Rolling back to 0.4.1

0.4.1 refuses to read a 0.5.0 store (major version 2), so restore the backup:

1. Stop Home Assistant.
2. Copy `<config>/.storage/home_return_predictor.<entry id>.v1.bak` over
   `<config>/.storage/home_return_predictor.<entry id>` (keep the `.v1.bak` file).
3. Install 0.4.1 (HACS → Redownload → 0.4.1, or copy the 0.4.1 files) and start
   Home Assistant.

The learning between the upgrade and the rollback is lost (0.4.1 restarts from the
state it had when you upgraded).

**Copy the first backup away before rolling back twice.** A later upgrade never
overwrites an existing `.v1.bak`: it keeps the first one and does not back up the
newer file. If you upgrade, roll back, use 0.4.1 for a while and upgrade again, the
`.v1.bak` on disk is still the one from the first upgrade. Before the second upgrade,
move the old `.v1.bak` somewhere else (or delete it) so that the second upgrade backs up
your current 0.4.1 state.
