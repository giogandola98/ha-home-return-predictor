# Home Return Predictor 0.5.0 — release notes

0.5.0 moves the learning state onto an **episode store**: every absence is stored once,
compactly, and maturity is computed from those absences. Entities, entity ids, unique
ids, options, services and blueprints are unchanged. The return probability uses the
same model as 0.4.1 (habit prior × calibrated GPS evidence); it is computed from the
stored absences, so after the first-start import (below) and while the GPS counts are
re-learnt it can differ slightly from what 0.4.1 would show.

## What changes for you

### Maturity has a new meaning (it may differ after the upgrade)

`sensor.<p>_model_maturity` no longer comes from a log of the predictions the model
made while Home Assistant was running. Each absence that ends is **replayed**: the habit
model, given only the absences that had ended before, predicts the return every 10
minutes after the departure. The signal is "on" while `p ≥` the return threshold (it
goes off 5 points below). An absence is a *hit* when an "on" run reaches into the
horizon before the arrival. Every "on" run that ends before that window is one *false
alarm*, and a hit whose run started at least two horizons before the arrival costs one
more (at most one such charge per absence). Maturity is the 20th percentile of
Beta(1 + hits, 3 + false alarms) over the last 60 scorable absences. The replay scores
routine absences only: trips and holidays are left out of it (no holiday flag), and the
probabilities actually shown live replace the replay where they were recorded.

Consequences:

- after the upgrade **maturity is recomputed from the stored absences**, so it may be
  higher or lower than the value 0.4.1 showed, and in `auto` mode a person can switch
  between `learning` and `live` at the first update. Select `learning` (or `live`)
  explicitly before upgrading if you do not want that;
- maturity is defined from the first start for anyone with stored or recorded absences:
  they are scored by the replay right away (0.4.1 started its log-based maturity at 0);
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
migrating, the original file is copied to

```
<config>/.storage/home_return_predictor.<entry id>.v1.bak
```

(a later upgrade writes `.v1.bak.2`, `.v1.bak.3`, …: a backup is never overwritten).
If the backup cannot be written, an **error** is logged: the upgrade still runs, but
rolling back is then not possible.

The migration itself is exact: absences, trips and their timestamps are carried over
unchanged, and the absence in progress (if any) goes on. Then, at the first start, the
absences found in the recorder (last 120 days) are imported again and take precedence
over the migrated copies, so their times may shift by a few minutes; a recorder
absence that overlaps a migrated one replaces it, so nothing is counted twice. Both
sides time a presence change the same way (`last_changed` when the state changed,
`last_updated` for coordinate-only zone changes).

## Rolling back to 0.4.1

0.4.1 refuses to read a 0.5.0 store (major version 2), so restore the backup:

1. Stop Home Assistant.
2. Copy the **newest** backup (`.v1.bak`, or the highest `.v1.bak.<n>`) over
   `<config>/.storage/home_return_predictor.<entry id>` (keep the backup file).
3. Install 0.4.1 (HACS → Redownload → 0.4.1, or copy the 0.4.1 files) and start
   Home Assistant.

The learning between the upgrade and the rollback is lost (0.4.1 restarts from the
state it had when you upgraded).

**Rolling back twice.** Each upgrade writes its own numbered backup and never
overwrites an older one, so after upgrade → rollback → upgrade the newest backup
(`.v1.bak.2`) holds your 0.4.1 state from just before the second upgrade. If you
prefer to keep a single file, copy the first backup away (and delete it) before
rolling back twice: the next upgrade then writes a plain `.v1.bak` again.
