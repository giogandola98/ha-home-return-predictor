# Homeward 0.10.0 — release notes

0.10.0 completes the diagnostics and the documentation. The model, the stored data
(schema 3) and the configuration entry (version 2) are unchanged: nothing is migrated
and nothing learnt is touched. Predictions are the same as in 0.9.0.

## What changes for you

### Diagnostics

The diagnostics (the entry's ⋮ menu → *Download diagnostics*, or the
`export_diagnostics` service) now also contain, per person:

- the **reliability table** of the score window: the scored 10-minute landmarks in 7
  probability bins, with the mean predicted probability and the share that really
  returned within the horizon, for the probabilities shown (`served`) and for the
  habits alone (`habit`);
- the **day types**: the stored absences by work and rest day, the day type of the
  absence in progress, and whether today is a rest day for the person now;
- `on_trip` of the absence in progress;
- the **exclusions**: excluded absences, the score records set aside for an
  `include_absences`, and what they took from the co-arrival counts;
- the **person sub-entry**: its settings as stored and as read.

For the house: the **announced return** (its time, when it was set, whether it drives
the house numbers now), the day-type sources with their state now, and the rest flag.

The ensemble weights, the GPS cell intercepts, the timing calibration state and the
score records were already there.

Privacy: keys named `latitude` or `longitude` are now **removed** from the diagnostics
wherever they occur (before, their values were replaced by `**REDACTED**`); the person
sub-entry titles (the persons' friendly names) are redacted; the trackers of a person
are **counted** instead of listed. The person entity ids, the home zone and the
day-type sources stay, because they say what is configured.

The person settings, which 0.9.0 listed under `entry.persons`, are now under each
person (`persons.<person>.subentry.config`). A tool that read the old place needs to
read the new one.

### Blueprint

The VTherm zone blueprint's description explains how it uses
`datetime.house_expected_return`. Its logic and inputs are unchanged; re-importing it
is optional.

### Documentation

- The README has new sections: what each number means, how long until live, holidays
  and the announced return, households without GPS, upgrade and rollback, and running
  the evaluation on your own data. The retired challenger section is gone.
- `docs/DESIGN.md` describes the design, the storage format and the validation
  criteria. It replaces `docs/PLAN.md`, the plan of the first release, which no longer
  described the code.

### For contributors

`scripts/check_translations.py` checks that `strings.json` and the four translations
have the same keys and placeholders, that every entity and service has an icon, and
that every service in `services.yaml` has strings. CI runs it.

## Numbers

`python scripts/evaluate.py --scenario all --check baseline thresholds` (seeds 1–3, the
CI gate) is unchanged from 0.9.0: the model did not change.

## Going back to 0.9.0

Install 0.9.0 and restart. Nothing else is needed: the store and the configuration
entry are the same. To go back further, see
[Upgrade and rollback](../README.md#upgrade-and-rollback).
