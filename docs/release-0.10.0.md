# Homeward 0.10.0 — release notes

0.10.0 makes the announced return work for every household, adds a per-person
arrival sensor and a repair issue for unreadable stored data, and completes the
diagnostics and the documentation. The model, the stored data (schema 3) and the
configuration entry (version 2) are unchanged: nothing is migrated and nothing learnt
is touched. The predictions are the same as in 0.9.0; the house entities differ only
while an announced return is in force.

## What changes for you

### The announced return acts while learning and beyond the horizon

Until 0.9.0, `datetime.house_expected_return` moved the house numbers, but the house
stayed in learning while the persons did, so the VTherm blueprint with its default
"act only in live mode" ignored it; and the house ETA appeared only within the
90-minute horizon. From 0.10.0, while the house is empty and the announced time lies
ahead:

- every house entity has `mode: live` and `advisory: false` (it is your statement,
  not a model's guess), and `source: announced` with the time in `announced`;
- `sensor.house_next_return_eta` shows the announced time however far ahead it is;
- the `candidates` attribute holds a return at 100 % at that time (`person: null`,
  `source: announced`), beside the candidates of the persons in live mode, sorted by
  ETA; persons still learning, and a person on a trip predicted from habits only, are
  left out (someone approaching with GPS stays, so an early return still pre-heats);
- a restart keeps the announced return unless someone came home after the house had
  emptied with it set (in 0.9.0 any arrival after it was set cleared it, so a
  return announced at home in the morning was lost on a restart);
- `sensor.house_return_probability` keeps its meaning (the chance within the horizon).

The VTherm blueprint then pre-heats from the announced time minus the zone's pre-heat
minutes; with Heatcast, its `preheat_now` fed by `sensor.house_next_arrival` decides
when. Without an announced return the house entities are exactly as in 0.9.0.

### New: `sensor.<person>_arrival`

The time by which the person is home with the configured arrival quantile (default
25 %), with `quantiles` (q10 … q90), `cdf`, `quantile`, `source`, `mode` and
`advisory`, like `sensor.house_next_arrival` for the house. It is read from the same
distribution as the person's probability and ETA (the ETA is its q50). Unknown at
home. It is a new entity: enabled, with its own unique id.

### New repair issue: unreadable stored data

When the stored data of a person cannot be read, Homeward already kept it aside in the
store and started that person over from the recorder history; it now also raises a
dismissible repair issue saying so.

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

A **migration log**: the store version, whether this start migrated the store (from
which version, the backup written, the warnings), whether `.v1.bak` backups are on
disk, the configuration entry version and whether its migration to version 2 is done,
and how many persons had unreadable stored data.

For the house: the **announced return** (its time, when it was set, whether it drives
the house numbers now), the day-type sources with their state now, and the rest flag.

The ensemble weights, the GPS cell intercepts, the timing calibration state and the
score records were already there.

Privacy: keys named `latitude` or `longitude` are now **removed** from the diagnostics
wherever they occur (before, their values were replaced by `**REDACTED**`); the person
sub-entry titles (the persons' friendly names) are redacted; the trackers of a person
are **counted** instead of listed. The person entity ids, the home zone and the
day-type sources stay, because they say what is configured: if your person entity
ids contain a name, edit the file before sharing it.

The person settings, which 0.9.0 listed under `entry.persons`, are now under each
person (`persons.<person>.subentry.config`). A tool that read the old place needs to
read the new one.

### Blueprint

The VTherm zone blueprint's description explains how it uses
`datetime.house_expected_return`. Its logic and inputs are unchanged, and it acts on
an announced return without being re-imported (the change is in the integration).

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
CI gate) is unchanged from 0.9.0: the model did not change, and the gate does not use
the announced return.

## Going back to 0.9.0

Install 0.9.0 and restart. Nothing else is needed: the store and the configuration
entry are the same. `sensor.<person>_arrival` becomes unavailable (remove it from the
entity settings if you do not upgrade again), and the announced return goes back to
0.9.0's behaviour. To go back further, see
[Upgrade and rollback](../README.md#upgrade-and-rollback).
