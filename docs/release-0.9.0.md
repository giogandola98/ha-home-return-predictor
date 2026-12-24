# Homeward 0.9.0 — release notes

0.9.0 reorganises the configuration: **one sub-entry per person** with that person's
own settings, the options in a **Basic** and an **Advanced** section, a
**Reconfigure** for the home zone, and **one entry per home zone**. Entity ids, unique
ids and devices stay as they are, and so does the store (schema 3): nothing learnt is
touched.

> **Take a backup before upgrading** (Settings → System → Backups). On the first
> start the configuration entry moves from version 1 to version 2 by itself. Home
> Assistant refuses to load a version 2 entry in an older release, so **going back to
> 0.8.0 or earlier means restoring that backup** (or deleting and re-adding the
> integration in the older release). The learnt data would still be readable by the
> older release; only the configuration entry is not.

## What changes for you

### People are sub-entries

Each person is a sub-entry of the Homeward entry (Settings → Devices & services →
Homeward). **Add person** adds one; a person's ⋮ menu edits or deletes them. Adding,
editing or removing a person **no longer reloads the others**: their models keep
running. A removed person's entities become unavailable (as when 0.8.0 dropped a
person from the list; their device can be deleted from the device page) and their
learnt data **stays stored**: adding the same person again brings it back.

A person has their own settings:

- **GPS use**: *auto* (as before: GPS fixes sharpen the prediction while the person
  is away) or *off* (presence history only, for a tracker without reliable
  coordinates; no "person without usable tracker" repair is raised for them).
- **Personal day-type calendars** and **workday sensors** (with their own *invert*):
  they make a day rest for that person only, on top of the home's sources (OR-ed).
  The recorded history is stamped with them at the next retrain.
- **Trip threshold override**: the hours after which that person's absence is a trip
  (empty: the home's setting).

### Options in two sections

| Section | Option | Default |
|---|---|---|
| Basic | Prediction horizon | 90 min |
| Basic | Return threshold | 0.6 |
| Basic | Arrival quantile | 0.25 |
| Basic | Day-type calendars, workday sensors, invert | — |
| Advanced (collapsed) | Maturity threshold | 0.7 |
| Advanced | Trip hours (new) | 36 h |
| Advanced | Update interval | 2 min |
| Advanced | Short-memory half-life (new) | 30 observed days |

Every field says, in all four languages, what happens when it changes. Saving the
options reloads the entry, as before.

- **Trip hours** was fixed at 36 h; it is now an option (and a per-person override).
  Changing it applies to the absences that end from then on (stored ones keep their
  kind) and replays the score window once.
- **Short-memory half-life** was fixed at 30 observed days; it is now an option.
  Changing it replays the score window once. A store written before 0.9.0 counts as
  30 days: nothing is replayed on the upgrade.
- **Half-life** (`half_life_days`) is **retired**. It shaped nothing since 0.6.0 (the
  habits learn which of their two memories to trust); the migration drops a stored
  value and the options no longer show it. The new short-memory half-life is a
  different setting, in observed days, not a new name for it.
- The 0.7.0 *Holiday calendar*, still stored in some entries, becomes the first
  day-type calendar during the migration (unless a list is already stored) and is
  dropped.

### One entry per home zone, and Reconfigure

The unique id of the entry is now its home zone. A second home (a holiday cottage) is
a second entry: add the integration again and pick the other zone; the same zone
twice is refused. Its house entities get their own entity ids (`_2`). The services
act on every entry that tracks the persons given (all persons of all entries without
a `person` field); `export_diagnostics` writes one file per entry (`paths`).

**Reconfigure** (the entry's ⋮ menu) moves the entry to another zone. The entry
reloads; the learnt habits are kept, and presence and GPS distance are measured
against the new zone from then on.

## The migration, step by step

On the first start of 0.9.0 the version 1 entry becomes version 2:

1. the person list (the one in the options if it was ever saved there, else the one
   chosen at setup) becomes one *person* sub-entry each, with GPS *auto* and no
   personal sources (the old behaviour);
2. the entry keeps only the home zone in its data; the zone becomes its unique id;
3. `half_life_days` and the old `holiday_calendar` are dropped from the options (the
   latter kept as the first day-type calendar), the other options stay;
4. the entry id does not change, so devices, entities, their ids, names you gave
   them and their enabled/disabled state are exactly as before (tested against the
   registries 0.8.0 writes).

The store is not migrated. Its only addition is the short-memory half-life the
score window was replayed with (`scores.sm`), which older releases ignore.

## Numbers

`python scripts/evaluate.py --scenario all --check baseline thresholds` (seeds 1–3, the
CI gate) is unchanged from 0.8.0: the defaults are the values that were fixed before.

## Going back to 0.8.0 or earlier

Restore the backup taken before upgrading. Without one: delete the Homeward entry,
install the older release, restart, and add the integration again with the same
persons and zone. The new entry has a new entry id, so its entities are new ones
(the old ones can be deleted), and the learnt data of the deleted entry is not
picked up by it.
