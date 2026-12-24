# Homeward 0.8.0 — release notes

0.8.0 is the first step of the configuration phase. It adds **day-type sources**
(several calendars and workday sensors), an **on-trip** sensor per person, the
**announced return** of the house (`datetime.house_expected_return`), and two services
to **exclude** absences from the learning and to **include** them again. Entity ids,
unique ids and the existing options keep working; the store keeps its format
(schema 3), so the upgrade needs nothing and going back to 0.7.0 or 0.5.0 is a
reinstall.

**Coming from 0.5.0 or 0.6.0?** Neither 0.6.0 nor 0.7.0 was published on its own:
0.8.0 brings them too. Read the [0.6.0](release-0.6.0.md) and
[0.7.0](release-0.7.0.md) notes first — [Coming from 0.5.0](release-0.7.0.md#coming-from-050)
lists the background jobs of the first start — then these notes. The upgrade from
0.5.0 needs nothing either: same store, no migration.

## What changes for you

### Day types: calendars and workday sensors

Homeward keys its habits on the day type of the departure: **work** or **rest**. A
Saturday or a Sunday is rest, as before; the options now say which other days are:

- **Day-type calendars** (`day_type_calendars`, any number): a calendar with an event
  at the departure makes the day rest (public holidays, leave). The 0.7.0 option
  *Holiday calendar* becomes the first of them, with nothing to do; it stays stored
  until the options are saved again.
- **Workday sensors** (`day_type_sensors`, any number of `binary_sensor`, typically the
  [Workday](https://www.home-assistant.io/integrations/workday/) integration): off
  means a rest day. **Invert workday sensors** (`day_type_sensors_inverted`) reads them
  the other way round (on = rest), for a "holiday today" sensor.

The sources are OR-ed: any one that says rest makes the day rest. They can only add
rest days; a weekend stays rest whatever a sensor says. The flag is taken when the
person leaves and stamped on the absence when it ends. The recorder history is stamped
at the next start or retrain: from the calendars' events, and from the state each
workday sensor had at noon of each day (if the recorder keeps it). A household where
the day type means nothing (shift work) loses nothing by leaving these empty: half of
the experts ignore the day type.

The sources apply to the whole house; personal sources come with the per-person
settings of a later release.

### On trip

New per person: `binary_sensor.<person>_on_trip`. It turns on while the absence lasts
longer than the trip clock (36 h), or while the person's last position puts home more
than 6 h away at 90 km/h. The distance is judged when that position was reported, so
the sensor stays on while the phone is silent, until a new position brings home within
6 h. Its attributes give the departure, the minutes away and the minimum travel time.
Past the trip clock no landmarks are recorded for the maturity. On a trip by distance
alone they are, with the probability actually published (near zero while home is out
of reach), so an absence that ends before 36 h is scored on what Homeward said. As in
0.7.0, no GPS observation is taken once home is out of reach. The parts of
`sensor.<person>_return_reason` gain `on_trip`.

### The announced return

New on the house device: `datetime.house_expected_return`. Set it to when the house
will be occupied again — the end of a holiday no habit can predict. While the house is
empty and the time lies ahead, the house distribution **is** the announced return: all
its mass at that time. Every house number follows it, as every house number is read
from that one distribution:

- `sensor.house_next_arrival` (and all its quantiles) is the announced time, with
  `source: announced`;
- `sensor.house_return_probability` is 0 until the announced time is within the
  horizon, then 100 %;
- `sensor.house_next_return_eta` is the announced time once it is within the horizon
  (the 25 % gate is unchanged);
- `sensor.house_expected_absence` is the time left until it.

It **clears itself** when someone arrives into the empty house. Set while someone is
home, it waits for the house to empty; a time already past is ignored (and cleared at
the next arrival). To cancel it, set a time in the past. It survives a restart, unless
it went stale meanwhile: after a restart it is dropped if its time is past or if
someone came home after it was set. The persons' own sensors are not changed: the
announced return is about the house, not about who comes first. A step at the
announced time (rather than the ±30 min of the first design) is what makes the next
arrival equal to the announced time: preheating `L` minutes before it starts `L`
minutes before that time.

### Excluding absences

Two new services, both with `person` (one or more), `start` and `end` (a time without
a zone is local):

- `home_return_predictor.exclude_absences` leaves the absences that **started** in
  `[start, end)` out of the learning: a hospital stay, a week of guests using someone's
  tracker. They stay stored (kind `x`) and are ignored by the habits, the maturity
  window (an older absence takes their place when there is one), the GPS warm-up from
  the recorder and the co-arrival share of the house.
- `home_return_predictor.include_absences` undoes it: the same range brings the scores,
  the maturity and the co-arrival share back **exactly** as they were, also after a
  restart. Records that were not kept aside (an exclusion made before a round trip to
  0.7.0) are rebuilt by replay instead, right away.

Both answer with the number of absences changed per person. What they do not undo:
the expert weights and the GPS cells keep what they learnt from those absences while
they happened (the weights through a bounded update, the cells through at most one
observation each per approach). An absence still in progress is not affected: exclude
it once it has ended.

### Timing calibration per person (prepared, not active)

A person's habits can run early or late, or be too wide: the arrival then comes
before the published first quartile (q25) more or less often than one time in four.
0.8.0 prepares a per-person correction of the arrival distribution, learnt from the
absences already scored, **but does not apply it yet**:

- At every 10-minute landmark of a scored absence, Homeward now notes where the real
  arrival fell in the habit distribution of that moment (its *PIT*, a number from 0
  to 1; a calibrated person spreads them evenly). They are an extra column of the
  score records (`scores.u`). A store of 0.7.0 or 0.5.0 has none: the first start
  replays the score window once in the background (served values and q25 counts are
  kept), as after any habit change.
- From the last 60 scored absences a monotone map of the distribution can be learnt
  that puts the arrivals back at their nominal share before q25, q50 and q75. With
  few absences it stays close to doing nothing (full weight at 20 scored absences),
  and the part of a gap that the noise of the data can explain is never corrected.
  Applied, it would act on the habits before the GPS evidence and before the house
  is combined, so every number would still come from one distribution.
- Why not active: it brings the quantiles closer to their nominal coverage, but the
  near-term probability (`F(horizon)`, what the return threshold reads) does not
  always improve with it. On the synthetic scenarios it fails the reliability gate
  in one bin, and on a private real-data check it did not leave every score
  better. Switching it on is work for a later release of its own (the GPS cells
  were learnt against the uncorrected habits and need re-baselining, and the gates
  must be rerun with the map served); the PITs it needs are already stored.
- Diagnostics show the state per person (`timing_calibration`: on or off, the knots,
  the raw coverage of q25/q50/q75, how many absences, the weight, the largest change
  it would make) and `calibration_weight` in the reason of the last prediction.
- A `reset` forgets it with the records; `exclude_absences` and `include_absences`
  act on it exactly as on the records.

### Smaller changes

- A person whose prediction keeps failing no longer stops the co-arrival counting of
  the others.
- `reset` of a person also forgets the co-arrival shift of that person's exclusions.
- The co-location sightings of two people in the same car no longer accumulate during
  a long absence together.
- `sensor.house_next_arrival` is rounded to the nearest second (0.7.0 cut it).

## Numbers

`python scripts/evaluate.py --scenario all --check baseline thresholds` (seeds 1–3, the
CI gate) is unchanged from 0.7.0: the day-type sources, the trip sensor and the
announced return do not enter it, and the timing calibration is off. A new table
gives the share of arrivals before the habits' q25 / q50 / q75, raw and with the map
(measured even while it is off, with `--timing`; scoring the PITs costs about a
third of the scenario replay, so the default gate run skips it); its criterion CAL
(no level further from nominal with the map than without) is printed as informative
while the map is off and gates only with `--calibration on`. Pooled over the scenarios:

| | q25 | q50 | q75 |
|---|---|---|---|
| raw habits | 0.111 | 0.433 | 0.860 |
| with the map | 0.198 | 0.445 | 0.804 |

`--calibration on` serves the map: the pooled Brier goes from 0.0475 to 0.0470 and the
house q25 coverage of the couple from 0.093 to 0.168, but the reliability bin
[0.14, 0.29) fails A5 (predicted 0.220, observed 0.335).

## Upgrading

Nothing to do. The holiday calendar of 0.7.0 keeps working as a day-type calendar.

## Going back to 0.7.0 or 0.5.0

Both read a 0.8.0 store: install the older release and restart Home Assistant.

- Excluded absences stay excluded (0.5.0 already stored them); the records set aside
  for an `include` (`scores.x`) and the co-arrival shift of the exclusions
  (`house.x`) are ignored and dropped on the first save, so an `include` after
  upgrading again replays those absences instead of restoring their records.
- The older release keeps the co-arrival counts without the exclusions' shift. An
  `include` after upgrading again adds the co-arrivals of those absences once more:
  they are counted twice. It moves the house's `ρ` a little; a `reset` of the person
  removes that person's shift (and everything else learnt for them).
- The day-type options are ignored; the first day-type calendar is also saved as the
  old *Holiday calendar*, so 0.7.0 keeps one of them.
- The PIT column of the timing calibration (`scores.u`) is dropped on the first
  save; upgrading again replays the score window once to learn it back.
- `binary_sensor.<person>_on_trip` and `datetime.house_expected_return` become
  unavailable; remove them from the entity settings if you do not upgrade again.

Going back to 0.5.0 also goes back over 0.6.0 and 0.7.0: see
[Going back to 0.6.0 or 0.5.0](release-0.7.0.md#going-back-to-060-or-050).
