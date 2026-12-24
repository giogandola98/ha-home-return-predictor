# Homeward 1.0.0 — release notes

1.0.0 is the first release under the new name. The integration domain changes from
`home_return_predictor` to `homeward`; the model, the stored data (schema 3) and the
configuration entry (version 2) are those of 0.10.0, so the predictions are the same.

## Coming from Home Return Predictor

HACS installs Homeward next to Home Return Predictor (a new domain is a new
integration). The setup is imported once, from the user interface:

1. Take a backup (Settings → System → Backups).
2. Download Homeward from HACS and restart Home Assistant.
3. Settings → Devices & services → Add integration → Homeward → **Import my Home
   Return Predictor setup**.
4. Remove Home Return Predictor from HACS and restart.

The import keeps the entity IDs and the registry IDs of every entity and device (so
history, dashboards, automations and device triggers keep working), the names, icons,
areas and disabled entities you set, the settings and the persons, and everything
learnt. A version 1 setup (0.8 and older) becomes one sub-entry per person, and a 0.4
store is migrated, exactly as in 0.9.0 and 0.5.0. The old store files stay in
`.storage/` for a rollback. Details: [README → Coming from Home Return
Predictor](../README.md#coming-from-home-return-predictor).

## What changes for you

- Services are now `homeward.<service>`; update scripts and automations that call
  `home_return_predictor.<service>`.
- The event is now `homeward_return_detected`. `home_return_predictor_return_detected`
  is still fired, with the same data, until 2.0.
- The blueprints moved to `blueprints/automation/homeward/`; the old folder is still
  published, so existing blueprints re-import as before.
- Two new repair issues: "Home Return Predictor setup left to import" and "Home Return
  Predictor is still installed".

## Rollback

Restore the backup taken before the import. Without one: remove the Homeward entry,
reinstall Home Return Predictor 0.10 and add it again (new entities; the learnt data
in the old store file is not picked up).
