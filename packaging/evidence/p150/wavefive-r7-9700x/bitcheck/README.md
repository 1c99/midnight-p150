# Bit-identity check of the code change after the accuracy check v2 (WAVEFIVE p150a, 2026-12-17)

The accuracy check v2 result in `../cleanroom-v2/results.json` was measured at commit `9b723fb`. Later, the host weight
layout of this port moved to the shared `tt_med_common.vit_weights` (tt-med-common 0.3.0), in commit `440dc37`.
This folder shows that the change does not move a single output bit on the card.

- `midnight-p150.old.json`: sha256 of every device output, both profiles, at the baseline `dc32526` (126 outputs per
  profile). Between `9b723fb` and `dc32526` only docs and tests changed, no model code.
- `midnight-p150.new.json`: the same outputs at `440dc37`, after the change. Both trees were clean (`"dirty": false`).
- The two files are equal except for the `run` field (the commit): `BIT-IDENTICAL` in `run.log`.
- Tool: `tools/bitcheck.py` of tt-med-common. Script: `run.sh`. Same card, same tt-metal `18b718f8`, same day.

So the accuracy check v2 result also holds for the code after `440dc37`. Commits after it change only the container
smoke script, its host test and docs.

The commit hashes here are from the development history, which is not public, so they cannot be looked up in the
public repository. `../cleanroom-v2/results.json` records the commit of the accuracy run, `*.old.json` and
`*.new.json` record the two commits of this check, and `build_info.json` records the sha256 of the `code/` folder a
release ships.
