# W7-X transverse patch files (reference for tests/test_winding_pack.py)

Hand-generated `transverse_CONDUCTOR_*.csv` patch files of three W7-X
winding-pack models, as used by the decks under `models/w7x` until they were
converted to the `winding_pack` section (2026-12-10). The tests compare the
contacts generated from `winding_pack` with these files.

- `wp_model_no_induced_losses/`: copies of the files of that deck as they
  were before the conversion (shape factor 26.666667, glass-epoxy).
- `wp_model_insulation_conductance_0.5x/`, `wp_model_insulation_conductance_2x/`:
  the same rows with the shape factor 13.333334 and 53.333334. The original
  files of these two decks were not kept; they are rebuilt here from the
  reference files by replacing the shape factor (the conductor lengths of
  the three decks are the same, and the originals were checked against the
  generated contacts before they were deleted).
