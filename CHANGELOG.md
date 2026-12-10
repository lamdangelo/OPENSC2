# Changelog

All notable changes to OPENSC² are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- CoolProp 8.1 or newer is now required (`CoolProp>=8.1`, previously
  `>=6.6`). CoolProp 8 changed the nitrogen viscosity and thermal
  conductivity (0.2 to 1.2 % lower viscosity and about 1.1 % lower liquid
  conductivity than 7.2.0 at the sampled states); density, heat capacity and
  enthalpy agree to 1e-7 relative, and helium and hydrogen are unchanged.
  Results of nitrogen-cooled models computed with CoolProp 7 do not
  reproduce exactly.
- The reference data of the CASE_3 regression test (nitrogen-cooled HVDC
  cable) was regenerated with CoolProp 8.1.0 for this reason. The largest
  change is in the nitrogen channel (Reynolds number, 4e-2 of the column
  scale); the helium channel temperature changes by 1.5e-5. CASE_1 and
  CASE_2 are unaffected.

## [2.1.0] - 2026-12-10

### Added

- Winding-pack description of the transverse insulation contacts: an optional
  top-level `winding_pack:` section of `simulation.yaml` (conductors in
  stacking order, layers per conductor, turns per layer, insulation width,
  thickness and material per contact type, optional casing sink and explicit
  extra contacts) from which the turn-to-turn, layer-to-layer and
  conductor-to-conductor contacts are generated
  (`opensc2/components/solid/winding_pack.py`). It replaces the hand-written
  `transverse_coupling_file` patch files, which keep working; a component may
  use only one of the two. `write_transverse_coupling_files`
  (`opensc2/adapters/output/transverse_coupling_writer.py`) writes generated
  contacts in the patch-file format.
- Material law for the transverse insulation coupling: a patch row
  `..., shape_factor, material` (for example `26.67, ge`) takes the insulation
  conductance from the thermal conductivity correlation of the material; the
  exchanged flux is the shape factor times the difference of the conductivity
  integral between the two temperatures.

### Changed

- Performance of the time loop (about 2.2 times faster on the W7-X
  winding-pack model, 6 conductors of 14 000 elements):
  - the tabulated fluid properties are evaluated by a compiled kernel that
    computes all requested properties of a point in one pass (same B-splines
    as before; values differ at round-off level, 1e-15 relative);
  - the band matrices are assembled directly from the Gauss-point matrices
    by a compiled kernel (bit-identical; the element-matrix route is kept
    for studies and tests that wrap `build_el*mat` or
    `assemble_system_matrices`, and as fallback without numba);
  - the copper resistivity reuses its most recent results for identical
    inputs, index complements no longer sort, the eigenvalue estimate uses
    the array maximum, and the electric mass matrix is built without the
    LIL slice assignment (all bit-identical).
- `electrical_resistivity_cu_nist` (copper and MgB2 modules) now warns when a
  point is out of range (RRR <= 1, negative field, non-positive
  temperature); the check was ineffective before.
- Transverse insulation coupling (`transverse_coupling_file`) is evaluated
  pairwise: the two reciprocal rows of a contact form one pair whose flux is
  computed once on the overlap partition of the two meshes (two-point Gauss
  rule) and applied to both sides with opposite sign. The integrated exchange
  is equal and opposite to round-off for any pair of lengths and meshes. The
  contact conductance is `g * (L_local + L_partner) / 2`. Results of decks
  with transverse coupling change slightly. See
  `docs/revised_transverse_heat_model.tex`.
- The W7-X winding-pack decks with transverse conduction (`models/w7x`) use
  the glass-epoxy material law (shape factor 26.67: 16 mm jacket width over
  0.6 mm of insulation) instead of the power law.
- A non-`BOUNDARY` patch row without a reciprocal row on its partner, with a
  reciprocal row that disagrees on the conductance law, or with an interval
  outside the mesh now raises `ValueError` at start-up.

## [2.0.0] - 2026-10-09

First tagged release of the refactored OPENSC² fork maintained by the
Stellarator Reactor Studies group at IPP Greifswald. It supersedes the
`develop` branch of the upstream MAHTEP project (merged as pull request #1 on
2026-07-06) and bundles the complete refactoring, modernization and
performance work since then.

### Breaking changes

- The source tree is now the installable `opensc2` package. The `source_code/`
  directory and its top-level modules (`conductor`, `simulation`, `hydraulics`,
  ...) are gone. Every import needs the `opensc2.` prefix, for example
  `from opensc2.simulation import Simulation`. No compatibility shims are
  provided.
- Entry points: `python -m opensc2.drivers.cli <model_directory>` or the
  installed `opensc2` command for headless runs, `python -m
  opensc2.simulation_starter` for the GUI. Driver scripts that inserted
  `source_code` into `sys.path` must be updated.
- Existing editable installs must be refreshed with `pip install -e .`.
- Python 3.11 or newer is required (previously 3.8).
- An unknown `superconducting_material` name now raises at construction. It
  previously left the critical properties silently unset.
- Conductor run-time state is exposed only through its state objects
  (`conductor.time_state`, `.electric`, `.balances`, `.save_schedule`). The
  legacy aliases such as `conductor.cond_time` no longer exist.

### Added

- YAML input format (schema v2) as a fully interchangeable alternative to the
  Excel workbooks, with `tools/convert_inputs_to_yaml.py` and bit-identical
  results between the two formats. YAML takes precedence when both are present.
- Hydraulic network coupling: conductors are embedded in a lumped-element
  coolant circuit (manifolds, valves, lines) solved together with the
  distributed channels in a single Schur-complement system, including node
  enthalpy balances and thermal expansion sources.
- Mass-flow formulation `(mdot, p, T)` of the channel equations next to the
  original velocity formulation, selectable per deck, plus an explicit variant.
- Adaptive time integration: Galerkin and second-order backward-differentiation
  time steppers with error-controlled step adaption.
- Autosave checkpoints and restart of finalized or interrupted runs.
- Opt-in AC-loss heat sources: inter-strand coupling loss with relaxation
  model, eddy currents in jackets and stabilizers, hysteresis loss for NbTi,
  Nb3Sn and HTS stacks.
- Thermal coupling between neighbouring conductors through insulation patches
  (`transverse_coupling_file`), read through the external-input port.
- HTS stack component (`StackComponent`) with a steady-state electric solver
  for current distribution.
- External mesh files for two-dimensional conductor layouts (`mesh_type -1`).
- Steady-state and analytical verification suite (`tests/verification`),
  a constant-property fluid for analytical checks, and regression tests for
  the three TDD examples running in GitHub Actions.
- `tests/tools/compare_trees.py` for byte-wise comparison of output trees
  between commits.
- Architecture documentation (`docs/architecture.md`) with recipes for adding
  outputs, input formats, materials and external quantities.

### Changed

- Clean Architecture layering: domain packages (physics, numerics, runtime
  state), ports, application use cases, adapters (input, output, plotting,
  checkpoint) and drivers (CLI, GUI). Dependencies point inward only, enforced
  by `tests/test_architecture.py` and import-linter contracts.
- Fortran-heritage names and string-keyed dictionaries replaced by typed data
  classes and enumerations throughout.
- Superconductor correlations are `Superconductor` material objects with a
  common critical-surface interface; material-string dispatch is gone.
- In-memory mesh and contact tables are numpy arrays instead of pandas frames.
  The analytical inductance path works again under pandas 3.
- Sparse banded system assembly, vectorized element construction, LAPACK
  solvers and tabulated fluid properties: the W7-X quench benchmark
  (17 000 elements, 25 s transient) runs in about 19 minutes instead of hours.
- Regression references of the TDD examples re-baselined to the current
  physics (hydraulic network and mass-flow work); the refactoring itself is
  byte-identical to the previous `main`.

### Fixed

- CASE_2 and CASE_3 of the TDD examples run again: workbook `"None"` cells
  read as NaN, dangling laminar friction-factor enum member, laminar branch
  of the HTS CICC friction correlations, jacket insulation material `nan`,
  scalar bisection bounds for RE123 current sharing, nitrogen as coolant,
  optional strain input for stabilizer strands.
- Fluid-property evaluation robust against CoolProp returning arrays for
  single-element inputs.
- Headless runs no longer force the Tk matplotlib backend.

[2.0.0]: https://github.com/lamdangelo/OPENSC2/releases/tag/v2.0.0
[2.1.0]: https://github.com/lamdangelo/OPENSC2/releases/tag/v2.1.0
