# OPENSC²

Python package for the 1D thermal-hydraulic and electric transient simulation of
superconducting cables (LTS and HTS conductors, quench, AC losses), with a lumped hydraulic
network coupled to the conductor channels.

## Commands

Use the virtual environment at the repository root (`.venv/bin/python`, Python 3.11).

- Install for development: `pip install -e ".[dev]"`
- Developer loop: `.venv/bin/python -m pytest -m "not slow"`
- Full suite (regression, checkpoint restart, verification; several minutes):
  `.venv/bin/python -m pytest tests`
- Run one file or test: `.venv/bin/python -m pytest tests/test_transverse_coupling.py -k closed_form`
- Lint: `ruff check .` and `lint-imports` (both from the `dev` extra)
- Run a model: `.venv/bin/python -m opensc2.drivers.cli <model_directory>`
- Bitwise output check: `.venv/bin/python tests/tools/compare_trees.py record|check CASE_1|CASE_2|CASE_3|all`

Run `pytest -m "not slow"` and `ruff check .` before reporting any code change as done. Run
the full suite when the change touches the solver, the transient loop, the input loaders or
anything the regression cases exercise. If a tool is not installed, say so; do not report the
check as passed.

## Layout

All code is the `opensc2` package; `docs/architecture.md` is the reference for the layers
and has recipes for new outputs, input formats, materials and fluid libraries.

- domain (imports only numpy, scipy, numba):
  - `opensc2/conductor/` the `Conductor`, its typed state objects, mesh and topology
  - `opensc2/components/` fluid, solid (strands, stacks, stabilizers) and jacket components
  - `opensc2/thermal/` energy equation, heat sources, heat transfer, transverse exchange
  - `opensc2/hydraulics/` channels, friction, velocity and mass-flow formulations,
    `network/` (lumped network and its Schur coupling)
  - `opensc2/electromagnetics/` electric solver, inductance, resistance, current waveforms
  - `opensc2/properties_of_materials/` material and superconductor correlations and registry
  - `opensc2/numerics/` band assembly, time stepping, interpolation
  - `opensc2/runtime/` the `SimulationContext`; `opensc2/ports/` the Protocols the domain
    depends on
- `opensc2/application/` use cases: build, transient loop, post-processing
- `opensc2/adapters/` input (YAML, frozen legacy Excel), output, plotting, CoolProp
- `opensc2/simulation.py`, `opensc2/drivers/` composition root, CLI and GUI
- `tests/` unit tests, `test_case*_regression.py` against `tests/reference_data/`,
  `tests/verification/` (analytical cases), `tests/reference/` (independent reference
  solutions); shared builders live in `tests/factories.py`
- `TDD_examples/` the three regression decks; `models/`, `studies/`, `scripts/` model decks,
  study drivers and plotting scripts (not part of the package)
- `docs/` architecture, model notes and reports

## Conventions

- Dependencies point inward: drivers -> adapters -> application -> domain. The domain never
  reads or writes files, plots or imports pandas, yaml, CoolProp or matplotlib; it goes
  through `ports/`. `tests/test_architecture.py` and `lint-imports` enforce this, and their
  baselines are empty: do not add entries.
- No `print` in the domain and application layers (ruff T20). The per-file ignore list in
  `pyproject.toml` may only shrink.
- A new physics option is opt-in, and with the option off the outputs stay bit-identical.
  Refactoring without behaviour change keeps the output trees byte-identical
  (`compare_trees.py`), which is stricter than the 1e-5 regression tolerance.
- New input keys go through the YAML input registry
  (`opensc2/adapters/input/yaml_input_registry.py`). The Excel reader is frozen legacy; do
  not extend it.
- Materials and superconductors are looked up in the registry in
  `properties_of_materials/material.py`, fluid properties through `FluidPropertyProvider`.
- numba is used for kernels; every numba-accelerated function needs a numpy fallback and a
  test that the two agree.
- SI units throughout. Every physical quantity in a docstring or constant comment carries
  its unit in brackets, e.g. `Matching tolerance of the interval ends (m)`.
- Names are full words (`temperature`, `mass_flow_rate`), not abbreviations. Existing names
  keep their spelling; do not rename them in passing.
- Docstrings in the style of the surrounding code (Google-style `Args:` / `Returns:`). Each
  module starts with a docstring that says what the module does and states the model and
  its assumptions.
- Formulas taken from a paper or from a note in `docs/` cite the source and equation number
  in a comment or docstring.
- Line length 88 (black and ruff), Python 3.11.

## Rules

- Never change a test, a tolerance or reference data to make a failing test pass. If a test
  looks wrong, stop and explain why.
- Never regenerate or overwrite the files in `tests/reference_data/` without asking.
  Re-baselining is Laura's decision and needs a stated physical reason.
- Never commit, push or create branches. Laura does all git operations herself.
- When a formula, sign or unit is unclear, ask rather than guess.
- Do not edit the decks in `TDD_examples/` or the measurement data under `models/` to make
  a run succeed.
- Long simulations: start them in the background from a script that already exists on
  disk, and report the process id and the log file. Results produced before a solver change
  are stale; say so instead of reusing them.

## Tests

Tests follow the pattern already in the suite; copy it:

- closed-form or limiting cases first (e.g. laminar pipe resistance, a single contact with
  prescribed temperatures, a constant-property fluid)
- conservation: mass, energy and exchanged heat close to round-off or to the stated order
- convergence-order assertions for discretised quantities, not only "error is small"
- off-switch test for every opt-in option: option off gives exactly the previous result
- unit tests build bare components and conductors with `tests/factories.py`, so they do not
  run a full `Simulation` and do not depend on CoolProp unless they test that interface
- tests that run a full `Simulation` are slow: add the file to `SLOW_TEST_FILES` in
  `tests/conftest.py`
- regression against `tests/reference_data/` only where no closed form exists
- every tolerance has a comment that says where it comes from

## Workflow

New features and behaviour changes go through `/feature <description>`: plan and spec, then
tests by the `test-writer` agent, then implementation, then review by the `code-reviewer`
agent. Small fixes, refactorings without behaviour change and questions do not need it.
