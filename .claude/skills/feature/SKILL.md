---
name: feature
description: Test-first workflow for a new OPENSC2 feature or behaviour change - plan and spec, tests by the test-writer agent, implementation, review by the code-reviewer agent.
argument-hint: [description of the feature]
disable-model-invocation: true
---

Implement the following in OPENSC2 with the test-first workflow below:

$ARGUMENTS

There are five stages and two points where you stop and wait for the user. Do not skip a stage
or a stop. Never commit, push or create branches at any stage; the user does that herself.

## Stage 1: Plan and specification

Read the code the feature touches and `docs/architecture.md`. Do not write any code yet.
Then write:

**Plan**

- which files change and which are new, and in which layer each sits (domain, application,
  adapters, drivers); if the domain needs something from outside, which port carries it
- the approach, and the alternatives you rejected with a reason each
- the effect on existing results: opt-in and bit-identical when off, or a change of the
  regression outputs (then say which cases and why)
- open questions for the user

**Specification** (this is what the tests will be written from, so it has to stand alone)

- public interface: names, signatures, types, units of every argument and return value
- input keys: name, file, unit, default, valid values, and what an invalid value raises
- the physics or numerics: formulas with their source (paper or note in `docs/` and equation
  number), assumptions, sign and orientation conventions, what is frozen at the old state
- where it acts in the time step, and its behaviour under step rejection, adaptive stepping
  and checkpoint restart
- whether it applies to the velocity formulation, the mass-flow formulation or both
- invariants, conservation statements, scalings and limiting cases with their expected values
- edge cases and error behaviour: which input raises which exception
- expected accuracy: discretisation order, or the tolerance class (round-off, correlation
  accuracy)
- what is out of scope

If a formula, unit or sign is unclear, list it as an open question instead of choosing.

**STOP 1.** Show the plan and the specification and wait for the user's approval. Apply her
changes to the specification before going on.

## Stage 2: Tests

Delegate to the `test-writer` agent. Give it the approved specification in full and the
names of the existing modules the feature builds on. Do not give it your implementation
ideas, and do not write any implementation before this stage is finished.

When it returns, check that the tests fail because the feature is missing and not because
of an error in the tests. Then show the user:

- the table of tests with the source of each expected value
- the open questions the test-writer raised
- anything in the specification that is not covered by a test

**STOP 2.** Wait for the user's approval of the tests. This is also the natural point for her
to commit them.

## Stage 3: Implementation

If the change is meant to leave existing results untouched, record the baseline first:
`.venv/bin/python tests/tools/compare_trees.py record all`.

Implement the feature until `.venv/bin/python -m pytest tests`, `ruff check .` and
`lint-imports` pass.

- Do not edit the tests from stage 2, their tolerances, `tests/factories.py` or
  `tests/reference_data/`. If a test seems wrong, or can only pass with a looser tolerance,
  stop and explain the discrepancy to the user. The tests may be right and the specification
  or your implementation wrong.
- Do not special-case the test inputs. The implementation has to be correct in general.
- Follow the conventions in CLAUDE.md (layers and ports, no print in the domain, YAML input
  registry, SI units, docstrings with units, full-word names, numpy fallback for numba).
- Run the full suite, not only the new tests, so regressions elsewhere show up. It takes
  several minutes; use `-m "not slow"` while iterating and the full suite before stage 4.
- For an opt-in feature, run `compare_trees.py check all` and report the result. If a
  regression case changes although the feature is off, that is a bug, not a reason to
  re-baseline.
- If the feature changes the regression outputs on purpose, do not regenerate the reference
  data. Report the size and location of the differences and leave the decision to the user.

## Stage 4: Review

Delegate to the `code-reviewer` agent. Give it the approved specification and tell it the
change is the uncommitted work in the repository (or everything since the commit the user
made at stop 2), and name the files that belong to it, because the working tree may hold
unrelated untracked files. Do not give it your reasoning or a summary of what you did.

## Stage 5: Fix and report

Go through the findings:

- fix every **blocking** finding and every **should fix** finding you agree with, then run
  `pytest`, `ruff check .` and `lint-imports` again
- if a fix needs a new or changed test, say so and ask the user rather than editing the
  stage 2 tests yourself
- do not silently drop a finding: for each one you did not act on, give the reason

Finish with a report for the user:

1. what was implemented, with the files changed
2. the final pytest, ruff, lint-imports and `compare_trees.py` results
3. the review findings and what happened to each (fixed, not fixed and why, needs your
   decision)
4. deviations from the specification, and open points
5. documentation that should follow: a `CHANGELOG.md` entry, new input keys for
   `docs/yaml_input_key_reference.tex`, model notes in `docs/`
6. a suggested commit message in the repository's style (Conventional Commits, see
   `CONTRIBUTION.md`), e.g. `feat(network): add ...`

Leave all changes uncommitted.
