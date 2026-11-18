"""Rejection of time steps that violate the adaptive time-stepping tolerance.

With the error-controlled adaptive time stepping (IADAPTIME == 4) a step
whose local truncation error ratio exceeds the tolerance is rolled back and
recomputed with a finer step. Two properties are checked on the shortened
CASE_1 scenario, plain and network-coupled:

* the rollback is exact: a step rejected and recomputed with the SAME time
  step leaves an Output tree byte-identical to the run without rejection;
* the control is effective: every accepted step satisfies the tolerance or
  already sits at the minimum time step, and the number of rejections is
  recorded and reported in simulation.log after the total time steps.
"""

from pathlib import Path

import pytest
import yaml

import opensc2.application.transient_loop as transient_loop
from opensc2.adapters.input import yaml_input_registry
from opensc2.simulation import Simulation

from test_checkpoint_restart import output_tree_hashes
from test_network_coupling import (
    NETWORK_SECTION,
    prepare_run_directory,
    run_simulation,
)

MINIMUM_STEP = 1.0e-3
MAXIMUM_STEP = 0.5
TOLERANCE = 1.0e-6


def set_error_controlled_stepping(run_directory: Path) -> None:
    simulation_file = run_directory / "simulation.yaml"
    document = yaml.safe_load(simulation_file.read_text())
    document["simulation"]["time_stepping"].update(
        adaptivity="ERROR_CONTROLLED",
        minimum_step=MINIMUM_STEP,
        maximum_step=MAXIMUM_STEP,
        tolerance=TOLERANCE,
    )
    simulation_file.write_text(yaml.safe_dump(document, sort_keys=False))
    yaml_input_registry._registry_cache.clear()


def prepare(tmp_path, name, network_section):
    run_directory = prepare_run_directory(
        tmp_path, name, network_section=network_section
    )
    set_error_controlled_stepping(run_directory)
    return run_directory


@pytest.mark.parametrize(
    "network_section", [None, NETWORK_SECTION], ids=["plain", "coupled"]
)
def test_rollback_of_a_rejected_step_is_exact(tmp_path, monkeypatch, network_section):
    forced_steps = (3, 4, 9)

    # Reference: no step is ever rejected.
    monkeypatch.setattr(
        transient_loop, "step_violates_tolerance", lambda conductor, settings: False
    )
    reference_directory = prepare(tmp_path, "reference", network_section)
    reference = run_simulation(reference_directory)
    assert reference.rejected_steps == 0

    # Forced: the listed steps are rejected once (step 4 twice) and
    # recomputed with an unchanged time step.
    attempts = {}

    def violates(conductor, settings):
        step = conductor.time_state.cond_num_step
        attempts[step] = attempts.get(step, 0) + 1
        allowed = 2 if step == 4 else 1
        return step in forced_steps and attempts[step] <= allowed

    monkeypatch.setattr(transient_loop, "step_violates_tolerance", violates)
    monkeypatch.setattr(
        transient_loop,
        "reduced_time_step_after_rejection",
        lambda rejected_time_step, error_ratio, settings: rejected_time_step,
    )
    forced_directory = prepare(tmp_path, "forced", network_section)
    forced = run_simulation(forced_directory)
    assert forced.rejected_steps == len(forced_steps) + 1
    assert forced.num_step == reference.num_step

    reference_hashes = output_tree_hashes(reference_directory)
    forced_hashes = output_tree_hashes(forced_directory)
    differing = sorted(
        name
        for name in set(reference_hashes) | set(forced_hashes)
        if reference_hashes.get(name) != forced_hashes.get(name)
    )
    assert not differing, (
        "a rejected and identically recomputed step changed the results; "
        f"differing files: {differing}"
    )


@pytest.mark.parametrize(
    "network_section", [None, NETWORK_SECTION], ids=["plain", "coupled"]
)
def test_accepted_steps_satisfy_the_tolerance(tmp_path, network_section):
    run_directory = prepare(tmp_path, "controlled", network_section)
    accepted = []

    def record(simulation):
        # Called before every step: the state is the last accepted step.
        if simulation.num_step > 0:
            conductor = simulation.list_of_Conductors[0]
            accepted.append(
                (
                    conductor.time_state.time_step,
                    conductor.time_state.local_truncation_error_ratio,
                )
            )
        return False

    simulation = Simulation(str(run_directory), step_callback=record)
    simulation.run()

    assert simulation.rejected_steps > 0, "scenario does not exercise the rejection"
    for time_step, error_ratio in accepted:
        assert (
            error_ratio is None
            or error_ratio <= TOLERANCE
            or time_step <= MINIMUM_STEP * (1.0 + 1.0e-12)
        ), f"accepted step {time_step} s violates the tolerance: {error_ratio}"

    log_files = list(run_directory.glob("*/*/simulation.log")) + list(
        run_directory.glob("*/*/*/simulation.log")
    )
    assert len(log_files) == 1, log_files
    lines = log_files[0].read_text().splitlines()
    total_index = next(
        index for index, line in enumerate(lines) if line.startswith("Total time steps")
    )
    assert lines[total_index] == f"Total time steps        : {simulation.num_step}"
    assert (
        lines[total_index + 1]
        == f"Rejected time steps     : {simulation.rejected_steps}"
    )
