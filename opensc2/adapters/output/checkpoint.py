"""Autosave checkpoints and restart of a simulation run.

A checkpoint is a single ``np.savez`` archive of every quantity that evolves
across time steps and is not recomputed deterministically at the start of a
step: the time-integration history, the per-conductor counters and diagnostic
accumulators, the multi-level heat-source arrays and the dB/dt cache of the
solid components, the coolant primary fields, the electric solution, and the
hydraulic-network state. Everything else (material properties, heat transfer
coefficients, friction factors, Gauss-point averages, ...) is rebuilt each
step from this state, so a restarted run continues bit-identically.

Writing happens every ``AUTOSAVE_INTERVAL`` accepted time steps, after the
time-evolution buffers have been flushed to file (the caller's duty), so a
checkpoint never has to carry buffered output rows: the output files are
complete up to the checkpoint time by construction. On restart the normal
(deterministic) initialization runs first, then :func:`restore_from_checkpoint`
overwrites the evolving state and truncates the output files to the
checkpoint time, and the time loop continues as if never interrupted.

Restart is refused when the checkpoint was written by an incompatible
configuration (schema version, integration method, or - once the selectable
hydraulic formulation exists - a mismatched formulation): converting state
between formulations would be inconsistent with the stored history levels.
"""

import os
import re
from pathlib import Path

import numpy as np

from opensc2.adapters.fluid_properties import coolprop_provider as cpi
from opensc2.hydraulics import hydraulics

CHECKPOINT_SCHEMA_VERSION = 1

_CHECKPOINT_NAME_PATTERN = re.compile(r"^checkpoint_step_(\d{8})\.npz$")

# Number of most recent checkpoints kept on disk; older ones are pruned
# after a new checkpoint has been written successfully.
_CHECKPOINTS_KEPT = 2

# Optional per-solid multi-level heat-source arrays (missing when the
# component never carried a transport current).
_SOLID_NODE_FIELD_NAMES = ("JHTFLX", "EEXT", "EJHT", "total_linear_power_el_cond")
_SOLID_GAUSS_FIELD_NAMES = ("linear_power_el_resistance",)
_FIELD_RATE_ATTRIBUTES = (
    "_field_rate_field_old",
    "_field_rate_time_old",
    "_field_rate_time",
    "_field_rate_value",
    "_field_rate_interval",
)
# Per-family nodal magnetisation of the relaxation coupling-loss model
# (StrandComponent.get_coupling_loss with a relaxation time); stored as one
# (families, nodes) array.
_COUPLING_MAGNETISATION_ATTRIBUTE = "_coupling_magnetisation"


def checkpoint_file_name(step: int) -> str:
    return f"checkpoint_step_{step:08d}.npz"


def _put(state: dict, key: str, value) -> None:
    """Store ``value`` under ``key``; ``None`` values are simply skipped
    (the loader leaves the corresponding attribute at its initialization
    default, which is ``None`` for every optional quantity)."""
    if value is not None:
        state[key] = np.asarray(value)


def _collect_conductor_state(state: dict, conductor) -> None:
    prefix = f"conductor/{conductor.identifier}"
    _put(state, f"{prefix}/method", conductor.inputs.thermohydraulic_method.value)
    _put(state, f"{prefix}/solution", conductor.time_integration.solution)
    _put(state, f"{prefix}/load_vector", conductor.time_integration.load_vector)
    _put(
        state,
        f"{prefix}/adams_moulton_matrices",
        conductor.time_integration.adams_moulton_matrices,
    )
    _put(state, f"{prefix}/time_step", conductor.time_state.time_step)
    _put(state, f"{prefix}/previous_time_step", conductor.time_state.previous_time_step)
    _put(
        state,
        f"{prefix}/local_truncation_error_ratio",
        conductor.time_state.local_truncation_error_ratio,
    )
    _put(state, f"{prefix}/cond_time", np.asarray(conductor.time_state.cond_time))
    _put(state, f"{prefix}/cond_num_step", conductor.time_state.cond_num_step)
    _put(state, f"{prefix}/equation_eigenvalues", conductor.time_state.equation_eigenvalues)
    _put(state, f"{prefix}/enthalpy_balance", conductor.balances.enthalpy_balance)
    _put(state, f"{prefix}/enthalpy_out", conductor.balances.enthalpy_out)
    _put(state, f"{prefix}/enthalpy_inl", conductor.balances.enthalpy_inl)
    _put(state, f"{prefix}/i_save", conductor.save_schedule.i_save)
    _put(state, f"{prefix}/num_step_save", conductor.save_schedule.num_step_save)
    _put(state, f"{prefix}/electric_time", conductor.electric.electric_time)
    _put(state, f"{prefix}/cond_el_num_step", conductor.electric.cond_el_num_step)
    _put(
        state,
        f"{prefix}/electric_solution",
        conductor.electric.electric_solution,
    )
    formulation = getattr(conductor, "hydraulic_formulation", None)
    if formulation is not None:
        _put(state, f"{prefix}/hydraulic_formulation", formulation.value)

    for f_comp in conductor.inventory.fluids.collection:
        fluid_prefix = f"{prefix}/fluid/{f_comp.identifier}"
        fields = f_comp.coolant.node_fields
        _put(state, f"{fluid_prefix}/velocity", fields.velocity)
        _put(state, f"{fluid_prefix}/pressure", fields.pressure)
        _put(state, f"{fluid_prefix}/temperature", fields.temperature)
        if "mass_flow_rate" in fields:
            # Native unknown of the mass-flow formulations: the per-step
            # refresh derives the velocity from it, so it must be restored
            # exactly (a stale value would silently replace the velocity
            # and the Reynolds number on the first restarted step).
            _put(state, f"{fluid_prefix}/mass_flow_rate", fields.mass_flow_rate)

    for s_comp in conductor.inventory.solids.collection:
        solid_prefix = f"{prefix}/solid/{s_comp.identifier}"
        _put(state, f"{solid_prefix}/temperature", s_comp.node_fields.temperature)
        for name in _SOLID_NODE_FIELD_NAMES:
            _put(
                state,
                f"{solid_prefix}/node/{name}",
                getattr(s_comp.node_fields, name, None),
            )
        for name in _SOLID_GAUSS_FIELD_NAMES:
            _put(
                state,
                f"{solid_prefix}/gauss/{name}",
                getattr(s_comp.gauss_fields, name, None),
            )
        for name in _FIELD_RATE_ATTRIBUTES:
            _put(state, f"{solid_prefix}{name}", getattr(s_comp, name, None))
        magnetisation = getattr(s_comp, _COUPLING_MAGNETISATION_ATTRIBUTE, None)
        if magnetisation:
            _put(
                state,
                f"{solid_prefix}/coupling_magnetisation",
                np.array([np.ravel(row) for row in magnetisation]),
            )


def _collect_network_state(state: dict, network) -> None:
    _put(state, "network/node_pressure", network.node_pressure)
    _put(state, "network/branch_mass_flow", network.branch_mass_flow)
    _put(state, "network/node_temperature", network.node_temperature)
    _put(
        state,
        "network/node_advective_temperature_rate",
        network.node_advective_temperature_rate,
    )
    _put(state, "network/solution_history", network._solution_history)
    _put(state, "network/previous_source", network._previous_source)
    _put(state, "network/last_source", network._last_source)
    _put(state, "network/num_step", network.num_step)
    _put(state, "network/previous_time_step", network.previous_time_step)
    if network.relief_valve_open:
        _put(
            state,
            "network/relief_valve_branches",
            np.asarray(sorted(network.relief_valve_open), dtype=int),
        )
        _put(
            state,
            "network/relief_valve_open",
            np.asarray(
                [network.relief_valve_open[b] for b in sorted(network.relief_valve_open)],
                dtype=bool,
            ),
        )


class InMemoryStateSnapshot:
    """In-memory copy of the evolving simulation state, used by the transient
    loop to roll a rejected time step back (ports.state_snapshot).

    The snapshot holds exactly the quantities of a checkpoint (conductors
    and hydraulic network), so a rolled-back step restarts from the same
    state a restarted run would; the clock and the step counters of the
    simulation itself are handled by the transient loop.
    """

    @staticmethod
    def capture(simulation) -> dict:
        state: dict = {}
        for conductor in simulation.list_of_Conductors:
            _collect_conductor_state(state, conductor)
        if simulation.hydraulic_network is not None:
            _collect_network_state(state, simulation.hydraulic_network)
        # _put stores views of the live arrays; the snapshot must not alias
        # the state the rejected step is about to overwrite.
        return {key: np.array(value, copy=True) for key, value in state.items()}

    @staticmethod
    def restore(simulation, state: dict) -> None:
        # Restore from a private copy: some quantities are handed over by
        # reference, and the same snapshot may be restored more than once.
        fresh = {key: value.copy() for key, value in state.items()}
        for conductor in simulation.list_of_Conductors:
            _restore_conductor_state(fresh, conductor)
            prefix = f"conductor/{conductor.identifier}"
            for s_comp in conductor.inventory.solids.collection:
                # Optional caches created during the rejected step (absent
                # from the snapshot) are removed again; the components test
                # for them with hasattr.
                solid_prefix = f"{prefix}/solid/{s_comp.identifier}"
                for name in _FIELD_RATE_ATTRIBUTES:
                    if f"{solid_prefix}{name}" not in fresh and hasattr(s_comp, name):
                        delattr(s_comp, name)
                if f"{solid_prefix}/coupling_magnetisation" not in fresh and hasattr(
                    s_comp, _COUPLING_MAGNETISATION_ATTRIBUTE
                ):
                    delattr(s_comp, _COUPLING_MAGNETISATION_ATTRIBUTE)
        if simulation.hydraulic_network is not None:
            _restore_network_state(fresh, simulation.hydraulic_network)


def write_checkpoint(simulation) -> Path:
    """Write a checkpoint of the current simulation state and prune old ones.

    The archive is written to a temporary name and moved into place
    atomically, so a run killed mid-write never corrupts the newest
    checkpoint on disk.
    """
    directory = Path(simulation.dict_path["Checkpoints_dir"])
    directory.mkdir(parents=True, exist_ok=True)

    state: dict = {
        "manifest/schema_version": np.asarray(CHECKPOINT_SCHEMA_VERSION),
        "manifest/step": np.asarray(simulation.num_step),
        "manifest/time": np.asarray(simulation.simulation_time[-1]),
        "manifest/tend": np.asarray(simulation.transient_input["TEND"]),
        "manifest/rejected_steps": np.asarray(
            getattr(simulation, "rejected_steps", 0)
        ),
    }
    for conductor in simulation.list_of_Conductors:
        _collect_conductor_state(state, conductor)
    if simulation.hydraulic_network is not None:
        _collect_network_state(state, simulation.hydraulic_network)

    target = directory / checkpoint_file_name(simulation.num_step)
    temporary = directory / (target.name + ".tmp.npz")
    with open(temporary, "wb") as stream:
        np.savez(stream, **state)
    os.replace(temporary, target)

    for stale in list_checkpoints(directory)[:-_CHECKPOINTS_KEPT]:
        stale.unlink()
    return target


def list_checkpoints(directory) -> list:
    """Checkpoint files in ``directory``, oldest first."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    matches = [
        (int(match.group(1)), path)
        for path in directory.iterdir()
        if (match := _CHECKPOINT_NAME_PATTERN.match(path.name))
    ]
    return [path for _, path in sorted(matches)]


def _get(archive, key: str, default=None):
    if key in archive:
        value = archive[key]
        return value.item() if value.ndim == 0 else value
    return default


def _restore_conductor_state(archive, conductor) -> None:
    prefix = f"conductor/{conductor.identifier}"
    if f"{prefix}/solution" not in archive:
        raise ValueError(
            f"Checkpoint holds no state for conductor {conductor.identifier!r}:"
            " the input deck does not match the checkpointed run."
        )
    stored_method = _get(archive, f"{prefix}/method")
    if stored_method != conductor.inputs.thermohydraulic_method.value:
        raise ValueError(
            f"Checkpoint of conductor {conductor.identifier!r} was written "
            f"with integration method {stored_method!r}, but the input deck "
            f"declares {conductor.inputs.thermohydraulic_method.value!r}; "
            "restart requires the identical method."
        )
    stored_formulation = _get(archive, f"{prefix}/hydraulic_formulation")
    active_formulation = getattr(conductor, "hydraulic_formulation", None)
    if stored_formulation is not None and active_formulation is not None:
        if stored_formulation != active_formulation.value:
            raise ValueError(
                f"Checkpoint of conductor {conductor.identifier!r} was "
                f"written with hydraulic formulation {stored_formulation!r}, "
                f"but this run resolves to {active_formulation.value!r}; "
                "state is not converted between formulations - restart with "
                "the original formulation instead."
            )

    conductor.time_integration.solution[...] = archive[f"{prefix}/solution"]
    conductor.time_integration.load_vector[...] = archive[f"{prefix}/load_vector"]
    if f"{prefix}/adams_moulton_matrices" in archive:
        conductor.time_integration.adams_moulton_matrices[...] = archive[
            f"{prefix}/adams_moulton_matrices"
        ]
    conductor.time_state.time_step = _get(archive, f"{prefix}/time_step")
    conductor.time_state.previous_time_step = _get(archive, f"{prefix}/previous_time_step")
    conductor.time_state.local_truncation_error_ratio = _get(
        archive, f"{prefix}/local_truncation_error_ratio"
    )
    conductor.time_state.cond_time = list(archive[f"{prefix}/cond_time"])
    conductor.time_state.cond_num_step = _get(archive, f"{prefix}/cond_num_step")
    conductor.time_state.equation_eigenvalues[...] = archive[f"{prefix}/equation_eigenvalues"]
    conductor.balances.enthalpy_balance = _get(archive, f"{prefix}/enthalpy_balance")
    conductor.balances.enthalpy_out = _get(archive, f"{prefix}/enthalpy_out")
    conductor.balances.enthalpy_inl = _get(archive, f"{prefix}/enthalpy_inl")
    conductor.save_schedule.i_save = _get(archive, f"{prefix}/i_save")
    conductor.save_schedule.num_step_save[...] = archive[f"{prefix}/num_step_save"]
    conductor.electric.electric_time = _get(archive, f"{prefix}/electric_time")
    conductor.electric.cond_el_num_step = _get(archive, f"{prefix}/cond_el_num_step")
    if f"{prefix}/electric_solution" in archive:
        conductor.electric.electric_solution = archive[f"{prefix}/electric_solution"]

    for f_comp in conductor.inventory.fluids.collection:
        fluid_prefix = f"{prefix}/fluid/{f_comp.identifier}"
        fields = f_comp.coolant.node_fields
        fields.velocity = archive[f"{fluid_prefix}/velocity"].copy()
        fields.pressure = archive[f"{fluid_prefix}/pressure"].copy()
        fields.temperature = archive[f"{fluid_prefix}/temperature"].copy()
        if f"{fluid_prefix}/mass_flow_rate" in archive:
            fields.mass_flow_rate = archive[f"{fluid_prefix}/mass_flow_rate"].copy()
        elif "mass_flow_rate" in fields:
            # Checkpoint written before the mass flow rate was stored:
            # rebuild it from the restored velocity and the density at the
            # restored (p, T), the inverse of the per-step refresh (exact
            # up to roundoff, which is far below the stale-value error).

            density = cpi.compute_mass_density(
                f_comp.coolant.fluid_type, fields.temperature, fields.pressure
            )
            fields.mass_flow_rate = hydraulics.compute_mass_flow_rate(
                f_comp.coolant.inputs.cross_section, fields.velocity, density
            )

    for s_comp in conductor.inventory.solids.collection:
        solid_prefix = f"{prefix}/solid/{s_comp.identifier}"
        s_comp.node_fields.temperature = archive[
            f"{solid_prefix}/temperature"
        ].copy()
        for name in _SOLID_NODE_FIELD_NAMES:
            if f"{solid_prefix}/node/{name}" in archive:
                getattr(s_comp.node_fields, name)[...] = archive[
                    f"{solid_prefix}/node/{name}"
                ]
        for name in _SOLID_GAUSS_FIELD_NAMES:
            if f"{solid_prefix}/gauss/{name}" in archive:
                getattr(s_comp.gauss_fields, name)[...] = archive[
                    f"{solid_prefix}/gauss/{name}"
                ]
        for name in _FIELD_RATE_ATTRIBUTES:
            if f"{solid_prefix}{name}" in archive:
                setattr(s_comp, name, _get(archive, f"{solid_prefix}{name}"))
        if f"{solid_prefix}/coupling_magnetisation" in archive:
            setattr(
                s_comp,
                _COUPLING_MAGNETISATION_ATTRIBUTE,
                [row.copy() for row in archive[f"{solid_prefix}/coupling_magnetisation"]],
            )


def _restore_network_state(archive, network) -> None:
    if "network/node_pressure" not in archive:
        raise ValueError(
            "The input deck declares a hydraulic network but the checkpoint "
            "holds no network state: it does not match the checkpointed run."
        )
    network.node_pressure[...] = archive["network/node_pressure"]
    network.branch_mass_flow[...] = archive["network/branch_mass_flow"]
    network.node_temperature[...] = archive["network/node_temperature"]
    if "network/node_advective_temperature_rate" not in archive:
        raise ValueError(
            "The checkpoint predates the isentropic node compliance of the "
            "hydraulic network (it stores the total node temperature rate, "
            "not its advective part) and cannot be restarted with this "
            "version: rerun the producing simulation."
        )
    network.node_advective_temperature_rate[...] = archive[
        "network/node_advective_temperature_rate"
    ]
    network._solution_history[...] = archive["network/solution_history"]
    network._previous_source = _get(archive, "network/previous_source")
    network._last_source = _get(archive, "network/last_source")
    network.num_step = _get(archive, "network/num_step")
    network.previous_time_step = _get(archive, "network/previous_time_step")
    if "network/relief_valve_branches" in archive:
        branches = archive["network/relief_valve_branches"]
        opened = archive["network/relief_valve_open"]
        for branch, is_open in zip(branches, opened):
            network.relief_valve_open[int(branch)] = bool(is_open)


def restore_from_checkpoint(simulation) -> float:
    """Overwrite the freshly initialized simulation state from the newest
    checkpoint and truncate the output files to the checkpoint time.

    Returns the checkpoint time. Must run after ``conductor_initialization``
    (which builds every object and resets the counters this function
    overwrites) and before ``conductor_solution``.
    """
    directory = Path(simulation.dict_path["Checkpoints_dir"])
    checkpoints = list_checkpoints(directory)
    if not checkpoints:
        raise FileNotFoundError(
            f"RESTART is set but no checkpoint exists under {directory}. "
            "Run with autosave_interval first, or unset restart."
        )
    newest = checkpoints[-1]
    with np.load(newest, allow_pickle=False) as archive:
        schema_version = _get(archive, "manifest/schema_version")
        if schema_version != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"{newest.name}: checkpoint schema version {schema_version} "
                f"does not match this code ({CHECKPOINT_SCHEMA_VERSION})."
            )
        checkpoint_time = _get(archive, "manifest/time")
        simulation.num_step = _get(archive, "manifest/step")
        # Absent in checkpoints written before step rejection existed.
        simulation.rejected_steps = _get(archive, "manifest/rejected_steps", 0)
        simulation.simulation_time = [checkpoint_time]
        for conductor in simulation.list_of_Conductors:
            _restore_conductor_state(archive, conductor)
        if simulation.hydraulic_network is not None:
            _restore_network_state(archive, simulation.hydraulic_network)

    for conductor in simulation.list_of_Conductors:
        _reject_finalized_run(simulation, conductor)
        _truncate_conductor_outputs(simulation, conductor, checkpoint_time)

    print(
        f"Restart: resuming from {newest.name} "
        f"(t = {checkpoint_time} s, step {simulation.num_step}).\n"
    )
    return checkpoint_time


# --------------------------------------------------------------------------
# Output-file truncation
# --------------------------------------------------------------------------

_SPATIAL_SAVE_STEP_PATTERN = re.compile(r"_\((\d+)\)_(?:gauss_)?sd\.tsv$")


def _reject_finalized_run(simulation, conductor) -> None:
    """Decide whether a run whose post-processing already completed can
    still be continued.

    ``reorganize_spatial_distribution`` consumes (deletes) the raw per-step
    spatial-distribution files. When the consolidated files it produced are
    still on disk, a continuation is possible: the consolidated columns up
    to the checkpoint time are kept (see ``_truncate_conductor_outputs``)
    and the post-processing of the continued run appends its own saves to
    them (``conductor.time_state.restart_after_finalization`` tells the writer to
    merge). When neither the raw files nor the consolidated ones exist the
    saved history is lost and the restart is refused.
    """
    conductor.time_state.restart_after_finalization = False
    if conductor.inventory.fluids.collection:
        reference_component = conductor.inventory.fluids.collection[0]
    else:
        reference_component = conductor.inventory.solids.collection[0]
    spatial_dir = Path(
        simulation.dict_path[
            f"Output_Spatial_distribution_{conductor.identifier}_dir"
        ]
    )
    for save_index in range(conductor.save_schedule.i_save):
        step_number = conductor.save_schedule.num_step_save[save_index]
        raw_file = spatial_dir / (
            f"{reference_component.identifier}_({step_number})_sd.tsv"
        )
        if raw_file.is_file():
            continue
        consolidated = spatial_dir / (
            f"{reference_component.identifier}_temperature_sd.tsv"
        )
        if consolidated.is_file():
            conductor.time_state.restart_after_finalization = True
            print(
                f"Restart: conductor {conductor.identifier!r} was already "
                "finalized; its consolidated spatial files up to the "
                "checkpoint time are kept and the continuation appends to "
                "them.\n"
            )
            return
        raise RuntimeError(
            f"Cannot restart conductor {conductor.identifier!r}: the raw "
            f"spatial save {raw_file.name} is missing and no consolidated "
            "spatial file exists either - the saved history of this run is "
            "lost. Rerun from scratch instead."
        )


def _truncate_conductor_outputs(simulation, conductor, checkpoint_time) -> None:
    """Drop output content produced after the checkpoint time.

    Time-evolution files get every data row with time > checkpoint time
    removed (line-based, so the kept prefix stays byte-identical); spatial
    distribution files stamped with a step counter beyond the checkpoint are
    deleted (the resumed run regenerates them at the same names).
    """
    time_evolution_dir = simulation.dict_path[
        f"Output_Time_evolution_{conductor.identifier}_dir"
    ]
    for path in sorted(Path(time_evolution_dir).glob("*.tsv")):
        _truncate_time_column_file(path, checkpoint_time)

    spatial_dir = Path(
        simulation.dict_path[
            f"Output_Spatial_distribution_{conductor.identifier}_dir"
        ]
    )
    for path in sorted(spatial_dir.glob("*.tsv")):
        match = _SPATIAL_SAVE_STEP_PATTERN.search(path.name)
        if match and int(match.group(1)) > conductor.time_state.cond_num_step:
            path.unlink()
        elif not match and conductor.time_state.restart_after_finalization:
            # Consolidated file of a finalized run: keep the columns up to
            # the checkpoint time (Time_sd_actual.tsv is a time-column
            # file and is handled below).
            _truncate_time_labelled_columns(path, checkpoint_time)
    _truncate_time_column_file(
        spatial_dir / "Time_sd_actual.tsv", checkpoint_time
    )


_TIME_LABEL_PATTERN = re.compile(r"^time = ([0-9.eE+-]+) \(s\)$")


def _truncate_time_labelled_columns(path, checkpoint_time) -> None:
    """Drop the columns labelled ``time = X (s)`` with X > checkpoint_time
    from a consolidated spatial file; files with other headers are left
    untouched."""
    path = Path(path)
    if not path.is_file():
        return
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
    labels = [_TIME_LABEL_PATTERN.match(column.strip()) for column in header]
    if not header or not all(labels):
        return
    keep = [
        column
        for column, match in zip(header, labels)
        if float(match.group(1)) <= checkpoint_time * (1.0 + 1e-12)
    ]
    if len(keep) == len(header):
        return
    import pandas as pd

    frame = pd.read_csv(path, sep="\t", float_precision="round_trip")
    frame[keep].to_csv(path, sep="\t", index=False)


def _truncate_time_column_file(path, checkpoint_time) -> None:
    """Remove trailing rows with time > checkpoint_time from a tsv whose
    first column is a time in seconds; files without such a column (or
    absent files) are left untouched. Kept lines are preserved verbatim."""
    path = Path(path)
    if not path.is_file():
        return
    lines = path.read_text().splitlines(keepends=True)
    kept = []
    for line_number, line in enumerate(lines):
        first_field = line.split("\t", 1)[0].strip()
        try:
            time_value = float(first_field)
        except ValueError:
            if line_number == 0:
                kept.append(line)  # header
                continue
            return  # not a time-column file: leave untouched
        if time_value > checkpoint_time * (1.0 + 1e-12):
            break
        kept.append(line)
    if len(kept) < len(lines):
        path.write_text("".join(kept))
