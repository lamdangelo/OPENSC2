"""Initialization use cases: instantiate the conductors and bring them to
their initial state (formerly Simulation.conductor_instance and
Simulation.conductor_initialization). Depends on the domain and the ports
only; the facade injects the definition loader and the observers."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from opensc2.components.solid.transverse_coupling import (
    POSITION_TOLERANCE,
    build_boundary_patches,
    build_transverse_exchange,
    partner_index,
)
from opensc2.components.solid.winding_pack import (
    parse_winding_pack,
    resolve_contact_components,
    winding_pack_rows,
)
from opensc2.conductor.conductor import Conductor
from opensc2.conductor.conductor_definition import ConductorDefinition
from opensc2.electromagnetics.electromagnetic_flags import CurrentMode
from opensc2.hydraulics.formulation import resolve_hydraulic_formulation
from opensc2.hydraulics.hydraulic_flags import HydraulicFormulation
from opensc2.hydraulics.network.coupling import build_coupled_network
from opensc2.runtime.context import SimulationContext


def instantiate_conductors(
    ctx: SimulationContext,
    conductor_count: int,
    load_definition: Callable[[int], ConductorDefinition],
    conductor_contacts,
    observers,
    observer_target=None,
    winding_pack=None,
) -> None:
    """Build every conductor from its definition and wire its geometry.
    ``winding_pack`` is the raw ``winding_pack:`` section of the deck (or
    None), see :func:`wire_transverse_coupling`."""
    target = ctx if observer_target is None else observer_target
    for counter in range(1, 1 + conductor_count):
        conductor = Conductor(load_definition(counter))
        conductor.initialize_with_simulation(ctx)
        ctx.conductors.append(conductor)
    ctx.conductor_contacts = conductor_contacts
    ctx.transverse_exchange = wire_transverse_coupling(ctx.conductors, winding_pack)
    for conductor in ctx.conductors:
        observers.on_conductor_created(target, conductor)


def generate_winding_pack_rows(conductors, winding_pack) -> dict:
    """Transverse coupling rows of the raw ``winding_pack`` section,
    {(conductor identifier, component identifier): rows}, for the meshed
    ``conductors`` (components.solid.winding_pack). The length of a
    conductor is the extent of its mesh node coordinates (m); the contact
    component is looked up among its solid components.

    Raises:
        ValueError: if the section is invalid, names a conductor that does
            not exist, or its contact component cannot be resolved.
    """
    pack = parse_winding_pack(winding_pack)
    components = {
        conductor.identifier: [
            solid.identifier for solid in conductor.inventory.solids.collection
        ]
        for conductor in conductors
    }
    lengths = {
        conductor.identifier: float(np.ptp(conductor.mesh.node_coordinates))
        for conductor in conductors
    }
    return winding_pack_rows(
        pack, lengths, resolve_contact_components(pack, components)
    )


def wire_transverse_coupling(conductors, winding_pack=None):
    """Resolve the transverse insulation-coupling rows of every solid
    component against the meshes of all conductors (cross-conductor wiring;
    needs every conductor instantiated and meshed).

    The rows of a component come from its ``transverse_coupling_file`` or,
    for the contact components of the optional ``winding_pack`` (raw
    section of the deck), from :func:`generate_winding_pack_rows`; the
    generated rows replace the (empty) ``transverse_coupling_rows`` of the
    component. BOUNDARY rows become the nodal ``transverse_patches`` of
    their component; all other rows are matched into the pairs of the
    returned components.solid.transverse_coupling.TransverseExchange.

    Raises:
        ValueError: see :func:`generate_winding_pack_rows`; also if a
            contact component of the pack has a ``transverse_coupling_file``
            (its contacts would be defined twice).
    """
    partners = partner_index(conductors)
    generated = (
        generate_winding_pack_rows(conductors, winding_pack)
        if winding_pack is not None
        else {}
    )
    rows_by_owner = {}
    for conductor in conductors:
        for solid in conductor.inventory.solids.collection:
            owner = (conductor.identifier, solid.identifier)
            if owner in generated:
                if solid.operations.transverse_coupling_file:
                    raise ValueError(
                        f"winding_pack: {owner[0]}/{owner[1]} is a contact "
                        "component of the winding pack and also has the "
                        "transverse_coupling_file "
                        f"{solid.operations.transverse_coupling_file!r}; "
                        "use one of the two"
                    )
                solid.transverse_coupling_rows = generated[owner]
            # Generated interval ends are computed turn boundaries: match
            # them to the nodes within the position tolerance. Patch files
            # keep the exact comparison.
            solid.transverse_patches = build_boundary_patches(
                solid.transverse_coupling_rows,
                conductor.mesh.node_coordinates,
                tolerance=POSITION_TOLERANCE if owner in generated else 0.0,
            )
            rows_by_owner[owner] = solid.transverse_coupling_rows
    return build_transverse_exchange(rows_by_owner, partners)


def initialize_conductors(
    ctx: SimulationContext,
    network_mapping: Optional[dict],
    observers,
    observer_target=None,
    report=print,
) -> None:
    """Initial state of every conductor, the heat-source containers and the
    optional hydraulic network."""
    target = ctx if observer_target is None else observer_target
    # Resolve the declared hydraulic formulation of every conductor before
    # any initialization work: the solution seeding inside
    # cond.initialization already depends on it. A conductor counts as
    # network-coupled when the (YAML-only) hydraulic_network section
    # declares a port on it; the network itself is built further below.
    ported_conductor_identifiers = set()
    if network_mapping is not None:
        ported_conductor_identifiers = {
            port.get("conductor") for port in network_mapping.get("ports", [])
        }
    for cond in ctx.conductors:
        coupling_enabled = cond.identifier in ported_conductor_identifiers
        cond.set_hydraulic_formulation(
            resolve_hydraulic_formulation(
                cond.inputs.hydraulic_formulation,
                coupling_enabled,
                cond.inputs.explicit_mass_flow_formulation,
            )
        )
        declared = cond.inputs.hydraulic_formulation
        reason = (
            f"auto: network coupling {'declared' if coupling_enabled else 'absent'}"
            if declared is HydraulicFormulation.AUTO
            else "explicit input"
        )
        report(
            f"Conductor {cond.identifier}: hydraulic formulation "
            f"'{cond.hydraulic_formulation.value}' ({reason}).\n"
        )
    for cond in ctx.conductors:
        # ** INITIALIZATION **
        ctx.simulation_time = [0.0]
        ctx.num_step = 0
        cond.initialization(ctx)
        observers.on_conductor_initialized(target, cond)
        # Use the electric method only if needed, i.e. the user specifies a
        # current.
        if cond.inputs.current_mode != CurrentMode.CURRENT_NOT_DEFINED:
            cond.eval_total_operating_current()
            cond.electric_method()
        else:
            # Solid component thermophysical, electromagnetic and critical
            # properties are updated in operating_conditions_em, which
            # electric_method calls in all the other cases.
            cond.operating_conditions_em()
        observers.on_initial_state(target, cond)
        # ** END INITIALIZATION **

    # Heat-source containers (one per conductor; the number of columns is
    # the number of SolidComponent equations, see numerics build_svec).
    ctx.qsources = dict()
    number = len(ctx.conductors)
    if number == 1:
        ctx.qsources[cond.identifier] = np.zeros(
            (cond.mesh.number_of_nodes, cond.equation_counts.solid_equations)
        )
    else:
        contacts = np.asarray(ctx.conductor_contacts)
        for rr in range(number):
            cond_r = ctx.conductors[rr]
            if all(contacts[rr, :]) == 0:
                # No contact between cond_r and all the others.
                ctx.qsources[cond_r.identifier] = np.zeros(
                    (cond_r.mesh.number_of_nodes, cond_r.equation_counts.solid_equations)
                )
            else:
                for cc in range(rr + 1, number):
                    cond_c = ctx.conductors[cc]
                    if contacts[rr, cc] == 1:
                        raise ValueError(
                            "Multi conductors with thermal contact: not yet managed the situation, need to build dict_qsource properly!!"
                        )
                    else:
                        ctx.qsources[f"{cond_r.identifier}_{cond_c.identifier}"] = np.zeros(
                            (cond_r.mesh.number_of_nodes, cond_r.equation_counts.solid_equations)
                        )
                        raise ValueError(
                            "Multi conductors with thermal contact: not yet managed the situation, need to build dict_qsource properly!!"
                        )

    # Build, resolve and initialize the optional hydraulic network coupled
    # to conductor channel ends. Must run after the conductor loop above:
    # the port resolution reuses the boundary-condition equation indices and
    # the initial flow built there.
    if network_mapping is not None:
        ctx.hydraulic_network = build_coupled_network(ctx, network_mapping)
        observers.on_network_built(target)
