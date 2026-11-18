"""Standalone solver of the lumped-parameter hydraulic network (stage 0 of
the hydraulic field-circuit coupling).

Formulation: hydraulic modified nodal analysis in the unknown vector

    x = [pressure at the internal nodes | mass flow rate in the branches]

with the reservoir pressures acting as fixed sources. Mass balance of
internal node i (the KCL analog, with the compliance of a real-fluid
volume):

    C_i dp_i/dt + sum_b N[i, b] * mdot_b = q_i,   C_i = V_i * (rho*kappa_s)_old

(isentropic compliance and an advective-heating part of q_i, see the
energy transport paragraph below)

and momentum balance of branch b oriented from node u to node v (the KVL +
resistance/inertance analog):

    L_b dmdot_b/dt + R_b * mdot_b - (p_u - p_v) = dp_source_b

where N is the oriented incidence matrix (+1 leaving, -1 entering), L_b the
inertance (length/cross_section for pipes; the density cancels in the
mass-flow formulation) and R_b the Picard-linearized resistance. Every
coefficient is frozen at the previous state -- density, viscosity and
compressibility through the shared CoolProp interface (same
cached property table as the channels), the friction factor at the previous
Reynolds number times the previous flow magnitude -- exactly the
linearize-at-old-state pattern of the 1D solver (see
hydraulics.momentum_equation.build_smat_fluid_momentum). One linear solve
advances a time step; there is no sub-iteration.

Energy transport (stage 4): the internal node temperatures are advanced by
a segregated backward Euler step of the node enthalpy balances after every
pressure/flow solve (:meth:`update_node_temperatures`) -- inflows carry
the upstream temperature, outflows the node's own well-mixed temperature,
and the pressure work V beta T dp/dt of the rigid volume enters as an
explicit source built from the pressure rate of the solve just completed.
The node mass storage depends on the temperature as well,

    d(rho V)/dt = V * (rho kappa_T dp/dt - rho beta dT/dt),

and dT/dt is eliminated with the node enthalpy balance
rho V cp dT/dt = H_adv + V beta T dp/dt (H_adv the advective heating
sum_inflows mdot_in cp (T_up - T_n)):

    d(rho V)/dt = V rho kappa_s dp/dt - (beta / cp) * H_adv,
    kappa_s = kappa_T - beta^2 T / (rho cp).

The pressure part of the temperature dependence is therefore implicit, as
the isentropic compliance C = V rho kappa_s of the mass matrix; only the
advective heating remains as an explicit known source of the mass balance
(heating a node by hot inflow acts as a mass source pushing flow out),
taken from the temperature update of the previous step.

Time discretization mirrors the conductor (theta family and variable-step
BDF2, selected with conductor_flags.MethodFlag). Rows without a storage
term (zero-volume junctions, zero-inertance branches) are algebraic
constraints of the resulting DAE and are always enforced fully implicitly,
so that e.g. Crank-Nicolson cannot sustain an oscillating constraint
residual.
"""

from dataclasses import dataclass

import numpy as np

from opensc2.ports.fluid_properties import FluidPropertyProvider, provider_for
from opensc2.conductor.conductor_flags import MethodFlag
from opensc2.hydraulics.friction_factor_factory import FrictionFactorFactory
from opensc2.hydraulics.friction_factor_models import FrictionFactorModelType
from opensc2.hydraulics.network.network_inputs import (
    HydraulicNetworkInput,
    NetworkBranchKind,
    NetworkNodeKind,
)

# Reynolds number floor of the pipe resistance evaluation. In the laminar
# regime the product f(Re) * mdot is constant (f ~ 1/Re), so any floor
# inside that regime returns the exact laminar (Hagen-Poiseuille)
# resistance; it also keeps the resistance nonzero at zero-flow startup.
LAMINAR_REYNOLDS_FLOOR = 10.0

# Linear resistance presented by a closed (or reverse-flowing) relief
# valve, Pa/(kg/s): effectively no flow, same order as the check-valve
# reverse resistances used in the facility models.
RELIEF_VALVE_BLOCKED_RESISTANCE = 1.0e12

# Flow seeded into branches that start the steady-state Picard iteration at
# exactly zero flow: a purely quadratic resistance (or pure droop pump)
# linearized at zero flow would make the first iteration matrix singular.
STEADY_STATE_FLOW_SEED = 1.0e-3  # kg/s

# Same theta values as Conductor.__initialize_attributes; BDF2 uses its own
# multi-level coefficients and Adams-Moulton is not supported here.
_THETA_BY_METHOD = {
    MethodFlag.BACKWARD_EULER: 1.0,
    MethodFlag.CRANK_NICOLSON: 0.5,
    MethodFlag.GALERKIN: 2.0 / 3.0,
}

_NODE_PROPERTY_ALIASES = {
    "total_density": "Dmass",
    "isothermal_compressibility": "isothermal_compressibility",
    "isobaric_expansion_coefficient": "isobaric_expansion_coefficient",
    "total_isobaric_specific_heat": "Cpmass",
}
_ENTHALPY_ALIAS = {"total_enthalpy": "Hmass"}
# Below this |T_up - T_n| (K) the secant cp of an inflow term falls back to
# the node cp (0/0 guard; the term itself is negligible there).
SECANT_MINIMUM_TEMPERATURE_DIFFERENCE = 1.0e-6
_BRANCH_PROPERTY_ALIASES = {
    "total_density": "Dmass",
    "total_dynamic_viscosity": "viscosity",
    "total_isobaric_specific_heat": "Cpmass",
}


@dataclass
class _PipeFrictionGeometry:
    """Duck-typed stand-in for FluidComponentInputs carrying exactly the
    attributes FrictionFactorFactory reads."""
    friction_factor_model: FrictionFactorModelType
    hydraulic_diameter: float
    roughness: float
    cross_section: float
    is_rectangular: bool = False
    width: float = 0.0
    height: float = 0.0
    void_fraction: float = 0.0


class HydraulicNetwork:
    """Topology, state and one-step solver of the lumped hydraulic network.

    Public solve entry points:
        * :meth:`solve_steady_state`: Picard iteration on the steady system,
          used to initialize the network flow (the network analog of
          gen_flow).
        * :meth:`step`: advance one time step (freeze properties at the old
          state, assemble, one linear solve).
    The split methods :meth:`update_properties`, :meth:`assemble_transient`
    and :meth:`advance` are exposed for the stage-1 bordered (Schur
    complement) solve, which needs the network blocks without an internal
    solve.
    """

    def __init__(
        self,
        inputs: HydraulicNetworkInput,
        method: MethodFlag = MethodFlag.BACKWARD_EULER,
        fluid_properties: FluidPropertyProvider = None,
    ):
        self.inputs = inputs
        self.fluid_type = inputs.fluid_type
        self.fluid_properties = (
            fluid_properties if fluid_properties is not None
            else provider_for(self.fluid_type)
        )
        self.method = method
        if (
            method is not MethodFlag.BACKWARD_DIFFERENCE_2
            and method not in _THETA_BY_METHOD
        ):
            raise ValueError(
                f"Unsupported time integration method {method!r} for the "
                "hydraulic network."
            )
        self.theta = _THETA_BY_METHOD.get(method, 1.0)

        # Topology.
        self.node_inputs = list(inputs.nodes)
        self.branch_inputs = list(inputs.branches)
        self.node_index = {
            node.identifier: k for k, node in enumerate(self.node_inputs)
        }
        self.branch_index = {
            branch.identifier: k for k, branch in enumerate(self.branch_inputs)
        }
        number_of_nodes = len(self.node_inputs)
        number_of_branches = len(self.branch_inputs)
        # Oriented incidence matrix: +1 where the branch leaves the node,
        # -1 where it enters it.
        self.incidence = np.zeros((number_of_nodes, number_of_branches))
        self._branch_from = np.zeros(number_of_branches, dtype=int)
        self._branch_to = np.zeros(number_of_branches, dtype=int)
        for b, branch in enumerate(self.branch_inputs):
            self._branch_from[b] = self.node_index[branch.from_node]
            self._branch_to[b] = self.node_index[branch.to_node]
            self.incidence[self._branch_from[b], b] = 1.0
            self.incidence[self._branch_to[b], b] = -1.0
        self.internal_node_indices = np.array(
            [
                k for k, node in enumerate(self.node_inputs)
                if node.kind is NetworkNodeKind.INTERNAL
            ],
            dtype=int,
        )
        self.reservoir_node_indices = np.array(
            [
                k for k, node in enumerate(self.node_inputs)
                if node.kind is NetworkNodeKind.RESERVOIR
            ],
            dtype=int,
        )
        self.number_of_unknowns = (
            self.internal_node_indices.size + number_of_branches
        )
        # Relief valves: per-branch open/closed state (hysteresis) and the
        # node whose pressure triggers them (default: the from-node).
        self.relief_valve_open = {
            b: False
            for b, branch in enumerate(self.branch_inputs)
            if branch.kind is NetworkBranchKind.RELIEF_VALVE
        }
        self._relief_monitored_node = {
            b: self.node_index[
                self.branch_inputs[b].monitored_node
                or self.branch_inputs[b].from_node
            ]
            for b in self.relief_valve_open
        }

        # State (reservoir entries of node_pressure stay at their fixed
        # values; only the internal entries are unknowns).
        self.node_pressure = np.array(
            [node.pressure for node in self.node_inputs]
        )
        self.node_temperature = np.array(
            [node.temperature for node in self.node_inputs]
        )
        self.node_volume = np.array([node.volume for node in self.node_inputs])
        self.branch_mass_flow = np.array(
            [branch.initial_mass_flow for branch in self.branch_inputs]
        )
        self.branch_inertance = np.array(
            [branch.resolved_inertance() for branch in self.branch_inputs]
        )
        # Advective part of the temperature rate of change of the last
        # completed step, H_adv / (rho V cp) (zero at reservoirs and at
        # zero-volume nodes): the lagged explicit thermal-expansion source
        # of the node mass balances. The pressure-work part of dT/dt is
        # not in here; it is implicit in the isentropic node_capacitance.
        self.node_advective_temperature_rate = np.zeros(number_of_nodes)

        # Channel-style friction models of the pipe branches.
        self._friction_models = {
            b: FrictionFactorFactory.create(
                _PipeFrictionGeometry(
                    friction_factor_model=branch.friction_factor_model,
                    hydraulic_diameter=branch.hydraulic_diameter,
                    roughness=branch.roughness,
                    cross_section=branch.cross_section,
                )
            )
            for b, branch in enumerate(self.branch_inputs)
            if branch.kind is NetworkBranchKind.PIPE
        }

        # External mass sources into internal nodes, by node identifier
        # (kg/s, positive into the node); used for genuinely prescribed
        # sources and for the steady initialization with frozen port flows.
        self.external_mass_sources = {}

        # Optional inflow temperature (K) of an external mass source, by
        # node identifier. A declared temperature makes the (positive)
        # source carry enthalpy in the node balance of
        # update_node_temperatures; undeclared sources stay thermally
        # neutral as before.
        self.external_source_temperatures = {}

        # Identifiers of internal nodes whose mass balance receives an
        # implicit conductor port flow (filled by the port resolution).
        # Their rows are enforced fully implicitly by assemble_transient:
        # the port term has no old-time-level counterpart in the network
        # known term, so a theta blend of the rest of the row would mix
        # time levels inconsistently at the interface.
        self.coupled_node_identifiers = set()

        # Frozen properties, filled by update_properties.
        self.node_capacitance = np.zeros(number_of_nodes)
        self.node_density = np.zeros(number_of_nodes)
        self.node_isobaric_specific_heat = np.zeros(number_of_nodes)
        self.node_expansion_coefficient = np.zeros(number_of_nodes)
        self.branch_density = np.zeros(number_of_branches)
        self.branch_dynamic_viscosity = np.zeros(number_of_branches)
        self.branch_isobaric_specific_heat = np.zeros(number_of_branches)
        self.update_properties()

        # Record of the state time evolution (node pressures and branch
        # mass flow rates), buffered like Coolant.time_evol_io and flushed
        # to file by adapters.output.solution_writer.save_network_simulation_time.
        # With several coupled conductors the file is written exactly once
        # per time step, into the directory of the conductor named here
        # (assigned by coupling.build_coupled_network).
        self.time_evolution_record = {
            header: list() for header in self.time_evolution_headers()
        }
        self.output_conductor_identifier = None

        # Time integration history: two solution levels (BDF2 and the local
        # truncation error estimation of a later stage read the second one).
        self._solution_history = np.tile(self._pack_state()[:, None], (1, 2))
        self._last_source = None
        self._previous_source = None
        self.num_step = 0
        self.previous_time_step = 0.0

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(fluid: {self.fluid_type.value}, "
            f"{len(self.node_inputs)} nodes, "
            f"{len(self.branch_inputs)} branches)"
        )

    def node_pressure_of(self, identifier: str) -> float:
        return float(self.node_pressure[self.node_index[identifier]])

    def branch_mass_flow_of(self, identifier: str) -> float:
        return float(self.branch_mass_flow[self.branch_index[identifier]])

    def node_temperature_of(self, identifier: str) -> float:
        return float(self.node_temperature[self.node_index[identifier]])

    def set_reservoir_state(
        self,
        identifier: str,
        pressure: float = None,
        temperature: float = None,
    ):
        """Update the fixed state of a reservoir node.

        Time-dependent boundary schedules are realized by the caller
        (driver) between steps: the reservoir pressure acts as a fixed
        source in the branch momentum rows and the reservoir temperature
        as the upstream state of the node enthalpy balances, both frozen
        over the step about to be taken.
        """
        node_index = self.node_index[identifier]
        if node_index not in self.reservoir_node_indices:
            raise ValueError(
                f"Node {identifier!r} is not a reservoir; only reservoir "
                "states can be prescribed."
            )
        if pressure is not None:
            self.node_pressure[node_index] = pressure
        if temperature is not None:
            self.node_temperature[node_index] = temperature

    def state_vector(self) -> np.ndarray:
        """Current state in unknown-vector layout
        [internal node pressures | branch mass flows]."""
        return self._pack_state()

    def time_evolution_headers(self) -> list:
        """Column headers of the state time-evolution record: time, the
        pressure and temperature of every node (reservoirs included,
        documenting the fixed references) and the mass flow rate of every
        branch."""
        return (
            ["time (s)"]
            + [
                f"pressure_{node.identifier} (Pa)"
                for node in self.node_inputs
            ]
            + [
                f"temperature_{node.identifier} (K)"
                for node in self.node_inputs
            ]
            + [
                f"mass_flow_rate_{branch.identifier} (kg/s)"
                for branch in self.branch_inputs
            ]
        )

    def record_time_evolution(self, time: float):
        """Append the current state to the time-evolution record buffer."""
        record = self.time_evolution_record
        record["time (s)"].append(float(time))
        for node in self.node_inputs:
            record[f"pressure_{node.identifier} (Pa)"].append(
                self.node_pressure_of(node.identifier)
            )
            record[f"temperature_{node.identifier} (K)"].append(
                self.node_temperature_of(node.identifier)
            )
        for branch in self.branch_inputs:
            record[f"mass_flow_rate_{branch.identifier} (kg/s)"].append(
                self.branch_mass_flow_of(branch.identifier)
            )

    def clear_time_evolution_record(self):
        """Empty the record buffer (after a flush to file)."""
        self.time_evolution_record = {
            header: list() for header in self.time_evolution_headers()
        }

    def internal_node_unknown_index(self, identifier: str) -> int:
        """Position of an internal node's pressure in the unknown vector
        (which is also its equation row); raises for reservoirs."""
        node_index = self.node_index[identifier]
        positions = np.nonzero(self.internal_node_indices == node_index)[0]
        if positions.size == 0:
            raise ValueError(
                f"Network node {identifier!r} is not an internal node."
            )
        return int(positions[0])

    def _pack_state(self) -> np.ndarray:
        return np.concatenate(
            (
                self.node_pressure[self.internal_node_indices],
                self.branch_mass_flow,
            )
        )

    def _unpack_state(self, solution: np.ndarray):
        number_of_internal = self.internal_node_indices.size
        self.node_pressure[self.internal_node_indices] = solution[
            :number_of_internal
        ]
        self.branch_mass_flow = solution[number_of_internal:].copy()

    def update_properties(self):
        """Freeze the fluid properties at the current (old) state: node
        compliance C = V * rho * kappa_s and branch density/viscosity.

        kappa_s = kappa_T - beta^2 T / (rho cp) is built from the same
        frozen beta, rho and cp that the pressure work of
        update_node_temperatures uses, so the compliance and the
        temperature update describe one and the same node mass change.

        The branch state point is the mean pressure of its end nodes at the
        temperature of the upstream node (by the current flow sign; the
        from-node on a tie). Same CoolProp interface and cached property
        table as the channel coolant."""
        node_properties = self.fluid_properties.properties(
            _NODE_PROPERTY_ALIASES,
            self.node_temperature,
            self.node_pressure,
        )
        self.node_density = node_properties["total_density"]
        self.node_isobaric_specific_heat = node_properties[
            "total_isobaric_specific_heat"
        ]
        self.node_expansion_coefficient = node_properties[
            "isobaric_expansion_coefficient"
        ]
        isentropic_compressibility = (
            node_properties["isothermal_compressibility"]
            - self.node_expansion_coefficient ** 2
            * self.node_temperature
            / (self.node_density * self.node_isobaric_specific_heat)
        )
        self.node_capacitance = (
            self.node_volume * self.node_density * isentropic_compressibility
        )
        upstream = np.where(
            self.branch_mass_flow >= 0.0, self._branch_from, self._branch_to
        )
        branch_properties = self.fluid_properties.properties(
            _BRANCH_PROPERTY_ALIASES,
            self.node_temperature[upstream],
            0.5
            * (
                self.node_pressure[self._branch_from]
                + self.node_pressure[self._branch_to]
            ),
        )
        self.branch_density = branch_properties["total_density"]
        self.branch_dynamic_viscosity = branch_properties[
            "total_dynamic_viscosity"
        ]
        self.branch_isobaric_specific_heat = branch_properties[
            "total_isobaric_specific_heat"
        ]

    def _branch_resistance_and_source(self) -> tuple:
        """Linearized resistance R_b and pressure source dp_source_b of
        every branch, frozen at the previous flow and properties.

        Pipe: dp = 2 f l rho v|v| / D_h in the flow variable, so
        R = 2 f(Re_old) l |mdot_old| / (D_h rho A^2), the lumped twin of the
        2 f |v| / D_h diagonal of build_smat_fluid_momentum (the friction
        multiplier applies to the total factor, as in
        Channel.evaluate_friction_factors). Pump: the droop terms act as a
        (stabilizing) resistance and the zero-flow head as a source.

        Quadratic characteristics (valve dp = K mdot|mdot| and the pump
        quadratic droop) use the TANGENT (Newton) linearization
            dp ~ 2 K |mdot_old| mdot - K mdot_old |mdot_old|,
        not the secant K |mdot_old| mdot: the secant makes consecutive
        steps flip-flop around the characteristic when the flow moves far
        from the frozen state in one step (observed as a 1/(2 dt)
        sawtooth on the venturi branches during quench expulsion). The
        tangent has the same fixed point - at convergence both reduce to
        K mdot|mdot| - but relaxes geometrically (it is Newton's method
        for the square root), one tangent step per time step in the
        linearize-at-old-state architecture."""
        number_of_branches = len(self.branch_inputs)
        resistance = np.zeros(number_of_branches)
        source = np.zeros(number_of_branches)
        for b, branch in enumerate(self.branch_inputs):
            flow_magnitude = abs(self.branch_mass_flow[b])
            if branch.kind is NetworkBranchKind.PIPE:
                area = branch.cross_section
                diameter = branch.hydraulic_diameter
                viscosity = self.branch_dynamic_viscosity[b]
                flow_magnitude = max(
                    flow_magnitude,
                    LAMINAR_REYNOLDS_FLOOR * area * viscosity / diameter,
                )
                reynolds = flow_magnitude * diameter / (area * viscosity)
                models = self._friction_models[b]
                laminar = models.laminar(reynolds)
                turbulent = models.turbulent(reynolds)
                total = (
                    models.total(reynolds, laminar, turbulent)
                    * branch.friction_multiplier
                )
                resistance[b] = (
                    2.0
                    * total
                    * branch.length
                    * flow_magnitude
                    / (diameter * self.branch_density[b] * area ** 2)
                )
            elif branch.kind is NetworkBranchKind.VALVE:
                if (
                    branch.reverse_linear_resistance is not None
                    and self.branch_mass_flow[b] < 0.0
                ):
                    # Check valve: reverse flow sees a large linear
                    # resistance (switched on the previous-step sign).
                    resistance[b] = branch.reverse_linear_resistance
                    source[b] = 0.0
                    continue
                resistance[b] = (
                    branch.linear_resistance
                    + 2.0 * branch.quadratic_resistance * flow_magnitude
                )
                source[b] = (
                    branch.quadratic_resistance
                    * self.branch_mass_flow[b]
                    * flow_magnitude
                )
            elif branch.kind is NetworkBranchKind.RELIEF_VALVE:
                # Trip/reseat with hysteresis on the previous-step
                # monitored pressure (assembly runs once per step, so
                # the state switches at most once per step, like the
                # check valve on the previous-step flow sign).
                monitored_pressure = self.node_pressure[
                    self._relief_monitored_node[b]
                ]
                if (
                    not self.relief_valve_open[b]
                    and monitored_pressure >= branch.trip_pressure
                ):
                    self.relief_valve_open[b] = True
                elif (
                    self.relief_valve_open[b]
                    and monitored_pressure < branch.reseat_pressure
                ):
                    self.relief_valve_open[b] = False
                if not self.relief_valve_open[b] or (
                    self.branch_mass_flow[b] < 0.0
                ):
                    # Closed, or reverse flow: relief valves are
                    # one-directional by construction.
                    resistance[b] = RELIEF_VALVE_BLOCKED_RESISTANCE
                    source[b] = 0.0
                    continue
                resistance[b] = (
                    branch.linear_resistance
                    + 2.0 * branch.quadratic_resistance * flow_magnitude
                )
                source[b] = (
                    branch.quadratic_resistance
                    * self.branch_mass_flow[b]
                    * flow_magnitude
                )
            elif branch.kind is NetworkBranchKind.PUMP:
                characteristic = branch.characteristic
                resistance[b] = (
                    characteristic.linear_coefficient
                    + 2.0 * characteristic.quadratic_coefficient * flow_magnitude
                )
                source[b] = (
                    characteristic.head_at_zero_flow
                    + characteristic.quadratic_coefficient
                    * self.branch_mass_flow[b]
                    * flow_magnitude
                )
        return resistance, source

    def _assemble_raw(self) -> tuple:
        """Mass diagonal, stiffness matrix and source vector of
        M dx/dt + K x = s at the frozen state."""
        number_of_internal = self.internal_node_indices.size
        mass = np.zeros(self.number_of_unknowns)
        stiffness = np.zeros(
            (self.number_of_unknowns, self.number_of_unknowns)
        )
        source = np.zeros(self.number_of_unknowns)
        resistance, branch_source = self._branch_resistance_and_source()

        # Node rows: C_i dp_i/dt + sum_b N[i, b] mdot_b = q_i.
        internal_incidence = self.incidence[self.internal_node_indices, :]
        mass[:number_of_internal] = self.node_capacitance[
            self.internal_node_indices
        ]
        stiffness[:number_of_internal, number_of_internal:] = (
            internal_incidence
        )
        # Thermal-expansion part of the node mass storage that is not
        # already in the isentropic compliance: the advective heating
        # (beta / cp) * H_adv, known from the segregated temperature
        # update of the previous step (see the module docstring). Heating
        # a node by hot inflow expands the fluid and acts as a mass source
        # pushing flow out.
        expansion_source = (
            self.node_volume
            * self.node_density
            * self.node_expansion_coefficient
            * self.node_advective_temperature_rate
        )
        for local, node_index in enumerate(self.internal_node_indices):
            source[local] = (
                self.external_mass_sources.get(
                    self.node_inputs[node_index].identifier, 0.0
                )
                + expansion_source[node_index]
            )

        # Branch rows: L_b dmdot_b/dt + R_b mdot_b - sum_i N[i, b] p_i
        # = dp_source_b; the reservoir part of the pressure difference is
        # known and moves to the source.
        branch_rows = number_of_internal + np.arange(len(self.branch_inputs))
        mass[number_of_internal:] = self.branch_inertance
        stiffness[branch_rows, branch_rows] = resistance
        stiffness[number_of_internal:, :number_of_internal] = (
            -internal_incidence.T
        )
        source[number_of_internal:] = branch_source + (
            self.incidence[self.reservoir_node_indices, :].T
            @ self.node_pressure[self.reservoir_node_indices]
        )
        return mass, stiffness, source

    def assemble_steady(self) -> tuple:
        """Stiffness matrix and source of the steady system K x = s."""
        _, stiffness, source = self._assemble_raw()
        return stiffness, source

    def assemble_transient(self, time_step: float) -> tuple:
        """System matrix and known-term vector of one time step, with the
        conductor's discretization semantics: same frozen matrices on both
        sides of the theta blend, fully implicit BDF2.

        Algebraic rows (no storage term) are enforced fully implicitly: the
        theta blend on a constraint row would only damp -- for
        Crank-Nicolson, indefinitely sustain -- an initial constraint
        residual instead of eliminating it. Node rows flagged in
        coupled_node_identifiers get the same treatment (see the attribute
        comment). BDF2 rows are implicit by construction."""
        mass, stiffness, source = self._assemble_raw()
        old_solution = self._solution_history[:, 0]
        if self.method is MethodFlag.BACKWARD_DIFFERENCE_2:
            a0, a1, a2 = self._bdf2_coefficients(time_step)
            matrix = a0 / time_step * np.diag(mass) + stiffness
            known_term = (
                mass
                / time_step
                * (a1 * old_solution - a2 * self._solution_history[:, 1])
                + source
            )
        else:
            previous_source = (
                source if self._previous_source is None
                else self._previous_source
            )
            matrix = np.diag(mass) / time_step + self.theta * stiffness
            known_term = (
                mass / time_step * old_solution
                - (1.0 - self.theta) * (stiffness @ old_solution)
                + self.theta * source
                + (1.0 - self.theta) * previous_source
            )
            implicit = mass == 0.0
            for identifier in self.coupled_node_identifiers:
                implicit[self.internal_node_unknown_index(identifier)] = True
            # Backward Euler on the flagged rows; for the algebraic rows
            # (zero mass) this reduces to the plain implicit constraint.
            matrix[implicit, :] = (
                np.diag(mass) / time_step + stiffness
            )[implicit, :]
            known_term[implicit] = (
                mass / time_step * old_solution + source
            )[implicit]
        self._last_source = source
        return matrix, known_term

    def _bdf2_coefficients(self, time_step: float) -> tuple:
        """Variable-step BDF2 coefficients (a0, a1, a2); mirrors
        step_matrix_construction.backward_difference_2_coefficients (which
        reads them from a Conductor), including the backward Euler start."""
        if self.num_step < 1 or not self.previous_time_step:
            return 1.0, 1.0, 0.0
        step_ratio = time_step / self.previous_time_step
        return (
            (1.0 + 2.0 * step_ratio) / (1.0 + step_ratio),
            1.0 + step_ratio,
            step_ratio ** 2 / (1.0 + step_ratio),
        )

    def _relative_change(
        self, solution: np.ndarray, state: np.ndarray
    ) -> float:
        """Relative change between Picard iterates, measured per unknown
        block (internal pressures, branch flows) and worst block taken.

        A single global norm would be dominated by the pressure unknowns
        (~1e5 Pa) and could report convergence while the much smaller flow
        unknowns (often ~1e-3 kg/s) are still moving -- the same
        mixed-scale problem the per-field magnitude floors solve in the
        transient thermal-hydraulic error estimator."""
        number_of_internal = self.internal_node_indices.size
        worst = 0.0
        for block in (
            slice(0, number_of_internal),
            slice(number_of_internal, None),
        ):
            block_norm = np.linalg.norm(solution[block])
            if block_norm == 0.0:
                continue
            worst = max(
                worst,
                np.linalg.norm(solution[block] - state[block]) / block_norm,
            )
        return worst

    def _solve(self, matrix: np.ndarray, known_term: np.ndarray) -> np.ndarray:
        try:
            solution = np.linalg.solve(matrix, known_term)
        except np.linalg.LinAlgError as error:
            raise RuntimeError(
                "Singular hydraulic network system: check that every part "
                "of the network reaches a reservoir and that no branch has "
                "both zero linearized resistance and zero inertance."
            ) from error
        if not np.all(np.isfinite(solution)):
            raise RuntimeError(
                "Non-finite hydraulic network solution at step "
                f"{self.num_step + 1}."
            )
        return solution

    def step(self, time_step: float) -> np.ndarray:
        """Advance the network by one time step: freeze the properties at
        the old state, assemble, one linear solve (the network twin of the
        operating_conditions_th + step sequence of the conductor)."""
        self.update_properties()
        matrix, known_term = self.assemble_transient(time_step)
        solution = self._solve(matrix, known_term)
        self.advance(solution, time_step)
        self.update_node_temperatures(time_step)
        return solution

    def advance(self, solution: np.ndarray, time_step: float):
        """Store the solution of a completed step and shift the history."""
        self._solution_history[:, 1] = self._solution_history[:, 0]
        self._solution_history[:, 0] = solution
        self._unpack_state(solution)
        self._previous_source = self._last_source
        self.previous_time_step = time_step
        self.num_step += 1
        # Fail fast on unphysical pressures, mirroring the post-solve field
        # check of the 1D solver: CoolProp would otherwise fail one property
        # call later with a misleading message.
        internal_pressures = self.node_pressure[self.internal_node_indices]
        if np.any(internal_pressures <= 0.0):
            bad = int(
                self.internal_node_indices[
                    np.argmin(internal_pressures)
                ]
            )
            raise RuntimeError(
                "Non-positive pressure at network node "
                f"{self.node_inputs[bad].identifier!r} after step "
                f"{self.num_step}: {self.node_pressure[bad]} Pa."
            )

    def _secant_specific_heat(
        self, pressure, upstream_temperature, node_temperature, fallback
    ) -> np.ndarray:
        """Secant isobaric specific heat of inflow terms,
        [h(p, T_up) - h(p, T_n)] / (T_up - T_n), at the given (frozen)
        state; ``fallback`` where |T_up - T_n| is below
        SECANT_MINIMUM_TEMPERATURE_DIFFERENCE."""
        difference = upstream_temperature - node_temperature
        usable = np.abs(difference) >= SECANT_MINIMUM_TEMPERATURE_DIFFERENCE
        specific_heat = np.array(fallback, dtype=float, copy=True)
        if np.any(usable):
            count = int(usable.sum())
            enthalpy = np.asarray(
                self.fluid_properties.properties(
                    _ENTHALPY_ALIAS,
                    np.concatenate(
                        (upstream_temperature[usable], node_temperature[usable])
                    ),
                    np.concatenate((pressure[usable], pressure[usable])),
                )["total_enthalpy"]
            )
            specific_heat[usable] = (
                enthalpy[:count] - enthalpy[count:]
            ) / difference[usable]
        return specific_heat

    def update_node_temperatures(self, time_step: float, port_inflows=None):
        """Advance the internal node temperatures by one backward Euler
        step of the node enthalpy balances (the network-side energy
        transport), using the flows just computed by the pressure/flow
        solve.

        Subtracting h_node times the mass balance from the total energy
        balance of a well-mixed node leaves only the inflows:

            (rho V cp)_n dT_n/dt = sum_inflows mdot_in * cp * (T_up - T_n)
                                   + (V beta T)_n dp_n/dt

        (rho dh = rho cp dT + (1 - beta T) dp at fixed volume V: the
        V dp/dt of the energy balance leaves the pressure work
        V beta T dp/dt, the compression heating of a rigid node). It is
        an explicit source: dp/dt is the backward difference of the
        pressure/flow solve just completed, beta and T are frozen at the
        old state; it vanishes for a zero-volume node. The cp of every
        inflow term is the secant
            cp_bar = [h(p_n, T_up) - h(p_n, T_n)] / (T_up - T_n)
        frozen at the old state (old node pressure and temperature, old
        upstream temperature; the given port/source temperature for port
        and external inflows), so that cp_bar * (T_up - T_n) is the
        enthalpy difference h_in - h_node itself at the frozen state and
        not its tangent approximation; the balance stays linear in T.
        For |T_up - T_n| below SECANT_MINIMUM_TEMPERATURE_DIFFERENCE the
        secant falls back to the node cp. A branch (pipe, valve, relief
        valve) is isenthalpic, so its inflow arrives with h(p_up, T_up)
        and not with h(p_n, T_up): the pressure part
            mdot_in * [h(p_up, T_up) - h(p_n, T_up)]
        is added as an explicit source at the old state (equivalently the
        branch delivers the temperature T_arr with
        h(p_n, T_arr) = h(p_up, T_up)). Pump branches are excluded -- they
        are not isenthalpic and keep delivering T_up at the node pressure
        -- and ports have no such term because the channel end is at the
        node pressure. Outflows carry the node
        temperature and cancel; an external mass source is thermally
        neutral (entering at the node temperature) unless an inflow
        temperature is declared in external_source_temperatures, in which
        case the positive source carries enthalpy like a port inflow.
        A zero-volume node reduces to the algebraic
        flow-weighted inflow mixture; a node with neither storage nor
        inflow keeps its temperature. Reservoir temperatures are fixed
        boundary values.

        ``port_inflows`` maps a node identifier to a list of
        (mass_flow_into_node, temperature) pairs of its conductor ports,
        evaluated at the new field state by the coupled solve; negative
        (channel-feeding) port flows are skipped for the same
        outflow-cancellation reason.

        The balance is re-linearized every step (upwind directions from
        the just-computed flows, coefficients frozen at the old state), so
        it is enforced fully implicitly regardless of the pressure/flow
        method -- like the coupled node rows of assemble_transient. The
        advective part of the resulting temperature rate (the rate minus
        its pressure-work share beta T / (rho cp) * dp/dt, i.e. exactly
        the realized H_adv / (rho V cp) of this step, port and external
        inflows included) is stored and feeds the explicit expansion
        source of the next step's mass balances; the pressure-work share
        is already in the isentropic node compliance."""
        number_of_internal = self.internal_node_indices.size
        if number_of_internal == 0:
            return
        local_of = {
            node_index: local
            for local, node_index in enumerate(self.internal_node_indices)
        }
        old_temperature = self.node_temperature[self.internal_node_indices]
        heat_capacity_rate = (
            self.node_volume
            * self.node_density
            * self.node_isobaric_specific_heat
        )[self.internal_node_indices] / time_step
        matrix = np.diag(heat_capacity_rate)
        known_term = heat_capacity_rate * old_temperature
        # Pressure work V beta T dp/dt (explicit: old-state beta and T,
        # pressure rate of the step just completed, from the two stored
        # solution levels -- no extra state for checkpoint/restart).
        pressure_rate = (
            self._solution_history[:number_of_internal, 0]
            - self._solution_history[:number_of_internal, 1]
        ) / time_step
        known_term += (
            self.node_volume
            * self.node_expansion_coefficient
        )[self.internal_node_indices] * old_temperature * pressure_rate

        # Inflow terms (local node, mass flow, old/given upstream
        # temperature, local index of an internal upstream node or None).
        inflow_terms = []
        # Old-state pressure of every node (reservoirs: imposed value).
        old_pressure = self.node_pressure.copy()
        old_pressure[self.internal_node_indices] = self._solution_history[
            :number_of_internal, 1
        ]
        # Throttling branches (local node, mass flow, upstream pressure and
        # temperature) for the explicit pressure part of the enthalpy
        # difference.
        throttling_terms = []
        for b in range(len(self.branch_inputs)):
            flow = self.branch_mass_flow[b]
            if flow >= 0.0:
                upstream, downstream = self._branch_from[b], self._branch_to[b]
            else:
                upstream, downstream = self._branch_to[b], self._branch_from[b]
            local = local_of.get(downstream)
            if local is None:
                continue
            inflow_terms.append(
                (local, abs(flow), self.node_temperature[upstream],
                 local_of.get(upstream))
            )
            if self.branch_inputs[b].kind is not NetworkBranchKind.PUMP:
                throttling_terms.append(
                    (local, abs(flow), old_pressure[upstream],
                     self.node_temperature[upstream])
                )
        for identifier, inflows in (port_inflows or {}).items():
            local = local_of[self.node_index[identifier]]
            for mass_flow, temperature in inflows:
                if mass_flow <= 0.0:
                    continue
                inflow_terms.append((local, mass_flow, temperature, None))
        for identifier, temperature in self.external_source_temperatures.items():
            mass_flow = self.external_mass_sources.get(identifier, 0.0)
            if mass_flow <= 0.0:
                continue
            local = local_of.get(self.node_index[identifier])
            if local is None:
                continue
            inflow_terms.append((local, mass_flow, temperature, None))

        if inflow_terms:
            locals_ = np.array([term[0] for term in inflow_terms])
            specific_heat = self._secant_specific_heat(
                old_pressure[self.internal_node_indices][locals_],
                np.array([term[2] for term in inflow_terms], dtype=float),
                old_temperature[locals_],
                self.node_isobaric_specific_heat[
                    self.internal_node_indices
                ][locals_],
            )
            for (local, mass_flow, temperature, upstream_local), cp_bar in zip(
                inflow_terms, specific_heat
            ):
                advective = mass_flow * cp_bar
                matrix[local, local] += advective
                if upstream_local is None:
                    known_term[local] += advective * temperature
                else:
                    matrix[local, upstream_local] -= advective
        if throttling_terms:
            # Pressure part of h_up - h_n of the isenthalpic branches,
            # mdot * [h(p_up, T_up) - h(p_n, T_up)], all at the old state:
            # an explicit source (zero for an ideal gas, the Joule-Thomson
            # effect of the pressure drop otherwise).
            locals_ = np.array([term[0] for term in throttling_terms])
            count = locals_.size
            upstream_temperature = np.array(
                [term[3] for term in throttling_terms], dtype=float
            )
            enthalpy = np.asarray(
                self.fluid_properties.properties(
                    _ENTHALPY_ALIAS,
                    np.concatenate((upstream_temperature, upstream_temperature)),
                    np.concatenate(
                        (
                            np.array([term[2] for term in throttling_terms]),
                            old_pressure[self.internal_node_indices][locals_],
                        )
                    ),
                )["total_enthalpy"]
            )
            np.add.at(
                known_term,
                locals_,
                np.array([term[1] for term in throttling_terms])
                * (enthalpy[:count] - enthalpy[count:]),
            )
        # Every off-diagonal entry comes with a matching diagonal one, so a
        # zero diagonal means an empty balance (no storage, no inflow):
        # hold the temperature.
        stagnant = np.flatnonzero(matrix.diagonal() == 0.0)
        matrix[stagnant, stagnant] = 1.0
        known_term[stagnant] = old_temperature[stagnant]

        new_temperature = np.linalg.solve(matrix, known_term)
        if (
            not np.all(np.isfinite(new_temperature))
            or np.any(new_temperature <= 0.0)
        ):
            bad = int(
                self.internal_node_indices[np.argmin(new_temperature)]
            )
            raise RuntimeError(
                "Unphysical temperature at network node "
                f"{self.node_inputs[bad].identifier!r} after step "
                f"{self.num_step}: {new_temperature.min()} K."
            )
        # Realized advective heating of this step as a temperature rate:
        # the node row reads rho V cp (T_new - T_old) / dt
        # = H_adv + V beta T_old dp/dt, so subtracting the pressure-work
        # share leaves H_adv / (rho V cp). Zero-volume nodes have no
        # storage and no expansion source.
        has_volume = self.node_volume[self.internal_node_indices] > 0.0
        pressure_work_rate = (
            self.node_expansion_coefficient
            / (self.node_density * self.node_isobaric_specific_heat)
        )[self.internal_node_indices] * old_temperature * pressure_rate
        self.node_advective_temperature_rate[:] = 0.0
        self.node_advective_temperature_rate[self.internal_node_indices] = (
            np.where(
                has_volume,
                (new_temperature - old_temperature) / time_step
                - pressure_work_rate,
                0.0,
            )
        )
        self.node_temperature[self.internal_node_indices] = new_temperature

    def initialize_branch_flows_from_pressures(
        self,
        max_iterations: int = 200,
        tolerance: float = 1.0e-12,
        relaxation: float = 0.5,
    ):
        """Initialize every branch flow from the user-given node pressures
        through the branch's own characteristic, leaving the pressures
        untouched.

        This respects the declared initial condition: any residual node
        imbalance is resolved by the transient itself -- through the
        compliance of nodes with volume, or instantaneously by the
        algebraic balance of zero-volume junctions, which moves flows, not
        pressures. (An initialization that relocated the node pressures to
        the network's own operating point would apply a pressure step to
        the coupled channel ends on the first time step.)

        Branches whose linearized resistance vanishes together with their
        driving pressure difference (e.g. an ideal pump exactly matched by
        its node pressures) keep their declared initial flow; the first
        transient step determines the flow through the node balances."""
        self.node_advective_temperature_rate[:] = 0.0
        for b in range(len(self.branch_inputs)):
            if self.branch_mass_flow[b] == 0.0:
                self.branch_mass_flow[b] = STEADY_STATE_FLOW_SEED
        for _ in range(max_iterations):
            self.update_properties()
            resistance, pump_head = self._branch_resistance_and_source()
            driving = pump_head + (
                self.node_pressure[self._branch_from]
                - self.node_pressure[self._branch_to]
            )
            flows = np.where(
                resistance > 0.0,
                driving / np.where(resistance > 0.0, resistance, 1.0),
                np.array([
                    branch.initial_mass_flow for branch in self.branch_inputs
                ]),
            )
            change = np.abs(flows - self.branch_mass_flow).max() / max(
                np.abs(flows).max(), 1.0e-30
            )
            if change < tolerance:
                self.branch_mass_flow = flows
                break
            self.branch_mass_flow = (
                relaxation * flows
                + (1.0 - relaxation) * self.branch_mass_flow
            )
        self._solution_history[:, 0] = self._pack_state()
        self._solution_history[:, 1] = self._solution_history[:, 0]
        self._last_source = None
        self._previous_source = None
        self.num_step = 0
        self.previous_time_step = 0.0

    def solve_steady_state(
        self,
        max_iterations: int = 200,
        tolerance: float = 1.0e-10,
        relaxation: float = 0.5,
    ) -> np.ndarray:
        """Solve the steady network with a relaxed Picard iteration on the
        flow-linearized system; the network analog of the gen_flow
        initialization of the channels.

        The default relaxation 0.5 makes the fixed-point map of a purely
        quadratic resistance locally superlinear (the unrelaxed map has
        derivative -1 at the fixed point). Branches starting at exactly
        zero flow are seeded with a small flow so that quadratic-only
        resistances do not linearize to a singular first iteration.

        Returns the converged solution vector and resets the time
        integration history to the steady state."""
        self.node_advective_temperature_rate[:] = 0.0
        for b in range(len(self.branch_inputs)):
            if self.branch_mass_flow[b] == 0.0:
                self.branch_mass_flow[b] = STEADY_STATE_FLOW_SEED
        state = self._pack_state()
        for _ in range(max_iterations):
            self.update_properties()
            stiffness, source = self.assemble_steady()
            solution = self._solve(stiffness, source)
            change = self._relative_change(solution, state)
            if change < tolerance:
                # Adopt the last unrelaxed solve: linearized at a converged
                # state it is the fixed point itself (exact for linear
                # networks), while the relaxed iterate still carries
                # O(tolerance) of the relaxation path -- which matters for
                # the flow unknowns when the convergence norm is dominated
                # by the much larger pressure unknowns.
                self._unpack_state(solution)
                break
            state = relaxation * solution + (1.0 - relaxation) * state
            self._unpack_state(state)
        else:
            raise RuntimeError(
                "Hydraulic network steady state did not converge within "
                f"{max_iterations} Picard iterations (last relative change "
                f"{change:.3e})."
            )
        steady_state = self._pack_state()
        self._solution_history[:, 0] = steady_state
        self._solution_history[:, 1] = steady_state
        self._last_source = None
        self._previous_source = None
        self.num_step = 0
        self.previous_time_step = 0.0
        return steady_state
