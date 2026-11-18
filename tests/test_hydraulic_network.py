"""Unit tests of the standalone lumped hydraulic network (stage 0 of the
hydraulic field-circuit coupling).

The solver tests compare against closed-form references:

* quadratic valve between two reservoirs: mdot = sqrt(dp / R_quadratic);
* linear valves in series/parallel: exact resistive-network algebra;
* pump loop: intersection of the pump characteristic with the load curve,
  mdot = sqrt(a0 / (a2 + R_quadratic));
* laminar pipe: Hagen-Poiseuille, mdot = dp * rho * A * D^2 / (32 mu l),
  with the real-helium density and viscosity from the shared CoolProp
  interface;
* node filling: linearized RC transient with the compliance
  C = V * rho * kappa_T of a real-fluid volume, p(t) relaxing exponentially
  to the reservoir pressure with time constant R * C.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

import opensc2.adapters.fluid_properties.coolprop_provider as cpi
from opensc2.conductor.conductor_flags import MethodFlag
from opensc2.hydraulics.hydraulic_flags import FluidType
from opensc2.hydraulics.network import (
    HydraulicNetwork,
    HydraulicNetworkInput,
    NetworkBranchKind,
    NetworkNodeKind,
    PortEnd,
)

HELIUM_TEMPERATURE = 4.5  # K
BLASIUS_FLAG = 110  # smooth-tube laminar + Blasius turbulent, total = max


def reservoir(identifier, pressure, temperature=HELIUM_TEMPERATURE):
    return {
        "identifier": identifier,
        "kind": "reservoir",
        "pressure": pressure,
        "temperature": temperature,
    }


def internal(identifier, pressure, temperature=HELIUM_TEMPERATURE, volume=0.0):
    return {
        "identifier": identifier,
        "kind": "internal",
        "initial_pressure": pressure,
        "initial_temperature": temperature,
        "volume": volume,
    }


def valve(identifier, from_node, to_node, **resistances):
    return {
        "identifier": identifier,
        "kind": "valve",
        "from": from_node,
        "to": to_node,
        **resistances,
    }


def network_mapping(nodes, branches, ports=None):
    mapping = {"fluid_type": "helium", "nodes": nodes, "branches": branches}
    if ports is not None:
        mapping["ports"] = ports
    return mapping


def build_network(nodes, branches, ports=None, method=MethodFlag.BACKWARD_EULER):
    return HydraulicNetwork(
        HydraulicNetworkInput.from_mapping(
            network_mapping(nodes, branches, ports)
        ),
        method=method,
    )


# --------------------------------------------------------------------- #
# Input parsing and validation                                          #
# --------------------------------------------------------------------- #


def test_from_mapping_parses_full_section():
    mapping = network_mapping(
        nodes=[
            reservoir("bath", 3.26e5, temperature=4.1),
            internal("plenum", 3.62e5, temperature=4.1, volume=1.0e-3),
        ],
        branches=[
            {
                "identifier": "circulator",
                "kind": "pump",
                "from": "bath",
                "to": "plenum",
                "characteristic": {
                    "head_at_zero_flow": 4.0e4,
                    "quadratic_coefficient": 1.0e9,
                },
            },
            {
                "identifier": "bypass",
                "kind": "pipe",
                "from": "plenum",
                "to": "bath",
                "length": 5.0,
                "hydraulic_diameter": 1.0e-2,
                "cross_section": 7.85e-5,
                "friction_factor_model": BLASIUS_FLAG,
            },
            valve("relief", "plenum", "bath", quadratic_resistance=1.0e9),
        ],
        ports=[
            {
                "node": "plenum",
                "conductor": "CONDUCTOR_1",
                "channel": "CHAN_1",
                "end": "inlet",
            },
        ],
    )
    inputs = HydraulicNetworkInput.from_mapping(mapping)

    assert inputs.fluid_type is FluidType.HELIUM
    bath, plenum = inputs.nodes
    assert bath.kind is NetworkNodeKind.RESERVOIR
    assert plenum.kind is NetworkNodeKind.INTERNAL
    assert plenum.volume == 1.0e-3
    circulator, bypass, relief = inputs.branches
    assert circulator.kind is NetworkBranchKind.PUMP
    assert circulator.characteristic.head_at_zero_flow == 4.0e4
    assert circulator.characteristic.linear_coefficient == 0.0
    assert circulator.resolved_inertance() == 0.0
    assert bypass.kind is NetworkBranchKind.PIPE
    assert bypass.friction_multiplier == 1.0
    assert bypass.resolved_inertance() == pytest.approx(5.0 / 7.85e-5)
    assert relief.quadratic_resistance == 1.0e9
    (port,) = inputs.ports
    assert port.node == "plenum"
    assert port.end is PortEnd.INLET


@pytest.mark.parametrize(
    "nodes, branches, ports, message",
    [
        (
            [reservoir("a", 1.0e5), reservoir("a", 2.0e5)],
            [],
            None,
            "Duplicate network node",
        ),
        (
            [
                {**reservoir("a", 1.0e5), "volumee": 1.0},
                reservoir("b", 2.0e5),
            ],
            [valve("v", "a", "b", linear_resistance=1.0e9)],
            None,
            "Unknown key",
        ),
        (
            [reservoir("a", 1.0e5)],
            [valve("v", "a", "missing", linear_resistance=1.0e9)],
            None,
            "unknown node",
        ),
        (
            [reservoir("a", 1.0e5), reservoir("b", 2.0e5)],
            [valve("v", "a", "a", linear_resistance=1.0e9)],
            None,
            "different nodes",
        ),
        (
            [internal("a", 1.0e5), internal("b", 2.0e5)],
            [valve("v", "a", "b", linear_resistance=1.0e9)],
            None,
            "no reservoir",
        ),
        (
            [reservoir("a", 1.0e5), reservoir("b", 2.0e5)],
            [valve("v", "a", "b")],
            None,
            "positive linear_resistance",
        ),
        (
            [
                {
                    "identifier": "a",
                    "kind": "internal",
                    "initial_temperature": 4.5,
                }
            ],
            [],
            None,
            "Missing required key",
        ),
        (
            [reservoir("a", 1.0e5), reservoir("b", 2.0e5)],
            [valve("v", "a", "b", linear_resistance=1.0e9)],
            [
                {
                    "node": "missing",
                    "conductor": "CONDUCTOR_1",
                    "channel": "CHAN_1",
                    "end": "inlet",
                }
            ],
            "unknown node",
        ),
        (
            [reservoir("a", 1.0e5), reservoir("b", 2.0e5)],
            [valve("v", "a", "b", linear_resistance=1.0e9)],
            [
                {
                    "node": "a",
                    "conductor": "CONDUCTOR_1",
                    "channel": "CHAN_1",
                    "end": "inlet",
                }
            ],
            "must reference an internal node",
        ),
    ],
)
def test_validation_rejects_bad_input(nodes, branches, ports, message):
    with pytest.raises(ValueError, match=message):
        HydraulicNetworkInput.from_mapping(
            network_mapping(nodes, branches, ports)
        )


def test_unsupported_time_integration_method_rejected():
    inputs = HydraulicNetworkInput.from_mapping(
        network_mapping(
            [reservoir("a", 1.0e5), reservoir("b", 2.0e5)],
            [valve("v", "a", "b", linear_resistance=1.0e9)],
        )
    )
    with pytest.raises(ValueError, match="Unsupported time integration"):
        HydraulicNetwork(inputs, method=MethodFlag.ADAMS_MOULTON_4TH_ORDER)


# --------------------------------------------------------------------- #
# Steady states with analytic references                                 #
# --------------------------------------------------------------------- #


def test_steady_state_quadratic_valve_between_reservoirs():
    pressure_drop = 4.0e4
    quadratic_resistance = 1.0e9
    network = build_network(
        [reservoir("high", 3.6e5), reservoir("low", 3.2e5)],
        [
            valve(
                "v", "high", "low", quadratic_resistance=quadratic_resistance
            ),
            # Same valve oriented against the pressure gradient: the flow
            # must come out negative.
            valve(
                "v_reversed",
                "low",
                "high",
                quadratic_resistance=quadratic_resistance,
            ),
        ],
    )
    network.solve_steady_state()

    expected = np.sqrt(pressure_drop / quadratic_resistance)
    assert network.branch_mass_flow_of("v") == pytest.approx(
        expected, rel=1.0e-6
    )
    assert network.branch_mass_flow_of("v_reversed") == pytest.approx(
        -expected, rel=1.0e-6
    )


def test_steady_state_linear_valve_flow_split():
    p_high, p_low = 6.0e5, 5.0e5
    r_feed, r_1, r_2 = 1.0e9, 2.0e9, 3.0e9
    network = build_network(
        [
            reservoir("high", p_high),
            reservoir("low", p_low),
            internal("junction", 5.5e5),  # volume 0: algebraic KCL row
        ],
        [
            valve("feed", "high", "junction", linear_resistance=r_feed),
            valve("path_1", "junction", "low", linear_resistance=r_1),
            valve("path_2", "junction", "low", linear_resistance=r_2),
        ],
    )
    network.solve_steady_state()

    r_parallel = r_1 * r_2 / (r_1 + r_2)
    total_flow = (p_high - p_low) / (r_feed + r_parallel)
    junction_pressure = p_low + total_flow * r_parallel
    assert network.branch_mass_flow_of("feed") == pytest.approx(
        total_flow, rel=1.0e-8
    )
    assert network.node_pressure_of("junction") == pytest.approx(
        junction_pressure, rel=1.0e-8
    )
    assert network.branch_mass_flow_of("path_1") == pytest.approx(
        (junction_pressure - p_low) / r_1, rel=1.0e-8
    )
    assert network.branch_mass_flow_of("path_2") == pytest.approx(
        (junction_pressure - p_low) / r_2, rel=1.0e-8
    )
    # Exact mass conservation at the junction.
    assert network.branch_mass_flow_of("feed") == pytest.approx(
        network.branch_mass_flow_of("path_1")
        + network.branch_mass_flow_of("path_2"),
        rel=1.0e-12,
    )


def test_steady_state_pump_loop():
    head = 4.0e4
    pump_droop = 1.0e9
    load_resistance = 1.0e9
    reservoir_pressure = 3.2e5
    network = build_network(
        [
            reservoir("bath", reservoir_pressure),
            internal("discharge", 3.4e5),
        ],
        [
            {
                "identifier": "pump",
                "kind": "pump",
                "from": "bath",
                "to": "discharge",
                "characteristic": {
                    "head_at_zero_flow": head,
                    "quadratic_coefficient": pump_droop,
                },
            },
            valve(
                "load",
                "discharge",
                "bath",
                quadratic_resistance=load_resistance,
            ),
        ],
    )
    network.solve_steady_state()

    # Operating point: a0 - a2 mdot^2 = R mdot^2.
    expected_flow = np.sqrt(head / (pump_droop + load_resistance))
    expected_pressure = (
        reservoir_pressure + load_resistance * expected_flow ** 2
    )
    assert network.branch_mass_flow_of("pump") == pytest.approx(
        expected_flow, rel=1.0e-6
    )
    assert network.branch_mass_flow_of("load") == pytest.approx(
        expected_flow, rel=1.0e-6
    )
    assert network.node_pressure_of("discharge") == pytest.approx(
        expected_pressure, rel=1.0e-6
    )


def test_steady_state_laminar_pipe_matches_hagen_poiseuille():
    p_high, p_low = 5.001e5, 5.0e5
    length, diameter = 10.0, 5.0e-4
    area = np.pi / 4.0 * diameter ** 2
    network = build_network(
        [reservoir("high", p_high), reservoir("low", p_low)],
        [
            {
                "identifier": "pipe",
                "kind": "pipe",
                "from": "high",
                "to": "low",
                "length": length,
                "hydraulic_diameter": diameter,
                "cross_section": area,
                "friction_factor_model": BLASIUS_FLAG,
            }
        ],
    )
    network.solve_steady_state()

    properties = cpi.compute_properties(
        FluidType.HELIUM,
        {"rho": "Dmass", "mu": "viscosity"},
        HELIUM_TEMPERATURE,
        0.5 * (p_high + p_low),
    )
    density = float(properties["rho"][0])
    viscosity = float(properties["mu"][0])
    hagen_poiseuille_flow = (
        (p_high - p_low) * density * area * diameter ** 2
        / (32.0 * viscosity * length)
    )
    mass_flow = network.branch_mass_flow_of("pipe")
    reynolds = mass_flow * diameter / (area * viscosity)
    assert reynolds < 1500.0, "test must sit in the laminar regime"
    assert mass_flow == pytest.approx(hagen_poiseuille_flow, rel=5.0e-3)


def test_steady_state_external_mass_source():
    # The stage-1 hook: a port flow entering a node balance shifts the node
    # pressure by q * R through the discharge valve.
    reservoir_pressure = 5.0e5
    resistance = 1.0e8
    source_flow = 1.0e-3
    network = build_network(
        [reservoir("bath", reservoir_pressure), internal("node", 5.0e5)],
        [valve("discharge", "node", "bath", linear_resistance=resistance)],
    )
    network.external_mass_sources["node"] = source_flow
    network.solve_steady_state()

    assert network.branch_mass_flow_of("discharge") == pytest.approx(
        source_flow, rel=1.0e-10
    )
    assert network.node_pressure_of("node") == pytest.approx(
        reservoir_pressure + source_flow * resistance, rel=1.0e-10
    )


# --------------------------------------------------------------------- #
# Transients                                                             #
# --------------------------------------------------------------------- #


def filling_network(method, volume=1.0e-3, pressure_step=5.0e3,
                    resistance=1.0e9):
    """Reservoir -> linear valve -> compliant node, starting below the
    reservoir pressure: a linearized RC circuit with tau = R * C."""
    initial_pressure = 5.0e5
    network = build_network(
        [
            reservoir("bath", initial_pressure + pressure_step),
            internal("vessel", initial_pressure, volume=volume),
        ],
        [valve("fill", "bath", "vessel", linear_resistance=resistance)],
        method=method,
    )
    return network, initial_pressure, pressure_step, resistance


def test_node_capacitance_is_volume_rho_isentropic_kappa():
    network, initial_pressure, _, _ = filling_network(
        MethodFlag.BACKWARD_EULER
    )
    properties = cpi.compute_properties(
        FluidType.HELIUM,
        {"rho": "Dmass", "sound_speed": "speed_of_sound"},
        HELIUM_TEMPERATURE,
        initial_pressure,
    )
    # kappa_s = kappa_T - beta^2 T / (rho cp) = 1 / (rho a^2): the node
    # compliance is V / a^2, checked against the independent sound speed.
    expected = 1.0e-3 / float(properties["sound_speed"][0]) ** 2
    vessel = network.node_index["vessel"]
    assert network.node_capacitance[vessel] == pytest.approx(
        expected, rel=1.0e-6
    )


def test_transient_node_filling_follows_rc_time_constant():
    network, initial_pressure, pressure_step, resistance = filling_network(
        MethodFlag.BACKWARD_EULER
    )
    vessel = network.node_index["vessel"]
    # The pressure work V beta T dp/dt heats the vessel while it fills;
    # the inflow renews a negligible share of the vessel mass over the
    # transient, so the vessel compresses isentropically and the node
    # compliance C = V rho kappa_s sets the time constant.
    time_constant = resistance * network.node_capacitance[vessel]
    time_step = time_constant / 100.0

    times, pressures = [], []
    for step in range(1, 101):
        network.step(time_step)
        times.append(step * time_step)
        pressures.append(network.node_pressure_of("vessel"))

    analytic = (
        initial_pressure
        + pressure_step * (1.0 - np.exp(-np.array(times) / time_constant))
    )
    deviation = np.abs(np.array(pressures) - analytic) / pressure_step
    assert deviation.max() < 0.03
    assert np.all(np.diff(pressures) > 0.0), "filling must be monotone"


def test_bdf2_is_more_accurate_than_backward_euler():
    errors = {}
    for method in (MethodFlag.BACKWARD_EULER, MethodFlag.BACKWARD_DIFFERENCE_2):
        network, initial_pressure, pressure_step, resistance = (
            filling_network(method, pressure_step=500.0)
        )
        vessel = network.node_index["vessel"]
        time_constant = resistance * network.node_capacitance[vessel]
        time_step = time_constant / 20.0
        worst = 0.0
        for step in range(1, 21):
            network.step(time_step)
            analytic = initial_pressure + pressure_step * (
                1.0 - np.exp(-step * time_step / time_constant)
            )
            worst = max(
                worst,
                abs(network.node_pressure_of("vessel") - analytic)
                / pressure_step,
            )
        errors[method] = worst

    assert (
        errors[MethodFlag.BACKWARD_DIFFERENCE_2]
        < errors[MethodFlag.BACKWARD_EULER]
    )


def test_time_evolution_record():
    network, *_ = filling_network(MethodFlag.BACKWARD_EULER)
    assert network.time_evolution_headers() == [
        "time (s)",
        "pressure_bath (Pa)",
        "pressure_vessel (Pa)",
        "temperature_bath (K)",
        "temperature_vessel (K)",
        "mass_flow_rate_fill (kg/s)",
    ]
    network.record_time_evolution(0.0)
    network.step(0.5)
    network.record_time_evolution(0.5)

    record = network.time_evolution_record
    assert record["time (s)"] == [0.0, 0.5]
    assert record["pressure_vessel (Pa)"][1] == network.node_pressure_of(
        "vessel"
    )
    assert record["mass_flow_rate_fill (kg/s)"][1] == (
        network.branch_mass_flow_of("fill")
    )
    network.clear_time_evolution_record()
    assert all(
        len(values) == 0 for values in network.time_evolution_record.values()
    )


# --------------------------------------------------------------------- #
# Energy transport (network-side node enthalpy balances)                 #
# --------------------------------------------------------------------- #


def network_enthalpy(network, temperature, pressure):
    """Specific enthalpy from the property provider of the network."""
    return float(
        np.ravel(
            network.fluid_properties.properties(
                {"enthalpy": "Hmass"},
                np.atleast_1d(float(temperature)),
                np.atleast_1d(float(pressure)),
            )["enthalpy"]
        )[0]
    )


def temperature_of_enthalpy(network, enthalpy, pressure, low, high):
    """T with h(pressure, T) = enthalpy (bracketed root)."""
    return brentq(
        lambda temperature: network_enthalpy(network, temperature, pressure)
        - enthalpy,
        low,
        high,
        xtol=1.0e-13,
    )


def test_zero_volume_junction_mixes_inflow_temperatures():
    # Two reservoirs at different temperatures feed a zero-volume junction
    # that drains into a sink: the junction must sit at the flow-weighted
    # ENTHALPY mixture of its inflows, h(p_j, T_j) = sum(mdot h_up) /
    # sum(mdot) with h_up at the reservoir pressure and temperature (the
    # valves are isenthalpic). The secant cp of the inflow terms is frozen
    # at the old junction temperature, so the mixture is reached by the
    # Picard iteration of consecutive steps (observed: 6 digits after the
    # second step). The cold feed is declared with reversed orientation
    # (junction -> cold), so its physical inflow carries a negative branch
    # flow and exercises the upwind selection.
    hot_temperature, cold_temperature = 4.8, 4.4
    feed_pressure = 6.0e5
    network = build_network(
        [
            reservoir("hot", feed_pressure, temperature=hot_temperature),
            reservoir("cold", feed_pressure, temperature=cold_temperature),
            reservoir("sink", 5.0e5),
            internal("junction", 5.5e5),
        ],
        [
            valve("feed_hot", "hot", "junction", linear_resistance=1.0e9),
            valve("feed_cold", "junction", "cold", linear_resistance=2.0e9),
            valve("drain", "junction", "sink", linear_resistance=1.0e9),
        ],
    )
    network.solve_steady_state()
    for _ in range(8):
        network.step(1.0)

    hot_flow = network.branch_mass_flow_of("feed_hot")
    cold_flow = -network.branch_mass_flow_of("feed_cold")
    assert hot_flow > 0.0 and cold_flow > 0.0
    mixture_enthalpy = (
        hot_flow * network_enthalpy(network, hot_temperature, feed_pressure)
        + cold_flow * network_enthalpy(network, cold_temperature, feed_pressure)
    ) / (hot_flow + cold_flow)
    expected = temperature_of_enthalpy(
        network,
        mixture_enthalpy,
        network.node_pressure_of("junction"),
        cold_temperature - 0.2,
        hot_temperature + 0.2,
    )
    junction_temperature = network.node_temperature_of("junction")
    assert cold_temperature < junction_temperature < hot_temperature
    assert junction_temperature == pytest.approx(expected, rel=1.0e-9)

    # The mixture is algebraic (no storage): further steps hold it.
    network.step(1.0)
    assert network.node_temperature_of("junction") == pytest.approx(
        junction_temperature, rel=1.0e-9
    )


def test_volume_node_temperature_relaxation():
    # A compliant vessel initialized at the hydraulic fixed point between a
    # hot feed and a cold sink: the flow is steady from the start and the
    # vessel temperature relaxes towards the ARRIVAL temperature of the
    # feed, h(p_vessel, T_arr) = h(p_feed, T_feed) (isenthalpic valve),
    # with tau = (rho V cp)_node / (mdot cp_bar), cp_bar the secant cp of
    # the inflow between the vessel and the feed temperature. The first
    # step must match the backward Euler update with the frozen
    # coefficients exactly; the full trajectory follows the analytic
    # exponential (small temperature span, so the refrozen properties
    # barely drift).
    hot_temperature, initial_temperature = 4.6, 4.5
    initial_pressure, feed_pressure = 5.0e5, 5.05e5
    volume = 1.0e-3
    network = build_network(
        [
            reservoir("bath_hot", feed_pressure, temperature=hot_temperature),
            reservoir("sink", 4.95e5),
            internal("vessel", initial_pressure, volume=volume),
        ],
        [
            valve("fill", "bath_hot", "vessel", linear_resistance=1.0e9),
            valve("drain", "vessel", "sink", linear_resistance=1.0e9),
        ],
    )
    network.solve_steady_state()

    vessel = network.node_index["vessel"]
    mass_flow = network.branch_mass_flow_of("fill")
    heat_capacity = (
        volume
        * network.node_density[vessel]
        * network.node_isobaric_specific_heat[vessel]
    )
    vessel_pressure = network.node_pressure_of("vessel")
    feed_enthalpy_at_vessel_pressure = network_enthalpy(
        network, hot_temperature, vessel_pressure
    )
    secant_specific_heat = (
        feed_enthalpy_at_vessel_pressure
        - network_enthalpy(network, initial_temperature, vessel_pressure)
    ) / (hot_temperature - initial_temperature)
    throttling_source = mass_flow * (
        network_enthalpy(network, hot_temperature, feed_pressure)
        - feed_enthalpy_at_vessel_pressure
    )
    advective = mass_flow * secant_specific_heat
    time_constant = heat_capacity / advective
    time_step = time_constant / 50.0

    network.step(time_step)
    expected_first = (
        heat_capacity / time_step * initial_temperature
        + advective * hot_temperature
        + throttling_source
    ) / (heat_capacity / time_step + advective)
    assert network.node_temperature_of("vessel") == pytest.approx(
        expected_first, rel=1.0e-12
    )

    temperatures = [network.node_temperature_of("vessel")]
    for _ in range(99):
        network.step(time_step)
        temperatures.append(network.node_temperature_of("vessel"))
    times = time_step * np.arange(1, 101)
    arrival_temperature = temperature_of_enthalpy(
        network,
        network_enthalpy(network, hot_temperature, feed_pressure),
        vessel_pressure,
        initial_temperature,
        hot_temperature + 0.1,
    )
    analytic = arrival_temperature + (
        initial_temperature - arrival_temperature
    ) * np.exp(-times / time_constant)
    deviation = np.abs(np.array(temperatures) - analytic) / (
        arrival_temperature - initial_temperature
    )
    assert deviation.max() < 0.05
    assert np.all(np.diff(temperatures) > 0.0), "heating must be monotone"
    # Thermal expansion of the heated vessel acts as a mass source in the
    # node balance and must lift the vessel pressure off the fixed point.
    assert network.node_pressure_of("vessel") > initial_pressure


def test_rigid_node_pressure_work_heats_on_compression():
    # Filling a rigid vessel with fluid at its own temperature through an
    # isenthalpic valve: the temperature part cp_bar * (T_up - T_n) of the
    # enthalpy inflow vanishes at the old state (secant fallback to the
    # node cp), so the temperature change of a step is the pressure work
    # V beta T dp/dt plus the throttling source
    # mdot_in * [h(p_up, T) - h(p_n_old, T)], shared between the node
    # storage and the inflow renewal:
    #   (rho V cp / dt + mdot_in cp) (T_new - T_old)
    #       = V beta T_old dp/dt + mdot_in * [h(p_up, T) - h(p_n_old, T)].
    network, initial_pressure, pressure_step, _ = filling_network(
        MethodFlag.BACKWARD_EULER
    )
    time_step = 1.0e-3
    vessel = network.node_index["vessel"]
    network.step(time_step)
    # Properties are still frozen at the old state of this step.
    volume = network.node_volume[vessel]
    specific_heat = network.node_isobaric_specific_heat[vessel]
    pressure_rate = (
        network.node_pressure_of("vessel") - initial_pressure
    ) / time_step
    assert pressure_rate > 0.0
    mass_flow = network.branch_mass_flow_of("fill")
    pressure_work = (
        volume
        * network.node_expansion_coefficient[vessel]
        * HELIUM_TEMPERATURE
        * pressure_rate
    )
    throttling_source = mass_flow * (
        network_enthalpy(
            network, HELIUM_TEMPERATURE, initial_pressure + pressure_step
        )
        - network_enthalpy(network, HELIUM_TEMPERATURE, initial_pressure)
    )
    assert pressure_work > 0.0
    expected_rise = (pressure_work + throttling_source) / (
        volume * network.node_density[vessel] * specific_heat / time_step
        + mass_flow * specific_heat
    )
    rise = network.node_temperature_of("vessel") - HELIUM_TEMPERATURE
    assert rise == pytest.approx(expected_rise, rel=1.0e-9)
    # Only the advective share of the temperature rate is kept as the
    # explicit expansion source of the next mass balance (the
    # pressure-work share is in the isentropic compliance):
    # H_adv / (rho V cp) with H_adv = throttling source - mdot_in cp rise.
    # The tolerance covers the round-off of the rate, which is recovered
    # as a difference of temperature rates (one ulp of T over the step).
    expected_rate = (
        throttling_source - mass_flow * specific_heat * rise
    ) / (volume * network.node_density[vessel] * specific_heat)
    assert network.node_advective_temperature_rate[
        vessel
    ] == pytest.approx(
        expected_rate,
        rel=1.0e-6,
        abs=4.0 * np.spacing(HELIUM_TEMPERATURE) / time_step,
    )


def test_internal_node_unknown_index():
    network = build_network(
        [reservoir("bath", 5.0e5), internal("vessel", 5.0e5, volume=1.0e-3)],
        [valve("fill", "bath", "vessel", linear_resistance=1.0e9)],
    )
    assert network.internal_node_unknown_index("vessel") == 0
    with pytest.raises(ValueError, match="not an internal node"):
        network.internal_node_unknown_index("bath")


def test_quadratic_valve_tangent_linearization_relaxes_monotonically():
    # Starting a quadratic valve from rest with weak inertance makes the
    # first step overshoot enormously (zero frozen resistance). With the
    # secant freeze R = K|mdot_old| consecutive steps flip-flop between
    # overshoot and near-zero; the tangent (Newton) linearization must
    # instead approach the fixed point monotonically (it is Newton's
    # method for the square root) and land on mdot = sqrt(dp/K).
    pressure_drop = 1.0e5
    quadratic_resistance = 1.0e9
    network = build_network(
        [reservoir("high", 6.0e5), reservoir("low", 5.0e5)],
        [
            {
                "identifier": "venturi",
                "kind": "valve",
                "from": "high",
                "to": "low",
                "quadratic_resistance": quadratic_resistance,
                "inertance": 100.0,
            }
        ],
    )
    exact = np.sqrt(pressure_drop / quadratic_resistance)
    time_step = 0.1

    network.step(time_step)
    flows = [network.branch_mass_flow_of("venturi")]
    assert flows[0] > 100.0 * exact  # the provoked overshoot

    for _ in range(80):
        network.step(time_step)
        flows.append(network.branch_mass_flow_of("venturi"))
    distances = np.abs(np.array(flows) - exact)
    assert np.all(np.diff(distances) <= 1.0e-12), (
        "flow must relax monotonically toward the valve characteristic"
    )
    assert flows[-1] == pytest.approx(exact, rel=1.0e-6)


def test_set_reservoir_state_drives_flow_and_temperature():
    # A driver-prescribed reservoir schedule: after raising the supply
    # pressure and temperature between steps, the algebraic valve flow
    # follows the new pressure difference at once and the (zero-volume)
    # junction takes the enthalpy of the new upstream state through the
    # enthalpy balance: one step gives
    #   cp_bar (T_up - T_j) + h(p_up, T_up) - h(p_j_old, T_up) = 0,
    # the upstream temperature shifted by the throttling of the valve
    # (secant cp and pressures frozen at the old junction state).
    resistance = 1.0e9
    network = build_network(
        [
            reservoir("supply", 6.0e5, temperature=4.5),
            internal("junction", 5.5e5),
            reservoir("sink", 5.0e5),
        ],
        [
            valve("feed", "supply", "junction", linear_resistance=resistance),
            valve("drain", "junction", "sink", linear_resistance=resistance),
        ],
    )
    network.solve_steady_state()
    assert network.branch_mass_flow_of("feed") == pytest.approx(
        1.0e5 / (2 * resistance), rel=1.0e-9
    )
    assert network.node_temperature_of("junction") == pytest.approx(4.5)

    old_pressure = network.node_pressure_of("junction")
    network.set_reservoir_state("supply", pressure=7.0e5, temperature=4.8)
    network.step(1.0e-3)
    assert network.branch_mass_flow_of("feed") == pytest.approx(
        2.0e5 / (2 * resistance), rel=1.0e-9
    )
    upstream_enthalpy_at_junction = network_enthalpy(network, 4.8, old_pressure)
    secant_specific_heat = (
        upstream_enthalpy_at_junction
        - network_enthalpy(network, 4.5, old_pressure)
    ) / (4.8 - 4.5)
    expected = 4.8 + (
        network_enthalpy(network, 4.8, 7.0e5) - upstream_enthalpy_at_junction
    ) / secant_specific_heat
    assert network.node_temperature_of("junction") == pytest.approx(
        expected, rel=1.0e-9
    )

    with pytest.raises(ValueError, match="not a reservoir"):
        network.set_reservoir_state("junction", pressure=6.0e5)


def test_coupled_node_rows_are_backward_euler_under_crank_nicolson():
    # A node flagged as coupled (its balance receives an implicit conductor
    # port flow) must be discretized with backward Euler even when the
    # network runs Crank-Nicolson, matching the fully implicit treatment of
    # the interface on the field side.
    def assembled(method, coupled):
        network, *_ = filling_network(method)
        if coupled:
            network.coupled_node_identifiers.add("vessel")
        network.update_properties()
        return network, *network.assemble_transient(1.0)

    network_cn, matrix_cn, known_cn = assembled(
        MethodFlag.CRANK_NICOLSON, coupled=True
    )
    _, matrix_be, known_be = assembled(MethodFlag.BACKWARD_EULER,
                                       coupled=False)
    _, matrix_cn_plain, _ = assembled(MethodFlag.CRANK_NICOLSON,
                                      coupled=False)
    vessel_row = network_cn.internal_node_unknown_index("vessel")
    assert np.allclose(matrix_cn[vessel_row], matrix_be[vessel_row])
    assert known_cn[vessel_row] == pytest.approx(known_be[vessel_row])
    # Sanity: without the flag the Crank-Nicolson row genuinely differs.
    assert not np.allclose(matrix_cn_plain[vessel_row], matrix_be[vessel_row])


def test_crank_nicolson_enforces_junction_constraint_exactly():
    # A zero-volume junction between two valves is an algebraic constraint
    # row; the implicit enforcement must hold it exactly at every step even
    # under Crank-Nicolson (a plain theta blend would sustain an oscillating
    # constraint residual instead).
    network = build_network(
        [
            reservoir("bath", 5.05e5),
            internal("junction", 5.0e5),
            internal("vessel", 5.0e5, volume=1.0e-3),
        ],
        [
            valve("feed", "bath", "junction", linear_resistance=1.0e9),
            valve("drain", "junction", "vessel", linear_resistance=1.0e9),
        ],
        method=MethodFlag.CRANK_NICOLSON,
    )
    vessel = network.node_index["vessel"]
    time_constant = (
        2.0e9 * network.node_capacitance[vessel]
    )  # series resistance
    time_step = time_constant / 30.0

    for _ in range(30):
        network.step(time_step)
        inflow = network.branch_mass_flow_of("feed")
        outflow = network.branch_mass_flow_of("drain")
        assert abs(inflow - outflow) <= 1.0e-14 + 1.0e-10 * abs(inflow)
    # The vessel must have moved towards the bath pressure.
    assert network.node_pressure_of("vessel") > 5.02e5


def test_relief_valve_trips_and_reseats_with_hysteresis():
    # Quench-protection relief valve (first-class branch kind): blocked
    # until the monitored node crosses trip_pressure, then a
    # one-directional by-pass until the pressure falls below
    # reseat_pressure. The supply reservoir stands in for the pressure
    # transient: raise it above trip, the by-pass conducts; lower it into
    # the hysteresis band, it stays open; below reseat, it blocks again.
    # Soft feed vs stiff relief: the manifold tracks the supply closely
    # even while the relief conducts, so the hysteresis band is probed
    # by the supply schedule (a stiff feed would blow the manifold down
    # on opening - the chattering regime, not tested here).
    resistance = 1.0e4
    relief = {
        "identifier": "relief",
        "kind": "relief_valve",
        "from": "manifold",
        "to": "sink",
        "linear_resistance": 1.0e6,
        "trip_pressure": 6.5e5,
        "reseat_pressure": 6.1e5,
    }
    network = build_network(
        [
            reservoir("supply", 6.0e5),
            internal("manifold", 6.0e5, volume=1.0e-3),
            reservoir("sink", 5.0e5),
        ],
        [
            valve("feed", "supply", "manifold", linear_resistance=resistance),
            relief,
        ],
    )
    time_step = 1.0e-2
    # Below trip: the relief carries (essentially) nothing.
    network.step(time_step)
    assert not network.relief_valve_open[network.branch_index["relief"]]
    assert abs(network.branch_mass_flow_of("relief")) < 1.0e-6  # ~dp/1e12 leak

    # Drive the manifold above trip through the supply reservoir; the
    # state switches on the previous-step pressure, so it takes one step
    # to see the new pressure and one more to conduct fully.
    network.set_reservoir_state("supply", pressure=7.0e5)
    for _ in range(50):
        network.step(time_step)
    assert network.relief_valve_open[network.branch_index["relief"]]
    open_flow = network.branch_mass_flow_of("relief")
    assert open_flow > 1.0e-3

    # Into the hysteresis band (between reseat and trip): stays open.
    network.set_reservoir_state("supply", pressure=6.3e5)
    for _ in range(50):
        network.step(time_step)
    assert network.relief_valve_open[network.branch_index["relief"]]

    # Below reseat: blocks again.
    network.set_reservoir_state("supply", pressure=5.9e5)
    for _ in range(50):
        network.step(time_step)
    assert not network.relief_valve_open[network.branch_index["relief"]]
    assert abs(network.branch_mass_flow_of("relief")) < 1.0e-6  # ~dp/1e12 leak


def test_relief_valve_input_validation():
    base = {
        "identifier": "relief",
        "kind": "relief_valve",
        "from": "manifold",
        "to": "sink",
        "linear_resistance": 1.0e6,
        "trip_pressure": 6.5e5,
        "reseat_pressure": 6.1e5,
    }
    nodes = [
        reservoir("supply", 6.0e5),
        internal("manifold", 6.0e5, volume=1.0e-3),
        reservoir("sink", 5.0e5),
    ]
    feed = valve("feed", "supply", "manifold", linear_resistance=1.0e9)

    inverted = dict(base, trip_pressure=6.0e5)
    with pytest.raises(ValueError, match="hysteresis"):
        HydraulicNetworkInput.from_mapping(
            network_mapping(nodes, [feed, inverted])
        )

    unresisted = dict(base)
    del unresisted["linear_resistance"]
    with pytest.raises(ValueError, match="open-state"):
        HydraulicNetworkInput.from_mapping(
            network_mapping(nodes, [feed, unresisted])
        )

    bad_monitor = dict(base, monitored_node="nowhere")
    with pytest.raises(ValueError, match="monitored_node"):
        HydraulicNetworkInput.from_mapping(
            network_mapping(nodes, [feed, bad_monitor])
        )
