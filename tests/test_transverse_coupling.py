"""Unit tests of the nonlocal transverse-conduction heat source.

Every insulation contact is listed from both sides and resolved into one
pair that evaluates the flux once on the overlap partition of the two meshes
(two-point Gauss rule) and distributes it to both sides with opposite sign.
The tests drive bare SolidComponents with prescribed temperature fields and
check the closed form, the orientation reversal (decreasing partner
interval), the mean-length total conductance, the accumulation of
overlapping contacts, the conservation of the integrated exchange for
unequal lengths and meshes, the input validation and the opt-in behaviour
(no file -> exactly zero power).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from opensc2.adapters.input.external_inputs import FileExternalInputReader
from opensc2.application.build_simulation import wire_transverse_coupling
from opensc2.components.solid.solid_component import SolidComponent
from opensc2.components.solid.transverse_coupling import conductivity_integral
from opensc2.properties_of_materials.glass_epoxy import thermal_conductivity_ge
from factories import build_settings, make_conductor, make_jacket, solid_operations

NUMBER_OF_NODES = 11
LENGTH = 10.0
CONDUCTANCE = 0.7  # W/(m K)


def make_reader(tmp_path) -> FileExternalInputReader:
    """Reader resolving relative file names against the deck directory."""
    return FileExternalInputReader(
        SimpleNamespace(structure_elements_path=tmp_path / "conductor.yaml")
    )


def make_component(identifier: str, coupling_file: str,
                   temperature: np.ndarray, tmp_path) -> SolidComponent:
    component = make_jacket(
        identifier=identifier,
        operations=solid_operations(transverse_coupling_file=coupling_file),
        build=build_settings(external_inputs=make_reader(tmp_path)),
    )
    component.node_fields.temperature = temperature
    return component


def make_world(tmp_path, files: dict, temperatures: dict, lengths: dict = None):
    """Two single-component conductors CONDUCTOR_A / CONDUCTOR_B, wired.

    The number of nodes of each conductor follows from its temperature
    array; ``lengths`` overrides the conductor lengths. Returns the
    components, the conductors and the transverse exchange."""
    lengths = lengths or {}
    conductors = {}
    components = {}
    for name in ("A", "B"):
        component = make_component(
            f"COMP_{name}", files.get(name, ""), temperatures[name], tmp_path
        )
        conductors[name] = make_conductor(
            number_of_nodes=len(temperatures[name]),
            length=lengths.get(name, LENGTH),
            identifier=f"CONDUCTOR_{name}",
            components=[component],
        )
        components[name] = component
    exchange = wire_transverse_coupling(list(conductors.values()))
    return components, conductors, exchange


def evaluate(components, conductors, exchange) -> dict:
    """One source build: nodal linear power (W/m) of both components."""
    for name, component in components.items():
        component.get_transverse_coupling(conductors[name])  # allocates only
    exchange.evaluate()
    for name, component in components.items():
        component.get_transverse_coupling(conductors[name])
    return {
        name: component.node_fields.transverse_coupling_linear_power[:, 0]
        for name, component in components.items()
    }


def integrated_power(power: np.ndarray, coordinates: np.ndarray) -> float:
    """Power (W) that the consistent linear-element load deposits for a
    nodal linear power: the trapezoidal integral over the mesh."""
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(coordinates)))


def write_patch_file(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text("\n".join(",".join(str(v) for v in row) for row in rows))
    return name


def write_pair(tmp_path, interval_a, interval_b, *law, repeat=1):
    """Patch files of both sides of one contact between COMP_A on
    ``interval_a`` (increasing) and COMP_B on ``interval_b`` (decreasing =
    reversed orientation); ``law`` = conductance and optional columns."""
    law = law or (CONDUCTANCE,)
    low_b, high_b = sorted(interval_b)
    start_a, end_a = interval_a if interval_b[0] < interval_b[1] else interval_a[::-1]
    row_a = [*interval_a, "CONDUCTOR_B", "COMP_B", *interval_b, *law]
    row_b = [low_b, high_b, "CONDUCTOR_A", "COMP_A", start_a, end_a, *law]
    return {
        "A": write_patch_file(tmp_path, "a.csv", [row_a] * repeat),
        "B": write_patch_file(tmp_path, "b.csv", [row_b] * repeat),
    }


def test_matches_closed_form(tmp_path):
    """Matching meshes, linear fields: q = g*(T_B(x) - T_A(x)) at the
    interior nodes, and the integrated power is exact on both sides."""
    x = np.linspace(0.0, LENGTH, NUMBER_OF_NODES)
    files = write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH))
    world = make_world(
        tmp_path, files, {"A": np.full(NUMBER_OF_NODES, 6.0), "B": 6.0 + 0.5 * x}
    )
    power = evaluate(*world)
    assert np.allclose(power["A"][1:-1], CONDUCTANCE * 0.5 * x[1:-1])
    assert np.allclose(power["B"][1:-1], -CONDUCTANCE * 0.5 * x[1:-1])
    exact = CONDUCTANCE * 0.25 * LENGTH**2
    assert np.isclose(integrated_power(power["A"], x), exact)
    assert np.isclose(integrated_power(power["B"], x), -exact)


def test_reversed_interval_maps_mirror(tmp_path):
    """Decreasing partner interval: x on A faces LENGTH - x on B."""
    x = np.linspace(0.0, LENGTH, NUMBER_OF_NODES)
    files = write_pair(tmp_path, (0.0, LENGTH), (LENGTH, 0.0))
    world = make_world(
        tmp_path, files, {"A": np.full(NUMBER_OF_NODES, 6.0), "B": 6.0 + 0.5 * x}
    )
    power = evaluate(*world)
    assert np.allclose(power["A"][1:-1], CONDUCTANCE * 0.5 * (LENGTH - x[1:-1]))
    assert np.allclose(power["B"][1:-1], -CONDUCTANCE * 0.5 * x[1:-1])


def test_overlapping_contacts_accumulate(tmp_path):
    """The same contact listed twice exchanges twice the power."""
    x = np.linspace(0.0, LENGTH, NUMBER_OF_NODES)
    files = write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH), repeat=2)
    world = make_world(
        tmp_path, files, {"A": np.full(NUMBER_OF_NODES, 6.0), "B": 6.0 + 0.5 * x}
    )
    assert len(world[2].pairs) == 2
    power = evaluate(*world)
    assert np.allclose(power["A"][1:-1], 2.0 * CONDUCTANCE * 0.5 * x[1:-1])


def test_total_conductance_uses_the_mean_length(tmp_path):
    """Unequal interval lengths: G = g * (L_A + L_B) / 2 on both sides."""
    x = np.linspace(0.0, LENGTH, NUMBER_OF_NODES)
    files = write_pair(tmp_path, (2.0, 6.0), (1.0, 7.0))
    world = make_world(
        tmp_path, files,
        {"A": np.full(NUMBER_OF_NODES, 6.0), "B": np.full(NUMBER_OF_NODES, 9.0)},
    )
    power = evaluate(*world)
    exact = CONDUCTANCE * 0.5 * (4.0 + 6.0) * 3.0
    assert np.isclose(integrated_power(power["A"], x), exact)
    assert np.isclose(integrated_power(power["B"], x), -exact)
    # Nothing is deposited outside the contact intervals.
    assert np.all(power["A"][(x < 2.0) | (x > 6.0)] == 0.0)
    assert np.all(power["B"][(x < 1.0) | (x > 7.0)] == 0.0)


@pytest.mark.parametrize("law", [(CONDUCTANCE,), (CONDUCTANCE, 1.5, 10.0, 12.0)])
@pytest.mark.parametrize("interval_b", [(0.4, 12.9), (12.9, 0.4)])
def test_pair_conserves_energy_for_unequal_lengths_and_meshes(tmp_path, law, interval_b):
    """Different conductor lengths, incommensurate meshes, contact ends
    inside elements, steep nonlinear profiles: the integrated exchange of
    the two sides is equal and opposite to round-off."""
    length_a, length_b = 10.0, 13.0
    x_a = np.linspace(0.0, length_a, 38)
    x_b = np.linspace(0.0, length_b, 23)
    files = write_pair(tmp_path, (1.3, 9.1), interval_b, *law)
    world = make_world(
        tmp_path, files,
        {"A": 5.0 + 40.0 * np.exp(-((x_a - 4.0) / 0.6) ** 2),
         "B": 6.0 + 3.0 * np.sin(x_b) ** 2},
        lengths={"A": length_a, "B": length_b},
    )
    power = evaluate(*world)
    power_a = integrated_power(power["A"], x_a)
    power_b = integrated_power(power["B"], x_b)
    assert abs(power_a) > 1.0
    assert abs(power_a + power_b) < 1e-12 * abs(power_a)
    assert abs(world[2].net_power()) < 1e-12 * abs(power_a)


def test_constant_conductance_integrates_exactly(tmp_path):
    """Piecewise-linear fields on unequal meshes: the two-point rule on the
    overlap partition gives the exact integral of G * (T_B - T_A)."""
    length_a, length_b = 10.0, 13.0
    x_a = np.linspace(0.0, length_a, 38)
    x_b = np.linspace(0.0, length_b, 23)
    temperature_a = 5.0 + 40.0 * np.exp(-((x_a - 4.0) / 0.6) ** 2)
    temperature_b = 6.0 + 3.0 * np.sin(x_b) ** 2
    interval_a, interval_b = (1.3, 9.1), (12.9, 0.4)
    files = write_pair(tmp_path, interval_a, interval_b)
    world = make_world(
        tmp_path, files, {"A": temperature_a, "B": temperature_b},
        lengths={"A": length_a, "B": length_b},
    )
    power = evaluate(*world)
    # Reference: trapezoidal rule on the overlap partition (exact for the
    # piecewise-linear difference).
    to_s_a = (x_a - interval_a[0]) / (interval_a[1] - interval_a[0])
    to_s_b = (x_b - interval_b[0]) / (interval_b[1] - interval_b[0])
    s = np.unique(np.clip(np.concatenate((to_s_a, to_s_b)), 0.0, 1.0))
    difference = (
        np.interp(interval_b[0] + s * (interval_b[1] - interval_b[0]), x_b, temperature_b)
        - np.interp(interval_a[0] + s * (interval_a[1] - interval_a[0]), x_a, temperature_a)
    )
    total_conductance = CONDUCTANCE * 0.5 * (7.8 + 12.5)
    exact = total_conductance * np.sum(0.5 * (difference[1:] + difference[:-1]) * np.diff(s))
    assert np.isclose(integrated_power(power["A"], x_a), exact, rtol=1e-12)


def test_contact_within_one_component_conserves_energy(tmp_path):
    """Turn-to-turn contact: both sides are intervals of the same component."""
    x = np.linspace(0.0, LENGTH, 41)
    file_a = write_patch_file(
        tmp_path, "a.csv",
        [[0.0, 3.0, "CONDUCTOR_A", "COMP_A", 9.5, 6.0, CONDUCTANCE],
         [6.0, 9.5, "CONDUCTOR_A", "COMP_A", 3.0, 0.0, CONDUCTANCE]],
    )
    world = make_world(
        tmp_path, {"A": file_a},
        {"A": 5.0 + 0.3 * x**2, "B": np.full(NUMBER_OF_NODES, 6.0)},
    )
    assert len(world[2].pairs) == 1
    power = evaluate(*world)
    cold_side = integrated_power(np.where(x < 4.5, power["A"], 0.0), x)
    assert cold_side > 1.0
    assert abs(integrated_power(power["A"], x)) < 1e-12 * cold_side
    assert world[0]["B"].transverse_pair_linear_power is None


def test_no_file_gives_zero(tmp_path):
    """Opt-in: without a coupling file the power stays exactly zero."""
    world = make_world(
        tmp_path, {},
        {"A": np.full(NUMBER_OF_NODES, 6.0),
         "B": np.full(NUMBER_OF_NODES, 9.0)},
    )
    assert not world[2]
    power = evaluate(*world)
    assert np.all(power["A"] == 0.0) and np.all(power["B"] == 0.0)


def test_temperature_dependent_conductance(tmp_path):
    """Optional columns: g_eff = g * (min(T_mean, T_sat)/T_ref)^n."""
    exponent, t_ref, t_sat = 1.5, 10.0, 12.0
    for temperature_b, mean in ((14.0, 10.0), (20.0, t_sat)):  # below / at the cap
        files = write_pair(
            tmp_path, (0.0, LENGTH), (0.0, LENGTH), CONDUCTANCE, exponent, t_ref, t_sat
        )
        world = make_world(
            tmp_path, files,
            {"A": np.full(NUMBER_OF_NODES, 6.0),
             "B": np.full(NUMBER_OF_NODES, temperature_b)},
        )
        power = evaluate(*world)
        expected = CONDUCTANCE * (mean / t_ref) ** exponent * (temperature_b - 6.0)
        assert np.allclose(power["A"], expected)
        assert np.allclose(power["B"], -expected)


# --------------------------------------------------------------------------
# Material law (glass-epoxy)
# --------------------------------------------------------------------------

SHAPE_FACTOR = 22.5  # contact width / insulation thickness


def test_conductivity_integral_matches_the_material_curve():
    """K(T2) - K(T1) is the integral of the glass-epoxy conductivity."""
    from scipy.integrate import quad

    integral = conductivity_integral("ge")
    for low, high in ((4.5, 6.2), (6.2, 40.0), (40.0, 150.0)):
        exact, _ = quad(lambda t: float(thermal_conductivity_ge(t)), low, high)
        assert np.isclose(integral(high) - integral(low), exact, rtol=1e-6)
    # Small temperature differences: the local conductivity.
    assert np.isclose(
        (integral(10.0 + 1e-3) - integral(10.0)) / 1e-3,
        thermal_conductivity_ge(10.0), rtol=1e-4,
    )


def test_material_law_uses_the_conductivity_integral(tmp_path):
    """Uniform temperatures: q = S * (K(T_B) - K(T_A)) at every node."""
    integral = conductivity_integral("ge")
    files = write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH), SHAPE_FACTOR, "ge")
    world = make_world(
        tmp_path, files,
        {"A": np.full(NUMBER_OF_NODES, 6.0), "B": np.full(NUMBER_OF_NODES, 40.0)},
    )
    power = evaluate(*world)
    expected = SHAPE_FACTOR * (integral(40.0) - integral(6.0))
    assert np.allclose(power["A"], expected)
    assert np.allclose(power["B"], -expected)
    # The mean conductivity between 6 K and 40 K lies between the two
    # local values (the power law of the old decks is not involved).
    mean_conductivity = expected / SHAPE_FACTOR / 34.0
    assert thermal_conductivity_ge(6.0) < mean_conductivity < thermal_conductivity_ge(40.0)


def test_material_law_conserves_energy_for_unequal_lengths_and_meshes(tmp_path):
    length_a, length_b = 10.0, 13.0
    x_a = np.linspace(0.0, length_a, 38)
    x_b = np.linspace(0.0, length_b, 23)
    files = write_pair(tmp_path, (1.3, 9.1), (12.9, 0.4), SHAPE_FACTOR, "glass_epoxy")
    world = make_world(
        tmp_path, files,
        {"A": 5.0 + 40.0 * np.exp(-((x_a - 4.0) / 0.6) ** 2),
         "B": 6.0 + 3.0 * np.sin(x_b) ** 2},
        lengths={"A": length_a, "B": length_b},
    )
    power = evaluate(*world)
    power_a = integrated_power(power["A"], x_a)
    assert abs(power_a) > 1.0
    assert abs(power_a + integrated_power(power["B"], x_b)) < 1e-12 * abs(power_a)


def test_material_law_boundary_sink(tmp_path):
    x = np.linspace(0.0, LENGTH, NUMBER_OF_NODES)
    integral = conductivity_integral("ge")
    file_a = write_patch_file(
        tmp_path, "a.csv", [[8.0, LENGTH, "BOUNDARY", 4.5, 0.0, 0.0, SHAPE_FACTOR, "ge"]]
    )
    world = make_world(
        tmp_path, {"A": file_a},
        {"A": np.full(NUMBER_OF_NODES, 20.0), "B": np.full(NUMBER_OF_NODES, 6.0)},
    )
    power = evaluate(*world)
    expected = SHAPE_FACTOR * (integral(4.5) - integral(20.0))
    assert np.allclose(power["A"], np.where(x >= 8.0, expected, 0.0))


def test_material_law_input_errors(tmp_path):
    uniform = {"A": np.full(NUMBER_OF_NODES, 6.0), "B": np.full(NUMBER_OF_NODES, 6.0)}
    with pytest.raises(ValueError, match="unknown insulation material"):
        make_world(tmp_path, write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH), 1.0, "unobtainium"), uniform)
    with pytest.raises(ValueError, match="more than the temperature"):
        make_world(tmp_path, write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH), 1.0, "cu"), uniform)
    # Reciprocal rows must name the same law.
    files = write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH), SHAPE_FACTOR, "ge")
    files["B"] = write_patch_file(
        tmp_path, "b.csv",
        [[0.0, LENGTH, "CONDUCTOR_A", "COMP_A", 0.0, LENGTH, SHAPE_FACTOR]],
    )
    with pytest.raises(ValueError, match="disagree"):
        make_world(tmp_path, files, uniform)
    # A material row takes no power-law columns.
    name = write_patch_file(
        tmp_path, "rows.csv",
        [[0.0, 2.0, "CONDUCTOR_B", "COMP_B", 0.0, 2.0, SHAPE_FACTOR, "ge", 1.5]],
    )
    with pytest.raises(ValueError, match="takes no further columns"):
        make_reader(tmp_path).transverse_coupling_rows(name)


def test_reader_parses_material_rows(tmp_path):
    name = write_patch_file(
        tmp_path, "rows.csv",
        [[0.0, 2.0, "CONDUCTOR_B", "COMP_B", 2.0, 0.0, SHAPE_FACTOR, "GE"]],
    )
    (row,) = make_reader(tmp_path).transverse_coupling_rows(name)
    assert row.conductance == SHAPE_FACTOR and row.material == "ge"
    assert row.temperature_exponent == 0.0


# --------------------------------------------------------------------------
# Reader and wiring
# --------------------------------------------------------------------------

def test_reader_parses_rows_defaults_comments_and_boundary(tmp_path):
    name = write_patch_file(
        tmp_path, "rows.csv",
        [
            ["# x_low, x_high, partner, component, xs, xe, g, n, T_ref, T_sat"],
            [0.0, 2.0, "CONDUCTOR_B", "COMP_B", 2.0, 0.0, 0.7],
            [2.0, 4.0, "CONDUCTOR_B", "COMP_B", 0.0, 2.0, 0.5, 1.5, 10.0, 12.0],
            [4.0, 6.0, "BOUNDARY", 4.5, 0.0, 0.0, 0.1],
        ],
    )
    rows = make_reader(tmp_path).transverse_coupling_rows(name)
    assert len(rows) == 3
    first, second, third = rows
    assert (first.x_low, first.x_high, first.partner_x_start, first.partner_x_end) == (0.0, 2.0, 2.0, 0.0)
    assert first.conductance == 0.7
    assert (first.temperature_exponent, first.reference_temperature) == (0.0, 1.0)
    assert first.saturation_temperature == np.inf
    assert not first.is_boundary
    assert (second.temperature_exponent, second.reference_temperature, second.saturation_temperature) == (1.5, 10.0, 12.0)
    assert third.is_boundary and third.boundary_temperature == 4.5


def test_rows_are_read_at_construction_and_mapped_by_the_wiring(tmp_path):
    x = np.linspace(0.0, LENGTH, NUMBER_OF_NODES)
    file_a = write_patch_file(
        tmp_path, "a.csv",
        [[0.0, 4.0, "CONDUCTOR_B", "COMP_B", 0.0, 4.0, CONDUCTANCE],
         [20.0, 30.0, "BOUNDARY", 4.5, 0.0, 0.0, 0.1],  # no local node
         [8.0, LENGTH, "BOUNDARY", 4.5, 0.0, 0.0, 0.1]],
    )
    file_b = write_patch_file(
        tmp_path, "b.csv",
        [[0.0, 4.0, "CONDUCTOR_A", "COMP_A", 0.0, 4.0, CONDUCTANCE]],
    )
    comps, conductors, exchange = make_world(
        tmp_path, {"A": file_a, "B": file_b},
        {"A": np.full(NUMBER_OF_NODES, 6.0), "B": np.full(NUMBER_OF_NODES, 6.0)},
    )
    assert len(comps["A"].transverse_coupling_rows) == 3
    # Only BOUNDARY rows become nodal patches; the row covering no local
    # node is dropped.
    patches = comps["A"].transverse_patches
    assert len(patches) == 1
    np.testing.assert_array_equal(patches[0]["indices"], np.flatnonzero(x >= 8.0))
    assert patches[0]["partner"] is None and patches[0]["boundary_temperature"] == 4.5
    assert comps["B"].transverse_patches == []
    # The two reciprocal rows form one pair.
    assert len(exchange.pairs) == 1
    assert exchange.pairs[0].component_a is comps["A"]
    assert exchange.pairs[0].component_b is comps["B"]
    # One-sided boundary sink: g * (T_boundary - T_local) at the patch nodes.
    power = evaluate(comps, conductors, exchange)
    assert np.allclose(power["A"], np.where(x >= 8.0, 0.1 * (4.5 - 6.0), 0.0))
    assert np.all(power["B"] == 0.0)


def test_unknown_partner_is_reported_by_the_wiring(tmp_path):
    file_a = write_patch_file(
        tmp_path, "a.csv",
        [[0.0, LENGTH, "CONDUCTOR_Z", "COMP_B", 0.0, LENGTH, CONDUCTANCE]],
    )
    with pytest.raises(KeyError, match="unknown partner CONDUCTOR_Z/COMP_B"):
        make_world(
            tmp_path, {"A": file_a},
            {"A": np.full(NUMBER_OF_NODES, 6.0), "B": np.full(NUMBER_OF_NODES, 6.0)},
        )


def uniform_world(tmp_path, files):
    return make_world(
        tmp_path, files,
        {"A": np.full(NUMBER_OF_NODES, 6.0), "B": np.full(NUMBER_OF_NODES, 6.0)},
    )


def test_one_sided_row_is_rejected(tmp_path):
    file_a = write_patch_file(
        tmp_path, "a.csv",
        [[0.0, LENGTH, "CONDUCTOR_B", "COMP_B", 0.0, LENGTH, CONDUCTANCE]],
    )
    with pytest.raises(ValueError, match="no reciprocal row"):
        uniform_world(tmp_path, {"A": file_a})


def test_reciprocal_row_with_other_orientation_is_rejected(tmp_path):
    files = write_pair(tmp_path, (0.0, LENGTH), (LENGTH, 0.0))
    files["B"] = write_patch_file(
        tmp_path, "b.csv",
        [[0.0, LENGTH, "CONDUCTOR_A", "COMP_A", 0.0, LENGTH, CONDUCTANCE]],
    )
    with pytest.raises(ValueError, match="no reciprocal row"):
        uniform_world(tmp_path, files)


def test_reciprocal_rows_must_agree_on_the_conductance(tmp_path):
    files = write_pair(tmp_path, (0.0, LENGTH), (0.0, LENGTH))
    files["B"] = write_patch_file(
        tmp_path, "b.csv",
        [[0.0, LENGTH, "CONDUCTOR_A", "COMP_A", 0.0, LENGTH, 2.0 * CONDUCTANCE]],
    )
    with pytest.raises(ValueError, match="disagree on the conductance"):
        uniform_world(tmp_path, files)


def test_interval_outside_the_mesh_is_rejected(tmp_path):
    files = write_pair(tmp_path, (0.0, LENGTH), (5.0, 15.0))
    with pytest.raises(ValueError, match="lies outside the mesh"):
        uniform_world(tmp_path, files)
