"""Equivalence tests of the performance rewrites: compiled fluid-property
table evaluation, index complements, copper resistivity reuse and the direct
electric mass-matrix construction."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import lil_matrix

from opensc2.adapters.fluid_properties import coolprop_provider
from opensc2.components.solid.strand_component import complement_indices
from opensc2.electromagnetics import system_assembly
from opensc2.hydraulics.hydraulic_flags import FluidType
from opensc2.properties_of_materials import copper, magnesium_diboride


# --------------------------------------------------------------------------
# Fluid property table
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def helium_table():
    return coolprop_provider._get_property_table(FluidType.HELIUM)


def scipy_reference(table, alias, temperature, pressure):
    return table._splines[alias].ev(
        np.clip(np.log(temperature), *table._log_temperature_bounds),
        np.clip(np.log(pressure), *table._log_pressure_bounds),
    )


def test_compiled_table_matches_scipy_splines(helium_table):
    rng = np.random.default_rng(0)
    temperature_range = coolprop_provider._TABLE_TEMPERATURE_RANGE
    pressure_range = coolprop_provider._TABLE_PRESSURE_RANGE
    # Random interior points, the table corners, points outside the table
    # (clipped) and points exactly on grid lines.
    temperature = np.concatenate((
        rng.uniform(*temperature_range, 5000),
        [temperature_range[0], temperature_range[1], 1.0, 500.0],
        np.geomspace(*temperature_range, coolprop_provider._TABLE_POINTS[0])[::7],
    ))
    pressure = np.concatenate((
        rng.uniform(*pressure_range, 5000),
        [pressure_range[0], pressure_range[1], 1.0e4, 1.0e8],
        rng.uniform(*pressure_range, temperature.size - 5004),
    ))
    aliases = tuple(helium_table._splines)
    values = helium_table.evaluate_many(aliases, temperature, pressure)
    assert values.shape == (len(aliases), temperature.size)
    for row, alias in zip(values, aliases):
        np.testing.assert_allclose(
            row, scipy_reference(helium_table, alias, temperature, pressure),
            rtol=1e-13, atol=0.0,
        )


def test_single_property_and_subset_order(helium_table):
    temperature = np.linspace(4.5, 30.0, 11)
    pressure = np.linspace(3.0e5, 6.0e5, 11)
    subset = ("viscosity", "Dmass")
    values = helium_table.evaluate_many(subset, temperature, pressure)
    for row, alias in zip(values, subset):
        np.testing.assert_array_equal(
            row, helium_table.evaluate(alias, temperature, pressure)
        )


def test_table_broadcasts_and_propagates_nan(helium_table):
    values = helium_table.evaluate("Dmass", np.array([5.0, np.nan, 6.0]), 5.0e5)
    assert values.shape == (3,)
    assert np.isnan(values[1]) and np.all(np.isfinite(values[[0, 2]]))
    assert helium_table.evaluate("Dmass", 5.0, 5.0e5).shape == ()


def test_compute_properties_returns_contiguous_arrays_per_name():
    temperature = np.linspace(4.5, 30.0, 50)
    pressure = np.full(50, 5.0e5)
    aliases = {"total_density": "Dmass", "total_dynamic_viscosity": "viscosity"}
    properties = coolprop_provider.compute_properties(
        FluidType.HELIUM, aliases, temperature, pressure
    )
    assert set(properties) == set(aliases)
    for name, alias in aliases.items():
        assert properties[name].shape == (50,)
        np.testing.assert_array_equal(
            properties[name],
            coolprop_provider._get_property_table(FluidType.HELIUM).evaluate(
                alias, temperature, pressure
            ),
        )
    density = coolprop_provider.compute_mass_density(
        FluidType.HELIUM, temperature, pressure
    )
    np.testing.assert_array_equal(density, properties["total_density"])


# --------------------------------------------------------------------------
# Index complement
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size, count", [(0, 0), (5, 0), (5, 5), (200, 37)])
def test_complement_indices_equals_setdiff1d(size, count):
    rng = np.random.default_rng(size + count)
    indices = rng.permutation(size)[:count]
    result = complement_indices(size, indices)
    expected = np.setdiff1d(np.arange(size), indices)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype


# --------------------------------------------------------------------------
# Copper resistivity
# --------------------------------------------------------------------------


def test_copper_resistivity_reuse_returns_fresh_values():
    rng = np.random.default_rng(3)
    temperature = rng.uniform(4.0, 300.0, 400)
    field = rng.uniform(0.0, 6.0, 400)
    field[::5] = 0.0
    rrr = np.array([100.0])
    copper._resistivity_cache.clear()
    first = copper.electrical_resistivity_cu_nist(temperature, field, rrr)
    reference = copper._evaluate_electrical_resistivity_cu_nist(
        np.array(temperature), np.array(field), np.array(rrr)
    )
    np.testing.assert_array_equal(first, reference)
    # A repeated call returns an equal, independent array.
    first[:] = -1.0
    second = copper.electrical_resistivity_cu_nist(temperature, field, rrr)
    np.testing.assert_array_equal(second, reference)
    # Inputs changed in place are not served from the stored result.
    temperature[0] += 50.0
    third = copper.electrical_resistivity_cu_nist(temperature, field, rrr)
    assert third[0] != reference[0]
    np.testing.assert_array_equal(third[1:], reference[1:])
    assert len(copper._resistivity_cache) <= copper._RESISTIVITY_CACHE_SIZE


def test_copper_thermal_conductivity_unaffected_by_reuse():
    temperature = np.linspace(4.0, 300.0, 50)
    field = np.full(50, 3.0)
    rrr = np.array([100.0])
    copper._resistivity_cache.clear()
    cold = copper.thermal_conductivity_cu_nist(temperature, field, rrr)
    warm = copper.thermal_conductivity_cu_nist(temperature, field, rrr)
    np.testing.assert_array_equal(cold, warm)


@pytest.mark.parametrize("module", [copper, magnesium_diboride])
def test_out_of_range_resistivity_warns(module):
    temperature = np.array([10.0, 20.0, 30.0])
    rrr = np.array([100.0])
    if module is copper:
        copper._resistivity_cache.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module.electrical_resistivity_cu_nist(temperature, np.full(3, 2.0), rrr)
    with pytest.warns(UserWarning, match="out of range"):
        module.electrical_resistivity_cu_nist(
            temperature, np.array([2.0, -1.0, 2.0]), rrr
        )


# --------------------------------------------------------------------------
# Electric mass matrix
# --------------------------------------------------------------------------


def test_mass_matrix_equals_slice_assignment(monkeypatch):
    rng = np.random.default_rng(5)
    elements, nodes = 60, 64
    inductance = rng.standard_normal((elements, elements))
    inductance[rng.random((elements, elements)) < 0.4] = 0.0
    size = elements + nodes

    reference = lil_matrix((size, size), dtype=float)
    reference[:elements, :elements] = inductance
    reference = reference.tocsr(copy=True)

    conductor = SimpleNamespace(
        electric=SimpleNamespace(
            total_elements_current_carriers=elements,
            inductance_matrix=inductance,
            electric_mass_matrix=lil_matrix((size, size), dtype=float),
        )
    )
    monkeypatch.setattr(system_assembly, "build_inductance_matrix", lambda c: None)
    system_assembly.build_mass_matrix(conductor)
    result = conductor.electric.electric_mass_matrix
    assert result.format == "csr" and result.shape == reference.shape
    assert result.dtype == reference.dtype
    np.testing.assert_array_equal(result.indptr, reference.indptr)
    np.testing.assert_array_equal(result.indices, reference.indices)
    np.testing.assert_array_equal(result.data, reference.data)
