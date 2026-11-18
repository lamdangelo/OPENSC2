"""
This module provides an interface to the CoolProp module.
"""

import math
from dataclasses import dataclass
from typing import Optional

import CoolProp
from CoolProp import AbstractState
from CoolProp.CoolProp import PropsSI
import numpy as np

from opensc2.adapters.output.diagnostics_npz import NpzDiagnosticsSink
from scipy.interpolate import RectBivariateSpline

from opensc2.hydraulics.hydraulic_flags import FluidType

# Map from the CoolProp high-level property alias (as used by PropsSI) to the
# corresponding low-level AbstractState getter name.
_ABSTRACT_STATE_GETTER_NAMES = {
    "isobaric_expansion_coefficient": "isobaric_expansion_coefficient",
    "isothermal_compressibility": "isothermal_compressibility",
    "Prandtl": "Prandtl",
    "Dmass": "rhomass",
    "viscosity": "viscosity",
    "Hmass": "hmass",
    "Cpmass": "cpmass",
    "Cvmass": "cvmass",
    "speed_of_sound": "speed_sound",
    "conductivity": "conductivity",
}

# --- Constant-property fluid ------------------------------------------------
#
# FluidType.CONSTANT selects a fluid with user-given constant properties
# instead of the CoolProp equation of state. Every public compute_* entry
# point dispatches on it before any CoolProp machinery runs, so the solvers
# keep calling the same interface with no special casing. Used by the
# verification suite (tests/verification/) to compare simulation results
# against closed-form analytical solutions that assume constant coefficients.


@dataclass(frozen=True)
class ConstantFluidProperties:
    """Constant fluid properties served for FluidType.CONSTANT.

    The isobaric expansion coefficient must be zero: with beta = 0 the
    isentropic and isothermal compressibilities coincide (kappa_s = kappa_T
    - T beta^2 / (rho cp) ) and cp = cv (cp - cv = T beta^2 / (rho kappa_T)),
    which is what the derived speed_of_sound and Cvmass below assume.
    """

    density: float  # rho0 [kg/m^3]
    isothermal_compressibility: float  # kappa_T [1/Pa]
    viscosity: float  # mu [Pa s]
    isobaric_specific_heat: float  # cp [J/(kg K)]
    thermal_conductivity: float = 0.6  # k [W/(m K)]
    isobaric_expansion_coefficient: float = 0.0  # beta [1/K], must stay 0

    def __post_init__(self):
        for name in (
            "density",
            "isothermal_compressibility",
            "viscosity",
            "isobaric_specific_heat",
            "thermal_conductivity",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"ConstantFluidProperties.{name} must be positive.")
        if self.isobaric_expansion_coefficient != 0.0:
            raise ValueError(
                "ConstantFluidProperties requires a zero expansion coefficient:"
                " the derived speed_of_sound and Cvmass assume beta = 0."
            )

    @property
    def speed_of_sound(self) -> float:
        # a = 1/sqrt(rho kappa_s), and kappa_s = kappa_T at beta = 0.
        return 1.0 / math.sqrt(self.density * self.isothermal_compressibility)

    @property
    def prandtl(self) -> float:
        return (
            self.viscosity
            * self.isobaric_specific_heat
            / self.thermal_conductivity
        )

    def _alias_value(self, alias: str) -> float:
        values = {
            "Dmass": self.density,
            "viscosity": self.viscosity,
            "isothermal_compressibility": self.isothermal_compressibility,
            "isobaric_expansion_coefficient": self.isobaric_expansion_coefficient,
            "Cpmass": self.isobaric_specific_heat,
            "Cvmass": self.isobaric_specific_heat,  # cp = cv at beta = 0
            "speed_of_sound": self.speed_of_sound,
            "conductivity": self.thermal_conductivity,
            "Prandtl": self.prandtl,
        }
        try:
            return values[alias]
        except KeyError:
            raise ValueError(
                f"Constant-property fluid does not define alias {alias!r}."
            ) from None

    def evaluate(self, alias: str, temperature, pressure):
        """Evaluate a CoolProp property alias, matching the PropsSI return
        contract: a float for scalar inputs, an ndarray of the broadcast
        shape otherwise."""
        temperature = np.asarray(temperature, dtype=float)
        pressure = np.asarray(pressure, dtype=float)
        shape = np.broadcast_shapes(temperature.shape, pressure.shape)
        if alias == "Hmass":
            # h(T) = cp T: the only temperature-dependent property; the
            # arbitrary reference offset is irrelevant to enthalpy balances.
            values = np.broadcast_to(
                self.isobaric_specific_heat * temperature, shape
            )
            return float(values) if shape == () else np.array(values)
        value = self._alias_value(alias)
        return value if shape == () else np.full(shape, value)


DEFAULT_CONSTANT_FLUID = ConstantFluidProperties(
    density=1000.0,
    isothermal_compressibility=1.0e-6,
    viscosity=1.0e-3,
    isobaric_specific_heat=4000.0,
)

_constant_fluid_registry: dict = {FluidType.CONSTANT: DEFAULT_CONSTANT_FLUID}


def set_constant_fluid_properties(
    properties: ConstantFluidProperties,
) -> ConstantFluidProperties:
    """Register the properties served for FluidType.CONSTANT; returns the
    previous registration so callers (test fixtures) can restore it."""
    previous = _constant_fluid_registry[FluidType.CONSTANT]
    _constant_fluid_registry[FluidType.CONSTANT] = properties
    return previous


def get_constant_fluid_properties() -> ConstantFluidProperties:
    return _constant_fluid_registry[FluidType.CONSTANT]


def _constant_properties(
    fluid_type: FluidType,
) -> Optional[ConstantFluidProperties]:
    return _constant_fluid_registry.get(fluid_type)


# One reusable low-level state object per fluid (creation is expensive).
_abstract_state_cache: dict = {}


def _get_abstract_state(fluid_type: FluidType) -> AbstractState:
    if fluid_type not in _abstract_state_cache:
        _abstract_state_cache[fluid_type] = AbstractState("HEOS", fluid_type.value)
    return _abstract_state_cache[fluid_type]


# --- Tabular property evaluation -------------------------------------------
#
# The full Helmholtz equation of state costs ~7 us per point in a Python
# loop and dominates the thermal-hydraulic step. With this flag enabled the
# fast-path properties are instead read from a bicubic spline fit on a
# log(T) x log(p) grid, built once per fluid from the full EOS (~1 s) and
# evaluated vectorized. Agreement with the EOS is ~1e-6 relative at the
# 99th percentile; the worst case is ~1e-2 directly on the pseudocritical
# specific-heat peak. Queries outside the table range are clamped to its
# boundary. Isolated EOS failures on the grid (CoolProp's helium
# conductivity model returns NaN near the critical point) are filled from
# finite neighbours, which also makes the table more robust than the
# direct EOS calls it replaces.
USE_TABULAR_PROPERTIES = True
_TABLE_TEMPERATURE_RANGE = (2.4, 350.0)  # K
_TABLE_PRESSURE_RANGE = (1.0e5, 2.5e7)  # Pa
_TABLE_POINTS = (400, 300)  # (temperature, pressure) grid points

_property_table_cache: dict = {}


class _FluidPropertyTable:
    """Bicubic spline fit of all fast-path properties for one fluid."""

    def __init__(self, fluid_type: FluidType):
        temperature_grid = np.geomspace(*_TABLE_TEMPERATURE_RANGE, _TABLE_POINTS[0])
        pressure_grid = np.geomspace(*_TABLE_PRESSURE_RANGE, _TABLE_POINTS[1])
        state = AbstractState("HEOS", fluid_type.value)
        getters = [
            getattr(state, getter_name)
            for getter_name in _ABSTRACT_STATE_GETTER_NAMES.values()
        ]
        values = np.empty((temperature_grid.size, pressure_grid.size, len(getters)))
        for i, temperature in enumerate(temperature_grid):
            for j, pressure in enumerate(pressure_grid):
                try:
                    state.update(CoolProp.PT_INPUTS, pressure, temperature)
                    for k, getter in enumerate(getters):
                        values[i, j, k] = getter()
                except ValueError:
                    values[i, j, :] = np.nan
        for k in range(len(getters)):
            values[:, :, k] = _fill_from_finite_neighbours(values[:, :, k])

        self._log_temperature_bounds = np.log(temperature_grid[[0, -1]])
        self._log_pressure_bounds = np.log(pressure_grid[[0, -1]])
        log_temperature = np.log(temperature_grid)
        log_pressure = np.log(pressure_grid)
        self._splines = {
            alias: RectBivariateSpline(
                log_temperature, log_pressure, values[:, :, k], kx=3, ky=3
            )
            for k, alias in enumerate(_ABSTRACT_STATE_GETTER_NAMES)
        }
        # Compiled evaluation: all splines share the knot vectors, so their
        # B-spline coefficients are stacked as (temperature index, pressure
        # index, property) and one kernel pass locates the knot interval and
        # forms the basis functions once per point for every property.
        self._column = {
            alias: k for k, alias in enumerate(_ABSTRACT_STATE_GETTER_NAMES)
        }
        first = next(iter(self._splines.values()))
        self._temperature_knots, self._pressure_knots = (
            np.ascontiguousarray(knots, dtype=float)
            for knots in first.get_knots()
        )
        shape = (
            self._temperature_knots.size - 4,
            self._pressure_knots.size - 4,
        )
        self._coefficients = np.ascontiguousarray(
            np.stack(
                [
                    spline.get_coeffs().reshape(shape)
                    for spline in self._splines.values()
                ],
                axis=-1,
            )
        )
        for spline in self._splines.values():
            knots = spline.get_knots()
            if not (
                np.array_equal(knots[0], self._temperature_knots)
                and np.array_equal(knots[1], self._pressure_knots)
            ):  # pragma: no cover - same grid for every property
                raise RuntimeError("Property splines do not share the knots.")

    def evaluate(self, alias: str, temperature: np.ndarray,
                 pressure: np.ndarray) -> np.ndarray:
        """One property at the given points (shape of the broadcast inputs)."""
        return self.evaluate_many((alias,), temperature, pressure)[0]

    def evaluate_many(self, aliases, temperature: np.ndarray,
                      pressure: np.ndarray) -> np.ndarray:
        """Several properties at the given points in one pass.

        Returns an array of shape (len(aliases),) + broadcast input shape;
        row k holds the property aliases[k]. The compiled kernel evaluates
        the same tensor-product B-splines as RectBivariateSpline.ev (equal
        to rounding); without numba the scipy evaluation is used."""
        log_temperature = np.clip(np.log(temperature),
                                  *self._log_temperature_bounds)
        log_pressure = np.clip(np.log(pressure), *self._log_pressure_bounds)
        log_temperature, log_pressure = np.broadcast_arrays(
            log_temperature, log_pressure
        )
        if _evaluate_splines_numba is None:
            return np.stack(
                [
                    self._splines[alias].ev(log_temperature, log_pressure)
                    for alias in aliases
                ]
            )
        shape = log_temperature.shape
        values = np.empty((len(aliases), log_temperature.size))
        _evaluate_splines_numba(
            self._temperature_knots,
            self._pressure_knots,
            self._coefficients,
            np.array([self._column[alias] for alias in aliases], dtype=np.int64),
            np.ascontiguousarray(log_temperature, dtype=float).reshape(-1),
            np.ascontiguousarray(log_pressure, dtype=float).reshape(-1),
            values,
        )
        return values.reshape((len(aliases),) + shape)


try:  # compiled spline evaluation (about 10-20x faster than scipy's ev)
    import numba as _numba

    @_numba.njit(cache=True)
    def _knot_interval(knots, value, guess):
        """Index i with knots[i] <= value < knots[i+1] among the cubic
        B-spline intervals 3 .. len(knots)-5 (the last one closed on the
        right), starting the search from guess."""
        last = knots.size - 5
        i = min(max(guess, 3), last)
        while i > 3 and value < knots[i]:
            i -= 1
        while i < last and value >= knots[i + 1]:
            i += 1
        return i

    @_numba.njit(cache=True)
    def _cubic_basis(knots, value, interval, basis, left, right):
        """The four cubic B-splines that are non-zero on the knot interval
        (de Boor-Cox recurrence, as in FITPACK's fpbspl)."""
        basis[0] = 1.0
        for j in range(1, 4):
            left[j] = value - knots[interval + 1 - j]
            right[j] = knots[interval + j] - value
            saved = 0.0
            for r in range(j):
                term = basis[r] / (right[r + 1] + left[j - r])
                basis[r] = saved + right[r + 1] * term
                saved = left[j - r] * term
            basis[j] = saved

    @_numba.njit(cache=True)
    def _evaluate_splines_numba(temperature_knots, pressure_knots,
                                coefficients, columns, log_temperature,
                                log_pressure, values):
        # Interior knots are the (logarithmically uniform) grid points, so
        # the interval follows from the spacing; _knot_interval corrects the
        # guess and keeps the result right for any knot vector.
        temperature_last = temperature_knots.size - 5
        pressure_last = pressure_knots.size - 5
        temperature_origin = temperature_knots[3]
        pressure_origin = pressure_knots[3]
        temperature_spacing = (
            temperature_knots[temperature_last + 1] - temperature_origin
        ) / (temperature_last + 1)
        pressure_spacing = (
            pressure_knots[pressure_last + 1] - pressure_origin
        ) / (pressure_last + 1)
        temperature_basis = np.empty(4)
        pressure_basis = np.empty(4)
        left = np.empty(4)
        right = np.empty(4)
        for point in range(log_temperature.size):
            x = log_temperature[point]
            y = log_pressure[point]
            if not (x == x and y == y):
                for k in range(columns.size):
                    values[k, point] = np.nan
                continue
            i = _knot_interval(
                temperature_knots, x,
                int((x - temperature_origin) / temperature_spacing) + 2,
            )
            j = _knot_interval(
                pressure_knots, y,
                int((y - pressure_origin) / pressure_spacing) + 2,
            )
            _cubic_basis(temperature_knots, x, i, temperature_basis, left, right)
            _cubic_basis(pressure_knots, y, j, pressure_basis, left, right)
            for k in range(columns.size):
                column = columns[k]
                total = 0.0
                for a in range(4):
                    partial = 0.0
                    for b in range(4):
                        partial += (
                            pressure_basis[b]
                            * coefficients[i - 3 + a, j - 3 + b, column]
                        )
                    total += temperature_basis[a] * partial
                values[k, point] = total

except ImportError:  # pragma: no cover - exercised only without numba
    _evaluate_splines_numba = None


def _fill_from_finite_neighbours(grid: np.ndarray) -> np.ndarray:
    """Replace NaN grid entries by the mean of their finite neighbours,
    iterating until none remain (isolated holes converge immediately)."""
    grid = grid.copy()
    while True:
        invalid = ~np.isfinite(grid)
        if not invalid.any():
            return grid
        padded = np.pad(grid, 1, constant_values=np.nan)
        neighbours = np.stack(
            [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]]
        )
        with np.errstate(invalid="ignore"):
            neighbour_mean = np.nanmean(neighbours, axis=0)
        fillable = invalid & np.isfinite(neighbour_mean)
        if not fillable.any():
            raise ValueError("Property grid contains an unfillable NaN region.")
        grid[fillable] = neighbour_mean[fillable]


def _get_property_table(fluid_type: FluidType) -> _FluidPropertyTable:
    if fluid_type not in _property_table_cache:
        _property_table_cache[fluid_type] = _FluidPropertyTable(fluid_type)
    return _property_table_cache[fluid_type]


# CoolProp's PT flash fails (with a misleading "p is not a valid number")
# when the temperature lands within float noise (~1e-8 K) of the critical
# temperature, e.g. helium compression-heated smoothly through 5.1953 K.
# Shift such points by a physically invisible 1e-7 K.
_CRITICAL_TEMPERATURE_WINDOW = 1e-7  # K
_critical_temperature_cache: dict = {}


def _shift_temperature_off_critical(fluid_type: FluidType,
                                    temperature: np.ndarray) -> np.ndarray:
    if fluid_type not in _critical_temperature_cache:
        _critical_temperature_cache[fluid_type] = PropsSI(
            "Tcrit", fluid_type.value
        )
    critical_temperature = _critical_temperature_cache[fluid_type]
    near_critical = (
        np.abs(temperature - critical_temperature)
        < _CRITICAL_TEMPERATURE_WINDOW
    )
    if np.any(near_critical):
        temperature = np.where(
            near_critical,
            critical_temperature + _CRITICAL_TEMPERATURE_WINDOW,
            temperature,
        )
    return temperature


def compute_isobaric_expansion_coefficient(fluid_type: FluidType, 
                                           temperature: np.ndarray, 
                                           pressure: np.ndarray) -> np.ndarray:
    """
    Computes the isobaric expansion coefficient.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            isobaric expansion coefficient in 1/K
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("isobaric_expansion_coefficient",
                                 temperature, pressure)
    return PropsSI("isobaric_expansion_coefficient", "T", temperature,
                   "P", pressure, fluid_type.value)


def compute_isobaric_specific_heat(fluid_type: FluidType, 
                                   temperature: np.ndarray, 
                                   pressure: np.ndarray) -> np.ndarray:
    """
    Computes the isobaric specific heat (mass specific constrant pressure
    specific heat).
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            isobaric specific heat in J/(kg K)
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("Cpmass", temperature, pressure)
    return PropsSI("Cpmass", "T", temperature, "P", pressure, fluid_type.value)


def compute_isochoric_specific_heat(fluid_type: FluidType, 
                                    temperature: np.ndarray, 
                                    pressure: np.ndarray) -> np.ndarray:
    """
    Computes the isochoric specific heat (mass specific constant volume 
    specific heat).
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            isochoric specific heat in J/(kg K)
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("Cvmass", temperature, pressure)
    return PropsSI("Cvmass", "T", temperature, "P", pressure, fluid_type.value)


def compute_isothermal_compressibility(fluid_type: FluidType, 
                                       temperature: np.ndarray, 
                                       pressure: np.ndarray) -> np.ndarray:
    """
    Computes the isothermal compressibility.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            isothermal compressibility in 1/Pa
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("isothermal_compressibility",
                                 temperature, pressure)
    return PropsSI("isothermal_compressibility", "T", temperature,
                   "P", pressure, fluid_type.value)


def compute_mass_density(fluid_type: FluidType, 
                         temperature: np.ndarray, 
                         pressure: np.ndarray) -> np.ndarray:
    """
    Computes mass density.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            mass density in kg/m³
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("Dmass", temperature, pressure)
    scalar_inputs = np.ndim(temperature) == 0 and np.ndim(pressure) == 0
    temperature = _shift_temperature_off_critical(
        fluid_type, np.asarray(temperature, dtype=float)
    )
    if USE_TABULAR_PROPERTIES:
        values = _get_property_table(fluid_type).evaluate(
            "Dmass", temperature, np.asarray(pressure, dtype=float)
        )
        # Keep the PropsSI return contract: a float for scalar inputs, a 0-d
        # array for length-1 inputs.
        if scalar_inputs:
            return float(values)
        if np.size(values) == 1:
            return np.asarray(values).reshape(())
        return values
    return PropsSI("Dmass", "T", temperature, "P", pressure, fluid_type.value)


def compute_mass_specific_enthalpy(fluid_type: FluidType, 
                                   temperature: np.ndarray, 
                                   pressure: np.ndarray) -> np.ndarray:
    """
    Computes the mass specific enthalpy.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            mass specifc enthalpy in J/kg
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("Hmass", temperature, pressure)
    return PropsSI("Hmass", "T", temperature, "P", pressure, fluid_type.value)


def compute_prandtl_number(fluid_type: FluidType, 
                           temperature: np.ndarray, 
                           pressure: np.ndarray) -> np.ndarray:
    """
    Computes the Prandtl number.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            Prandtl number (dimensionless)
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("Prandtl", temperature, pressure)
    return PropsSI("Prandtl", "T", temperature, "P", pressure, fluid_type.value)


def compute_speed_of_sound(fluid_type: FluidType, 
                           temperature: np.ndarray, 
                           pressure: np.ndarray) -> np.ndarray:
    """
    Computes the speed of sound.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            speed of sound in m/s
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("speed_of_sound", temperature, pressure)
    return PropsSI("speed_of_sound", "T", temperature, "P", pressure, fluid_type.value)


def compute_thermal_conductivity(fluid_type: FluidType, 
                                 temperature: np.ndarray, 
                                 pressure: np.ndarray) -> np.ndarray:
    """
    Computes the thermal conductivity.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            thermal conductivity in W/(m K)
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("conductivity", temperature, pressure)
    return PropsSI("conductivity", "T", temperature, "P", pressure, fluid_type.value)


def compute_viscosity(fluid_type: FluidType, 
                      temperature: np.ndarray, 
                      pressure: np.ndarray) -> np.ndarray:
    """
    Computes viscosity.
    
    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        temperature : np.ndarray 
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray 
            viscosity in Pa s
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate("viscosity", temperature, pressure)
    return PropsSI("viscosity", "T", temperature, "P", pressure, fluid_type.value)

def compute_property(fluid_type: FluidType,
                     property_alias: str,
                     temperature: np.ndarray,
                     pressure: np.ndarray) -> np.ndarray:
    """
    Computes a generic fluid property from its CoolProp alias.

    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        property_alias: str
            CoolProp name of the property to evaluate (e.g. "Dmass",
            "viscosity", "Hmass")
        temperature : np.ndarray
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        np.ndarray
            the requested property in its CoolProp unit
    """
    constant = _constant_properties(fluid_type)
    if constant is not None:
        return constant.evaluate(property_alias, temperature, pressure)
    return PropsSI(property_alias, "T", temperature, "P", pressure, fluid_type.value)


def compute_properties(fluid_type: FluidType,
                       property_aliases: dict,
                       temperature: np.ndarray,
                       pressure: np.ndarray) -> dict:
    """
    Computes several fluid properties with a single equation-of-state flash
    per point.

    The high-level ``PropsSI`` interface repeats the full (T, P) flash for
    every requested property; the low-level ``AbstractState`` interface
    updates the thermodynamic state once per point and then reads all the
    requested properties from it, which is roughly ``len(property_aliases)``
    times faster. Values are identical to ``PropsSI`` since both use the
    same HEOS backend.

    Parameters
    ----------
        fluid_type: FluidType
            the coolant fluid, used as CoolProp fluid name
        property_aliases: dict
            mapping ``{result_name: CoolProp property alias}``; any alias
            without a known low-level getter falls back to ``PropsSI``
        temperature : np.ndarray
            nodal temperature values in K
        pressure: np.ndarray
            nodal pressure values in Pa

    Returns
    -------
        dict
            mapping ``{result_name: np.ndarray}`` with the requested
            properties in their CoolProp units
    """
    temperature = np.atleast_1d(np.asarray(temperature, dtype=float))
    pressure = np.atleast_1d(np.asarray(pressure, dtype=float))
    temperature, pressure = np.broadcast_arrays(temperature, pressure)

    constant = _constant_properties(fluid_type)
    if constant is not None:
        return {
            result_name: np.asarray(
                constant.evaluate(alias, temperature, pressure), dtype=float
            )
            for result_name, alias in property_aliases.items()
        }

    temperature = _shift_temperature_off_critical(fluid_type, temperature)

    bad = ~(np.isfinite(temperature) & np.isfinite(pressure))
    if bad.any():
        bad_points = np.nonzero(bad)[0]
        dump_path = NpzDiagnosticsSink().dump(
            "nonfinite_coolprop_inputs",
            temperature=temperature,
            pressure=pressure,
            bad_points=bad_points,
        )
        raise RuntimeError(
            f"Non-finite CoolProp inputs at {bad_points.size} of "
            f"{temperature.size} points (first at index {bad_points[0]}: "
            f"T = {temperature[bad_points[0]]}, p = {pressure[bad_points[0]]}). "
            f"Arrays dumped to {dump_path}."
        )

    state = _get_abstract_state(fluid_type)
    table = _get_property_table(fluid_type) if USE_TABULAR_PROPERTIES else None

    fast_names = []
    getters = []
    results = {}
    if table is not None:
        # All tabulated properties in one pass over the points.
        tabulated = {
            result_name: alias
            for result_name, alias in property_aliases.items()
            if alias in _ABSTRACT_STATE_GETTER_NAMES
        }
        if tabulated:
            values = table.evaluate_many(
                tuple(tabulated.values()), temperature, pressure
            )
            results.update(zip(tabulated, values))
    for result_name, alias in property_aliases.items():
        getter_name = _ABSTRACT_STATE_GETTER_NAMES.get(alias)
        if getter_name is None:
            # Unknown alias: keep the robust high-level path for it.
            results[result_name] = compute_property(
                fluid_type, alias, temperature, pressure
            )
        elif table is not None:
            continue
        else:
            fast_names.append(result_name)
            getters.append(getattr(state, getter_name))

    if not getters:
        return results

    values = np.empty((temperature.size, len(getters)))
    for point, (pressure_value, temperature_value) in enumerate(
        zip(pressure, temperature)
    ):
        try:
            state.update(CoolProp.PT_INPUTS, pressure_value, temperature_value)
        except ValueError as err:
            dump_path = NpzDiagnosticsSink().dump(
                "failed_coolprop_update",
                temperature=temperature,
                pressure=pressure,
                failed_point=point,
            )
            raise RuntimeError(
                f"CoolProp state update failed at point {point} of "
                f"{temperature.size}: T = {temperature_value!r} K, "
                f"p = {pressure_value!r} Pa. Arrays dumped to {dump_path}."
            ) from err
        for column, getter in enumerate(getters):
            values[point, column] = getter()

    for column, result_name in enumerate(fast_names):
        results[result_name] = values[:, column]

    return results


# --- Provider objects (implementations of ports.fluid_properties) -----------
#
# The domain objects (Coolant, FluidComponent, HydraulicNetwork, Environment)
# hold a FluidPropertyProvider and never call the module functions above
# directly. The composition root registers ``provider_for`` with
# ports.fluid_properties.register_provider_factory.


class CoolPropFluidProperties:
    """CoolProp-backed provider for one FluidType (tabulated fast path,
    near-critical shift and failure dumps as in the module functions)."""

    def __init__(self, fluid_type: FluidType):
        self.fluid_type = fluid_type

    def mass_density(self, temperature, pressure):
        return compute_mass_density(self.fluid_type, temperature, pressure)

    def viscosity(self, temperature, pressure):
        return compute_viscosity(self.fluid_type, temperature, pressure)

    def properties(self, aliases, temperature, pressure):
        return compute_properties(self.fluid_type, aliases, temperature, pressure)


class ConstantFluidPropertyProvider(CoolPropFluidProperties):
    """Provider for FluidType.CONSTANT: serves the registered
    ConstantFluidProperties (see set_constant_fluid_properties), looked up at
    call time so a registration made after construction is honoured, as with
    the module functions."""


class CoolPropNamedFluidProperties:
    """Provider for a fluid given by its CoolProp name (e.g. the environment
    medium "air"): plain PropsSI calls, one per property alias."""

    def __init__(self, fluid_name: str):
        self.fluid_type = None
        self.fluid_name = fluid_name

    def mass_density(self, temperature, pressure):
        return PropsSI("Dmass", "T", temperature, "P", pressure, self.fluid_name)

    def viscosity(self, temperature, pressure):
        return PropsSI("viscosity", "T", temperature, "P", pressure, self.fluid_name)

    def properties(self, aliases, temperature, pressure):
        return {
            name: PropsSI(alias, "T", temperature, "P", pressure, self.fluid_name)
            for name, alias in aliases.items()
        }


def provider_for(fluid_type: FluidType):
    """Factory registered by the composition root."""
    if fluid_type is FluidType.CONSTANT:
        return ConstantFluidPropertyProvider(fluid_type)
    return CoolPropFluidProperties(fluid_type)
