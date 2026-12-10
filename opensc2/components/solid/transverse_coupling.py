"""Nonlocal transverse insulation coupling between solid components.

File-driven heat exchange between winding-geometry-adjacent positions
(turn-to-turn and layer-to-layer contact through the insulation) that the
1D metric cannot see. The patch rows of a component (read through
ports.external_inputs at construction) are resolved here, once every
conductor exists.

Every contact is listed twice in the input, once from each side. The two
reciprocal rows are matched into one :class:`TransversePair`, which
evaluates the exchanged flux once on the common overlap partition of the two
meshes and distributes the same numbers to both sides with opposite sign
(see :class:`TransversePair`). The integrated exchange is therefore equal
and opposite to round-off for any pair of lengths and discretizations.
:class:`TransverseExchange` holds all pairs of a simulation and is evaluated
once per time-step attempt by the transient loop.

Rows naming the partner conductor ``BOUNDARY`` are one-sided sinks into a
fixed-temperature reservoir; they stay nodal patches evaluated by
SolidComponent.get_transverse_coupling.

The insulation conductance of a row follows either the power law of its
numeric columns or, if the row names a material, the thermal conductivity
correlation of that material through its conductivity integral
(:func:`conductivity_integral`).
"""

from __future__ import annotations

import functools
import math
from typing import Callable, Iterable, Mapping

import numpy as np

from opensc2.properties_of_materials.material import TEMPERATURE_ONLY, material_for

# Matching tolerance of the interval ends of reciprocal rows and of the
# interval ends against the mesh extent (m). The patch files are written
# with six decimals.
POSITION_TOLERANCE = 1.0e-6
# Abscissae of the two-point Gauss-Legendre rule on [-1, 1].
_GAUSS_ABSCISSA = 1.0 / math.sqrt(3.0)


# Temperature range and resolution of the tabulated conductivity integral.
# The material correlations are clipped to this range.
_INTEGRAL_TEMPERATURE_RANGE = (1.0, 1000.0)
_INTEGRAL_NUMBER_OF_POINTS = 20001


@functools.lru_cache(maxsize=None)
def conductivity_integral(material_name: str) -> Callable:
    """Conductivity integral K(T) = int_{1 K}^{T} k(T') dT' [W/m] of a
    material of properties_of_materials.material, as a function of
    temperature (arrays allowed).

    Steady conduction through an insulation layer of thickness d between
    the surface temperatures T_1 and T_2 carries the heat flux
    (K(T_2) - K(T_1)) / d exactly, whatever the temperature dependence of
    the conductivity; no mean temperature has to be chosen.

    K is tabulated once per material on a logarithmic temperature grid
    (trapezoidal rule) and interpolated linearly. Temperatures outside
    1 K ... 1000 K are clipped.

    Raises:
        ValueError: if the material is unknown or its thermal conductivity
            depends on more than the temperature (metals: field, RRR).
    """
    try:
        material = material_for(material_name)
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"transverse coupling: unknown insulation material {material_name!r}"
        ) from error
    if material.conductivity_signature != TEMPERATURE_ONLY:
        raise ValueError(
            f"transverse coupling: the thermal conductivity of {material_name!r} "
            "depends on more than the temperature and cannot be used as an "
            "insulation law"
        )
    temperature = np.geomspace(*_INTEGRAL_TEMPERATURE_RANGE, _INTEGRAL_NUMBER_OF_POINTS)
    conductivity = np.asarray(material.thermal_conductivity(temperature), dtype=float)
    integral = np.concatenate(
        (
            [0.0],
            np.cumsum(
                0.5 * (conductivity[1:] + conductivity[:-1]) * np.diff(temperature)
            ),
        )
    )

    def evaluate(value):
        return np.interp(value, temperature, integral)

    return evaluate


def partner_index(conductors: Iterable) -> dict:
    """{(conductor identifier, component identifier): {"component",
    "coordinates"}} over the strands and jackets of all conductors."""
    partners = {}
    for conductor in conductors:
        for collection in (
            conductor.inventory.strands.collection,
            conductor.inventory.jackets.collection,
        ):
            for component in collection:
                partners[(conductor.identifier, component.identifier)] = {
                    "component": component,
                    "coordinates": conductor.mesh.node_coordinates,
                }
    return partners


def build_boundary_patches(
    rows: Iterable, coordinates: np.ndarray, tolerance: float = 0.0
) -> list:
    """Map the BOUNDARY rows of one component onto its node coordinates.

    Each patch dict holds the local node ``indices`` in [x_low, x_high], the
    conductance and its temperature-dependence parameters, the
    ``conductivity_integral`` of the row material (None for the power law),
    ``partner`` (always None: a fixed-temperature reservoir) and the
    ``boundary_temperature``.
    Rows that cover no local node are dropped; rows that are not BOUNDARY
    rows are ignored (they belong to a :class:`TransversePair`).

    ``tolerance`` (m) widens the interval at both ends, so that a node on an
    interval end is selected whatever the round-off of the two positions.
    The default 0 is the exact comparison used for patch files.
    """
    patches = []
    for row in rows:
        if not row.is_boundary:
            continue
        mask = (coordinates >= row.x_low - tolerance) & (
            coordinates <= row.x_high + tolerance
        )
        if not mask.any():
            continue
        patches.append(
            {
                "indices": np.flatnonzero(mask),
                "conductance": row.conductance,
                "temperature_exponent": row.temperature_exponent,
                "reference_temperature": row.reference_temperature,
                "saturation_temperature": row.saturation_temperature,
                "conductivity_integral": (
                    conductivity_integral(row.material) if row.material else None
                ),
                "partner": None,
                "boundary_temperature": row.boundary_temperature,
            }
        )
    return patches


def _close(first: float, second: float) -> bool:
    return abs(first - second) <= POSITION_TOLERANCE


def _is_reciprocal(owner: tuple, row, other_owner: tuple, other) -> bool:
    """True if ``other`` (a row of ``other_owner``) describes the contact of
    ``row`` (a row of ``owner``) seen from the partner side."""
    if (other.partner_conductor, other.partner_component) != owner:
        return False
    if (row.partner_conductor, row.partner_component) != other_owner:
        return False
    reversed_orientation = row.partner_x_start > row.partner_x_end
    expected_start, expected_end = (
        (row.x_high, row.x_low) if reversed_orientation else (row.x_low, row.x_high)
    )
    return (
        _close(other.x_low, min(row.partner_x_start, row.partner_x_end))
        and _close(other.x_high, max(row.partner_x_start, row.partner_x_end))
        and _close(other.partner_x_start, expected_start)
        and _close(other.partner_x_end, expected_end)
    )


def _same_conductance_law(row, other) -> bool:
    return (
        row.conductance == other.conductance
        and row.temperature_exponent == other.temperature_exponent
        and row.reference_temperature == other.reference_temperature
        and row.saturation_temperature == other.saturation_temperature
        and row.material == other.material
    )


def match_reciprocal_rows(rows_by_owner: Mapping) -> list:
    """Match the non-BOUNDARY rows of all components into contacts.

    Args:
        rows_by_owner: {(conductor identifier, component identifier): rows}.

    Returns:
        list of (owner, row, partner owner, reciprocal row), one entry per
        contact; ``row`` is the one met first in iteration order.

    Raises:
        ValueError: if a row has no reciprocal row on its partner (a
            one-sided exchange cannot conserve energy) or if the two rows
            of a contact disagree on the conductance law.
    """
    entries = {
        owner: [[row, False] for row in rows if not row.is_boundary]
        for owner, rows in rows_by_owner.items()
    }
    contacts = []
    for owner, owner_entries in entries.items():
        for entry in owner_entries:
            row, consumed = entry
            if consumed:
                continue
            entry[1] = True
            partner_owner = (row.partner_conductor, row.partner_component)
            match = next(
                (
                    candidate
                    for candidate in entries.get(partner_owner, [])
                    if not candidate[1]
                    and _is_reciprocal(owner, row, partner_owner, candidate[0])
                ),
                None,
            )
            if match is None:
                raise ValueError(
                    f"transverse coupling of {owner[0]}/{owner[1]}: the patch "
                    f"[{row.x_low}, {row.x_high}] -> {partner_owner[0]}/"
                    f"{partner_owner[1]} [{row.partner_x_start}, "
                    f"{row.partner_x_end}] has no reciprocal row on the partner"
                )
            if not _same_conductance_law(row, match[0]):
                raise ValueError(
                    f"transverse coupling of {owner[0]}/{owner[1]}: the patch "
                    f"[{row.x_low}, {row.x_high}] and its reciprocal row on "
                    f"{partner_owner[0]}/{partner_owner[1]} disagree on the "
                    "conductance, its temperature dependence or the material"
                )
            match[1] = True
            contacts.append((owner, row, partner_owner, match[0]))
    return contacts


def _lumped_node_lengths(coordinates: np.ndarray) -> np.ndarray:
    """Length attributed to every node (half of each adjacent element): the
    column sums of the consistent linear-element load matrix."""
    element_lengths = np.diff(coordinates)
    lengths = np.zeros(coordinates.size)
    lengths[:-1] += 0.5 * element_lengths
    lengths[1:] += 0.5 * element_lengths
    return lengths


def _hat_weights(coordinates: np.ndarray, positions: np.ndarray) -> tuple:
    """Left node index and right-node weight of the linear shape functions
    of the mesh ``coordinates`` at ``positions``."""
    left = np.clip(
        np.searchsorted(coordinates, positions, side="right") - 1,
        0,
        coordinates.size - 2,
    )
    right_weight = np.clip(
        (positions - coordinates[left])
        / (coordinates[left + 1] - coordinates[left]),
        0.0,
        1.0,
    )
    return left, right_weight


class TransversePair:
    """One insulation contact between two solid components (or between two
    intervals of the same component).

    The contact is parametrised by s in [0, 1], mapped linearly onto the
    interval [x_low, x_high] of side A and onto the partner interval of side
    B (a decreasing partner interval encodes reversed orientation). With the
    input conductance g in W/(m K) the contact has the total conductance

        G = g * (L_A + L_B) / 2   [W/K],

    L_A and L_B being the two interval lengths. The overlap partition is
    the union of the nodes of both meshes inside the contact and of its two
    ends; on each of its segments both temperature fields are linear. Every
    segment carries a two-point Gauss rule with points s_q and weights w_q
    (sum of all w_q = 1), where the flux

        Phi_q = w_q * G * g_rel(T_mean_q) * (T_B(s_q) - T_A(s_q))   [W],
        g_rel = (min(T_mean, T_sat) / T_ref) ** n,

    is evaluated once. If the row names a material, the input value is the
    dimensionless shape factor S of the contact (contact width over
    insulation thickness), G = S * (L_A + L_B) / 2 is a length and the flux
    uses the conductivity integral K of the material
    (:func:`conductivity_integral`):

        Phi_q = w_q * G * (K(T_B(s_q)) - K(T_A(s_q)))   [W].

    Phi_q is added to the two nodes of side A enclosing
    s_q and subtracted from the two nodes of side B enclosing it, weighted
    by the linear shape functions. These sum to one, so the nodal powers of
    the two sides sum to +sum(Phi_q) and -sum(Phi_q): the pair conserves
    energy to round-off for any lengths, meshes and conductance law. For a
    temperature-independent conductance the rule integrates exactly.

    Raises:
        ValueError: if an interval is empty or lies outside its mesh, or
            if the row material cannot be used (:func:`conductivity_integral`).
    """

    def __init__(self, side_a: Mapping, side_b: Mapping, row, owner: str = ""):
        self.component_a = side_a["component"]
        self.component_b = side_b["component"]
        coordinates_a = np.asarray(side_a["coordinates"], dtype=float).ravel()
        coordinates_b = np.asarray(side_b["coordinates"], dtype=float).ravel()
        start_a, end_a = row.x_low, row.x_high
        start_b, end_b = row.partner_x_start, row.partner_x_end
        for label, start, end, coordinates in (
            ("local", start_a, end_a, coordinates_a),
            ("partner", start_b, end_b, coordinates_b),
        ):
            if abs(end - start) <= POSITION_TOLERANCE:
                raise ValueError(
                    f"transverse coupling of {owner}: empty {label} interval "
                    f"[{start}, {end}]"
                )
            if (
                min(start, end) < coordinates[0] - POSITION_TOLERANCE
                or max(start, end) > coordinates[-1] + POSITION_TOLERANCE
            ):
                raise ValueError(
                    f"transverse coupling of {owner}: {label} interval "
                    f"[{start}, {end}] lies outside the mesh "
                    f"[{coordinates[0]}, {coordinates[-1]}]"
                )
        self.total_conductance = (
            row.conductance * 0.5 * (abs(end_a - start_a) + abs(end_b - start_b))
        )
        self.temperature_exponent = row.temperature_exponent
        self.reference_temperature = row.reference_temperature
        self.saturation_temperature = row.saturation_temperature
        self.conductivity_integral = (
            conductivity_integral(row.material) if row.material else None
        )

        # Overlap partition in the contact coordinate s.
        nodes_a = (coordinates_a - start_a) / (end_a - start_a)
        nodes_b = (coordinates_b - start_b) / (end_b - start_b)
        breakpoints = np.unique(
            np.concatenate(
                (
                    [0.0, 1.0],
                    nodes_a[(nodes_a > 0.0) & (nodes_a < 1.0)],
                    nodes_b[(nodes_b > 0.0) & (nodes_b < 1.0)],
                )
            )
        )
        midpoints = 0.5 * (breakpoints[1:] + breakpoints[:-1])
        half_widths = 0.5 * (breakpoints[1:] - breakpoints[:-1])
        points = np.concatenate(
            (
                midpoints - _GAUSS_ABSCISSA * half_widths,
                midpoints + _GAUSS_ABSCISSA * half_widths,
            )
        )
        # Gauss weights in s (they sum to one) times the total conductance.
        self.weighted_conductance = self.total_conductance * np.concatenate(
            (half_widths, half_widths)
        )
        self.left_a, self.right_weight_a = _hat_weights(
            coordinates_a, start_a + points * (end_a - start_a)
        )
        self.left_b, self.right_weight_b = _hat_weights(
            coordinates_b, start_b + points * (end_b - start_b)
        )
        self.number_of_nodes_a = coordinates_a.size
        self.number_of_nodes_b = coordinates_b.size

    @staticmethod
    def _interpolate(temperature, left, right_weight):
        return (1.0 - right_weight) * temperature[left] + right_weight * temperature[left + 1]

    @staticmethod
    def _distribute(flux, left, right_weight, number_of_nodes):
        return np.bincount(
            left, weights=(1.0 - right_weight) * flux, minlength=number_of_nodes
        ) + np.bincount(
            left + 1, weights=right_weight * flux, minlength=number_of_nodes
        )

    def quadrature_flux(self) -> np.ndarray:
        """Flux Phi_q (W) from side B to side A at every quadrature point,
        from the present nodal temperatures of the two components."""
        temperature_a = self._interpolate(
            self.component_a.node_fields.temperature.ravel(),
            self.left_a,
            self.right_weight_a,
        )
        temperature_b = self._interpolate(
            self.component_b.node_fields.temperature.ravel(),
            self.left_b,
            self.right_weight_b,
        )
        if self.conductivity_integral is not None:
            return self.weighted_conductance * (
                self.conductivity_integral(temperature_b)
                - self.conductivity_integral(temperature_a)
            )
        flux = self.weighted_conductance * (temperature_b - temperature_a)
        if self.temperature_exponent != 0.0:
            mean_temperature = np.minimum(
                0.5 * (temperature_a + temperature_b), self.saturation_temperature
            )
            flux = flux * (
                mean_temperature / self.reference_temperature
            ) ** self.temperature_exponent
        return flux

    def add_nodal_power(self, nodal_power: Mapping) -> None:
        """Add the nodal powers (W) of the pair to ``nodal_power``, a
        {id(component): array over the nodes} mapping."""
        flux = self.quadrature_flux()
        nodal_power[id(self.component_a)] += self._distribute(
            flux, self.left_a, self.right_weight_a, self.number_of_nodes_a
        )
        nodal_power[id(self.component_b)] -= self._distribute(
            flux, self.left_b, self.right_weight_b, self.number_of_nodes_b
        )


class TransverseExchange:
    """All transverse insulation contacts of a simulation.

    :meth:`evaluate` computes every pair once from the present temperature
    fields and stores, on every participating component, the equivalent
    nodal linear power ``transverse_pair_linear_power`` (W/m, one value per
    node): the nodal power divided by the lumped node length. The source
    assembly integrates a nodal field with the consistent linear-element
    load, whose column sums are the lumped node lengths, so the power that
    reaches the energy equation of a component is exactly the sum of its
    nodal powers.
    """

    def __init__(self, pairs: Iterable, partners: Mapping):
        self.pairs = list(pairs)
        self._members = {}
        for pair in self.pairs:
            for component in (pair.component_a, pair.component_b):
                self._members[id(component)] = component
        self._node_lengths = {
            id(entry["component"]): _lumped_node_lengths(
                np.asarray(entry["coordinates"], dtype=float).ravel()
            )
            for entry in partners.values()
            if id(entry["component"]) in self._members
        }

    def __bool__(self) -> bool:
        return bool(self.pairs)

    def evaluate(self) -> None:
        """Evaluate all pairs; to be called once per time-step attempt,
        before the heat sources of any conductor are built."""
        nodal_power = {
            key: np.zeros(lengths.size) for key, lengths in self._node_lengths.items()
        }
        for pair in self.pairs:
            pair.add_nodal_power(nodal_power)
        for key, component in self._members.items():
            component.transverse_pair_linear_power = (
                nodal_power[key] / self._node_lengths[key]
            )

    def net_power(self) -> float:
        """Sum over all components of the integrated pair power (W) of the
        last evaluation; zero to round-off (conservation diagnostic)."""
        return float(
            sum(
                np.dot(component.transverse_pair_linear_power, self._node_lengths[key])
                for key, component in self._members.items()
            )
        )


def build_transverse_exchange(rows_by_owner: Mapping, partners: Mapping) -> TransverseExchange:
    """Resolve the non-BOUNDARY rows of all components into the pairs of a
    :class:`TransverseExchange`.

    Raises:
        KeyError: if a row names a partner that no conductor provides.
        ValueError: see :func:`match_reciprocal_rows` and
            :class:`TransversePair`.
    """
    for owner, rows in rows_by_owner.items():
        for row in rows:
            partner_key = (row.partner_conductor, row.partner_component)
            if not row.is_boundary and partner_key not in partners:
                raise KeyError(
                    f"transverse coupling of {owner[1]}: unknown "
                    f"partner {partner_key[0]}/{partner_key[1]}"
                )
    pairs = [
        TransversePair(
            partners[owner], partners[partner_owner], row, f"{owner[0]}/{owner[1]}"
        )
        for owner, row, partner_owner, _ in match_reciprocal_rows(rows_by_owner)
    ]
    return TransverseExchange(pairs, partners)
