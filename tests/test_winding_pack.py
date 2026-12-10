"""Tests of the ``winding_pack`` description that generates the transverse
insulation contacts of a winding pack.

A winding pack lists its conductors in stacking order, the number of layers
per conductor and of turns per layer, and the insulation between turns,
layers and conductors. From it the code generates the patch rows that were
written by hand into ``transverse_<conductor>.csv`` files before
(ports.external_inputs.TransverseCouplingRow, every contact listed from both
sides), an optional fixed-temperature casing sink (BOUNDARY rows) and
explicit extra contacts.

The tests cover

* the geometry on small packs with hand-enumerated contacts,
* the reciprocity of the generated rows and the contact counts,
* the comparison with the existing calculations: the CSV files of the W7-X
  decks, and the nodal power of hand-written patch files (old route) against
  the same contacts given as a winding pack (new route),
* the input validation,
* the wiring (application.build_simulation.wire_transverse_coupling),
* the CSV writer round trip and the input sources.
"""

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import opensc2.adapters.input.yaml_input_registry as yaml_input_registry
from opensc2.adapters.input.excel_source import ExcelInputSource
from opensc2.adapters.input.external_inputs import FileExternalInputReader
from opensc2.adapters.input.yaml_source import YamlInputSource
from opensc2.adapters.output.transverse_coupling_writer import (
    write_transverse_coupling_files,
)
from opensc2.application.build_simulation import wire_transverse_coupling
from opensc2.components.solid.transverse_coupling import match_reciprocal_rows
from opensc2.components.solid.winding_pack import (
    parse_winding_pack,
    resolve_contact_components,
    winding_pack_rows,
)
from opensc2.ports.external_inputs import TransverseCouplingRow
from factories import build_settings, make_conductor, make_jacket, solid_operations
from regression_utilities import copy_input_files

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
W7X_DIRECTORY = REPOSITORY_ROOT / "models" / "w7x"
# The patch files the W7-X decks used before they were converted to the
# winding_pack section (see the README in that directory); the conductor
# decks are still read from models/w7x.
W7X_PATCH_FILE_DIRECTORY = (
    Path(__file__).parent / "reference_data" / "w7x_transverse_patch_files"
)
W7X_REFERENCE_MODEL = W7X_PATCH_FILE_DIRECTORY / "wp_model_no_induced_losses"
W7X_CONDUCTORS = [f"CONDUCTOR_{number}00" for number in range(1, 7)]
# (model directory, multiplier of the insulation shape factor)
W7X_MODELS = [
    ("wp_model_no_induced_losses", 1.0),
    ("wp_model_insulation_conductance_0.5x", 0.5),
    ("wp_model_insulation_conductance_2x", 2.0),
]
CASE_1_INPUT_DIRECTORY = REPOSITORY_ROOT / "TDD_examples" / "CASE_1_ITER_like_LTS"

WIDTH = 16.0e-3  # m, contact width
THICKNESS = 0.6e-3  # m, insulation thickness


def w7x_model_is_available(model: str) -> bool:
    return all(
        (W7X_PATCH_FILE_DIRECTORY / model / f"transverse_{conductor}.csv").is_file()
        and (W7X_DIRECTORY / model / f"conductor_{conductor}.yaml").is_file()
        for conductor in W7X_CONDUCTORS
    )


requires_w7x_reference_model = pytest.mark.skipif(
    not w7x_model_is_available("wp_model_no_induced_losses"),
    reason="models/w7x/wp_model_no_induced_losses is not available",
)


# --------------------------------------------------------------------------
# Row helpers
# --------------------------------------------------------------------------

def segment(length: float, number_of_turns: int, index: int) -> tuple:
    """Turn segment ``index`` (0-based) of a conductor."""
    return (
        index * length / number_of_turns,
        (index + 1) * length / number_of_turns,
    )


def contact(owner_a, interval_a, owner_b, interval_b, shape_factor, material="ge"):
    """The two reciprocal rows of one contact as (owner, row) tuples.

    ``interval_a`` is increasing; a decreasing ``interval_b`` is a contact
    of reversed orientation."""
    low_b, high_b = sorted(interval_b)
    start_a, end_a = (
        interval_a if interval_b[0] < interval_b[1] else interval_a[::-1]
    )
    return [
        (
            owner_a,
            TransverseCouplingRow(
                interval_a[0], interval_a[1], owner_b[0], owner_b[1],
                interval_b[0], interval_b[1], shape_factor, material=material,
            ),
        ),
        (
            owner_b,
            TransverseCouplingRow(
                low_b, high_b, owner_a[0], owner_a[1],
                start_a, end_a, shape_factor, material=material,
            ),
        ),
    ]


def boundary(owner, interval, temperature, shape_factor, material="ge"):
    """A fixed-temperature sink row as an (owner, row) tuple."""
    return (
        owner,
        TransverseCouplingRow(
            interval[0], interval[1], "BOUNDARY", str(temperature),
            0.0, 0.0, shape_factor, material=material,
        ),
    )


def rows_by_owner(owners, owner_rows) -> dict:
    """{owner: [rows]} with an entry (possibly empty) for every owner."""
    result = {owner: [] for owner in owners}
    for owner, row in owner_rows:
        result[owner].append(row)
    return result


def same_row(actual, expected, position_tolerance, relative_tolerance) -> bool:
    if actual.partner_conductor != expected.partner_conductor:
        return False
    if expected.is_boundary:
        # The reservoir temperature is held as a string.
        if not math.isclose(
            float(actual.partner_component), float(expected.partner_component),
            rel_tol=relative_tolerance,
        ):
            return False
    elif actual.partner_component != expected.partner_component:
        return False
    positions_agree = all(
        abs(getattr(actual, name) - getattr(expected, name)) <= position_tolerance
        for name in ("x_low", "x_high", "partner_x_start", "partner_x_end")
    )
    return (
        positions_agree
        and math.isclose(
            actual.conductance, expected.conductance, rel_tol=relative_tolerance
        )
        and actual.material == expected.material
        and actual.temperature_exponent == expected.temperature_exponent
        and actual.reference_temperature == expected.reference_temperature
        and actual.saturation_temperature == expected.saturation_temperature
    )


def assert_same_rows(actual, expected, position_tolerance=1.0e-9,
                     relative_tolerance=1.0e-9, label=""):
    """``actual`` and ``expected`` hold the same rows, in any order."""
    actual = list(actual)
    expected = list(expected)
    assert len(actual) == len(expected), (
        f"{label}: {len(actual)} rows, expected {len(expected)}"
    )
    unmatched = list(actual)
    for row in expected:
        match = next(
            (
                candidate
                for candidate in unmatched
                if same_row(candidate, row, position_tolerance, relative_tolerance)
            ),
            None,
        )
        assert match is not None, f"{label}: no generated row equals {row}"
        unmatched.remove(match)


def assert_same_rows_by_owner(actual, expected, **tolerances):
    """Same owners, and the same rows per owner in any order."""
    assert set(actual) == set(expected)
    for owner, rows in expected.items():
        assert isinstance(actual[owner], tuple)
        assert_same_rows(actual[owner], rows, label=str(owner), **tolerances)


# --------------------------------------------------------------------------
# Small packs
# --------------------------------------------------------------------------

def owner_of(conductor: str) -> tuple:
    """Contact component of a small-pack conductor (C1 -> JACKET_1)."""
    return (conductor, f"JACKET_{conductor[1:]}")


def small_pack(conductors=("C1",), layers=2, turns=3, **sections) -> dict:
    return {
        "conductors": list(conductors),
        "layers_per_conductor": layers,
        "turns_per_layer": turns,
        "contact_component": "JACKET",
        **sections,
    }


def insulation(**entries) -> dict:
    """Insulation section; ``turn`` / ``layer`` / ``conductor`` give the
    thickness of that contact type (a mapping is taken verbatim)."""
    names = {
        "turn": "turn_to_turn",
        "layer": "layer_to_layer",
        "conductor": "conductor_to_conductor",
    }
    section = {"material": "ge", "contact_width": WIDTH}
    for key, value in entries.items():
        if key in names:
            section[names[key]] = (
                value if isinstance(value, dict) else {"thickness": value}
            )
        else:
            section[key] = value
    return section


def generate(mapping: dict, lengths: dict) -> dict:
    """Rows of a small pack whose conductor Cn holds the components
    STRAND_n and JACKET_n."""
    pack = parse_winding_pack(mapping)
    components = resolve_contact_components(
        pack,
        {
            conductor: [f"STRAND_{conductor[1:]}", f"JACKET_{conductor[1:]}"]
            for conductor in mapping["conductors"]
        },
    )
    return winding_pack_rows(pack, lengths, components)


def expected_small(conductors, owner_rows) -> dict:
    return rows_by_owner([owner_of(name) for name in conductors], owner_rows)


def pairs_in_conductor(conductor, length, number_of_turns, index_pairs, shape_factor,
                       material="ge"):
    """Contacts between the turn segments ``index_pairs`` of one conductor."""
    owner = owner_of(conductor)
    owner_rows = []
    for first, second in index_pairs:
        owner_rows += contact(
            owner, segment(length, number_of_turns, first),
            owner, segment(length, number_of_turns, second),
            shape_factor, material,
        )
    return owner_rows


SHAPE = WIDTH / THICKNESS


def test_pack_without_insulation_generates_no_rows():
    rows = generate(small_pack(("C1", "C2")), {"C1": 12.0, "C2": 18.0})
    assert rows == {owner_of("C1"): (), owner_of("C2"): ()}


def test_turn_to_turn_contacts():
    """Neighbouring segments of the same layer; the layer joint (segments
    2 and 3) is not a turn contact."""
    rows = generate(small_pack(insulation=insulation(turn=THICKNESS)), {"C1": 12.0})
    expected = expected_small(
        ["C1"],
        pairs_in_conductor("C1", 12.0, 6, [(0, 1), (1, 2), (3, 4), (4, 5)], SHAPE),
    )
    assert_same_rows_by_owner(rows, expected)


def test_turn_to_turn_contacts_do_not_depend_on_the_layer_winding():
    mapping = small_pack(insulation=insulation(turn=THICKNESS), layer_winding="aligned")
    expected = expected_small(
        ["C1"],
        pairs_in_conductor("C1", 12.0, 6, [(0, 1), (1, 2), (3, 4), (4, 5)], SHAPE),
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


@pytest.mark.parametrize(
    "layer_winding, index_pairs",
    [
        (None, [(0, 5), (1, 4), (2, 3)]),  # default: reversed
        ("reversed", [(0, 5), (1, 4), (2, 3)]),
        ("aligned", [(0, 3), (1, 4), (2, 5)]),
    ],
)
def test_layer_to_layer_contacts(layer_winding, index_pairs):
    mapping = small_pack(insulation=insulation(layer=THICKNESS))
    if layer_winding is not None:
        mapping["layer_winding"] = layer_winding
    expected = expected_small(
        ["C1"], pairs_in_conductor("C1", 12.0, 6, index_pairs, SHAPE)
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


@pytest.mark.parametrize(
    "layer_winding, index_pairs",
    [
        # Stack positions, 3 layers x 2 turns, reversed:
        # layer 0: segments 0, 1 at 0, 1; layer 1: 2, 3 at 1, 0; layer 2: 4, 5 at 0, 1.
        ("reversed", [(0, 3), (1, 2), (3, 4), (2, 5)]),
        ("aligned", [(0, 2), (1, 3), (2, 4), (3, 5)]),
    ],
)
def test_layer_to_layer_contacts_of_three_layers(layer_winding, index_pairs):
    mapping = small_pack(
        layers=3, turns=2, layer_winding=layer_winding,
        insulation=insulation(layer=THICKNESS),
    )
    expected = expected_small(
        ["C1"], pairs_in_conductor("C1", 9.0, 6, index_pairs, SHAPE)
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 9.0}), expected)


def test_turn_and_layer_contacts_of_three_layers():
    mapping = small_pack(
        layers=3, turns=2, insulation=insulation(turn=THICKNESS, layer=1.2e-3)
    )
    expected = expected_small(
        ["C1"],
        pairs_in_conductor("C1", 9.0, 6, [(0, 1), (2, 3), (4, 5)], SHAPE)
        + pairs_in_conductor(
            "C1", 9.0, 6, [(0, 3), (1, 2), (3, 4), (2, 5)], WIDTH / 1.2e-3
        ),
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 9.0}), expected)


def test_single_layer_has_no_layer_contacts():
    mapping = small_pack(
        layers=1, turns=4, insulation=insulation(turn=THICKNESS, layer=THICKNESS)
    )
    expected = expected_small(
        ["C1"], pairs_in_conductor("C1", 10.0, 4, [(0, 1), (1, 2), (2, 3)], SHAPE)
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 10.0}), expected)


def test_single_turn_per_layer_has_no_turn_contacts():
    mapping = small_pack(
        layers=3, turns=1, insulation=insulation(turn=THICKNESS, layer=THICKNESS)
    )
    expected = expected_small(
        ["C1"], pairs_in_conductor("C1", 9.0, 3, [(0, 1), (1, 2)], SHAPE)
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 9.0}), expected)


def test_single_conductor_has_no_conductor_contacts():
    mapping = small_pack(insulation=insulation(conductor=THICKNESS))
    assert generate(mapping, {"C1": 12.0}) == {owner_of("C1"): ()}


@pytest.mark.parametrize(
    "layer_winding, index_pairs",
    [
        # Last layer of C1 (segments 3, 4, 5) against the first layer of
        # C2 (segments 0, 1, 2), equal stack position.
        ("reversed", [(5, 0), (4, 1), (3, 2)]),
        ("aligned", [(3, 0), (4, 1), (5, 2)]),
    ],
)
def test_conductor_to_conductor_contacts_with_unequal_lengths(layer_winding, index_pairs):
    lengths = {"C1": 12.0, "C2": 18.0}
    mapping = small_pack(
        ("C1", "C2"), layer_winding=layer_winding,
        insulation=insulation(conductor=THICKNESS),
    )
    owner_rows = []
    for first, second in index_pairs:
        owner_rows += contact(
            owner_of("C1"), segment(12.0, 6, first),
            owner_of("C2"), segment(18.0, 6, second), SHAPE,
        )
    assert_same_rows_by_owner(
        generate(mapping, lengths), expected_small(["C1", "C2"], owner_rows)
    )


def test_conductor_contacts_follow_the_stacking_order():
    """Three single-layer conductors listed as C2, C3, C1: C3 is in the
    middle and touches both others; C2 and C1 do not touch."""
    lengths = {"C1": 8.0, "C2": 10.0, "C3": 12.0}
    mapping = small_pack(
        ("C2", "C3", "C1"), layers=1, turns=2,
        insulation=insulation(conductor=THICKNESS),
    )
    owner_rows = []
    for index in range(2):
        owner_rows += contact(
            owner_of("C2"), segment(10.0, 2, index),
            owner_of("C3"), segment(12.0, 2, index), SHAPE,
        )
        owner_rows += contact(
            owner_of("C3"), segment(12.0, 2, index),
            owner_of("C1"), segment(8.0, 2, index), SHAPE,
        )
    assert_same_rows_by_owner(
        generate(mapping, lengths), expected_small(["C1", "C2", "C3"], owner_rows)
    )


def test_all_contact_types_of_two_conductors():
    lengths = {"C1": 12.0, "C2": 18.0}
    mapping = small_pack(
        ("C1", "C2"),
        insulation=insulation(turn=0.5e-3, layer=1.0e-3, conductor=2.0e-3),
    )
    owner_rows = []
    for name in ("C1", "C2"):
        owner_rows += pairs_in_conductor(
            name, lengths[name], 6, [(0, 1), (1, 2), (3, 4), (4, 5)], WIDTH / 0.5e-3
        )
        owner_rows += pairs_in_conductor(
            name, lengths[name], 6, [(0, 5), (1, 4), (2, 3)], WIDTH / 1.0e-3
        )
    for first, second in [(5, 0), (4, 1), (3, 2)]:
        owner_rows += contact(
            owner_of("C1"), segment(12.0, 6, first),
            owner_of("C2"), segment(18.0, 6, second), WIDTH / 2.0e-3,
        )
    assert_same_rows_by_owner(
        generate(mapping, lengths), expected_small(["C1", "C2"], owner_rows)
    )


def test_multiplier_scales_the_shape_factor():
    mapping = small_pack(
        insulation=insulation(turn=THICKNESS, layer=1.2e-3, multiplier=2.5)
    )
    expected = expected_small(
        ["C1"],
        pairs_in_conductor(
            "C1", 12.0, 6, [(0, 1), (1, 2), (3, 4), (4, 5)], 2.5 * SHAPE
        )
        + pairs_in_conductor(
            "C1", 12.0, 6, [(0, 5), (1, 4), (2, 3)], 2.5 * WIDTH / 1.2e-3
        ),
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


def test_contact_types_override_width_and_material():
    mapping = small_pack(
        insulation=insulation(
            turn={"thickness": THICKNESS, "contact_width": 10.0e-3, "material": "ss"},
            layer={"thickness": THICKNESS},
        )
    )
    expected = expected_small(
        ["C1"],
        pairs_in_conductor(
            "C1", 12.0, 6, [(0, 1), (1, 2), (3, 4), (4, 5)], 10.0e-3 / THICKNESS, "ss"
        )
        + pairs_in_conductor("C1", 12.0, 6, [(0, 5), (1, 4), (2, 3)], SHAPE, "ge"),
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


def test_contact_type_with_own_width_and_material_needs_no_defaults():
    mapping = small_pack(
        insulation={
            "layer_to_layer": {
                "thickness": THICKNESS, "contact_width": WIDTH, "material": "ge",
            }
        }
    )
    expected = expected_small(
        ["C1"], pairs_in_conductor("C1", 12.0, 6, [(0, 5), (1, 4), (2, 3)], SHAPE)
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


def test_generated_rows_use_the_material_law_and_increasing_partner_intervals():
    mapping = small_pack(
        ("C1", "C2"),
        insulation=insulation(turn=THICKNESS, layer=THICKNESS, conductor=THICKNESS),
    )
    rows = generate(mapping, {"C1": 12.0, "C2": 18.0})
    assert sum(len(owner_rows) for owner_rows in rows.values()) == 2 * (2 * 7 + 3)
    for owner_rows in rows.values():
        for row in owner_rows:
            assert isinstance(row, TransverseCouplingRow)
            assert not row.is_boundary
            assert row.x_low < row.x_high
            assert row.partner_x_start < row.partner_x_end
            assert row.material == "ge"
            assert row.temperature_exponent == 0.0
            assert row.reference_temperature == 1.0
            assert row.saturation_temperature == math.inf


# --------------------------------------------------------------------------
# Casing
# --------------------------------------------------------------------------

CASING_TEMPERATURE = 6.24
CASING_THICKNESS = 2.0e-3
CASING_SHAPE = WIDTH / CASING_THICKNESS


def casing(faces, **entries) -> dict:
    return {
        "temperature": CASING_TEMPERATURE,
        "thickness": CASING_THICKNESS,
        "faces": list(faces),
        **entries,
    }


def sink(conductor, interval, shape_factor=CASING_SHAPE, material="ge"):
    return boundary(
        owner_of(conductor), interval, CASING_TEMPERATURE, shape_factor, material
    )


TWO_CONDUCTOR_LENGTHS = {"C1": 12.0, "C2": 18.0}


def casing_rows(faces, conductors=("C1", "C2"), lengths=None, **pack_entries):
    mapping = small_pack(
        conductors, insulation=insulation(), casing=casing(faces), **pack_entries
    )
    return generate(mapping, lengths or TWO_CONDUCTOR_LENGTHS)


def test_casing_inner_face_spans_the_first_layer_of_the_first_conductor():
    expected = expected_small(["C1", "C2"], [sink("C1", (0.0, 6.0))])
    assert_same_rows_by_owner(casing_rows(["inner"]), expected)


def test_casing_outer_face_spans_the_last_layer_of_the_last_conductor():
    expected = expected_small(["C1", "C2"], [sink("C2", (9.0, 18.0))])
    assert_same_rows_by_owner(casing_rows(["outer"]), expected)


def test_casing_sides_cover_the_edge_turns_of_every_layer():
    """Stack positions 0 and 2 of 3: segments 0, 2, 3, 5 of every conductor."""
    expected = expected_small(
        ["C1", "C2"],
        [
            sink(name, segment(TWO_CONDUCTOR_LENGTHS[name], 6, index))
            for name in ("C1", "C2")
            for index in (0, 2, 3, 5)
        ],
    )
    assert_same_rows_by_owner(casing_rows(["sides"]), expected)
    # The stack positions of the edge turns do not depend on the winding.
    assert_same_rows_by_owner(
        casing_rows(["sides"], layer_winding="aligned"), expected
    )


def test_casing_sides_with_one_turn_per_layer_list_every_segment_once():
    rows = casing_rows(["sides"], conductors=("C1",), lengths={"C1": 12.0},
                       layers=3, turns=1)
    expected = expected_small(
        ["C1"], [sink("C1", segment(12.0, 3, index)) for index in range(3)]
    )
    assert_same_rows_by_owner(rows, expected)


def test_casing_sides_with_two_turns_per_layer_list_every_segment():
    rows = casing_rows(["sides"], conductors=("C1",), lengths={"C1": 12.0},
                       layers=2, turns=2)
    expected = expected_small(
        ["C1"], [sink("C1", segment(12.0, 4, index)) for index in range(4)]
    )
    assert_same_rows_by_owner(rows, expected)


def test_casing_all_faces_of_a_single_layer_conductor():
    """One conductor with one layer: its only layer is both the inner and
    the outer face."""
    rows = casing_rows(["inner", "outer", "sides"], conductors=("C1",),
                       lengths={"C1": 12.0}, layers=1, turns=3)
    expected = expected_small(
        ["C1"],
        [
            sink("C1", (0.0, 12.0)),
            sink("C1", (0.0, 12.0)),
            sink("C1", (0.0, 4.0)),
            sink("C1", (8.0, 12.0)),
        ],
    )
    assert_same_rows_by_owner(rows, expected)


def test_casing_rows_are_boundary_rows():
    rows = casing_rows(["inner", "outer", "sides"])
    all_rows = [row for owner_rows in rows.values() for row in owner_rows]
    assert len(all_rows) == 2 + 8
    for row in all_rows:
        assert row.is_boundary
        assert row.partner_conductor == "BOUNDARY"
        assert isinstance(row.partner_component, str)
        assert row.boundary_temperature == CASING_TEMPERATURE
        assert (row.partner_x_start, row.partner_x_end) == (0.0, 0.0)
        assert row.material == "ge"
        assert row.temperature_exponent == 0.0
        assert row.reference_temperature == 1.0
        assert row.saturation_temperature == math.inf


def test_multiplier_does_not_apply_to_the_casing():
    mapping = small_pack(
        insulation=insulation(layer=THICKNESS, multiplier=3.0),
        casing=casing(["inner"]),
    )
    expected = expected_small(
        ["C1"],
        pairs_in_conductor("C1", 12.0, 6, [(0, 5), (1, 4), (2, 3)], 3.0 * SHAPE)
        + [sink("C1", (0.0, 6.0))],
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


def test_casing_overrides_width_and_material():
    mapping = small_pack(
        insulation=insulation(),
        casing=casing(["outer"], contact_width=40.0e-3, material="ss"),
    )
    expected = expected_small(
        ["C1"], [sink("C1", (6.0, 12.0), 40.0e-3 / CASING_THICKNESS, "ss")]
    )
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


def test_casing_with_own_width_and_material_needs_no_insulation():
    mapping = small_pack(
        casing=casing(["inner"], contact_width=WIDTH, material="ge")
    )
    expected = expected_small(["C1"], [sink("C1", (0.0, 6.0))])
    assert_same_rows_by_owner(generate(mapping, {"C1": 12.0}), expected)


# --------------------------------------------------------------------------
# Explicit contacts
# --------------------------------------------------------------------------

EXPLICIT_LENGTHS = {"C1": 12.0, "C2": 24.0}


def explicit_pack(*contacts, **sections) -> dict:
    return small_pack(("C1", "C2"), contacts=list(contacts), **sections)


def test_explicit_contact_from_a_turn_to_a_reversed_interval():
    """Turn 3 of C1 is its segment 2; the decreasing interval on side b
    reverses the orientation."""
    mapping = explicit_pack(
        {
            "a": {"conductor": "C1", "turn": 3},
            "b": {"conductor": "C2", "interval": [20.0, 10.0]},
            "thickness": 1.0e-3,
        },
        insulation=insulation(),
    )
    expected = rows_by_owner(
        [owner_of("C1"), owner_of("C2")],
        [
            (
                owner_of("C1"),
                TransverseCouplingRow(
                    4.0, 6.0, "C2", "JACKET_2", 20.0, 10.0, WIDTH / 1.0e-3,
                    material="ge",
                ),
            ),
            (
                owner_of("C2"),
                TransverseCouplingRow(
                    10.0, 20.0, "C1", "JACKET_1", 6.0, 4.0, WIDTH / 1.0e-3,
                    material="ge",
                ),
            ),
        ],
    )
    assert_same_rows_by_owner(generate(mapping, EXPLICIT_LENGTHS), expected)


def test_explicit_contact_from_an_interval_to_a_turn():
    """Turn 2 of C2 (24 m, 6 turns) is [4, 8]; same orientation."""
    mapping = explicit_pack(
        {
            "a": {"conductor": "C1", "interval": [1.0, 3.5]},
            "b": {"conductor": "C2", "turn": 2},
            "thickness": 1.0e-3,
        },
        insulation=insulation(),
    )
    expected = expected_small(
        ["C1", "C2"],
        contact(owner_of("C1"), (1.0, 3.5), owner_of("C2"), (4.0, 8.0), WIDTH / 1.0e-3),
    )
    assert_same_rows_by_owner(generate(mapping, EXPLICIT_LENGTHS), expected)


def test_explicit_contact_between_the_last_and_the_first_turn():
    mapping = explicit_pack(
        {
            "a": {"conductor": "C1", "turn": 6},
            "b": {"conductor": "C2", "turn": 1},
            "thickness": 1.0e-3,
        },
        insulation=insulation(),
    )
    expected = expected_small(
        ["C1", "C2"],
        contact(owner_of("C1"), (10.0, 12.0), owner_of("C2"), (0.0, 4.0), WIDTH / 1.0e-3),
    )
    assert_same_rows_by_owner(generate(mapping, EXPLICIT_LENGTHS), expected)


def test_explicit_contact_overrides_and_multiplier():
    mapping = explicit_pack(
        {
            "a": {"conductor": "C1", "interval": [0.0, 12.0]},
            "b": {"conductor": "C2", "interval": [24.0, 0.0]},
            "thickness": 1.0e-3,
            "contact_width": 5.0e-3,
            "material": "ss",
        },
        {
            "a": {"conductor": "C1", "interval": [2.0, 3.0]},
            "b": {"conductor": "C2", "interval": [7.0, 9.0]},
            "thickness": 0.5e-3,
        },
        insulation=insulation(multiplier=2.0),
    )
    expected = expected_small(
        ["C1", "C2"],
        contact(
            owner_of("C1"), (0.0, 12.0), owner_of("C2"), (24.0, 0.0),
            2.0 * 5.0e-3 / 1.0e-3, "ss",
        )
        + contact(
            owner_of("C1"), (2.0, 3.0), owner_of("C2"), (7.0, 9.0),
            2.0 * WIDTH / 0.5e-3,
        ),
    )
    assert_same_rows_by_owner(generate(mapping, EXPLICIT_LENGTHS), expected)


def test_explicit_contact_with_own_width_and_material_needs_no_insulation():
    mapping = explicit_pack(
        {
            "a": {"conductor": "C1", "turn": 1},
            "b": {"conductor": "C2", "turn": 1},
            "thickness": 1.0e-3,
            "contact_width": WIDTH,
            "material": "ge",
        }
    )
    expected = expected_small(
        ["C1", "C2"],
        contact(owner_of("C1"), (0.0, 2.0), owner_of("C2"), (0.0, 4.0), WIDTH / 1.0e-3),
    )
    assert_same_rows_by_owner(generate(mapping, EXPLICIT_LENGTHS), expected)


def test_explicit_contacts_add_to_the_generated_ones():
    mapping = explicit_pack(
        {
            "a": {"conductor": "C1", "turn": 1},
            "b": {"conductor": "C2", "interval": [24.0, 20.0]},
            "thickness": 1.0e-3,
        },
        insulation=insulation(conductor=THICKNESS),
    )
    owner_rows = contact(
        owner_of("C1"), (0.0, 2.0), owner_of("C2"), (24.0, 20.0), WIDTH / 1.0e-3
    )
    for first, second in [(5, 0), (4, 1), (3, 2)]:
        owner_rows += contact(
            owner_of("C1"), segment(12.0, 6, first),
            owner_of("C2"), segment(24.0, 6, second), SHAPE,
        )
    assert_same_rows_by_owner(
        generate(mapping, EXPLICIT_LENGTHS), expected_small(["C1", "C2"], owner_rows)
    )


@pytest.mark.parametrize(
    "side, interval",
    [
        ("a", [10.0, 12.5]),  # C1 is 12 m long
        ("a", [-0.5, 3.0]),
        ("b", [20.0, 24.5]),  # C2 is 24 m long
        ("b", [24.5, 20.0]),
        ("b", [3.0, -0.5]),
    ],
)
def test_explicit_interval_outside_the_conductor_is_rejected(side, interval):
    entry = {
        "a": {"conductor": "C1", "interval": [1.0, 3.0]},
        "b": {"conductor": "C2", "interval": [4.0, 8.0]},
        "thickness": 1.0e-3,
    }
    entry[side]["interval"] = interval
    mapping = explicit_pack(entry, insulation=insulation())
    with pytest.raises(ValueError):
        generate(mapping, EXPLICIT_LENGTHS)


def test_conductor_without_length_is_rejected():
    mapping = small_pack(("C1", "C2"), insulation=insulation(turn=THICKNESS))
    with pytest.raises(ValueError):
        generate(mapping, {"C1": 12.0})


# --------------------------------------------------------------------------
# Reciprocity
# --------------------------------------------------------------------------

def test_every_generated_row_has_its_reciprocal_row():
    """3 conductors, 2 layers x 3 turns: per conductor 4 turn and 3 layer
    contacts, 3 contacts between neighbours, plus one explicit contact."""
    mapping = small_pack(
        ("C1", "C2", "C3"),
        insulation=insulation(turn=0.5e-3, layer=1.0e-3, conductor=2.0e-3),
        casing=casing(["inner", "outer", "sides"]),
        contacts=[
            {
                "a": {"conductor": "C1", "turn": 1},
                "b": {"conductor": "C3", "interval": [15.0, 10.0]},
                "thickness": 1.0e-3,
            }
        ],
    )
    rows = generate(mapping, {"C1": 12.0, "C2": 18.0, "C3": 15.0})
    contacts = match_reciprocal_rows(rows)  # raises on a one-sided row
    assert len(contacts) == 3 * (4 + 3) + 2 * 3 + 1
    number_of_boundary_rows = sum(
        row.is_boundary for owner_rows in rows.values() for row in owner_rows
    )
    assert number_of_boundary_rows == 2 + 3 * 4
    number_of_rows = sum(len(owner_rows) for owner_rows in rows.values())
    assert number_of_rows == 2 * len(contacts) + number_of_boundary_rows
    between_conductors = [
        entry for entry in contacts if entry[0][0] != entry[2][0]
    ]
    assert len(between_conductors) == 2 * 3 + 1


# --------------------------------------------------------------------------
# Contact components
# --------------------------------------------------------------------------

def pack_with_component(contact_component, conductors=("C1", "C2")):
    mapping = small_pack(conductors)
    mapping["contact_component"] = contact_component
    return parse_winding_pack(mapping)


def test_contact_component_is_resolved_by_unique_prefix():
    components = resolve_contact_components(
        pack_with_component("Z_JACKET2"),
        {
            "C1": ["STR_MIX1_D1", "Z_JACKET1_D1", "Z_JACKET2_D1"],
            "C2": ("STR_MIX1_D2", "Z_JACKET1_D2", "Z_JACKET2_D2"),
        },
    )
    assert components == {"C1": "Z_JACKET2_D1", "C2": "Z_JACKET2_D2"}


def test_exact_contact_component_wins_over_prefix_matches():
    components = resolve_contact_components(
        pack_with_component("Z_JACKET"),
        {
            "C1": ["Z_JACKET_1", "Z_JACKET", "Z_JACKET_2"],
            "C2": ["Z_JACKET_OUTER"],
        },
    )
    assert components == {"C1": "Z_JACKET", "C2": "Z_JACKET_OUTER"}


def test_contact_component_mapping_is_taken_verbatim():
    components = resolve_contact_components(
        pack_with_component({"C1": "Z_JACKET_1", "C2": "STRAND"}),
        {"C1": ["STRAND", "Z_JACKET_1", "Z_JACKET_10"], "C2": ["STRAND", "Z_JACKET_1"]},
    )
    assert components == {"C1": "Z_JACKET_1", "C2": "STRAND"}


def test_only_the_conductors_of_the_pack_are_resolved():
    components = resolve_contact_components(
        pack_with_component("JACKET", conductors=("C2",)),
        {"C1": ["JACKET_1"], "C2": ["JACKET_2"], "C3": ["OTHER"]},
    )
    assert components == {"C2": "JACKET_2"}


@pytest.mark.parametrize(
    "contact_component, identifiers",
    [
        # no component matches
        ("Z_JACKET2", {"C1": ["Z_JACKET2_D1"], "C2": ["Z_JACKET1_D2", "STRAND"]}),
        # the prefix matches more than one component
        ("Z_JACKET", {"C1": ["Z_JACKET1_D1", "Z_JACKET2_D1"], "C2": ["Z_JACKET1_D2"]}),
        # a conductor of the pack is missing
        ("Z_JACKET", {"C1": ["Z_JACKET_1"]}),
        # the mapping names a component that does not exist
        (
            {"C1": "Z_JACKET_1", "C2": "Z_JACKET_9"},
            {"C1": ["Z_JACKET_1"], "C2": ["Z_JACKET_2"]},
        ),
        # the mapping takes exact identifiers only, no prefixes
        (
            {"C1": "Z_JACKET_1", "C2": "Z_JACKET"},
            {"C1": ["Z_JACKET_1"], "C2": ["Z_JACKET_2"]},
        ),
        # a conductor of the pack is missing (mapping)
        ({"C1": "Z_JACKET_1", "C2": "Z_JACKET_2"}, {"C2": ["Z_JACKET_2"]}),
    ],
)
def test_unresolvable_contact_component_is_rejected(contact_component, identifiers):
    pack = pack_with_component(contact_component)
    with pytest.raises(ValueError):
        resolve_contact_components(pack, identifiers)


def test_contact_component_mapping_must_cover_every_conductor():
    """Rejected by the parser or, at the latest, by the resolution."""
    with pytest.raises(ValueError):
        pack = pack_with_component({"C1": "Z_JACKET_1"})
        resolve_contact_components(
            pack, {"C1": ["Z_JACKET_1"], "C2": ["Z_JACKET_2"]}
        )


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def full_mapping() -> dict:
    """A valid mapping with every section (2 x 3 turns per conductor)."""
    return {
        "conductors": ["C1", "C2"],
        "layers_per_conductor": 2,
        "turns_per_layer": 3,
        "layer_winding": "reversed",
        "contact_component": "JACKET",
        "insulation": {
            "material": "ge",
            "contact_width": WIDTH,
            "multiplier": 1.0,
            "turn_to_turn": {"thickness": THICKNESS},
            "layer_to_layer": {"thickness": THICKNESS},
            "conductor_to_conductor": {"thickness": THICKNESS},
        },
        "casing": {
            "temperature": CASING_TEMPERATURE,
            "thickness": CASING_THICKNESS,
            "faces": ["inner", "outer", "sides"],
        },
        "contacts": [
            {
                "a": {"conductor": "C1", "turn": 3},
                "b": {"conductor": "C2", "interval": [20.0, 10.0]},
                "thickness": 1.0e-3,
            }
        ],
    }


def test_full_mapping_is_valid():
    mapping = full_mapping()
    original = copy.deepcopy(mapping)
    rows = generate(mapping, {"C1": 12.0, "C2": 24.0})
    assert mapping == original  # the raw mapping is not modified
    assert len(match_reciprocal_rows(rows)) == 2 * 7 + 3 + 1


def set_entry(*path_and_value):
    """Mutation: mapping[path[0]][path[1]]... = value."""
    *path, value = path_and_value

    def mutate(mapping):
        target = mapping
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def delete_entry(*path):
    def mutate(mapping):
        target = mapping
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def delete_entries(*paths):
    def mutate(mapping):
        for path in paths:
            delete_entry(*path)(mapping)

    return mutate


INVALID_MAPPINGS = {
    # missing required keys
    "missing conductors": delete_entry("conductors"),
    "missing layers_per_conductor": delete_entry("layers_per_conductor"),
    "missing turns_per_layer": delete_entry("turns_per_layer"),
    "missing contact_component": delete_entry("contact_component"),
    "missing contact type thickness": set_entry("insulation", "turn_to_turn", {}),
    "missing casing temperature": delete_entry("casing", "temperature"),
    "missing casing thickness": delete_entry("casing", "thickness"),
    "missing casing faces": delete_entry("casing", "faces"),
    "missing contact thickness": delete_entry("contacts", 0, "thickness"),
    "missing contact side a": delete_entry("contacts", 0, "a"),
    "missing contact side b": delete_entry("contacts", 0, "b"),
    "missing contact side conductor": delete_entry("contacts", 0, "a", "conductor"),
    # unknown keys
    "unknown top-level key": set_entry("layer_windings", "reversed"),
    "unknown insulation key": set_entry("insulation", "contact_widht", WIDTH),
    "unknown contact type": set_entry(
        "insulation", "turn_to_layer", {"thickness": THICKNESS}
    ),
    "unknown contact type key": set_entry(
        "insulation", "turn_to_turn", "thicknes", THICKNESS
    ),
    "unknown casing key": set_entry("casing", "temprature", 6.0),
    "unknown contact key": set_entry("contacts", 0, "widht", WIDTH),
    "unknown contact side key": set_entry("contacts", 0, "b", "turns", 2),
    # wrong types
    "layers as string": set_entry("layers_per_conductor", "two"),
    "layers as fraction": set_entry("layers_per_conductor", 2.5),
    "turns as string": set_entry("turns_per_layer", "nine"),
    "turns as fraction": set_entry("turns_per_layer", 2.5),
    "conductors as string": set_entry("conductors", "C1"),
    "conductors of numbers": set_entry("conductors", [1, 2]),
    "contact_component as number": set_entry("contact_component", 5),
    "insulation as list": set_entry("insulation", ["ge", WIDTH]),
    "contact type as number": set_entry("insulation", "turn_to_turn", THICKNESS),
    "contact_width as string": set_entry("insulation", "contact_width", "wide"),
    "thickness as string": set_entry(
        "insulation", "layer_to_layer", "thickness", "thin"
    ),
    "material as number": set_entry("insulation", "material", 3),
    "casing as list": set_entry("casing", ["inner"]),
    "casing temperature as string": set_entry("casing", "temperature", "cold"),
    "contacts as mapping": set_entry("contacts", {"a": 1}),
    "contact as string": set_entry("contacts", 0, "C1-C2"),
    "contact side as string": set_entry("contacts", 0, "a", "C1"),
    "turn as string": set_entry("contacts", 0, "a", "turn", "third"),
    "interval as number": set_entry("contacts", 0, "b", "interval", 20.0),
    # non-positive numbers
    "zero layers": set_entry("layers_per_conductor", 0),
    "negative layers": set_entry("layers_per_conductor", -2),
    "zero turns": set_entry("turns_per_layer", 0),
    "negative turns": set_entry("turns_per_layer", -3),
    "zero contact_width": set_entry("insulation", "contact_width", 0.0),
    "negative contact_width": set_entry("insulation", "contact_width", -WIDTH),
    "zero multiplier": set_entry("insulation", "multiplier", 0.0),
    "negative multiplier": set_entry("insulation", "multiplier", -1.0),
    "zero thickness": set_entry("insulation", "turn_to_turn", "thickness", 0.0),
    "negative thickness": set_entry(
        "insulation", "conductor_to_conductor", "thickness", -THICKNESS
    ),
    "negative contact type width": set_entry(
        "insulation", "layer_to_layer", "contact_width", -WIDTH
    ),
    "zero casing temperature": set_entry("casing", "temperature", 0.0),
    "negative casing temperature": set_entry("casing", "temperature", -4.5),
    "zero casing thickness": set_entry("casing", "thickness", 0.0),
    "negative casing width": set_entry("casing", "contact_width", -WIDTH),
    "zero contact thickness": set_entry("contacts", 0, "thickness", 0.0),
    "negative contact width": set_entry("contacts", 0, "contact_width", -WIDTH),
    # conductors
    "no conductors": set_entry("conductors", []),
    "duplicate conductors": set_entry("conductors", ["C1", "C2", "C1"]),
    # enumerations
    "unknown layer_winding": set_entry("layer_winding", "spiral"),
    "unknown casing face": set_entry("casing", "faces", ["inner", "top"]),
    "no casing faces": set_entry("casing", "faces", []),
    # material and contact width must be available
    "contact types without material": delete_entry("insulation", "material"),
    "contact types without contact_width": delete_entry("insulation", "contact_width"),
    "casing without material": delete_entries(("insulation",), ("contacts",)),
    "contact without material": delete_entries(("insulation",), ("casing",)),
    # explicit contact sides
    "side with turn and interval": set_entry("contacts", 0, "a", "interval", [4.0, 6.0]),
    "side without turn and interval": delete_entry("contacts", 0, "b", "interval"),
    "turn zero": set_entry("contacts", 0, "a", "turn", 0),
    "negative turn": set_entry("contacts", 0, "a", "turn", -1),
    "turn beyond the last": set_entry("contacts", 0, "a", "turn", 7),
    "side b turn beyond the last": set_entry("contacts", 0, "b", {"conductor": "C2", "turn": 7}),
    "side a interval decreasing": set_entry(
        "contacts", 0, "a", {"conductor": "C1", "interval": [6.0, 4.0]}
    ),
    "side a interval empty": set_entry(
        "contacts", 0, "a", {"conductor": "C1", "interval": [4.0, 4.0]}
    ),
}


@pytest.mark.parametrize("case", sorted(INVALID_MAPPINGS))
def test_invalid_mapping_is_rejected(case):
    mapping = full_mapping()
    INVALID_MAPPINGS[case](mapping)
    with pytest.raises(ValueError, match="winding_pack"):
        parse_winding_pack(mapping)


@pytest.mark.parametrize(
    "missing, own",
    [
        ("material", {"contact_width": WIDTH}),
        ("contact_width", {"material": "ge"}),
    ],
)
@pytest.mark.parametrize("section", ["casing", "contact", "contact type"])
def test_section_without_material_or_width_is_rejected(section, missing, own):
    """Neither an own value nor an insulation-level default."""
    mapping = small_pack(("C1", "C2"))
    if section == "casing":
        mapping["casing"] = casing(["inner"], **own)
    elif section == "contact":
        mapping["contacts"] = [
            {
                "a": {"conductor": "C1", "turn": 1},
                "b": {"conductor": "C2", "turn": 1},
                "thickness": 1.0e-3,
                **own,
            }
        ]
    else:
        mapping["insulation"] = {"turn_to_turn": {"thickness": THICKNESS, **own}}
    with pytest.raises(ValueError, match="winding_pack"):
        parse_winding_pack(mapping)
    # The insulation-level default makes the same mapping valid.
    default = {"material": "ge", "contact_width": WIDTH}[missing]
    mapping.setdefault("insulation", {})[missing] = default
    parse_winding_pack(mapping)


# --------------------------------------------------------------------------
# Comparison with the existing W7-X patch files
# --------------------------------------------------------------------------

def w7x_mapping(multiplier: float = 1.0) -> dict:
    mapping = {
        "conductors": list(W7X_CONDUCTORS),
        "layers_per_conductor": 2,
        "turns_per_layer": 9,
        "layer_winding": "reversed",
        "contact_component": "Z_JACKET2",
        "insulation": {
            "material": "ge",
            "contact_width": 16.0e-3,
            "turn_to_turn": {"thickness": 0.6e-3},
            "layer_to_layer": {"thickness": 0.6e-3},
            "conductor_to_conductor": {"thickness": 0.6e-3},
        },
    }
    if multiplier != 1.0:
        mapping["insulation"]["multiplier"] = multiplier
    return mapping


def read_w7x_decks(model: str) -> tuple:
    """Lengths and solid component identifiers of the six conductor decks."""
    lengths = {}
    identifiers = {}
    for conductor in W7X_CONDUCTORS:
        with open(W7X_DIRECTORY / model / f"conductor_{conductor}.yaml") as stream:
            deck = yaml.safe_load(stream)
        assert deck["conductor"]["identifier"] == conductor
        lengths[conductor] = float(deck["conductor"]["inputs"]["length"])
        identifiers[conductor] = [
            component["identifier"]
            for component in deck["components"]
            if component["kind"] != "CHAN"
        ]
    return lengths, identifiers


def w7x_reader(model: str) -> FileExternalInputReader:
    directory = W7X_PATCH_FILE_DIRECTORY / model
    return FileExternalInputReader(
        SimpleNamespace(structure_elements_path=directory / "conductor.yaml")
    )


def read_w7x_patch_files(model: str) -> dict:
    """{(conductor, Z_JACKET2_D<n>): rows of transverse_<conductor>.csv}."""
    reader = w7x_reader(model)
    return {
        (conductor, f"Z_JACKET2_D{number}"): reader.transverse_coupling_rows(
            f"transverse_{conductor}.csv"
        )
        for number, conductor in enumerate(W7X_CONDUCTORS, start=1)
    }


def generate_w7x_rows(model: str, multiplier: float) -> dict:
    lengths, identifiers = read_w7x_decks(model)
    pack = parse_winding_pack(w7x_mapping(multiplier))
    return winding_pack_rows(
        pack, lengths, resolve_contact_components(pack, identifiers)
    )


@pytest.mark.parametrize("model, multiplier", W7X_MODELS)
def test_w7x_rows_reproduce_the_existing_patch_files(model, multiplier):
    if not w7x_model_is_available(model):
        pytest.skip(f"models/w7x/{model} is not available")
    from_files = read_w7x_patch_files(model)
    assert sorted(len(rows) for rows in from_files.values()) == [59, 59, 68, 68, 68, 68]
    generated = generate_w7x_rows(model, multiplier)
    # The files hold six decimals.
    assert_same_rows_by_owner(
        generated, from_files, position_tolerance=1.0e-6, relative_tolerance=1.0e-6
    )


@requires_w7x_reference_model
def test_w7x_contact_components_and_lengths():
    lengths, identifiers = read_w7x_decks("wp_model_no_induced_losses")
    pack = parse_winding_pack(w7x_mapping())
    assert resolve_contact_components(pack, identifiers) == {
        conductor: f"Z_JACKET2_D{number}"
        for number, conductor in enumerate(W7X_CONDUCTORS, start=1)
    }
    assert lengths == {
        conductor: 144.5 + 4.0 * index
        for index, conductor in enumerate(W7X_CONDUCTORS)
    }


@requires_w7x_reference_model
def test_w7x_contact_counts():
    """9 layer and 16 turn contacts per conductor, 9 between neighbours."""
    generated = generate_w7x_rows("wp_model_no_induced_losses", 1.0)
    contacts = match_reciprocal_rows(generated)
    assert len(contacts) == 6 * (9 + 16) + 5 * 9
    within = {conductor: 0 for conductor in W7X_CONDUCTORS}
    between = {}
    for owner, _, partner_owner, _ in contacts:
        if owner[0] == partner_owner[0]:
            within[owner[0]] += 1
        else:
            key = tuple(sorted((owner[0], partner_owner[0])))
            between[key] = between.get(key, 0) + 1
    assert within == {conductor: 9 + 16 for conductor in W7X_CONDUCTORS}
    assert between == {
        (first, second): 9
        for first, second in zip(W7X_CONDUCTORS[:-1], W7X_CONDUCTORS[1:])
    }
    for owner, rows in generated.items():
        number_of_neighbours = 1 if owner[0] in ("CONDUCTOR_100", "CONDUCTOR_600") else 2
        assert len(rows) == 2 * (9 + 16) + 9 * number_of_neighbours
        assert all(row.conductance == pytest.approx(16.0 / 0.6) for row in rows)


@requires_w7x_reference_model
def test_w7x_layer_contact_joins_the_two_ends_of_a_conductor():
    """The first turn faces the last one (the 'wormhole' of the legacy
    generator), the ninth turn faces the tenth."""
    generated = generate_w7x_rows("wp_model_no_induced_losses", 1.0)
    rows = generated[("CONDUCTOR_100", "Z_JACKET2_D1")]
    turn = 144.5 / 18.0
    for local, partner in ((0, 17), (8, 9)):
        matches = [
            row
            for row in rows
            if row.partner_conductor == "CONDUCTOR_100"
            and abs(row.x_low - local * turn) < 1.0e-9
            and abs(row.partner_x_start - partner * turn) < 1.0e-9
        ]
        assert len(matches) == 1
        assert matches[0].x_high == pytest.approx((local + 1) * turn)
        assert matches[0].partner_x_end == pytest.approx((partner + 1) * turn)


# --------------------------------------------------------------------------
# Wiring: worlds of single- or multi-component conductors
# --------------------------------------------------------------------------

def make_reader(directory) -> FileExternalInputReader:
    """Reader resolving relative file names against ``directory``."""
    return FileExternalInputReader(
        SimpleNamespace(structure_elements_path=Path(directory) / "conductor.yaml")
    )


def write_patch_file(directory, name, rows):
    """Patch file from TransverseCouplingRow tuples (material law) or from
    plain lists, at full float precision."""
    lines = []
    for row in rows:
        if isinstance(row, TransverseCouplingRow):
            row = [
                row.x_low, row.x_high, row.partner_conductor, row.partner_component,
                row.partner_x_start, row.partner_x_end, row.conductance, row.material,
            ]
        lines.append(",".join(str(value) for value in row))
    (Path(directory) / name).write_text("\n".join(lines))
    return name


def make_world(conductor_specifications, winding_pack="old route", directory=None):
    """Conductors of jackets, wired.

    ``conductor_specifications``: {conductor identifier: (length,
    {component identifier: (temperature array, coupling file name or "")})};
    the number of nodes of a conductor follows from its temperature arrays.
    ``winding_pack``: the raw mapping (or None) handed to the wiring; by
    default the wiring is called with the conductors only.
    Returns ({(conductor, component): component}, {conductor identifier:
    conductor}, exchange)."""
    components = {}
    conductors = {}
    for conductor_identifier, (length, members) in conductor_specifications.items():
        members_of_conductor = []
        number_of_nodes = None
        for component_identifier, (temperature, file_name) in members.items():
            component = make_jacket(
                identifier=component_identifier,
                operations=solid_operations(transverse_coupling_file=file_name),
                build=build_settings(
                    conductor_identifier=conductor_identifier,
                    conductor_length=length,
                    external_inputs=make_reader(directory) if directory else None,
                ),
            )
            component.node_fields.temperature = np.array(temperature, dtype=float)
            number_of_nodes = len(temperature)
            components[(conductor_identifier, component_identifier)] = component
            members_of_conductor.append(component)
        conductors[conductor_identifier] = make_conductor(
            number_of_nodes=number_of_nodes,
            length=length,
            identifier=conductor_identifier,
            components=members_of_conductor,
        )
    if isinstance(winding_pack, str):
        exchange = wire_transverse_coupling(list(conductors.values()))
    else:
        exchange = wire_transverse_coupling(
            list(conductors.values()), winding_pack=winding_pack
        )
    return components, conductors, exchange


def evaluate(components, conductors, exchange) -> dict:
    """One source build: nodal linear power (W/m) of every component."""
    for (conductor_identifier, _), component in components.items():
        component.get_transverse_coupling(conductors[conductor_identifier])  # allocates
    exchange.evaluate()
    for (conductor_identifier, _), component in components.items():
        component.get_transverse_coupling(conductors[conductor_identifier])
    return {
        key: component.node_fields.transverse_coupling_linear_power[:, 0].copy()
        for key, component in components.items()
    }


def integrated_power(power: np.ndarray, coordinates: np.ndarray) -> float:
    """Power (W) that the consistent linear-element load deposits for a
    nodal linear power: the trapezoidal integral over the mesh."""
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(coordinates)))


def assert_same_power(actual: dict, expected: dict, relative_tolerance=1.0e-10):
    assert set(actual) == set(expected)
    scale = max(np.max(np.abs(power)) for power in expected.values())
    assert scale > 0.0
    for key, power in expected.items():
        assert actual[key].shape == power.shape
        assert np.allclose(
            actual[key], power, rtol=relative_tolerance,
            atol=relative_tolerance * scale,
        ), f"nodal power of {key} differs"


# Two conductors of unequal length and node count, 2 layers x 2 turns each
# (turn lengths 2.5 m and 3.25 m, exact in floating point).
OWNER_A = ("CONDUCTOR_A", "Z_JACKET2_DA")
OWNER_B = ("CONDUCTOR_B", "Z_JACKET2_DB")
LENGTH_A, LENGTH_B = 10.0, 13.0
NODES_A, NODES_B = 38, 23
TURN_THICKNESS, LAYER_THICKNESS, CONDUCTOR_THICKNESS = 0.6e-3, 0.8e-3, 2.0e-3
MULTIPLIER = 1.5
EXPLICIT_THICKNESS = 1.0e-3


def temperature_fields(name: str) -> dict:
    x_a = np.linspace(0.0, LENGTH_A, NODES_A)
    x_b = np.linspace(0.0, LENGTH_B, NODES_B)
    if name == "hot spot":
        return {
            OWNER_A: 5.0 + 40.0 * np.exp(-((x_a - 4.0) / 0.6) ** 2),
            OWNER_B: 6.0 + 3.0 * np.sin(x_b) ** 2,
        }
    if name == "ramps":
        return {OWNER_A: 4.5 + 2.0 * x_a, OWNER_B: 80.0 - 5.0 * x_b}
    raise KeyError(name)


def two_conductor_world(fields, files=None, winding_pack="old route", directory=None):
    files = files or {}
    return make_world(
        {
            "CONDUCTOR_A": (
                LENGTH_A, {OWNER_A[1]: (fields[OWNER_A], files.get(OWNER_A, ""))}
            ),
            "CONDUCTOR_B": (
                LENGTH_B, {OWNER_B[1]: (fields[OWNER_B], files.get(OWNER_B, ""))}
            ),
        },
        winding_pack=winding_pack,
        directory=directory,
    )


def hand_written_contacts(layer_winding: str) -> list:
    """The contacts of the two-conductor pack, enumerated by hand, as
    (owner, row) tuples."""

    def turn_a(index):
        return (2.5 * index, 2.5 * (index + 1))

    def turn_b(index):
        return (3.25 * index, 3.25 * (index + 1))

    turn_shape = MULTIPLIER * WIDTH / TURN_THICKNESS
    layer_shape = MULTIPLIER * WIDTH / LAYER_THICKNESS
    conductor_shape = MULTIPLIER * WIDTH / CONDUCTOR_THICKNESS
    explicit_shape = MULTIPLIER * WIDTH / EXPLICIT_THICKNESS
    owner_rows = []
    for owner, turn in ((OWNER_A, turn_a), (OWNER_B, turn_b)):
        owner_rows += contact(owner, turn(0), owner, turn(1), turn_shape)
        owner_rows += contact(owner, turn(2), owner, turn(3), turn_shape)
        if layer_winding == "reversed":
            owner_rows += contact(owner, turn(0), owner, turn(3), layer_shape)
            owner_rows += contact(owner, turn(1), owner, turn(2), layer_shape)
        else:
            owner_rows += contact(owner, turn(0), owner, turn(2), layer_shape)
            owner_rows += contact(owner, turn(1), owner, turn(3), layer_shape)
    if layer_winding == "reversed":
        owner_rows += contact(OWNER_A, turn_a(3), OWNER_B, turn_b(0), conductor_shape)
        owner_rows += contact(OWNER_A, turn_a(2), OWNER_B, turn_b(1), conductor_shape)
    else:
        owner_rows += contact(OWNER_A, turn_a(2), OWNER_B, turn_b(0), conductor_shape)
        owner_rows += contact(OWNER_A, turn_a(3), OWNER_B, turn_b(1), conductor_shape)
    # Explicit contact of reversed orientation, ends inside elements.
    owner_rows += contact(OWNER_A, (1.0, 4.0), OWNER_B, (12.5, 8.0), explicit_shape)
    return owner_rows


NUMBER_OF_HAND_WRITTEN_CONTACTS = 2 * (2 + 2) + 2 + 1


def two_conductor_pack(layer_winding: str) -> dict:
    return {
        "conductors": ["CONDUCTOR_A", "CONDUCTOR_B"],
        "layers_per_conductor": 2,
        "turns_per_layer": 2,
        "layer_winding": layer_winding,
        "contact_component": "Z_JACKET2",
        "insulation": {
            "material": "ge",
            "contact_width": WIDTH,
            "multiplier": MULTIPLIER,
            "turn_to_turn": {"thickness": TURN_THICKNESS},
            "layer_to_layer": {"thickness": LAYER_THICKNESS},
            "conductor_to_conductor": {"thickness": CONDUCTOR_THICKNESS},
        },
        "contacts": [
            {
                "a": {"conductor": "CONDUCTOR_A", "interval": [1.0, 4.0]},
                "b": {"conductor": "CONDUCTOR_B", "interval": [12.5, 8.0]},
                "thickness": EXPLICIT_THICKNESS,
            }
        ],
    }


def write_owner_files(directory, owner_rows) -> dict:
    """One patch file per owner: {owner: file name}."""
    grouped = {}
    for owner, row in owner_rows:
        grouped.setdefault(owner, []).append(row)
    return {
        owner: write_patch_file(
            directory, f"hand_written_{owner[0]}_{owner[1]}.csv", rows
        )
        for owner, rows in grouped.items()
    }


@pytest.mark.parametrize("layer_winding", ["reversed", "aligned"])
@pytest.mark.parametrize("field", ["hot spot", "ramps"])
def test_winding_pack_gives_the_power_of_hand_written_patch_files(
    tmp_path, layer_winding, field
):
    """Old route (patch files) and new route (winding pack) deposit the
    same nodal power on both components, and the exchange conserves energy."""
    fields = temperature_fields(field)
    files = write_owner_files(tmp_path, hand_written_contacts(layer_winding))
    old_world = two_conductor_world(fields, files=files, directory=tmp_path)
    new_world = two_conductor_world(
        fields, winding_pack=two_conductor_pack(layer_winding)
    )
    assert len(old_world[2].pairs) == NUMBER_OF_HAND_WRITTEN_CONTACTS
    assert len(new_world[2].pairs) == NUMBER_OF_HAND_WRITTEN_CONTACTS
    old_power = evaluate(*old_world)
    new_power = evaluate(*new_world)
    assert_same_power(new_power, old_power)
    # Non-trivial exchange that sums to zero over both conductors.
    x_a = np.linspace(0.0, LENGTH_A, NODES_A)
    x_b = np.linspace(0.0, LENGTH_B, NODES_B)
    exchanged = integrated_power(np.abs(new_power[OWNER_A]), x_a)
    assert exchanged > 1.0
    total = integrated_power(new_power[OWNER_A], x_a) + integrated_power(
        new_power[OWNER_B], x_b
    )
    assert abs(total) < 1.0e-10 * exchanged
    assert abs(new_world[2].net_power()) < 1.0e-10 * exchanged


def test_the_two_layer_windings_give_different_power(tmp_path):
    """Guard of the equivalence test: its two parametrizations differ."""
    fields = temperature_fields("hot spot")
    power = {
        layer_winding: evaluate(
            *two_conductor_world(fields, winding_pack=two_conductor_pack(layer_winding))
        )
        for layer_winding in ("reversed", "aligned")
    }
    assert not np.allclose(
        power["reversed"][OWNER_A], power["aligned"][OWNER_A], rtol=1.0e-3
    )


def test_winding_pack_with_contact_component_mapping_gives_the_same_power():
    fields = temperature_fields("hot spot")
    pack = two_conductor_pack("reversed")
    by_prefix = evaluate(*two_conductor_world(fields, winding_pack=pack))
    pack["contact_component"] = dict([OWNER_A, OWNER_B])
    by_mapping = evaluate(*two_conductor_world(fields, winding_pack=pack))
    assert_same_power(by_mapping, by_prefix, relative_tolerance=1.0e-14)


# Casing sink: conductors of 12 m (25 nodes) and 13 m (27 nodes), turn
# lengths 3 m and 3.25 m; the nodes sit every 0.5 m.
CASING_LENGTH_A, CASING_LENGTH_B = 12.0, 13.0


def casing_fields() -> dict:
    x_a = np.linspace(0.0, CASING_LENGTH_A, 25)
    x_b = np.linspace(0.0, CASING_LENGTH_B, 27)
    return {
        OWNER_A: 6.0 + 30.0 * np.exp(-((x_a - 5.0) / 1.5) ** 2),
        OWNER_B: 5.0 + 1.5 * x_b,
    }


def casing_world(files=None, winding_pack="old route", directory=None):
    fields = casing_fields()
    files = files or {}
    return make_world(
        {
            "CONDUCTOR_A": (
                CASING_LENGTH_A,
                {OWNER_A[1]: (fields[OWNER_A], files.get(OWNER_A, ""))},
            ),
            "CONDUCTOR_B": (
                CASING_LENGTH_B,
                {OWNER_B[1]: (fields[OWNER_B], files.get(OWNER_B, ""))},
            ),
        },
        winding_pack=winding_pack,
        directory=directory,
    )


def casing_pack(faces, **insulation_entries) -> dict:
    return {
        "conductors": ["CONDUCTOR_A", "CONDUCTOR_B"],
        "layers_per_conductor": 2,
        "turns_per_layer": 2,
        "contact_component": "Z_JACKET2",
        "insulation": {"material": "ge", "contact_width": WIDTH, **insulation_entries},
        "casing": {"temperature": 4.5, "thickness": 2.0e-3, "faces": list(faces)},
    }


def hand_written_casing_rows(faces) -> list:
    shape = WIDTH / 2.0e-3
    owner_rows = []
    if "inner" in faces:
        owner_rows.append(boundary(OWNER_A, (0.0, 6.0), 4.5, shape))
    if "outer" in faces:
        owner_rows.append(boundary(OWNER_B, (6.5, 13.0), 4.5, shape))
    if "sides" in faces:
        # Two turns per layer: every turn is an edge turn.
        for index in range(4):
            owner_rows.append(
                boundary(OWNER_A, (3.0 * index, 3.0 * (index + 1)), 4.5, shape)
            )
            owner_rows.append(
                boundary(OWNER_B, (3.25 * index, 3.25 * (index + 1)), 4.5, shape)
            )
    return owner_rows


@pytest.mark.parametrize(
    "faces", [["inner"], ["outer"], ["sides"], ["inner", "outer", "sides"]]
)
def test_casing_sink_gives_the_power_of_hand_written_boundary_rows(tmp_path, faces):
    files = write_owner_files(tmp_path, hand_written_casing_rows(faces))
    old_world = casing_world(files=files, directory=tmp_path)
    new_world = casing_world(winding_pack=casing_pack(faces))
    old_power = evaluate(*old_world)
    new_power = evaluate(*new_world)
    assert_same_power(new_power, old_power)
    # BOUNDARY rows are nodal patches of their component, not pairs.
    assert not new_world[2]
    for owner in (OWNER_A, OWNER_B):
        old_patches = old_world[0][owner].transverse_patches
        new_patches = new_world[0][owner].transverse_patches
        assert len(new_patches) == len(old_patches)
        assert all(patch["partner"] is None for patch in new_patches)
        assert all(patch["boundary_temperature"] == 4.5 for patch in new_patches)
        assert sorted(tuple(patch["indices"]) for patch in new_patches) == sorted(
            tuple(patch["indices"]) for patch in old_patches
        )
    # The casing is colder than the conductors: it only removes heat.
    cooled = [power for power in new_power.values() if np.any(power != 0.0)]
    assert cooled and all(np.all(power <= 0.0) for power in cooled)


def test_casing_sink_and_contacts_together(tmp_path):
    """Pairs and BOUNDARY patches of one pack add up on the components."""
    owner_rows = hand_written_casing_rows(["inner", "outer"])
    shape = WIDTH / THICKNESS
    owner_rows += contact(OWNER_A, (0.0, 3.0), OWNER_A, (9.0, 12.0), shape)
    owner_rows += contact(OWNER_A, (3.0, 6.0), OWNER_A, (6.0, 9.0), shape)
    owner_rows += contact(OWNER_B, (0.0, 3.25), OWNER_B, (9.75, 13.0), shape)
    owner_rows += contact(OWNER_B, (3.25, 6.5), OWNER_B, (6.5, 9.75), shape)
    files = write_owner_files(tmp_path, owner_rows)
    old_world = casing_world(files=files, directory=tmp_path)
    new_world = casing_world(
        winding_pack=casing_pack(
            ["inner", "outer"], layer_to_layer={"thickness": THICKNESS}
        )
    )
    assert len(new_world[2].pairs) == len(old_world[2].pairs) == 4
    assert_same_power(evaluate(*new_world), evaluate(*old_world))


# --------------------------------------------------------------------------
# Wiring: conflicts, unknown names, coexistence with patch files
# --------------------------------------------------------------------------

INNER_A = ("CONDUCTOR_A", "Z_JACKET1_DA")
INNER_B = ("CONDUCTOR_B", "Z_JACKET1_DB")


def four_component_world(directory, inner_files=None, winding_pack="old route",
                         outer_files=None):
    """Both conductors hold an inner jacket Z_JACKET1_* (patch files) and
    the contact component Z_JACKET2_* of the pack."""
    fields = temperature_fields("hot spot")
    inner_files = inner_files or {}
    outer_files = outer_files or {}
    return make_world(
        {
            "CONDUCTOR_A": (
                LENGTH_A,
                {
                    INNER_A[1]: (fields[OWNER_A] + 2.0, inner_files.get(INNER_A, "")),
                    OWNER_A[1]: (fields[OWNER_A], outer_files.get(OWNER_A, "")),
                },
            ),
            "CONDUCTOR_B": (
                LENGTH_B,
                {
                    INNER_B[1]: (fields[OWNER_B] + 7.0, inner_files.get(INNER_B, "")),
                    OWNER_B[1]: (fields[OWNER_B], outer_files.get(OWNER_B, "")),
                },
            ),
        },
        winding_pack=winding_pack,
        directory=directory,
    )


def inner_patch_files(directory) -> dict:
    """Patch files of the inner jackets: one pair between them and a sink."""
    owner_rows = contact(INNER_A, (1.3, 9.1), INNER_B, (12.9, 0.4), 22.5)
    owner_rows.append(boundary(INNER_A, (8.0, 10.0), 4.5, 3.0))
    return write_owner_files(directory, owner_rows)


def test_pack_coexists_with_patch_files_of_other_components(tmp_path):
    files = inner_patch_files(tmp_path)
    pack = two_conductor_pack("reversed")
    files_only = four_component_world(tmp_path, inner_files=files)
    pack_only = four_component_world(tmp_path, winding_pack=pack)
    both = four_component_world(tmp_path, inner_files=files, winding_pack=pack)
    assert len(files_only[2].pairs) == 1
    assert len(pack_only[2].pairs) == NUMBER_OF_HAND_WRITTEN_CONTACTS
    assert len(both[2].pairs) == 1 + NUMBER_OF_HAND_WRITTEN_CONTACTS
    assert len(both[0][INNER_A].transverse_patches) == 1
    assert both[0][OWNER_A].transverse_patches == []
    power_of_files = evaluate(*files_only)
    power_of_pack = evaluate(*pack_only)
    power = evaluate(*both)
    assert np.any(power_of_files[INNER_A] != 0.0)
    assert np.any(power_of_pack[OWNER_A] != 0.0)
    assert_same_power(
        power,
        {
            INNER_A: power_of_files[INNER_A],
            INNER_B: power_of_files[INNER_B],
            OWNER_A: power_of_pack[OWNER_A],
            OWNER_B: power_of_pack[OWNER_B],
        },
    )
    assert abs(both[2].net_power()) < 1.0e-9 * np.max(np.abs(power[OWNER_A]))


def test_pack_on_a_component_with_a_patch_file_is_rejected(tmp_path):
    files = write_owner_files(tmp_path, [boundary(OWNER_A, (8.0, 10.0), 4.5, 3.0)])
    # The patch file alone is fine.
    four_component_world(tmp_path, outer_files=files)
    with pytest.raises(ValueError):
        four_component_world(
            tmp_path, outer_files=files, winding_pack=two_conductor_pack("reversed")
        )


def test_pack_naming_an_unknown_conductor_is_rejected():
    pack = two_conductor_pack("reversed")
    pack["conductors"] = ["CONDUCTOR_A", "CONDUCTOR_B", "CONDUCTOR_Z"]
    with pytest.raises(ValueError):
        two_conductor_world(temperature_fields("hot spot"), winding_pack=pack)


def test_pack_with_an_ambiguous_contact_component_is_rejected(tmp_path):
    """Z_JACKET is a prefix of both jackets of each conductor."""
    pack = two_conductor_pack("reversed")
    pack["contact_component"] = "Z_JACKET"
    with pytest.raises(ValueError):
        four_component_world(tmp_path, winding_pack=pack)


def test_pack_with_an_unknown_contact_component_is_rejected():
    pack = two_conductor_pack("reversed")
    pack["contact_component"] = "Z_JACKET3"
    with pytest.raises(ValueError):
        two_conductor_world(temperature_fields("hot spot"), winding_pack=pack)


def test_invalid_pack_is_rejected_by_the_wiring():
    pack = two_conductor_pack("reversed")
    pack["layer_winding"] = "spiral"
    with pytest.raises(ValueError, match="winding_pack"):
        two_conductor_world(temperature_fields("hot spot"), winding_pack=pack)


def test_pack_leaves_other_conductors_alone(tmp_path):
    """A pack of CONDUCTOR_A only: CONDUCTOR_B keeps its patch file."""
    fields = temperature_fields("hot spot")
    files = write_owner_files(tmp_path, [boundary(OWNER_B, (0.0, 13.0), 4.5, 3.0)])
    pack = two_conductor_pack("reversed")
    pack["conductors"] = ["CONDUCTOR_A"]
    del pack["contacts"]
    world = two_conductor_world(
        fields, files=files, winding_pack=pack, directory=tmp_path
    )
    assert len(world[2].pairs) == 2 + 2  # turn and layer contacts of A
    assert len(world[0][OWNER_B].transverse_patches) == 1
    power = evaluate(*world)
    reference = evaluate(
        *two_conductor_world(fields, files=files, directory=tmp_path)
    )
    assert np.any(power[OWNER_A] != 0.0)
    assert np.all(reference[OWNER_A] == 0.0)
    assert np.allclose(power[OWNER_B], reference[OWNER_B], rtol=1.0e-12, atol=0.0)
    assert np.any(power[OWNER_B] != 0.0)


def test_without_winding_pack_the_wiring_is_unchanged(tmp_path):
    fields = temperature_fields("hot spot")
    files = write_owner_files(tmp_path, hand_written_contacts("reversed"))
    default = two_conductor_world(fields, files=files, directory=tmp_path)
    explicit_none = two_conductor_world(
        fields, files=files, winding_pack=None, directory=tmp_path
    )
    assert len(explicit_none[2].pairs) == len(default[2].pairs)
    power_default = evaluate(*default)
    power_none = evaluate(*explicit_none)
    for owner in (OWNER_A, OWNER_B):
        np.testing.assert_array_equal(power_none[owner], power_default[owner])


def test_without_winding_pack_and_files_the_power_is_zero():
    world = two_conductor_world(temperature_fields("hot spot"), winding_pack=None)
    assert not world[2]
    power = evaluate(*world)
    assert all(np.all(values == 0.0) for values in power.values())


# --------------------------------------------------------------------------
# W7-X at the pair level: patch files against the winding pack
# --------------------------------------------------------------------------

W7X_NUMBER_OF_NODES = 181


def w7x_world(lengths, winding_pack="old route"):
    """Six single-jacket conductors with the real lengths and a coarse
    mesh; the old route reads the patch files of the reference model."""
    specifications = {}
    for number, conductor in enumerate(W7X_CONDUCTORS, start=1):
        x = np.linspace(0.0, lengths[conductor], W7X_NUMBER_OF_NODES)
        temperature = (
            6.0
            + 30.0 * np.exp(-((x - 60.0 - 5.0 * number) / 12.0) ** 2)
            + 0.02 * number * x
        )
        file_name = f"transverse_{conductor}.csv" if winding_pack == "old route" else ""
        specifications[conductor] = (
            lengths[conductor], {f"Z_JACKET2_D{number}": (temperature, file_name)}
        )
    return make_world(
        specifications, winding_pack=winding_pack, directory=W7X_REFERENCE_MODEL
    )


@requires_w7x_reference_model
def test_w7x_winding_pack_gives_the_power_of_the_patch_files():
    lengths, _ = read_w7x_decks("wp_model_no_induced_losses")
    old_world = w7x_world(lengths)
    new_world = w7x_world(lengths, winding_pack=w7x_mapping())
    assert len(old_world[2].pairs) == len(new_world[2].pairs) == 6 * 25 + 5 * 9
    old_power = evaluate(*old_world)
    new_power = evaluate(*new_world)
    # The files round the positions to 1e-6 m and the shape factor to 1e-6.
    assert_same_power(new_power, old_power, relative_tolerance=1.0e-5)
    scale = max(np.max(np.abs(power)) for power in new_power.values())
    assert scale > 1.0
    exchanged = sum(
        integrated_power(np.abs(new_power[key]), conductor.mesh.node_coordinates)
        for key, conductor in zip(new_power, new_world[1].values())
    )
    assert abs(new_world[2].net_power()) < 1.0e-10 * exchanged


# --------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------

def read_back(paths: dict) -> dict:
    reader = make_reader("/nonexistent")  # the paths are absolute
    return {
        owner: reader.transverse_coupling_rows(str(path))
        for owner, path in paths.items()
    }


def test_writer_round_trip(tmp_path):
    mapping = small_pack(
        ("C1", "C2", "C3"),
        insulation=insulation(
            turn=0.5e-3,
            layer={"thickness": 1.0e-3, "material": "ss"},
            conductor=2.0e-3,
            multiplier=0.7,
        ),
        casing=casing(["inner", "outer", "sides"]),
        contacts=[
            {
                "a": {"conductor": "C1", "turn": 1},
                "b": {"conductor": "C3", "interval": [15.0, 10.0]},
                "thickness": 1.0e-3,
            }
        ],
    )
    # Turn lengths without a short decimal representation.
    rows = generate(mapping, {"C1": 144.5, "C2": 10.0 / 3.0, "C3": 15.0})
    paths = write_transverse_coupling_files(rows, tmp_path)
    assert set(paths) == set(rows)
    for (conductor, component), path in paths.items():
        assert isinstance(path, Path)
        assert path.name == f"transverse_{conductor}_{component}.csv"
        assert path.parent.resolve() == tmp_path.resolve()
        assert path.is_file()
    assert_same_rows_by_owner(
        read_back(paths), rows, position_tolerance=1.0e-6, relative_tolerance=1.0e-6
    )


def test_writer_accepts_a_directory_given_as_string(tmp_path):
    rows = generate(
        small_pack(insulation=insulation(layer=THICKNESS)), {"C1": 12.0}
    )
    paths = write_transverse_coupling_files(rows, str(tmp_path))
    assert (tmp_path / "transverse_C1_JACKET_1.csv").is_file()
    assert_same_rows_by_owner(
        read_back(paths), rows, position_tolerance=1.0e-6, relative_tolerance=1.0e-6
    )


def test_written_files_drive_the_same_exchange(tmp_path):
    """Rows written to files and read back by the components (old route)
    give the power of the pack they were generated from."""
    fields = temperature_fields("hot spot")
    mapping = two_conductor_pack("reversed")
    pack = parse_winding_pack(mapping)
    components = resolve_contact_components(
        pack, {"CONDUCTOR_A": [OWNER_A[1]], "CONDUCTOR_B": [OWNER_B[1]]}
    )
    rows = winding_pack_rows(
        pack, {"CONDUCTOR_A": LENGTH_A, "CONDUCTOR_B": LENGTH_B}, components
    )
    paths = write_transverse_coupling_files(rows, tmp_path)
    files = {owner: path.name for owner, path in paths.items()}
    from_files = evaluate(
        *two_conductor_world(fields, files=files, directory=tmp_path)
    )
    from_pack = evaluate(*two_conductor_world(fields, winding_pack=mapping))
    assert_same_power(from_files, from_pack, relative_tolerance=1.0e-5)


@requires_w7x_reference_model
def test_writer_reproduces_the_w7x_patch_files(tmp_path):
    generated = generate_w7x_rows("wp_model_no_induced_losses", 1.0)
    paths = write_transverse_coupling_files(generated, tmp_path)
    assert sorted(path.name for path in paths.values()) == [
        f"transverse_CONDUCTOR_{number}00_Z_JACKET2_D{number}.csv"
        for number in range(1, 7)
    ]
    assert_same_rows_by_owner(
        read_back(paths),
        read_w7x_patch_files("wp_model_no_induced_losses"),
        position_tolerance=2.0e-6,
        relative_tolerance=2.0e-6,
    )


# --------------------------------------------------------------------------
# Input sources
# --------------------------------------------------------------------------

def make_case_1_directory(tmp_path, input_format: str, winding_pack=None) -> Path:
    model_directory = tmp_path / f"model_{input_format}"
    model_directory.mkdir()
    copy_input_files(CASE_1_INPUT_DIRECTORY, model_directory, input_format)
    if winding_pack is not None:
        simulation_file = model_directory / "simulation.yaml"
        document = yaml.safe_load(simulation_file.read_text())
        document["winding_pack"] = winding_pack
        simulation_file.write_text(yaml.safe_dump(document, sort_keys=False))
    return model_directory


CASE_1_WINDING_PACK = {
    "conductors": ["CONDUCTOR_1"],
    "layers_per_conductor": 2,
    "turns_per_layer": 3,
    "contact_component": "Z_JACKET_1",
    "insulation": {
        "material": "ge",
        "contact_width": 16.0e-3,
        "turn_to_turn": {"thickness": 0.6e-3},
        "layer_to_layer": {"thickness": 0.6e-3},
    },
}


def test_yaml_sources_return_the_raw_winding_pack_mapping(tmp_path):
    directory = make_case_1_directory(tmp_path, "yaml", CASE_1_WINDING_PACK)
    registry = yaml_input_registry.get_registry(directory)
    assert registry.winding_pack() == CASE_1_WINDING_PACK
    assert YamlInputSource(registry).winding_pack() == CASE_1_WINDING_PACK
    # The raw mapping is what the parser takes.
    parse_winding_pack(registry.winding_pack())


def test_yaml_sources_return_none_without_winding_pack(tmp_path):
    directory = make_case_1_directory(tmp_path, "yaml")
    registry = yaml_input_registry.get_registry(directory)
    assert registry.winding_pack() is None
    assert YamlInputSource(registry).winding_pack() is None


def test_excel_source_has_no_winding_pack(tmp_path):
    directory = make_case_1_directory(tmp_path, "excel")
    assert ExcelInputSource(directory).winding_pack() is None
