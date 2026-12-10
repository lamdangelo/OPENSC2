"""Winding-pack description of the transverse insulation contacts.

Instead of listing every insulation contact by hand in patch files
(``transverse_coupling_file``, ports.external_inputs.TransverseCouplingRow),
a deck may describe the winding once (top-level ``winding_pack:`` section of
simulation.yaml); this module generates the patch rows from it. The rows are
the same objects the patch files are read into, so the exchange itself
(components.solid.transverse_coupling) is unchanged.

Model and assumptions:

* The conductors are listed in stacking order. Every conductor of length L
  is wound as ``layers_per_conductor`` layers of ``turns_per_layer`` turns
  and is split into N = layers * turns turn segments of equal length L / N;
  segment j (0-based) is [j L / N, (j + 1) L / N], and layer l (0-based)
  holds the segments l T ... l T + T - 1 (T = turns per layer).
* The i-th segment of layer l sits at the stack position p = i if the layer
  is wound in the direction of the first one, p = T - 1 - i if it is wound
  back over it. ``layer_winding: reversed`` (default) alternates the
  direction from layer to layer (a double layer / double pancake wound from
  one conductor length); ``aligned`` keeps p = i in every layer.
* Contacts: turn to turn (segments j and j + 1 of one layer), layer to layer
  (segments of consecutive layers of a conductor at equal stack position)
  and conductor to conductor (last layer of one conductor against the first
  layer of the next, at equal stack position). All turns are traversed in
  the same contour direction, so equal fractions of two turns face each
  other (increasing partner interval).
* The insulation of a contact is a slab of width ``contact_width`` and
  thickness ``thickness``: its shape factor is contact_width / thickness
  (-), times the ``multiplier`` of the insulation section, and the
  conductivity follows the correlation of ``material`` (material law of the
  rows).
* Optional casing: a fixed-temperature reservoir (BOUNDARY rows) behind the
  ``inner`` face (the whole first layer of the first conductor), the
  ``outer`` face (the whole last layer of the last conductor) and the
  ``sides`` (the turns at the stack positions 0 and T - 1 of every layer).
* Optional explicit contacts between two turns or intervals, for anything
  the regular pattern does not cover.

Turns of unequal length within a conductor are not described.

The casing sink is nodal, unlike the contacts between components (which are
integrated over the overlap of the two meshes): every node inside a BOUNDARY
interval carries its full lumped node length, so a sink acts over up to one
element more than its interval, and a node shared by two adjacent side turns
(at the turn-around between two layers of a ``reversed`` winding) carries
both. The error is of first order in the element size. Interval ends are
matched to the mesh nodes within the position tolerance of
components.solid.transverse_coupling.

Keys of the section (required unless marked optional)::

    conductors              list of conductor identifiers, stacking order
    layers_per_conductor    integer >= 1
    turns_per_layer         integer >= 1
    layer_winding           optional: reversed (default) | aligned
    contact_component       component identifier, or unique identifier
                            prefix, of the component of every conductor
                            that carries the contacts; or a mapping
                            {conductor identifier: component identifier}
    insulation              optional mapping
      material              optional default material name (e.g. ge)
      contact_width         optional default contact width (m)
      multiplier            optional factor on the shape factor (-), 1.0
      turn_to_turn          optional mapping, see below
      layer_to_layer        optional mapping, see below
      conductor_to_conductor optional mapping, see below
    casing                  optional mapping
      temperature           reservoir temperature (K)
      faces                 list out of inner, outer, sides
      thickness             insulation thickness (m)
      contact_width, material  optional, default to the insulation values
    contacts                optional list of mappings
      a, b                  the two sides: {conductor, turn} with the
                            1-based turn number along the conductor, or
                            {conductor, interval: [x_start, x_end]} (m);
                            a decreasing interval on side b reverses the
                            orientation
      thickness             insulation thickness (m)
      contact_width, material  optional, default to the insulation values

A contact type (turn_to_turn, layer_to_layer, conductor_to_conductor) is a
mapping with ``thickness`` (m) and optionally its own ``contact_width`` (m)
and ``material``; a type that is left out generates no contacts. The
``multiplier`` applies to the three contact types and to ``contacts``, not
to the casing.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from opensc2.components.solid.transverse_coupling import (
    POSITION_TOLERANCE,
    conductivity_integral,
)
from opensc2.ports.external_inputs import TransverseCouplingRow

LAYER_WINDINGS = ("reversed", "aligned")
CASING_FACES = ("inner", "outer", "sides")
CONTACT_TYPES = ("turn_to_turn", "layer_to_layer", "conductor_to_conductor")

_TOP_LEVEL_KEYS = {
    "conductors",
    "layers_per_conductor",
    "turns_per_layer",
    "layer_winding",
    "contact_component",
    "insulation",
    "casing",
    "contacts",
}
_INSULATION_KEYS = {"material", "contact_width", "multiplier", *CONTACT_TYPES}
_LAW_KEYS = {"thickness", "contact_width", "material"}
_CASING_KEYS = {"temperature", "faces", *_LAW_KEYS}
_CONTACT_KEYS = {"a", "b", *_LAW_KEYS}
_SIDE_KEYS = {"conductor", "turn", "interval"}


@dataclass(frozen=True)
class ContactLaw:
    """Insulation of a contact: shape factor (-) and material name."""

    shape_factor: float
    material: str


@dataclass(frozen=True)
class ContactSide:
    """One side of an explicit contact: either the 1-based ``turn`` number
    along the conductor or the ``interval`` (x_start, x_end) in m."""

    conductor: str
    turn: Optional[int] = None
    interval: Optional[tuple] = None


@dataclass(frozen=True)
class ExplicitContact:
    """One entry of ``contacts``: the two sides and the insulation."""

    side_a: ContactSide
    side_b: ContactSide
    law: ContactLaw


@dataclass(frozen=True)
class Casing:
    """Fixed-temperature reservoir (temperature in K) behind ``faces``."""

    temperature: float
    faces: tuple
    law: ContactLaw


@dataclass(frozen=True)
class WindingPack:
    """Validated ``winding_pack`` section (see the module docstring).

    ``contact_component`` is either a string (exact component identifier,
    else unique identifier prefix, in every conductor) or a mapping
    {conductor identifier: component identifier}. A contact type that is
    None generates no contacts."""

    conductors: tuple
    layers_per_conductor: int
    turns_per_layer: int
    layer_winding: str
    contact_component: object
    turn_to_turn: Optional[ContactLaw] = None
    layer_to_layer: Optional[ContactLaw] = None
    conductor_to_conductor: Optional[ContactLaw] = None
    casing: Optional[Casing] = None
    contacts: tuple = ()

    @property
    def turns_per_conductor(self) -> int:
        return self.layers_per_conductor * self.turns_per_layer


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _fail(message: str):
    raise ValueError(f"winding_pack: {message}")


def _section(value, where: str, allowed: set, required: Sequence = ()) -> Mapping:
    """``value`` as a mapping with string keys out of ``allowed``."""
    if not isinstance(value, Mapping):
        _fail(f"{where} must be a mapping, got {value!r}")
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        _fail(
            f"unknown key(s) {', '.join(unknown)} in {where}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )
    missing = [key for key in required if key not in value]
    if missing:
        _fail(f"{where} lacks the required key(s) {', '.join(missing)}")
    return value


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _positive_number(value, where: str) -> float:
    if not _is_number(value) or value <= 0:
        hint = ""
        if isinstance(value, str):
            # YAML reads 1e-3 as a string; a float needs the decimal point.
            hint = " (a string; write floats with a decimal point, e.g. 1.0e-3)"
        _fail(f"{where} must be a positive number, got {value!r}{hint}")
    return float(value)


def _positive_integer(value, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        _fail(f"{where} must be an integer >= 1, got {value!r}")
    return value


def _material(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{where} must be a material name, got {value!r}")
    try:
        conductivity_integral(value)
    except ValueError as error:
        _fail(f"{where}: {error}")
    return value


def _contact_law(
    section, where: str, defaults: Mapping, multiplier: float
) -> ContactLaw:
    """Shape factor multiplier * contact_width / thickness (-) and material
    of a section with the keys of ``_LAW_KEYS``; contact width and material
    fall back to the insulation-level ``defaults``."""
    thickness = _positive_number(section.get("thickness"), f"thickness of {where}")
    values = {}
    for key, convert in (("contact_width", _positive_number), ("material", _material)):
        if key in section:
            values[key] = convert(section[key], f"{key} of {where}")
        elif key in defaults:
            values[key] = defaults[key]
        else:
            _fail(f"{where} has no {key} (neither its own nor in insulation)")
    shape_factor = multiplier * values["contact_width"] / thickness
    if not math.isfinite(shape_factor):
        _fail(f"the shape factor of {where} is not finite")
    return ContactLaw(shape_factor=shape_factor, material=values["material"])


def _conductors(value) -> tuple:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or not all(isinstance(entry, str) and entry for entry in value)
    ):
        _fail(f"conductors must be a non-empty list of identifiers, got {value!r}")
    if len(set(value)) != len(value):
        _fail(f"conductors lists a conductor more than once: {value!r}")
    return tuple(value)


def _contact_component(value, conductors: tuple):
    if isinstance(value, str) and value:
        return value
    if isinstance(value, Mapping):
        unknown = sorted(str(key) for key in value if key not in conductors)
        if unknown:
            _fail(
                "contact_component names conductor(s) outside the pack: "
                + ", ".join(unknown)
            )
        missing = [conductor for conductor in conductors if conductor not in value]
        if missing:
            _fail(f"contact_component lacks the conductor(s) {', '.join(missing)}")
        if not all(isinstance(entry, str) and entry for entry in value.values()):
            _fail("contact_component must map conductors to component identifiers")
        return dict(value)
    _fail(
        "contact_component must be a component identifier (or prefix) or a "
        f"mapping conductor -> component identifier, got {value!r}"
    )


def _casing(value, defaults: Mapping) -> Casing:
    section = _section(
        value, "casing", _CASING_KEYS, ("temperature", "thickness", "faces")
    )
    faces = section["faces"]
    if not isinstance(faces, (list, tuple)) or not faces:
        _fail(f"faces of casing must be a non-empty list, got {faces!r}")
    for face in faces:
        if face not in CASING_FACES:
            _fail(
                f"unknown casing face {face!r}; allowed: {', '.join(CASING_FACES)}"
            )
    if len(set(faces)) != len(faces):
        _fail(f"faces of casing lists a face more than once: {faces!r}")
    return Casing(
        temperature=_positive_number(section["temperature"], "temperature of casing"),
        faces=tuple(faces),
        # The multiplier scales the winding insulation, not the ground
        # insulation toward the casing.
        law=_contact_law(section, "casing", defaults, 1.0),
    )


def _contact_side(
    value, where: str, pack: WindingPack, increasing: bool
) -> ContactSide:
    section = _section(value, where, _SIDE_KEYS, ("conductor",))
    conductor = section["conductor"]
    if conductor not in pack.conductors:
        _fail(f"{where} names the conductor {conductor!r}, which is not in the pack")
    if ("turn" in section) == ("interval" in section):
        _fail(f"{where} needs exactly one of turn and interval")
    if "turn" in section:
        turn = section["turn"]
        if (
            not isinstance(turn, int)
            or isinstance(turn, bool)
            or not 1 <= turn <= pack.turns_per_conductor
        ):
            _fail(
                f"turn of {where} must be an integer in "
                f"1 ... {pack.turns_per_conductor}, got {turn!r}"
            )
        return ContactSide(conductor=conductor, turn=turn)
    interval = section["interval"]
    if (
        not isinstance(interval, (list, tuple))
        or len(interval) != 2
        or not all(_is_number(end) for end in interval)
    ):
        _fail(f"interval of {where} must be [x_start, x_end] in m, got {interval!r}")
    start, end = (float(end) for end in interval)
    if start == end:
        _fail(f"interval of {where} is empty: {interval!r}")
    if increasing and start > end:
        _fail(
            f"interval of {where} must be increasing (a reversed orientation "
            f"is given by a decreasing interval on side b), got {interval!r}"
        )
    return ContactSide(conductor=conductor, interval=(start, end))


def _explicit_contacts(value, pack: WindingPack, defaults, multiplier) -> tuple:
    if not isinstance(value, (list, tuple)):
        _fail(f"contacts must be a list, got {value!r}")
    contacts = []
    for number, entry in enumerate(value, start=1):
        where = f"contacts entry {number}"
        section = _section(entry, where, _CONTACT_KEYS, ("a", "b", "thickness"))
        contacts.append(
            ExplicitContact(
                side_a=_contact_side(section["a"], f"side a of {where}", pack, True),
                side_b=_contact_side(section["b"], f"side b of {where}", pack, False),
                law=_contact_law(section, where, defaults, multiplier),
            )
        )
    return tuple(contacts)


def parse_winding_pack(mapping) -> WindingPack:
    """Validate the raw ``winding_pack`` mapping of a deck.

    Args:
        mapping: the section as read from simulation.yaml (not modified).

    Returns:
        the validated :class:`WindingPack`.

    Raises:
        ValueError: for a missing or unknown key, a value of the wrong type
            or sign, a contact without material or contact width, or an
            inconsistent explicit contact. The message starts with
            ``winding_pack:``.
    """
    section = _section(
        mapping,
        "the winding_pack section",
        _TOP_LEVEL_KEYS,
        ("conductors", "layers_per_conductor", "turns_per_layer", "contact_component"),
    )
    conductors = _conductors(section["conductors"])
    layer_winding = section.get("layer_winding", "reversed")
    if layer_winding not in LAYER_WINDINGS:
        _fail(
            f"unknown layer_winding {layer_winding!r}; "
            f"allowed: {', '.join(LAYER_WINDINGS)}"
        )

    insulation = _section(
        section.get("insulation", {}), "insulation", _INSULATION_KEYS
    )
    defaults = {}
    if "material" in insulation:
        defaults["material"] = _material(
            insulation["material"], "material of insulation"
        )
    if "contact_width" in insulation:
        defaults["contact_width"] = _positive_number(
            insulation["contact_width"], "contact_width of insulation"
        )
    multiplier = _positive_number(
        insulation.get("multiplier", 1.0), "multiplier of insulation"
    )
    laws = {
        contact_type: _contact_law(
            _section(insulation[contact_type], contact_type, _LAW_KEYS, ("thickness",)),
            contact_type,
            defaults,
            multiplier,
        )
        for contact_type in CONTACT_TYPES
        if contact_type in insulation
    }

    pack = WindingPack(
        conductors=conductors,
        layers_per_conductor=_positive_integer(
            section["layers_per_conductor"], "layers_per_conductor"
        ),
        turns_per_layer=_positive_integer(
            section["turns_per_layer"], "turns_per_layer"
        ),
        layer_winding=layer_winding,
        contact_component=_contact_component(section["contact_component"], conductors),
        casing=_casing(section["casing"], defaults) if "casing" in section else None,
        **laws,
    )
    if "contacts" not in section:
        return pack
    contacts = _explicit_contacts(section["contacts"], pack, defaults, multiplier)
    return dataclasses.replace(pack, contacts=contacts)


# --------------------------------------------------------------------------
# Contact components
# --------------------------------------------------------------------------


def resolve_contact_components(
    winding_pack: WindingPack, component_identifiers: Mapping
) -> dict:
    """The component of every conductor of the pack that carries the
    contacts.

    Args:
        winding_pack: the parsed pack.
        component_identifiers: {conductor identifier: identifiers of its
            solid components}. Conductors outside the pack are ignored.

    Returns:
        {conductor identifier: component identifier} over the conductors of
        the pack.

    Raises:
        ValueError: if a conductor of the pack is missing, if the
            ``contact_component`` string is neither an identifier nor the
            prefix of exactly one identifier of a conductor, or if the
            mapping form names a component that does not exist.
    """
    requested = winding_pack.contact_component
    resolved = {}
    for conductor in winding_pack.conductors:
        if conductor not in component_identifiers:
            _fail(f"the simulation has no conductor {conductor!r}")
        identifiers = list(component_identifiers[conductor])
        if isinstance(requested, Mapping):
            if conductor not in requested:
                _fail(f"contact_component lacks the conductor {conductor!r}")
            if requested[conductor] not in identifiers:
                _fail(
                    f"conductor {conductor!r} has no solid component "
                    f"{requested[conductor]!r} (contact_component)"
                )
            resolved[conductor] = requested[conductor]
            continue
        if requested in identifiers:
            resolved[conductor] = requested
            continue
        matches = [name for name in identifiers if name.startswith(requested)]
        if len(matches) != 1:
            _fail(
                f"contact_component {requested!r} matches "
                f"{'no' if not matches else 'more than one'} solid component of "
                f"conductor {conductor!r} ({', '.join(matches or identifiers)})"
            )
        resolved[conductor] = matches[0]
    return resolved


# --------------------------------------------------------------------------
# Row generation
# --------------------------------------------------------------------------


def _segment_index(pack: WindingPack, layer: int, position: int) -> int:
    """Segment (0-based, along the conductor) at stack ``position`` of
    ``layer``."""
    turns = pack.turns_per_layer
    wound_back = pack.layer_winding == "reversed" and layer % 2 == 1
    return layer * turns + (turns - 1 - position if wound_back else position)


def _segment(pack: WindingPack, length: float, index: int) -> tuple:
    """x-interval (m) of turn segment ``index`` of a conductor of ``length``."""
    turns = pack.turns_per_conductor
    return length * index / turns, length * (index + 1) / turns


def _side_interval(pack: WindingPack, side: ContactSide, length: float) -> tuple:
    """(x_start, x_end) in m of one side of an explicit contact."""
    if side.turn is not None:
        return _segment(pack, length, side.turn - 1)
    if (
        min(side.interval) < -POSITION_TOLERANCE
        or max(side.interval) > length + POSITION_TOLERANCE
    ):
        _fail(
            f"the interval {list(side.interval)} of an explicit contact lies "
            f"outside conductor {side.conductor!r} (length {length} m)"
        )
    return side.interval


def winding_pack_rows(
    winding_pack: WindingPack, conductor_lengths: Mapping, contact_components: Mapping
) -> dict:
    """Generate the transverse coupling rows of a winding pack.

    Args:
        winding_pack: the parsed pack.
        conductor_lengths: {conductor identifier: length (m)}.
        contact_components: {conductor identifier: component identifier},
            see :func:`resolve_contact_components`.

    Returns:
        {(conductor identifier, component identifier): tuple of
        TransverseCouplingRow} with one key per conductor of the pack. As in
        a patch file, every contact between components appears from both
        sides (reciprocal rows); casing rows are BOUNDARY rows.

    Raises:
        ValueError: if a conductor of the pack has no (positive) length or
            no contact component, or an explicit interval lies outside its
            conductor.
    """
    pack = winding_pack
    owners = {}
    lengths = {}
    for conductor in pack.conductors:
        if conductor not in contact_components:
            _fail(f"no contact component for conductor {conductor!r}")
        length = conductor_lengths.get(conductor)
        try:
            length = float(length)
        except (TypeError, ValueError):
            length = math.nan
        if not math.isfinite(length) or length <= 0:
            _fail(
                f"no positive length (m) for conductor {conductor!r}: "
                f"{conductor_lengths.get(conductor)!r}"
            )
        owners[conductor] = (conductor, contact_components[conductor])
        lengths[conductor] = length
    rows = {owner: [] for owner in owners.values()}

    listed = set()

    def contact_key(conductor_a, interval_a, conductor_b, interval_b) -> frozenset:
        """Identity of a contact, whichever side it is listed from; interval
        ends are compared within the position tolerance."""
        return frozenset(
            (conductor, *(round(end / POSITION_TOLERANCE) for end in sorted(interval)))
            for conductor, interval in (
                (conductor_a, interval_a),
                (conductor_b, interval_b),
            )
        )

    def add_contact(conductor_a, interval_a, conductor_b, interval_b, law):
        """One contact, listed from both sides. ``interval_a`` increases; a
        decreasing ``interval_b`` reverses the orientation."""
        description = (
            f"{conductor_a} {list(interval_a)} <-> {conductor_b} {list(interval_b)}"
        )
        if conductor_a == conductor_b and (
            min(interval_a[1], max(interval_b)) - max(interval_a[0], min(interval_b))
            > POSITION_TOLERANCE
        ):
            _fail(f"the two sides of the contact {description} overlap")
        key = contact_key(conductor_a, interval_a, conductor_b, interval_b)
        if key in listed:
            _fail(f"the contact {description} is defined more than once")
        listed.add(key)
        owner_a, owner_b = owners[conductor_a], owners[conductor_b]
        rows[owner_a].append(
            TransverseCouplingRow(
                *interval_a, *owner_b, *interval_b, law.shape_factor,
                material=law.material,
            )
        )
        reversed_orientation = interval_b[0] > interval_b[1]
        rows[owner_b].append(
            TransverseCouplingRow(
                min(interval_b), max(interval_b), *owner_a,
                *(interval_a[::-1] if reversed_orientation else interval_a),
                law.shape_factor, material=law.material,
            )
        )

    def segment_of(conductor, index):
        """x-interval (m) of turn segment ``index`` of ``conductor``."""
        return _segment(pack, lengths[conductor], index)

    def segment(conductor, layer, position):
        return segment_of(conductor, _segment_index(pack, layer, position))

    layers = range(pack.layers_per_conductor)
    positions = range(pack.turns_per_layer)
    for conductor in pack.conductors:
        if pack.turn_to_turn is not None:
            for layer in layers:
                first = layer * pack.turns_per_layer
                for index in range(first, first + pack.turns_per_layer - 1):
                    add_contact(
                        conductor, segment_of(conductor, index),
                        conductor, segment_of(conductor, index + 1),
                        pack.turn_to_turn,
                    )
        if pack.layer_to_layer is not None:
            for layer in layers[:-1]:
                for position in positions:
                    add_contact(
                        conductor, segment(conductor, layer, position),
                        conductor, segment(conductor, layer + 1, position),
                        pack.layer_to_layer,
                    )
    if pack.conductor_to_conductor is not None:
        for conductor, neighbour in zip(pack.conductors, pack.conductors[1:]):
            for position in positions:
                add_contact(
                    conductor, segment(conductor, layers[-1], position),
                    neighbour, segment(neighbour, 0, position),
                    pack.conductor_to_conductor,
                )
    for contact in pack.contacts:
        add_contact(
            contact.side_a.conductor,
            _side_interval(pack, contact.side_a, lengths[contact.side_a.conductor]),
            contact.side_b.conductor,
            _side_interval(pack, contact.side_b, lengths[contact.side_b.conductor]),
            contact.law,
        )

    if pack.casing is not None:
        casing = pack.casing

        def add_sink(conductor, x_low, x_high):
            rows[owners[conductor]].append(
                TransverseCouplingRow(
                    x_low, x_high, "BOUNDARY", repr(casing.temperature), 0.0, 0.0,
                    casing.law.shape_factor, material=casing.law.material,
                )
            )

        def layer_extent(conductor, layer):
            first = layer * pack.turns_per_layer
            return (
                segment_of(conductor, first)[0],
                segment_of(conductor, first + pack.turns_per_layer - 1)[1],
            )

        if "inner" in casing.faces:
            add_sink(pack.conductors[0], *layer_extent(pack.conductors[0], 0))
        if "outer" in casing.faces:
            last = pack.conductors[-1]
            add_sink(last, *layer_extent(last, layers[-1]))
        if "sides" in casing.faces:
            for conductor in pack.conductors:
                for layer in layers:
                    for position in sorted({0, pack.turns_per_layer - 1}):
                        add_sink(conductor, *segment(conductor, layer, position))
    return {owner: tuple(owner_rows) for owner, owner_rows in rows.items()}
