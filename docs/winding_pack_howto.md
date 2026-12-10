# How to define the winding pack and the transverse heat transfer

In a wound coil, turns that are far apart along the conductor lie next to
each other in the winding pack and exchange heat through the insulation. The
1D model of a conductor cannot see this, so the contacts have to be declared.
This guide shows how to do that with the `winding_pack` section of
`simulation.yaml`, from which OPENSC² generates the contacts itself.

The older way, one hand-written patch file per conductor
(`transverse_coupling_file`), still works and is described at the
[end](#alternative-patch-files).

## Quick start

Add one section to `simulation.yaml`. This is the W7-X non-planar coil: six
double layers, each wound from one conductor length as 2 layers of 9 turns.

```yaml
winding_pack:
  conductors:                 # stacking order through the pack
  - CONDUCTOR_100
  - CONDUCTOR_200
  - CONDUCTOR_300
  - CONDUCTOR_400
  - CONDUCTOR_500
  - CONDUCTOR_600
  layers_per_conductor: 2
  turns_per_layer: 9
  layer_winding: reversed     # second layer wound back over the first
  contact_component: Z_JACKET2
  insulation:
    material: ge              # glass-epoxy
    contact_width: 16.0e-3    # m
    turn_to_turn:
      thickness: 0.6e-3       # m
    layer_to_layer:
      thickness: 0.6e-3
    conductor_to_conductor:
      thickness: 0.6e-3
```

Nothing else is needed. Do not set `transverse_coupling_file` on the
components named by `contact_component`.

For this deck the section generates 195 contacts: 16 turn-to-turn and 9
layer-to-layer contacts in each of the six conductors, and 9 contacts
between each pair of neighbouring conductors.

## How the winding is described

### Conductors, layers and turns

- `conductors` lists the conductors in the order in which they are stacked
  in the pack. Only neighbours in this list touch each other.
- Every conductor is wound as `layers_per_conductor` layers of
  `turns_per_layer` turns.
- A conductor of length L is cut into N = layers × turns **equal** turn
  segments. Turn 1 is `[0, L/N]`, turn 2 is `[L/N, 2L/N]`, and so on along
  the conductor. Layer 1 holds the first `turns_per_layer` turns, layer 2 the
  next ones.

Conductors may have different lengths; each is cut into its own equal turns.

### Layer winding

`layer_winding` says where the turns of consecutive layers sit:

- `reversed` (default): each layer is wound back over the previous one, as in
  a double layer or double pancake made from one conductor length. The last
  turn of a layer lies on the first turn of the next.
- `aligned`: every layer starts at the same side, so turn i of one layer lies
  on turn i of the next.

Example with 2 layers of 3 turns (turn numbers along the conductor):

```
reversed                       aligned

layer 2:   6   5   4           layer 2:   4   5   6
layer 1:   1   2   3           layer 1:   1   2   3
```

### Which contacts are generated

| Contact type | Between | In the example (`reversed`) |
|---|---|---|
| `turn_to_turn` | neighbouring turns of one layer | 1–2, 2–3, 4–5, 5–6 |
| `layer_to_layer` | turns of consecutive layers of one conductor that lie on each other | 1–6, 2–5, 3–4 |
| `conductor_to_conductor` | last layer of a conductor and first layer of the next conductor in the list, turns that lie on each other | — |

A contact type that is left out of `insulation` generates no contacts. With
one layer per conductor there are no layer contacts; with one conductor there
are no conductor contacts.

All turns are assumed to run in the same direction around the coil, so the
start of a turn faces the start of its neighbour.

### The contact component

`contact_component` names the solid component (strand or jacket) of each
conductor that carries the contacts, normally the outer insulation shell.
Heat reaches the rest of the conductor through the usual couplings inside the
conductor.

- A string is taken as the component identifier, or, if no component has
  exactly that name, as a prefix that must match exactly one solid component
  of each conductor. `Z_JACKET2` selects `Z_JACKET2_D1` in the first W7-X
  conductor, `Z_JACKET2_D2` in the second, and so on.
- A mapping gives the exact identifier per conductor:

  ```yaml
  contact_component:
    CONDUCTOR_100: Z_JACKET2_D1
    CONDUCTOR_200: Z_JACKET2_D2
  ```

## The insulation

Each contact is treated as a slab of insulation of width `contact_width` and
thickness `thickness`. Its dimensionless shape factor is

```
S = multiplier * contact_width / thickness
```

and the heat flowing from side B to side A of a contact is

```
Q = S * (L_A + L_B) / 2 * (K(T_B) - K(T_A))        [W]
```

where L_A and L_B are the lengths of the two facing intervals (m) and K(T)
is the integral of the thermal conductivity of `material` over temperature
(W/m). The temperature dependence of the insulation is therefore taken from
the material correlation of OPENSC²; no mean temperature has to be chosen.
The exchange is evaluated once per contact and applied to both sides with
opposite sign, so it conserves energy for any pair of lengths and meshes
(`docs/revised_transverse_heat_model.tex`).

Keys of `insulation`:

| Key | Meaning | Unit |
|---|---|---|
| `material` | default material for all contacts, e.g. `ge` (glass-epoxy) | – |
| `contact_width` | default width of the contact face | m |
| `multiplier` | optional factor on the shape factor of all contacts, default 1.0 | – |
| `turn_to_turn`, `layer_to_layer`, `conductor_to_conductor` | one mapping per contact type | |

Each contact type takes `thickness` (m, required) and may override
`contact_width` and `material`:

```yaml
insulation:
  material: ge
  contact_width: 16.0e-3
  turn_to_turn:
    thickness: 0.6e-3
  layer_to_layer:
    thickness: 0.6e-3
  conductor_to_conductor:
    thickness: 2.0e-3        # extra interlayer sheet
    contact_width: 18.0e-3
```

Notes:

- `thickness` is the insulation thickness the heat crosses between the two
  contact components. In the W7-X decks each contact component is the
  insulation shell of its turn, 0.6 mm thick; a contact joins the middles of
  two shells, hence two half shells, 0.6 mm.
- The material must have a thermal conductivity that depends on temperature
  only. Metals whose conductivity depends on field or RRR are rejected.
- `multiplier` is meant for sensitivity studies: `multiplier: 0.5` halves the
  conduction of every contact without touching the geometry.

## Optional: a casing heat sink

`casing` adds a reservoir at fixed temperature behind the ground insulation:

```yaml
casing:
  temperature: 6.24          # K
  thickness: 2.0e-3          # m
  faces: [inner, outer, sides]
  # contact_width and material default to the insulation values
```

| Face | Turns that touch the casing |
|---|---|
| `inner` | the whole first layer of the first conductor |
| `outer` | the whole last layer of the last conductor |
| `sides` | the first and the last turn position of every layer of every conductor |

The shape factor of the casing contact is `contact_width / thickness`; the
insulation `multiplier` does not apply to it.

Two things to know about the casing sink:

- It is applied node by node, not integrated like the contacts between
  components. Every node inside a casing interval counts with its full node
  length, so a sink acts over up to one element more than its interval, and
  a node shared by two adjacent side turns counts twice. The error shrinks
  in proportion to the element size; check it on coarse meshes.
- With one turn per layer, `sides` gives one sink per turn, although such a
  turn touches both side walls.

## Optional: explicit contacts

Contacts that the regular pattern does not cover go into `contacts`. They
are added to the generated ones.

```yaml
contacts:
- a: {conductor: CONDUCTOR_100, turn: 3}
  b: {conductor: CONDUCTOR_200, interval: [20.0, 10.0]}
  thickness: 1.0e-3
  # contact_width and material default to the insulation values
```

- Each side is either a `turn` (turn number along the conductor, starting at
  1) or an `interval: [x_start, x_end]` in m.
- A decreasing interval on side `b` means that the two sides run in opposite
  directions: the start of side `a` faces `x_start` of side `b`. The interval
  on side `a` must be increasing.
- Both conductors must be listed in `conductors`.
- The insulation `multiplier` applies to explicit contacts as well.
- A contact that repeats an existing one, or whose two sides overlap on the
  same conductor, is rejected.

## What happens in a run

- The contacts are generated when the conductors are built, using the mesh
  length of each conductor.
- As soon as any transverse coupling is present, all conductors advance with
  a common time step.
- `simulation.log` lists `transversal thermal coupling: true` for every
  conductor that carries contacts, and `casing bath (BOUNDARY sink): true`
  where a casing is attached.
- Without a `winding_pack` section and without patch files nothing changes:
  the transverse power is exactly zero.

## Checking the generated contacts

To look at what a section generates, write the contacts out in the patch-file
format (one CSV per contact component):

```python
import yaml

from opensc2.adapters.output.transverse_coupling_writer import (
    write_transverse_coupling_files,
)
from opensc2.components.solid.winding_pack import (
    parse_winding_pack,
    resolve_contact_components,
    winding_pack_rows,
)

with open("simulation.yaml") as stream:
    pack = parse_winding_pack(yaml.safe_load(stream)["winding_pack"])

# Lengths (m) and solid component identifiers, one entry for every conductor
# listed in the section (two shown here).
lengths = {"CONDUCTOR_100": 144.5, "CONDUCTOR_200": 148.5}
components = {
    "CONDUCTOR_100": ["STR_MIX1_D1", "Z_JACKET1_D1", "Z_JACKET2_D1"],
    "CONDUCTOR_200": ["STR_MIX1_D2", "Z_JACKET1_D2", "Z_JACKET2_D2"],
}

rows = winding_pack_rows(
    pack, lengths, resolve_contact_components(pack, components)
)
write_transverse_coupling_files(rows, "generated_contacts")
```

Each row of a written file is one contact seen from one side; every contact
between components therefore appears twice, once in the file of each side.

## Common errors

All input errors are reported when the simulation is built, with a message
that starts with `winding_pack:` and names the key.

| Message contains | Cause |
|---|---|
| `unknown key(s)` | a misspelt key; the message lists the allowed ones |
| `must be a positive number, got '1e-3'` | YAML reads `1e-3` as text; write floats with a decimal point: `1.0e-3` |
| `matches no solid component` / `more than one` | `contact_component` is not a component identifier and not a unique prefix in that conductor |
| `the simulation has no conductor` | a name in `conductors` is not a conductor of the deck |
| `has no material` / `has no contact_width` | neither the contact type nor `insulation` gives the value |
| `is a contact component of the winding pack and also has the transverse_coupling_file` | remove the patch file from that component, or take the conductor out of the pack |
| `the section is empty` | `winding_pack:` is present but has no content |
| `is defined more than once` / `overlap` | an explicit contact repeats a generated one or faces itself |

## Limitations

- All turns of a conductor have the same length. Windings in which the turn
  length changes from turn to turn are approximated by equal turns; for
  anything else use explicit contacts or patch files.
- One contact component per conductor.
- The casing sink is nodal (see above).

## Alternative: patch files

A solid component can instead list its contacts in a CSV file named by its
`transverse_coupling_file` operation. One row is one contact seen from that
component:

```
x_low, x_high, partner_conductor, partner_component, partner_x_start, partner_x_end, shape_factor, material
```

- `[x_low, x_high]` (m) on this component faces the partner interval from
  `partner_x_start` to `partner_x_end` (m); a decreasing partner interval
  reverses the orientation.
- Every contact must be listed from both sides, with the same shape factor
  and material, or the run stops with an error.
- Instead of `shape_factor, material`, a row may give a conductance per metre
  and a power law: `conductance [W/(m K)], temperature_exponent,
  reference_temperature [K], saturation_temperature [K]`.
- A row with the partner conductor `BOUNDARY` is a fixed-temperature sink;
  its fourth column is the reservoir temperature (K).
- Lines starting with `#` are comments.

A component uses either a patch file or the winding pack, not both. Patch
files and a winding pack can be mixed in one simulation as long as they act
on different components.
