"""Writer of transverse insulation-coupling patch files.

Writes transverse coupling rows (ports.external_inputs.TransverseCouplingRow,
e.g. those generated from a ``winding_pack`` section by
components.solid.winding_pack) in the CSV format that
adapters.input.external_inputs.FileExternalInputReader.transverse_coupling_rows
reads, so that generated contacts can be inspected, plotted or used as a
``transverse_coupling_file``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

_HEADER = (
    "# x_low [m], x_high [m], partner_conductor, partner_component, "
    "partner_x_start [m], partner_x_end [m], then either\n"
    "#   shape factor [-], insulation material\n"
    "# or\n"
    "#   conductance [W/(m K)], temperature_exponent [-], "
    "reference_temperature [K], saturation_temperature [K]\n"
)


def _format_row(row) -> str:
    """One CSV line; positions with six decimals (1e-6 m, the matching
    tolerance of reciprocal rows), the conductance law with full precision."""
    entries = [
        f"{row.x_low:.6f}",
        f"{row.x_high:.6f}",
        row.partner_conductor,
        row.partner_component,
        f"{row.partner_x_start:.6f}",
        f"{row.partner_x_end:.6f}",
        repr(float(row.conductance)),
    ]
    if row.material:
        entries.append(row.material)
    else:
        entries.extend(
            [
                repr(float(row.temperature_exponent)),
                repr(float(row.reference_temperature)),
                "inf"
                if math.isinf(row.saturation_temperature)
                else repr(float(row.saturation_temperature)),
            ]
        )
    return ", ".join(entries)


def write_transverse_coupling_files(rows_by_owner: Mapping, directory) -> dict:
    """Write one patch file per component.

    Args:
        rows_by_owner: {(conductor identifier, component identifier): rows}.
        directory: target directory (created if missing).

    Returns:
        {(conductor identifier, component identifier): pathlib.Path} of the
        files ``transverse_<conductor>_<component>.csv``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for (conductor, component), rows in rows_by_owner.items():
        path = directory / f"transverse_{conductor}_{component}.csv"
        path.write_text(_HEADER + "".join(_format_row(row) + "\n" for row in rows))
        paths[(conductor, component)] = path
    return paths
