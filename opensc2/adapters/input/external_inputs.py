"""File-backed implementation of ports.external_inputs.ExternalInputReader."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd

from opensc2.adapters.input.auxiliary_files import (
    get_from_xlsx,
    load_auxiliary_files,
    with_read_csv,
    with_read_excel,
)
from opensc2.conductor.conductor_inputs import ConductorInputFiles
from opensc2.numerics.interpolation import build_interpolator
from opensc2.ports.external_inputs import TabulatedSeries, TransverseCouplingRow

# Reader and default delimiter per file extension (formerly
# Simulation.func_open_aux / Simulation.default_vals).
_READERS = dict(dat=with_read_csv, csv=with_read_csv, tsv=with_read_csv, xlsx=with_read_excel)
_DEFAULT_DELIMITERS = dict(dat="\t", csv=";", tsv="\t", xlsx=0)

SCALING_INPUT_FILE = "scaling_input.dat"
_SCALING_INTEGER_KEYS = ("emode", "ieavside")


class FileExternalInputReader:
    def __init__(self, file_paths: ConductorInputFiles):
        self.file_paths = file_paths

    def tabulated_series(self, quantity, identifier, interpolation_kind):
        path = getattr(self.file_paths, f"external_{quantity}")
        frame, unit_flag = load_auxiliary_files(path, sheetname=identifier)
        interpolator, interpolation_flag = build_interpolator(frame, interpolation_kind)
        return TabulatedSeries(interpolator, interpolation_flag, unit_flag)

    def scaling_input(self) -> dict:
        # Looked up next to the deck first; the legacy location was the
        # current working directory, which is kept as fallback.
        candidates = [Path(self.file_paths.base_path) / SCALING_INPUT_FILE, Path(os.getcwd()) / SCALING_INPUT_FILE]
        path = next((p for p in candidates if p.exists()), candidates[-1])
        scaling = {}
        with open(path, "r") as stream:
            for line in stream:
                if line[0] == "#" or line[0] == "\n":
                    continue
                fields = line.split(" = ")
                if fields[0] in _SCALING_INTEGER_KEYS:
                    scaling[fields[0]] = int(fields[1][:-1])
                elif fields[0] == "superconducting_material":
                    scaling[fields[0]] = str(fields[1][:-1])
                else:
                    scaling[fields[0]] = float(fields[1][:-1])
        return scaling

    def read_flow_parameters(self, conductor, path, component, flag_name, *intial):
        return get_from_xlsx(conductor, path, component, flag_name, *intial)

    def user_defined_quantity(self, quantity: str, sheet_name: str):
        file_name = getattr(self.file_paths, quantity.lower())
        extension = str(file_name).split(".")[1]
        return _READERS[extension](file_name, sheet_name, _DEFAULT_DELIMITERS[extension])

    def user_defined_grid_tables(self) -> dict:
        frames = pd.read_excel(self.file_paths.external_grid, sheet_name=None)
        return {
            sheet: {str(column): frame[column].to_numpy() for column in frame.columns}
            for sheet, frame in frames.items()
        }

    def transverse_coupling_rows(self, file_name: str) -> tuple:
        """CSV without header, one patch per row:

            x_low, x_high, partner_conductor, partner_component,
            partner_x_start, partner_x_end, conductance_per_metre
            [, temperature_exponent, reference_temperature, saturation_temperature]

        or, with the insulation conductivity taken from a material
        correlation (e.g. ``ge``, glass-epoxy):

            x_low, x_high, partner_conductor, partner_component,
            partner_x_start, partner_x_end, shape_factor, material

        Blank lines and lines starting with ``#`` are skipped. A relative
        file name is resolved against the directory of the conductor
        definition (structure elements file)."""
        path = Path(file_name)
        if not path.is_absolute():
            path = Path(self.file_paths.structure_elements_path).parent / path
        rows = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [entry.strip() for entry in line.split(",")]
            if len(parts) > 7 and not _is_number(parts[7]):
                # Material law: column 7 is the shape factor, column 8 the
                # material name.
                if len(parts) > 8:
                    raise ValueError(
                        f"{path}: a transverse coupling row with the material "
                        f"{parts[7]!r} takes no further columns: {line!r}"
                    )
                rows.append(
                    TransverseCouplingRow(
                        x_low=float(parts[0]),
                        x_high=float(parts[1]),
                        partner_conductor=parts[2],
                        partner_component=parts[3],
                        partner_x_start=float(parts[4]),
                        partner_x_end=float(parts[5]),
                        conductance=float(parts[6]),
                        material=parts[7].lower(),
                    )
                )
                continue
            rows.append(
                TransverseCouplingRow(
                    x_low=float(parts[0]),
                    x_high=float(parts[1]),
                    partner_conductor=parts[2],
                    partner_component=parts[3],
                    partner_x_start=float(parts[4]),
                    partner_x_end=float(parts[5]),
                    conductance=float(parts[6]),
                    temperature_exponent=float(parts[7]) if len(parts) > 7 else 0.0,
                    reference_temperature=float(parts[8]) if len(parts) > 8 else 1.0,
                    saturation_temperature=float(parts[9]) if len(parts) > 9 else math.inf,
                )
            )
        return tuple(rows)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
