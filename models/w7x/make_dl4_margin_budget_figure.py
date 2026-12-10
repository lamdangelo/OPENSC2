"""Margin budget of one double layer at a mid-channel position, for the four
model variants of the combined figures.

Top: the channel pressure that drives the compression. Bottom: the strand
temperature and the compression-only helium temperature (isentropic
compression from the pre-dump state) against the current-sharing
temperature at the same position.

The trace is taken at one of the positions saved by the decks
(``time_evolution_positions``); for DL4 the mid-channel one is 78.25 m.
Every run is drawn on its own event time (its detection placed at the
measured detection, +0.461 s).

Output: ``combined_figures/dl<n>_margin_budget.eps``

    .venv/bin/python models/w7x/make_dl4_margin_budget_figure.py
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from CoolProp.CoolProp import PropsSI

import make_combined_figures as combined
from opensc2.properties_of_materials.niobium_titanium_w7x import (
    current_sharing_temperature_nbti_w7x,
)

pf, gf = combined.pf, combined.gf

BAR = 1.0e5
VARIANT_COLOURS = plt.get_cmap("plasma")(
    np.linspace(0.0, 0.8, len(combined.VARIANTS))
)
VARIANT_MARKERS = ("o", "s", "D", "^")


def probe_history(run, double_layer: int, file_name: str, position: float):
    """(event time, values) of one saved time-evolution position."""
    frame = pd.read_csv(
        gf.output_directory_of(run.directory) / "Time_evolution"
        / f"CONDUCTOR_{100 * double_layer}" / file_name,
        sep="\t", on_bad_lines="skip",
    ).dropna()
    matches = [name for name in frame.columns[1:]
               if float(name.split("=")[1].split("(")[0]) == position]
    if not matches:
        saved = ", ".join(name.split("=")[1].split("(")[0].strip()
                          for name in frame.columns[1:])
        raise SystemExit(f"no trace at {position} m in {run.directory.name}; "
                         f"saved positions (m): {saved}")
    return (gf.to_event_time(frame["time (s)"].to_numpy(), run.alignment),
            frame[matches[0]].to_numpy())


def strand_inputs(run, double_layer: int) -> dict:
    """Deck inputs of the strand of one double layer."""
    deck = run.directory / f"conductor_CONDUCTOR_{100 * double_layer}.yaml"
    text = deck.read_text()

    def find(node):
        if isinstance(node, dict):
            if node.get("identifier") == f"STR_MIX1_D{double_layer}":
                return node["inputs"]
            node = list(node.values())
        if isinstance(node, list):
            for item in node:
                found = find(item)
                if found is not None:
                    return found
        return None

    return find(yaml.safe_load(text))


def current_sharing_temperature(run, double_layer: int, field, current):
    inputs = strand_inputs(run, double_layer)
    superconductor_area = inputs["cross_section"] / (
        1.0 + inputs["stabilizer_to_superconductor_ratio"]
    )
    return current_sharing_temperature_nbti_w7x(
        np.asarray(field), np.abs(np.asarray(current)) / superconductor_area,
        inputs["upper_critical_field_at_zero_temperature"],
        inputs["critical_current_scaling_constant"],
        inputs["critical_temperature_at_zero_field"],
    )


def isentropic_temperature(pressure, temperature_0, pressure_0):
    """Helium temperature after isentropic compression from the pre-dump
    state to ``pressure`` (the compression share of the warming)."""
    entropy = PropsSI("S", "T", temperature_0, "P", pressure_0, "helium")
    return np.array(
        [PropsSI("T", "S", entropy, "P", float(p), "helium") for p in pressure]
    )


def margin_budget(double_layer: int, position: float, window,
                  temperature_limits, width: float = 8.0):
    figure, (pressure_axis, temperature_axis) = plt.subplots(
        2, 1, figsize=(width, 6.4), sharex=True, constrained_layout=True
    )
    runs = [combined.RunData(name) for name, _ in combined.VARIANTS]

    # Current-sharing temperature at the probe: the same for every run (same
    # dump waveform in event time, field proportional to the current).
    reference = runs[0]
    time, current = probe_history(
        reference, double_layer,
        f"STR_MIX1_D{double_layer}_current_along_te.tsv", position,
    )
    _, field = probe_history(
        reference, double_layer,
        f"STR_MIX1_D{double_layer}_B_field_te.tsv", position,
    )
    inside = (time >= window[0]) & (time <= window[1])
    temperature_axis.plot(
        time[inside],
        current_sharing_temperature(reference, double_layer,
                                    field[inside], current[inside]),
        "-", lw=3.0, color=gf.MPG_GREEN, zorder=1, label=r"$T_\mathrm{cs}$",
    )

    for run, (_, title), colour, marker in zip(
        runs, combined.VARIANTS, VARIANT_COLOURS, VARIANT_MARKERS
    ):
        label = title.split(") ", 1)[1]
        time, temperature = probe_history(
            run, double_layer,
            f"STR_MIX1_D{double_layer}_temperature_te.tsv", position,
        )
        _, pressure = probe_history(
            run, double_layer, f"CHAN1_D{double_layer}_pressure_te.tsv",
            position,
        )
        inside = (time >= window[0]) & (time <= window[1])
        temperature_axis.plot(time[inside], temperature[inside], "-", lw=1.5,
                              color=colour, marker=marker, markevery=0.08,
                              markersize=6, label=label, zorder=3)
        # Pre-dump reference state: the last sample before the event-time
        # origin.
        start = int(np.flatnonzero(time <= 0.0)[-1])
        compression = isentropic_temperature(
            pressure[inside], float(temperature[start]), float(pressure[start])
        )
        temperature_axis.plot(time[inside], compression, "--", lw=1.5,
                              color=colour, zorder=2)
        pressure_axis.plot(time[inside], pressure[inside] / BAR, "-", lw=1.5,
                           color=colour, marker=marker, markevery=0.08,
                           markersize=6, label=label)
        print(f"[{label}] {temperature[start]:.2f} K / "
              f"{pressure[start] / BAR:.2f} bar before the dump -> "
              f"{temperature[inside][-1]:.2f} K / "
              f"{pressure[inside][-1] / BAR:.2f} bar at {window[1]:.2f} s; "
              f"compression alone {compression[-1]:.2f} K")

    temperature_axis.plot([], [], "--", lw=1.5, color="0.35",
                          label="compression only")
    pressure_axis.set_title(f"DL{double_layer} at x = {position:g} m")
    pressure_axis.set_ylabel("pressure (bar)")
    pressure_axis.grid(alpha=0.3)
    temperature_axis.set_ylabel("temperature (K)")
    temperature_axis.set_ylim(*temperature_limits)
    temperature_axis.set_xlabel("event time (s)")
    temperature_axis.set_xlim(*window)
    temperature_axis.grid(alpha=0.3)
    figure.legend(*temperature_axis.get_legend_handles_labels(),
                  loc="outside lower center", ncol=3, fontsize=pf.LEGEND_FONT,
                  frameon=True)
    combined.OUTPUT.mkdir(exist_ok=True)
    return pf.save(figure, combined.OUTPUT, f"dl{double_layer}_margin_budget")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--double-layer", type=int, default=4)
    parser.add_argument("--position", type=float, default=78.25,
                        help="saved time-evolution position (m)")
    parser.add_argument("--window", type=float, nargs=2, default=(0.5, 2.25),
                        metavar=("START", "END"), help="event time (s)")
    parser.add_argument("--temperature-limits", type=float, nargs=2,
                        default=(6.0, 7.5), metavar=("LOW", "HIGH"))
    arguments = parser.parse_args()
    plt.rcParams["font.size"] = pf.BASE_FONT
    margin_budget(arguments.double_layer, arguments.position,
                  tuple(arguments.window), tuple(arguments.temperature_limits))


if __name__ == "__main__":
    main()
