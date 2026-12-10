"""Strand temperature of one double layer for the three insulation
conductances (0.5x, 1x, 2x).

Three figures go to ``combined_figures/``:

* ``insulation_conductance_strand_hotspot_DL<n>.eps``: the hot spot;
* ``insulation_conductance_strand_temperature_DL<n>_<position>m.eps``: the
  trace at ``--position``, one of the positions saved by the decks
  (``time_evolution_positions``);
* ``insulation_conductance_strand_temperatures_DL<n>.eps``: both next to
  each other on a common temperature axis.

Every run is drawn on its own event time (its detection placed at the
measured detection, +0.461 s), so the curves compare the quench evolution,
not the detection instant.

    .venv/bin/python models/w7x/make_insulation_conductance_figure.py
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import make_combined_figures as combined

pf, gf = combined.pf, combined.gf

# (directory, legend label, colour, line style, marker)
VARIANTS = (
    ("wp_model_insulation_conductance_0.5x", "0.5x", "#d95f02", "--", "s"),
    ("wp_model_throttled_outlets", "1x", "black", "-", "o"),
    ("wp_model_insulation_conductance_2x", "2x", "#1b9e77", "-.", "^"),
)
PANEL_SIZE = (6.4, 5.0)  # inches


def strand_trace(run, double_layer: int, position):
    """(simulation time, strand temperature): the hot spot
    (``position is None``) or the trace at a saved position (m)."""
    if position is None:
        return (run.hotspot_log["time"].to_numpy(),
                run.hotspot_log[f"strand_max_DL{double_layer}"].to_numpy())
    frame = pd.read_csv(
        gf.output_directory_of(run.directory) / "Time_evolution"
        / f"CONDUCTOR_{100 * double_layer}"
        / f"STR_MIX1_D{double_layer}_temperature_te.tsv", sep="\t",
    )
    column = f"zcoord = {position} (m)"
    if column not in frame:
        saved = ", ".join(name.split()[2] for name in frame.columns[1:])
        raise SystemExit(f"no trace at {position} m in {run.directory.name}; "
                         f"saved positions (m): {saved}")
    return frame["time (s)"].to_numpy(), frame[column].to_numpy()


def draw(axis, runs, double_layer: int, position, window, ylabel: str):
    start, end = window
    for run, (_, label, colour, style, marker) in zip(runs, VARIANTS):
        time, temperature = strand_trace(run, double_layer, position)
        time = gf.to_event_time(time, run.alignment)
        visible = (time >= start) & (time <= end)
        axis.plot(time[visible], temperature[visible], style, lw=1.5,
                  color=colour, marker=marker, markevery=0.08, markersize=6,
                  label=label)
    axis.axvline(0.0, color="gray", ls=":", lw=0.8)
    axis.set_xlim(start, end)
    axis.set_xlabel("event time (s)")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)


def legend(figure, axis):
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3,
                  frameon=True, fontsize=pf.LEGEND_FONT,
                  title="insulation conductance",
                  title_fontsize=pf.LEGEND_FONT)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--double-layer", type=int, default=2)
    parser.add_argument("--position", type=float, default=74.25,
                        help="saved position (m) of the fixed-location trace")
    parser.add_argument("--window", type=float, nargs=2, default=(-2.0, 15.0),
                        metavar=("START", "END"), help="event time range (s)")
    arguments = parser.parse_args(argv)
    double_layer, position = arguments.double_layer, arguments.position
    window = tuple(arguments.window)

    plt.rcParams["font.size"] = pf.BASE_FONT
    combined.OUTPUT.mkdir(exist_ok=True)
    runs = [combined.RunData(name) for name, *_ in VARIANTS]
    stem = "insulation_conductance_strand"

    figure, axis = plt.subplots(figsize=PANEL_SIZE, constrained_layout=True)
    draw(axis, runs, double_layer, None, window,
         f"DL{double_layer} hot-spot temperature (K)")
    legend(figure, axis)
    pf.save(figure, combined.OUTPUT, f"{stem}_hotspot_DL{double_layer}")

    figure, axis = plt.subplots(figsize=PANEL_SIZE, constrained_layout=True)
    draw(axis, runs, double_layer, position, window,
         f"DL{double_layer} strand temperature at {position:g} m (K)")
    legend(figure, axis)
    pf.save(figure, combined.OUTPUT,
            f"{stem}_temperature_DL{double_layer}_{position:g}m")

    figure, axes = plt.subplots(
        1, 2, figsize=(2 * PANEL_SIZE[0], PANEL_SIZE[1]), sharey=True,
        constrained_layout=True,
    )
    draw(axes[0], runs, double_layer, None, window, "strand temperature (K)")
    draw(axes[1], runs, double_layer, position, window, "")
    axes[0].set_title(f"DL{double_layer}: Hot-spot temperature")
    axes[1].set_title(f"DL{double_layer}: Temperature at center location")
    legend(figure, axes[0])
    pf.save(figure, combined.OUTPUT, f"{stem}_temperatures_DL{double_layer}")


if __name__ == "__main__":
    main()
