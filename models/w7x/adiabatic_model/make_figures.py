"""Hot-spot comparison of the adiabatic 1D model with the THEA reference.

Reads the OPENSC2 strand temperature at the heated zone (time-evolution
probe at z = 80.24 m of simulation_results/W7X) and the THEA strand hot-spot
temperature (validation_data/thea/high_fidelity_data_thermal.csv), computes
the relative difference |T_THEA - T_OPENSC2| / T_THEA on the OPENSC2 time
grid (THEA linearly interpolated; the comparison covers the common time
span, 0-25 s for the packaged deck) and writes

    figures/hot_spot_comparison_thea_opensc.eps
    figures/hot_spot_opensc.eps  (the OPENSC2 curve alone, in the style
                                 of the WP strand hot-spot figures)
    figures/hot_spot_all_components.eps  (all components: maximum over
                                 time, and profiles around the heat impulse
                                 at 2 s)
    figures/relative_difference_thea_opensc.csv

Usage (after run_model.py):
    .venv/bin/python models/w7x/adiabatic_model/make_figures.py [--model-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODEL_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIRECTORY.parent))
from common import publication_figures as pf  # noqa: E402

THEA_FILE = (
    MODEL_DIRECTORY.parent / "validation_data" / "thea" / "high_fidelity_data_thermal.csv"
)
PROBE_POSITION = 80.24  # m, time-evolution probe inside the heated zone

# MPG corporate design colours
MPG_GREEN = (0 / 255, 108 / 255, 102 / 255)
MPG_ORANGE = (239 / 255, 124 / 255, 0 / 255)


def opensc_hot_spot(model_directory: Path) -> tuple[np.ndarray, np.ndarray]:
    matches = sorted(
        model_directory.glob(
            "simulation_results/*/Output/Time_evolution/CONDUCTOR_1/"
            "STR_MIX_1_temperature_te.tsv"
        )
    )
    if not matches:
        raise FileNotFoundError(
            f"no STR_MIX_1_temperature_te.tsv under {model_directory}; run "
            "run_model.py first"
        )
    frame = pd.read_csv(matches[-1], sep="\t")
    probes = {
        column: float(column.split("=")[1].split("(")[0])
        for column in frame.columns
        if column.startswith("zcoord")
    }
    column = min(probes, key=lambda name: abs(probes[name] - PROBE_POSITION))
    return frame["time (s)"].to_numpy(), frame[column].to_numpy()


def thea_hot_spot() -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(THEA_FILE)
    return frame["Time"].to_numpy(), frame["Strand Temperature"].to_numpy()


# (identifier, legend label) of the conductor components
COMPONENTS = (
    ("STR_MIX_1", "strand"),
    ("CHAN_1", "helium"),
    ("Z_JACKET_1", "jacket"),
    ("Z_JACKET_2", "insulation"),
)
HEATED_ZONE = (80.0, 80.1)   # m, heat impulse
PROFILE_TIME = 2.0           # s, snapshot of the profile panel
PROFILE_RANGE = (70.0, 90.0)  # m, around the heat impulse
FONT_FACTOR = 1.25           # two-panel figure: fonts relative to the WP style


def all_components_figure(model_directory: Path, output_directory: Path) -> Path:
    """Two panels in the style of the WP hot-spot figures: the maximum
    temperature of every component over time (hotspot_log.tsv) and the
    temperature profiles of every component around the heat impulse at the
    saved snapshot nearest to ``PROFILE_TIME``."""
    output = sorted(model_directory.glob("simulation_results/*/Output"))[-1]
    hotspot = pd.read_csv(
        output / "Time_evolution" / "CONDUCTOR_1" / "hotspot_log.tsv", sep="\t"
    )
    spatial = output / "Spatial_distribution" / "CONDUCTOR_1"
    coordinates = pd.read_csv(spatial / "zcoord.tsv", sep="\t")
    snapshot_times = {
        column: float(column.split("=")[1].split("(")[0])
        for column in coordinates.columns
    }
    snapshot = min(snapshot_times,
                   key=lambda name: abs(snapshot_times[name] - PROFILE_TIME))
    position = coordinates[snapshot].to_numpy()
    window = (position >= PROFILE_RANGE[0]) & (position <= PROFILE_RANGE[1])
    colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.9, len(COMPONENTS)))

    with plt.rc_context({"font.size": pf.BASE_FONT * FONT_FACTOR}):
        fig, (axis_time, axis_profile) = plt.subplots(
            1, 2, figsize=(12.8, 4.0), constrained_layout=True
        )
        for (identifier, label), colour, marker in zip(
                COMPONENTS, colours, pf.DL_MARKERS):
            style = {"lw": 1.5, "color": colour, "marker": marker,
                     "markevery": 0.05, "markersize": 6}
            axis_time.plot(hotspot["time (s)"],
                           hotspot[f"{identifier}_max_temperature"], "-",
                           label=label, **style)
            profile = pd.read_csv(
                spatial / f"{identifier}_temperature_sd.tsv", sep="\t"
            )[snapshot].to_numpy()
            axis_profile.plot(position[window], profile[window], "-", **style)
        axis_time.set_title("Hot-spot temperature")
        axis_time.set_xlabel("time (s)")
        axis_time.set_ylabel("temperature (K)")
        axis_time.set_xlim(left=0.0)
        axis_profile.axvspan(*HEATED_ZONE, color="gray", lw=0.8)
        axis_profile.set_title(
            f"Temperature profile at {snapshot_times[snapshot]:.1f} s")
        axis_profile.set_xlabel("position along the conductor (m)")
        axis_profile.set_ylabel("temperature (K)")
        axis_profile.set_xlim(*PROFILE_RANGE)
        axis_profile.xaxis.set_major_locator(plt.MultipleLocator(5.0))
        for axis in (axis_time, axis_profile):
            axis.grid(alpha=0.3)
        fig.legend(loc="outside lower center", ncol=len(COMPONENTS),
                   fontsize=pf.LEGEND_FONT * FONT_FACTOR, frameon=True)
        target = output_directory / "hot_spot_all_components.eps"
        fig.savefig(target, format="eps")
        plt.close(fig)
    print(f"[figure] {target} (profile snapshot at "
          f"{snapshot_times[snapshot]:.3f} s)")
    return target


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIRECTORY)
    arguments = parser.parse_args(argv)
    output_directory = arguments.model_dir / "figures"
    output_directory.mkdir(exist_ok=True)

    all_components_figure(arguments.model_dir, output_directory)
    time_opensc, temperature_opensc = opensc_hot_spot(arguments.model_dir)
    time_thea, temperature_thea = thea_hot_spot()
    common = time_opensc <= min(time_opensc[-1], time_thea[-1])
    thea_on_opensc = np.interp(time_opensc[common], time_thea, temperature_thea)
    relative_difference = (
        np.abs(thea_on_opensc - temperature_opensc[common]) / thea_on_opensc
    )
    pd.DataFrame(
        {"time (s)": time_opensc[common], "relative difference (-)": relative_difference}
    ).to_csv(output_directory / "relative_difference_thea_opensc.csv", index=False)

    fig, ax_temperature = plt.subplots(figsize=(6.4, 3.2))
    plt.grid()
    ax_error = ax_temperature.twinx()
    line_thea, = ax_temperature.plot(
        time_thea, temperature_thea, color=MPG_ORANGE, linestyle="-", label="THEA"
    )
    line_opensc, = ax_temperature.plot(
        time_opensc, temperature_opensc, color=MPG_GREEN, linestyle="--",
        label="OPENSC$^2$",
    )
    line_error, = ax_error.semilogy(
        time_opensc[common], relative_difference, color="black",
        linestyle="dotted", label="Rel. diff.",
    )
    ax_temperature.set_xlabel("Time (s)")
    ax_temperature.set_ylabel("Hot-spot temperature (K)")
    ax_error.set_ylabel("Relative difference (-)")
    lines = [line_thea, line_opensc, line_error]
    # EPS does not support transparency, hence the opaque legend frame
    ax_temperature.legend(lines, [line.get_label() for line in lines], framealpha=1)
    fig.tight_layout()
    target = output_directory / "hot_spot_comparison_thea_opensc.eps"
    fig.savefig(target, format="eps")
    plt.close(fig)
    # Style of the WP figure strand_hotspot_all_dl, DL1 curve only.
    with plt.rc_context({"font.size": pf.BASE_FONT}):
        fig, axis = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)
        axis.plot(time_opensc, temperature_opensc, "-", lw=1.5,
                  color=pf.DL_VIRIDIS[0], marker=pf.DL_MARKERS[0],
                  markevery=0.05, markersize=6, label="DL1")
        axis.set_ylabel("hot-spot temperature (K)")
        axis.set_xlabel("time (s)")
        axis.set_xlim(left=0.0)
        axis.grid(alpha=0.3)
        pf.legend_below(fig, ncol=6)
        alone = output_directory / "hot_spot_opensc.eps"
        fig.savefig(alone, format="eps")
        plt.close(fig)
    print(f"[figure] {alone}")

    print(
        f"[figure] {target} (peak OPENSC2 {temperature_opensc.max():.1f} K, "
        f"THEA {temperature_thea.max():.1f} K; max relative difference "
        f"{relative_difference.max():.3f})"
    )


if __name__ == "__main__":
    main()
