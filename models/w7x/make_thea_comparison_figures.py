"""Comparison of the adiabatic 1D model with THEA, differences in their own
panel.

Two-column variants of the THEA comparison figures: the temperatures on the
left, the relative difference |T_THEA - T_OPENSC2| / T_THEA (left axis) and
the absolute difference |T_THEA - T_OPENSC2| (right axis) on the right.

* ``hot_spot_comparison_thea_opensc_differences.eps``: strand hot spot over
  time (OPENSC2 probe at 80.24 m; THEA interpolated onto the OPENSC2 times);
* ``spatial_profile_comparison_thea_opensc_differences.eps``: strand
  temperature along the conductor at 9 s (OPENSC2 snapshot nearest to 9 s,
  interpolated onto the THEA nodes).

Output: ``combined_figures/``

    .venv/bin/python models/w7x/make_thea_comparison_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE / "adiabatic_model"))

import make_figures as adiabatic  # noqa: E402

OUTPUT = PACKAGE / "combined_figures"
THEA_PROFILE_FILE = (
    PACKAGE / "validation_data" / "thea"
    / "high_fidelity_data_strand_profile_9s.csv"
)
PROFILE_TIME = 9.0  # s
ABSOLUTE_COLOUR = (0 / 255, 85 / 255, 150 / 255)


def opensc_profile(model_directory: Path, time: float):
    """(position, strand temperature, snapshot time) of the saved spatial
    distribution nearest to ``time``."""
    directory = sorted(
        model_directory.glob(
            "simulation_results/*/Output/Spatial_distribution/CONDUCTOR_1"
        )
    )[-1]
    saved = np.loadtxt(directory / "Time_sd_actual.tsv", skiprows=1)
    index = int(np.argmin(np.abs(saved - time)))
    position = np.loadtxt(directory / "zcoord.tsv", delimiter="\t", skiprows=1)
    temperature = np.loadtxt(
        directory / "STR_MIX_1_temperature_sd.tsv", delimiter="\t", skiprows=1
    )
    return position[:, index], temperature[:, index], float(saved[index])


def comparison(abscissa_thea, thea, abscissa_opensc, opensc, abscissa,
               reference, other, xlabel, ylabel, stem,
               difference_legend="upper right"):
    """Left: both temperatures; right: relative and absolute difference of
    ``other`` to ``reference`` over ``abscissa``."""
    absolute = np.abs(reference - other)
    relative = absolute / np.abs(reference)

    figure, (temperature_axis, relative_axis) = plt.subplots(
        1, 2, figsize=(9.0, 2.8), constrained_layout=True
    )
    temperature_axis.plot(abscissa_thea, thea, "-", color=adiabatic.MPG_ORANGE,
                          label="THEA")
    temperature_axis.plot(abscissa_opensc, opensc, "--",
                          color=adiabatic.MPG_GREEN, label="OPENSC$^2$")
    temperature_axis.set_xlabel(xlabel)
    temperature_axis.set_ylabel(ylabel)
    temperature_axis.grid()
    # EPS does not support transparency, hence the opaque legend frames
    temperature_axis.legend(framealpha=1)

    absolute_axis = relative_axis.twinx()
    line_relative, = relative_axis.semilogy(
        abscissa, relative, ":", color="black", label="Rel. diff."
    )
    line_absolute, = absolute_axis.semilogy(
        abscissa, absolute, "-.", color=ABSOLUTE_COLOUR, label="Abs. diff."
    )
    relative_axis.set_xlabel(xlabel)
    relative_axis.set_ylabel("Relative difference (-)")
    absolute_axis.set_ylabel("Absolute difference", color=ABSOLUTE_COLOUR)
    # Decade ticks written out with their unit (1 K, 10 K, ...).
    absolute_axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:g} K")
    )
    absolute_axis.tick_params(axis="y", which="both", colors=ABSOLUTE_COLOUR)
    relative_axis.set_xlim(temperature_axis.get_xlim())
    relative_axis.grid()
    relative_axis.legend(handles=[line_relative, line_absolute], framealpha=1,
                         loc=difference_legend)

    OUTPUT.mkdir(exist_ok=True)
    target = OUTPUT / f"{stem}.eps"
    figure.savefig(target, format="eps")
    plt.close(figure)
    worst = int(np.nanargmax(absolute))
    print(f"[figure] {target}: max absolute difference {absolute[worst]:.2f} K "
          f"at {abscissa[worst]:.3f}, max relative difference "
          f"{np.nanmax(relative):.3f}")
    return target


def main() -> None:
    model_directory = adiabatic.MODEL_DIRECTORY

    # Hot spot over time, differences on the OPENSC2 time grid.
    time_opensc, temperature_opensc = adiabatic.opensc_hot_spot(model_directory)
    time_thea, temperature_thea = adiabatic.thea_hot_spot()
    common = time_opensc <= min(time_opensc[-1], time_thea[-1])
    comparison(
        time_thea, temperature_thea, time_opensc, temperature_opensc,
        time_opensc[common],
        np.interp(time_opensc[common], time_thea, temperature_thea),
        temperature_opensc[common],
        "Time (s)", "Hot-spot temperature (K)",
        "hot_spot_comparison_thea_opensc_differences",
        difference_legend="lower right",
    )

    # Strand profile at 9 s, differences on the THEA nodes.
    thea = pd.read_csv(THEA_PROFILE_FILE)
    position_thea = thea["Position"].to_numpy()
    profile_thea = thea["Strand Temperature"].to_numpy()
    position_opensc, profile_opensc, snapshot = opensc_profile(
        model_directory, PROFILE_TIME
    )
    print(f"[snapshot] OPENSC2 profile at {snapshot:.3f} s, THEA at "
          f"{PROFILE_TIME:g} s")
    comparison(
        position_thea, profile_thea, position_opensc, profile_opensc,
        position_thea, profile_thea,
        np.interp(position_thea, position_opensc, profile_opensc),
        "Position (m)", "Temperature (K)",
        "spatial_profile_comparison_thea_opensc_differences",
    )


if __name__ == "__main__":
    main()
