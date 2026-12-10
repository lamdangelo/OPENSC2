"""Build the field-rotation variant of the full model and plot its field.

The start of the winding along the coil contour (where the double layers
begin and end) is uncertain. Each variant is a copy of the full-model deck
(wp_model_throttled_outlets) in which the magnetic field along every double layer
(``external_bfield.csv``) is rotated along the coil contour: the winding
start is moved forward along the contour by the angle phi, i.e. within
every turn

    B_rotated(s) = B_full((s + phi / (2 pi)) mod 1),

with s the fractional position along the turn (0 at the turn start). The
angle is a fraction of the turn length (arc length), not a geometric
angle. The field file holds 100 equidistant points per turn (18 turns per
double layer); values between them are interpolated linearly and
periodically. Everything else of the deck is unchanged.

For every variant ``magnetic_field_per_dl.eps/.png`` (six stacked panels)
and ``magnetic_field_per_dl_3x2.eps`` (3 x 2 panels) in the model directory
show the field along the six double layers together with the reference
(full-model) field.

Usage (from the repository root):
    .venv/bin/python models/w7x/common/tools/build_bfield_rotation_models.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))

from common import publication_figures as pf  # noqa: E402

SOURCE = PACKAGE_ROOT / "wp_model_throttled_outlets"
# model directory -> (rotation as a fraction of pi, label of the angle)
VARIANTS = {
    "wp_model_bfield_rotated": (0.75, "3 pi/4", r"$3\pi/4$"),
}
DOUBLE_LAYERS = range(1, 7)
TURNS_PER_DOUBLE_LAYER = 18
DECK_PATTERNS = ("simulation.yaml", "conductor_CONDUCTOR_*.yaml",
                 "transverse_CONDUCTOR_*.csv", "external_current.csv")

RUN_MODEL = '''"""Run the {name} model.

Variant of wp_model_throttled_outlets (the full model) with the magnetic field rotated along the coil contour by {angle}: the winding start is moved forward along the contour by {angle} (one eighth of a turn per pi/4), so external_bfield.csv holds within every turn the full-model field shifted by that fraction of the turn length (built by common/tools/build_bfield_rotation_models.py). Everything else as the full model: hydraulic network, transverse heat conduction, induced losses (n*tau = 58 ms, eddy, hysteresis), measured supply schedules.

Usage (from the repository root, with the repository .venv):
    .venv/bin/python models/w7x/{name}/run_model.py [--help] [--mesh-elements N --end-time T]

Outputs: simulation_results/W7X_QT/ (OPENSC2), final_run_log.tsv and
hotspot_log.tsv (controller) in this directory; make_figures.py draws from
them.
"""

import sys
from pathlib import Path

MODEL_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIRECTORY.parent))

from common.run_wp_model import main  # noqa: E402

if __name__ == "__main__":
    main(MODEL_DIRECTORY, coupling_tau=58e-3,
         event_snapshot_times=(2.0,), description=__doc__)
'''


def read_field_file(path: Path) -> dict:
    """component -> (header row, x, B) of an external_bfield.csv (the first
    row of every component block is the flag/time header)."""
    blocks: dict = {}
    for line in path.read_text().splitlines():
        component, first, second = line.split(",")
        blocks.setdefault(component, []).append((first, second))
    return {
        component: (rows[0],
                    np.array([float(x) for x, _ in rows[1:]]),
                    np.array([float(b) for _, b in rows[1:]]))
        for component, rows in blocks.items()
    }


def rotate(field: np.ndarray, turn_fraction: float) -> np.ndarray:
    """Shift the field of every turn by ``turn_fraction`` of the turn."""
    turns = field.reshape(TURNS_PER_DOUBLE_LAYER, -1)
    position = np.arange(turns.shape[1]) / turns.shape[1]
    return np.concatenate([
        np.interp(position + turn_fraction, position, turn, period=1.0)
        for turn in turns
    ])


def write_field_file(path: Path, blocks: dict) -> None:
    lines = []
    for component, (header, x, field) in blocks.items():
        lines.append(f"{component},{header[0]},{header[1]}")
        lines.extend(f"{component},{xi!r},{bi!r}"
                     for xi, bi in zip(x.tolist(), field.tolist()))
    path.write_text("\n".join(lines) + "\n")


def plot_field(target: Path, original: dict, rotated: dict, label: str,
               layout=(6, 1), figsize=(8.0, 11.0),
               formats=("eps", "png"), legend_scale=1.0) -> None:
    """One panel per double layer (filled row by row in ``layout`` = rows,
    columns): rotated field in colour over the reference (full model)."""
    plt.rcParams["font.size"] = pf.BASE_FONT
    figure, axes = plt.subplots(*layout, figsize=figsize, sharex=True,
                                sharey=True, constrained_layout=True)
    axes = np.atleast_2d(axes.T).T if axes.ndim == 1 else axes
    for double_layer, axis in zip(DOUBLE_LAYERS, axes.flat):
        component = f"STR_MIX1_D{double_layer}"
        _, x, field = rotated[component]
        axis.plot(original[component][1], original[component][2], "-",
                  color="0.65", lw=1.0,
                  label="reference" if double_layer == 1 else None)
        axis.plot(x, field, "-", color=pf.DL_VIRIDIS[double_layer - 1], lw=1.4,
                  label=f"rotated by {label}" if double_layer == 1 else None)
        axis.set_ylabel(f"DL{double_layer}\nB (T)")
        axis.grid(alpha=0.3)
    for axis in axes[-1]:
        axis.set_xlabel("position along the double layer (m)")
        axis.set_xlim(0.0, 165.0)
    figure.legend(loc="outside lower center", ncol=2, frameon=True,
                  fontsize=pf.LEGEND_FONT * legend_scale)
    for suffix in formats:
        figure.savefig(f"{target}.{suffix}", format=suffix, dpi=200)
        print(f"[figure] {target}.{suffix}")
    plt.close(figure)


def plot_fields(target_directory: Path, original: dict, rotated: dict,
                label: str) -> None:
    """Both layouts: six stacked panels (EPS, PNG) and 3 x 2 (EPS)."""
    plot_field(target_directory / "magnetic_field_per_dl", original, rotated,
               label)
    plot_field(target_directory / "magnetic_field_per_dl_3x2", original,
               rotated, label, layout=(3, 2), figsize=(12.8, 7.4),
               formats=("eps",), legend_scale=1.5)


def main() -> None:
    original = read_field_file(SOURCE / "external_bfield.csv")
    make_figures = (SOURCE / "make_figures.py").read_text()
    for name, (pi_fraction, angle, label) in VARIANTS.items():
        target = PACKAGE_ROOT / name
        target.mkdir(exist_ok=True)
        for pattern in DECK_PATTERNS:
            for path in sorted(SOURCE.glob(pattern)):
                shutil.copy2(path, target / path.name)
        rotated = {
            component: (header, x, rotate(field, pi_fraction / 2.0))
            for component, (header, x, field) in original.items()
        }
        write_field_file(target / "external_bfield.csv", rotated)
        (target / "run_model.py").write_text(
            RUN_MODEL.format(name=name, angle=angle))
        (target / "make_figures.py").write_text(
            make_figures.replace("wp_model_throttled_outlets", name))
        plot_fields(target, original, rotated, label)
        b1 = rotated["STR_MIX1_D1"][2]
        print(f"[build] {name}: shift {pi_fraction / 2.0:g} turn; DL1 "
              f"B = {b1.min():.3f}..{b1.max():.3f} T (mean {b1.mean():.4f}), "
              f"peak at x = {rotated['STR_MIX1_D1'][1][b1.argmax()]:.2f} m")


if __name__ == "__main__":
    main()
