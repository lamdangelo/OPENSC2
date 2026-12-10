"""Run the wp_model_bfield_rotated_3pi_4 model.

Variant of wp_model_full with the magnetic field rotated along the coil contour by 3 pi/4: the winding start is moved forward along the contour by 3 pi/4 (one eighth of a turn per pi/4), so external_bfield.csv holds within every turn the wp_model_full field shifted by that fraction of the turn length (built by common/tools/build_bfield_rotation_models.py). Everything else as wp_model_full: hydraulic network, transverse heat conduction, induced losses (n*tau = 58 ms, eddy, hysteresis), measured supply schedules.

Usage (from the repository root, with the repository .venv):
    .venv/bin/python models/w7x/wp_model_bfield_rotated_3pi_4/run_model.py [--help] [--mesh-elements N --end-time T]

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
