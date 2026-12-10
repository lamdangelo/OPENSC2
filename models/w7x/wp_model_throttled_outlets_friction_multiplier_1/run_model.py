"""Run the wp_model_throttled_outlets_friction_multiplier_1 model.

Friction variant of wp_model_throttled_outlets: the same deck with the channel friction multiplier set to 1 (uncalibrated porous-medium correlation) instead of 0.3765; the outlet throttles are re-sized to 3.854e10, 8.340e9, 6.608e9, 2.123e10 Pa s2/kg2 (groups 1 to 4) so that the pre-quench flows equal those of wp_model_throttled_outlets (0.6 g/s per double layer); the text below describes the parent deck. Variant of wp_model_full with throttled outlets: the valve directly after each outlet group node (outletN_to_return) is a quadratic resistance of 1.16e+11, 2.86e+10, 2.8e+10, 1.1e+11 Pa s2/kg2 (groups 1 to 4), sized for 0.6 g/s per double layer before the quench (wp_model_full: linear 1 Pa s/kg, i.e. no throttling). Full-feature winding-pack model of the AAB51 quench test (same deck as wp_model_full), rerun with the revised hydraulic network model (docs/revised_network_model.tex): hydraulic network, transverse heat conduction, induced losses (n*tau = 58 ms, eddy, hysteresis), measured supply schedules.

Usage (from the repository root, with the repository .venv):
    .venv/bin/python models/w7x/wp_model_throttled_outlets_friction_multiplier_1/run_model.py [--help] [--mesh-elements N --end-time T]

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
