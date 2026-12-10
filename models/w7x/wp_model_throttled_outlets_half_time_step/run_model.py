"""Run the wp_model_throttled_outlets_half_time_step model.

Time-step convergence check of wp_model_throttled_outlets: the same deck with half the time step everywhere (minimum step 0.5 ms instead of 1 ms, maximum step 0.5 s instead of 1 s, and a quarter of the error tolerance, 2.5e-4 instead of 1e-3, since the step controller scales the step with the square root of the tolerance). Variant of wp_model_full with throttled outlets: the valve directly after each outlet group node (outletN_to_return) is a quadratic resistance of 1.16e+11, 2.86e+10, 2.8e+10, 1.1e+11 Pa s2/kg2 (groups 1 to 4), sized for 0.6 g/s per double layer before the quench (wp_model_full: linear 1 Pa s/kg, i.e. no throttling). Full-feature winding-pack model of the AAB51 quench test (same deck as wp_model_full), rerun with the revised hydraulic network model (docs/revised_network_model.tex): hydraulic network, transverse heat conduction, induced losses (n*tau = 58 ms, eddy, hysteresis), measured supply schedules.

Usage (from the repository root, with the repository .venv):
    .venv/bin/python models/w7x/wp_model_throttled_outlets_half_time_step/run_model.py [--help] [--mesh-elements N --end-time T]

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
