"""Run the wp_model_insulation_conductance_0.5x model.

Variant of wp_model_full with the thermal conductance across the turn insulation scaled by 0.5: shape factor of the transverse patches 13.33 instead of 26.67 and jacket-to-insulation contact resistance 0.004226 instead of 0.002113 m2K/W. Full-feature winding-pack model of the AAB51 quench test (same deck as wp_model_full), rerun with the revised hydraulic network model (docs/revised_network_model.tex): hydraulic network, transverse heat conduction, induced losses (n*tau = 58 ms, eddy, hysteresis), measured supply schedules.

Usage (from the repository root, with the repository .venv):
    .venv/bin/python models/w7x/wp_model_insulation_conductance_0.5x/run_model.py [--help] [--mesh-elements N --end-time T]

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
