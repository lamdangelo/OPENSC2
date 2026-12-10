"""Run the revised_wp_model_no_network model.

Winding-pack model WITHOUT hydraulic network, quench driven by the measured inlet temperature: six double layers with transverse conduction and induced losses (58 ms); every channel sees the measured supply and return pressures (5.9503 -> 5.3319 bar) as fixed boundary conditions and its inlet temperature follows the measured supply temperature TT2113C, so the quench develops from the 6.18 -> 6.28 K step as in the network models (no heat impulse); 15 s simulated after the dump.

Usage (from the repository root, with the repository .venv):
    .venv/bin/python models/w7x/revised_wp_model_no_network/run_model.py [--help] [--mesh-elements N --end-time T]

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
    main(MODEL_DIRECTORY, coupling_tau=58e-3, apply_schedules=False,
         post_discharge=15.0, prescribe_inlet_temperature=True,
         event_snapshot_times=(2.0, 5.0, 10.0), description=__doc__)
