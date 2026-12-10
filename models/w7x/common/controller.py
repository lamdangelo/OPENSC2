"""Step callback of the winding-pack (WP) quench-test runs.

The controller replays the CEA Saclay quench test of coil AAB51 on the
six-double-layer model:

* the supply reservoir of the hydraulic network follows the measured
  PT2111 / TT2113C traces (pressure and temperature at the coil supply)
  with event re-anchoring: before the model detects a quench the
  schedule is clamped at measured time -2 s, afterwards the measured
  event window is replayed anchored to the MODEL detection (the real
  detection sits at +0.461 s); a model that has not detected at the clamp
  sees the supply temperature (not the pressure) rise further at the rate
  of the last measured staircase step until it detects, and the excess
  reached at the detection is kept as an offset of the replayed window;
* the quench is detected when the resistive voltage of any double layer
  reaches 0.5 V; 0.184 s later the coil current is switched to the
  measured IAL-C1 dump waveform;
* the run stops a fixed time after the dump starts;
* every step the double-layer voltages, the outlet group flows and the
  spatial hot spots (strand, jacket, epoxy of every double layer) are
  logged to ``final_run_log.tsv`` and ``hotspot_log.tsv`` in the model
  directory (the figure scripts read both).

The induced-loss source terms are configured at start-up: with
``induced_losses=True`` every strand's coupling-loss coefficient n*tau is
set to ``coupling_tau``; with ``induced_losses=False`` coupling, eddy and
hysteresis losses are zeroed on every strand and jacket.

Two options serve the reruns with the revised network model:

* ``prescribe_inlet_temperature`` (models without hydraulic network): the
  inlet temperature boundary condition of every channel follows the
  measured TT2113C trace with the same event re-anchoring as the supply
  reservoir of the network models, so the quench is triggered by the
  measured inlet-temperature staircase instead of a heat impulse;
* ``event_snapshot_times``: event times (s, measured-time convention) at
  which a spatial snapshot is saved; they are scheduled at the model
  detection, so the snapshots sit at the requested event time whatever the
  detection time of the run is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import measurement_data as md
from .constants import (
    BAR,
    DETECTION_THRESHOLD,
    DETECTION_TO_DISCHARGE_DELAY,
    EVENT_WINDOW_START,
    MEASURED_DETECTION_TIME,
    POST_DISCHARGE_DURATION,
    PRE_DETECTION_TEMPERATURE_RAMP_RATE,
    SIMULATION_START_MEASURED_TIME,
)

OUTLET_GROUPS = (1, 2, 3, 4)
SOLID_KINDS = ("strand", "jacket", "epoxy")


class QuenchTestController:
    def __init__(self, model_directory: Path, apply_schedules: bool = True,
                 post_discharge_duration: float = POST_DISCHARGE_DURATION,
                 induced_losses: bool = True,
                 coupling_tau: float = 58e-3,
                 prescribe_inlet_temperature: bool = False,
                 event_snapshot_times: tuple = ()):
        self.model_directory = Path(model_directory)
        self.apply_schedules = apply_schedules
        self.post_discharge_duration = post_discharge_duration
        self.induced_losses = induced_losses
        self.coupling_tau = coupling_tau
        self.prescribe_inlet_temperature = prescribe_inlet_temperature
        self.event_snapshot_times = tuple(event_snapshot_times)
        # True spatial hot-spot evolution (max over ALL mesh nodes, per
        # DL and solid kind), logged every step: the Output *_te.tsv
        # probes only sample a few fixed z-stations and under-read the
        # peak.
        self.hotspot_file = self.model_directory / "hotspot_log.tsv"
        self.hotspot_rows = []
        self.log_file = self.model_directory / "final_run_log.tsv"
        self.log_rows = []
        self.initialized = False
        self.detection_time = None
        self.discharge_time = None
        self.discharge_started = False

        if apply_schedules:
            self.supply_pressure = self._interpolant("PT2111_ai", "PT2111", BAR)
        if apply_schedules or prescribe_inlet_temperature:
            self.supply_temperature = self._interpolant(
                "TT2113C_ai", "TT2113C", 1.0,
                ramp_rate=PRE_DETECTION_TEMPERATURE_RAMP_RATE,
            )
        self.template_time, self.template_current = (
            md.discharge_current_template()
        )

    def _interpolant(self, slow_sensor: str, event_sensor: str,
                     scale: float, ramp_rate: float = 0.0):
        """Schedule of a measured supply quantity over simulation time.

        ``ramp_rate`` (units of the quantity per second) continues the rise
        past the pre-detection clamp until the model detects.
        """
        measured_time, value = md.merged_schedule(
            slow_sensor, event_sensor, scale=scale, window=(-1.4e3, 9.0)
        )

        clamp_time = EVENT_WINDOW_START - SIMULATION_START_MEASURED_TIME

        def evaluate(simulation_time: float) -> float:
            if self.detection_time is None:
                query = min(
                    simulation_time + SIMULATION_START_MEASURED_TIME,
                    EVENT_WINDOW_START,
                )
                ramp_duration = simulation_time - clamp_time
            else:
                query = MEASURED_DETECTION_TIME + (
                    simulation_time - self.detection_time
                )
                ramp_duration = self.detection_time - clamp_time
            excess = ramp_rate * max(ramp_duration, 0.0)
            return float(np.interp(query, measured_time, value)) + excess

        return evaluate

    def _initialize(self, simulation):
        self.double_layer_conductors = {}
        self.strands = []
        self.channels = [
            channel
            for conductor in simulation.list_of_Conductors
            for channel in conductor.inventory.fluids.collection
        ]
        for conductor in simulation.list_of_Conductors:
            double_layer = int(conductor.identifier.split("_")[1]) // 100
            self.double_layer_conductors.setdefault(double_layer, []).append(
                conductor
            )
            self.strands.extend(conductor.inventory.strands.collection)
        self.initial_current = float(
            simulation.list_of_Conductors[0].inputs.initial_current
        )
        # Per-DL solid components for the hot-spot log, keyed by the
        # report kind (strand / jacket / epoxy).
        self.solid_components = {}
        for double_layer, conductors in self.double_layer_conductors.items():
            groups = {kind: [] for kind in SOLID_KINDS}
            for conductor in conductors:
                groups["strand"].extend(
                    conductor.inventory.strands.collection
                )
                for jacket in conductor.inventory.jackets.collection:
                    kind = (
                        "jacket"
                        if jacket.identifier.startswith("Z_JACKET1")
                        else "epoxy"
                    )
                    groups[kind].append(jacket)
            self.solid_components[double_layer] = groups
        # Induced-loss configuration (coupling n*tau / eddy / hysteresis).
        touched_strands = 0
        for conductor in simulation.list_of_Conductors:
            for strand in conductor.inventory.strands.collection:
                if not self.induced_losses:
                    strand.operations.coupling_loss_time_constant = 0.0
                    strand.operations.eddy_loss_geometry_constant = 0.0
                    strand.operations.filament_diameter = 0.0
                else:
                    strand.operations.coupling_loss_time_constant = (
                        self.coupling_tau
                    )
                touched_strands += 1
            if not self.induced_losses:
                for jacket in conductor.inventory.jackets.collection:
                    jacket.operations.eddy_loss_geometry_constant = 0.0
        if not self.induced_losses:
            print(
                "[controller] induced losses disabled (coupling, eddy, "
                "hysteresis zeroed on all strands and jackets)"
            )
        else:
            print(
                f"[controller] coupling loss n·tau = "
                f"{self.coupling_tau:.4e} s on {touched_strands} strands"
            )
        self.initialized = True

    def schedule_event_snapshots(self, simulation, time_now: float):
        """Insert the spatial snapshots requested in event time into the
        save schedule of every conductor (called once, at the detection)."""
        for event_time in self.event_snapshot_times:
            target = self.detection_time + event_time - MEASURED_DETECTION_TIME
            for conductor in simulation.list_of_Conductors:
                schedule = conductor.save_schedule
                times = schedule.Space_save
                index = int(np.searchsorted(times, target))
                if (
                    target <= time_now
                    or target >= times[-1]
                    or index < schedule.i_save
                    or np.any(np.abs(times - target) < 2.0e-3)
                ):
                    continue
                schedule.Space_save = np.insert(times, index, target)
                schedule.num_step_save = np.insert(
                    schedule.num_step_save, index, 0
                )
            print(
                f"[controller] spatial snapshot scheduled at t = {target:.4f} s "
                f"(event time {event_time:+.3f} s)"
            )

    def double_layer_voltage(self, double_layer: int) -> float:
        voltage = 0.0
        for conductor in self.double_layer_conductors[double_layer]:
            for strand in conductor.inventory.strands.collection:
                resistance = strand.gauss_fields.electric_resistance
                current = getattr(strand.gauss_fields, "current_along", None)
                if resistance is None:
                    continue
                if current is None:
                    voltage += float(np.sum(resistance)) * self.initial_current
                else:
                    voltage += float(np.sum(resistance * current))
        return voltage

    def switch_to_discharge(self, time_now: float):
        from opensc2.numerics.interpolation import build_interpolator

        times = np.concatenate(
            (
                [0.0, self.discharge_time],
                self.discharge_time + self.template_time[1:],
            )
        )
        currents = np.concatenate(
            (
                [self.initial_current, self.initial_current],
                self.template_current[1:],
            )
        )
        frame = pd.DataFrame(
            np.vstack(
                (
                    np.concatenate(([0.0], times)),
                    np.concatenate(([0.0], currents)),
                )
            )
        )
        for strand in self.strands:
            (
                strand.current_interpolator,
                strand.current_interp_flag,
            ) = build_interpolator(
                frame, strand.operations.operating_current_interpolation
            )
        self.discharge_started = True
        print(
            f"[controller] discharge started at t = {time_now:.4f} s "
            f"(scheduled {self.discharge_time:.4f} s)"
        )

    def __call__(self, simulation) -> bool:
        if not self.initialized:
            self._initialize(simulation)
        time_now = simulation.simulation_time[-1]

        network = simulation.hydraulic_network
        if self.apply_schedules and network is not None:
            network.set_reservoir_state(
                "supply",
                pressure=self.supply_pressure(time_now),
                temperature=self.supply_temperature(time_now),
            )

        if self.prescribe_inlet_temperature:
            inlet_temperature = self.supply_temperature(time_now)
            for channel in self.channels:
                channel.coolant.operations.inlet_temperature = inlet_temperature

        voltages = {
            double_layer: self.double_layer_voltage(double_layer)
            for double_layer in sorted(self.double_layer_conductors)
        }
        if self.detection_time is None:
            if any(
                abs(voltage) >= DETECTION_THRESHOLD
                for voltage in voltages.values()
            ):
                self.detection_time = time_now
                self.discharge_time = time_now + DETECTION_TO_DISCHARGE_DELAY
                print(
                    f"[controller] detection at t = {time_now:.4f} s "
                    f"(t_meas {time_now + SIMULATION_START_MEASURED_TIME:+.1f}"
                    " s; voltages: "
                    + ", ".join(
                        f"DL{dl} {v:.3f} V" for dl, v in voltages.items()
                    )
                    + ")"
                )
                self.schedule_event_snapshots(simulation, time_now)
        elif not self.discharge_started and time_now >= self.discharge_time:
            self.switch_to_discharge(time_now)

        flows = [
            network.branch_mass_flow_of(f"outlet{group}_to_return")
            if network is not None
            else 0.0
            for group in OUTLET_GROUPS
        ]
        self.log_rows.append(
            (
                time_now,
                *(voltages[dl] for dl in sorted(voltages)),
                *flows,
            )
        )
        self.hotspot_rows.append(
            (
                time_now,
                *(
                    max(
                        float(np.max(component.node_fields.temperature))
                        for component in (
                            self.solid_components[double_layer][kind]
                        )
                    )
                    for double_layer in sorted(self.solid_components)
                    for kind in SOLID_KINDS
                ),
            )
        )
        if len(self.log_rows) % 200 == 0:
            self.flush_log()

        if (
            self.discharge_started
            and time_now >= self.discharge_time + self.post_discharge_duration
        ):
            print(f"[controller] stopping at t = {time_now:.4f} s")
            self.flush_log()
            return True
        return False

    def flush_log(self):
        if not self.log_rows:
            return
        labels = (
            ["time"]
            + [f"V_DL{dl}" for dl in sorted(self.double_layer_conductors)]
            + [f"mdot_group_{group}" for group in OUTLET_GROUPS]
        )
        pd.DataFrame(self.log_rows, columns=labels).to_csv(
            self.log_file, sep="\t", index=False
        )
        if self.hotspot_rows:
            hotspot_labels = ["time"] + [
                f"{kind}_max_DL{double_layer}"
                for double_layer in sorted(self.solid_components)
                for kind in SOLID_KINDS
            ]
            pd.DataFrame(self.hotspot_rows, columns=hotspot_labels).to_csv(
                self.hotspot_file, sep="\t", index=False
            )
