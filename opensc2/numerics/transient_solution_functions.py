from __future__ import annotations

# Functions invoked to solve conductors transient (cdp, 07/2020)

import numpy as np
from scipy.linalg import solve_banded
from typing import Union

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type-only: numerics must not import the model at runtime
    from opensc2.conductor.conductor import Conductor
from opensc2.conductor.conductor_flags import (
    MethodFlag,
    ONE_STEP_METHODS,
    THETA_FAMILY_METHODS,
)
from opensc2.numerics.step_matrix_construction import (
    array_initialization,
    GaussPointMatrices,
    ElementMatrices,
    build_amat,
    build_kmat_fluid,
    build_elmmat,
    build_elamat,
    build_elkmat,
    build_elsmat,
    build_elslod,
    assemble_system_matrices,
    assemble_system_matrices_from_gauss,
    assemble_syslod,
    eval_system_matrix,
    SystemMatrices,
)
from opensc2.thermal.thermal_transport import build_transport_coefficients
from opensc2.thermal.conduction import build_mmat_solid, build_kmat_solid
from opensc2.thermal.energy_equation import (
    build_smat_fluid_energy,
    build_smat_fluid_interface_energy,
    build_smat_fluid_solid_interface,
    build_smat_solid_interface,
    build_smat_env_solid_interface,
    build_svec,
    build_svec_env_jacket_interface,
    build_known_therm_vector,
)
from opensc2.hydraulics.formulation import transform_gauss_matrices_to_mass_flow
from opensc2.ports.diagnostics import DiagnosticsSink, NULL_DIAGNOSTICS, dumped_to
from opensc2.hydraulics.hydraulic_flags import (
    HydraulicFormulation,
    MASS_FLOW_FORMULATIONS,
)
from opensc2.hydraulics.mass_flow_equations import (
    debug_checks_enabled,
    build_amat_mass_flow,
    build_kmat_fluid_mass_flow,
    build_smat_fluid_energy_mass_flow,
    build_smat_fluid_interface_momentum_mass_flow,
    build_smat_fluid_momentum_mass_flow,
    check_source_consistency,
)
from opensc2.hydraulics.momentum_equation import (
    build_smat_fluid_momentum,
    build_smat_fluid_interface_momentum,
)
from opensc2.hydraulics.network.coupling import (
    apply_network_port_boundary_conditions,
)
from opensc2.thermal.thermal_flags import HeatExcitation

# Absolute magnitude floors used to normalize the per-field local truncation
# error: the relative error of a field is measured against
# max(|field|_inf, floor), so that fields resting near zero (e.g. stagnant
# velocity) cannot blow up the estimate the way the legacy eigenvalue
# estimator did.
FIELD_MAGNITUDE_FLOORS = {
    "velocity": 1.0,  # m/s
    "pressure": 1.0e5,  # Pa
    "temperature": 1.0,  # K
}
# Safety factor and growth/shrink clamps of the adaptive controller
# (IADAPTIME == 4). A step whose error measure exceeds the tolerance is
# rejected by the transient loop and recomputed with the finer step of
# reduced_time_step_after_rejection (application.transient_loop).
ADAPTIVE_SAFETY_FACTOR = 0.9
ADAPTIVE_MAX_GROWTH = 1.5
ADAPTIVE_MAX_SHRINK = 0.25
# Default tolerance on the relative local truncation error (TOLTIME).
DEFAULT_TIME_TOLERANCE = 1.0e-3


def time_step_tolerance(transient_input) -> float:
    """Tolerance on the relative local truncation error (TOLTIME)."""
    return float(transient_input.get("TOLTIME", DEFAULT_TIME_TOLERANCE))


def step_violates_tolerance(conductor, transient_input) -> bool:
    """True when the step just solved must be rejected: its local truncation
    error ratio exceeds the tolerance and the step can still be refined (a
    step already at STPMIN is accepted, as is a step without an estimate).
    """
    error_ratio = conductor.time_state.local_truncation_error_ratio
    if error_ratio is None:
        return False
    return bool(
        error_ratio > time_step_tolerance(transient_input)
        and conductor.time_state.time_step
        > transient_input["STPMIN"] * (1.0 + 1.0e-12)
    )


def reduced_time_step_after_rejection(
    rejected_time_step: float, error_ratio: float, transient_input
) -> float:
    """Finer time step with which a rejected step is recomputed: the step
    controller dt * safety * (tol / err)^(1/2) of get_time_step applied to
    the rejected step and its own error ratio, limited to the maximum
    shrink per attempt and to STPMIN from below. Since err > tol the result
    is always smaller than the rejected step, so the event-time and TEND
    limits already applied to the rejected step remain satisfied."""
    shrink_factor = ADAPTIVE_SAFETY_FACTOR * np.sqrt(
        time_step_tolerance(transient_input) / error_ratio
    )
    shrink_factor = max(shrink_factor, ADAPTIVE_MAX_SHRINK)
    return max(rejected_time_step * shrink_factor, transient_input["STPMIN"])

def get_time_step(conductor, transient_input, num_step, report=print):

    """
    ##############################################################################
      SUBROUTINE GETSTP(TIME,TEND  ,STPMIN,STPMAX, &
      PRVSTP,OPTSTP,ICOND,NCOND) # cza added NCOND (August 14, 2017)
    ##############################################################################
    # Translation from Fortran to Python: Placido D. PoliTo, 07/08/2020
    ##############################################################################
    """

    TINY = 1.0e-10
    FACTUP = 1.2
    FACTLO = 0.5

    if num_step == 1:
        # at the first step time_step is equal to STPMIN for all the conductors \
        # (cdo, 08/2020)
        conductor.time_state.time_step = transient_input["STPMIN"]
    else:
        # STORE THE PREVIOUS VALUE OF THE OPTIMAL TIME STEP
        #      PRVSTP=OPTSTP
        PRVSTP = conductor.time_state.time_step
        if transient_input["IADAPTIME"] == 0:
            conductor.time_state.time_step = transient_input["STPMIN"]
            # C * LIMIT THE TIME STEP IF PRINT-OUT OR STORAGE IS REQUIRED
            conductor.time_state.time_step = min(
                conductor.time_state.time_step, transient_input["TEND"] - conductor.time_state.cond_time[-1]
            )  # crb (March 9, 2011)
            return

        if transient_input["IADAPTIME"] == 4:
            # Adaptive time stepping with local-truncation-error control.
            # The relative error measure of the last completed step (computed
            # in function step from the deviation of the solution from its
            # linear extrapolation, normalized per field) is driven towards
            # the user tolerance TOLTIME with the standard step controller
            # dt_new = dt * safety * (tol / err)^(1/2), the exponent matching
            # the dt^2 scaling of the curvature-based estimate.
            tolerance = time_step_tolerance(transient_input)
            error_ratio = conductor.time_state.local_truncation_error_ratio
            if error_ratio is not None and error_ratio > 0.0:
                growth_factor = ADAPTIVE_SAFETY_FACTOR * np.sqrt(
                    tolerance / error_ratio
                )
                growth_factor = min(
                    max(growth_factor, ADAPTIVE_MAX_SHRINK), ADAPTIVE_MAX_GROWTH
                )
                conductor.time_state.time_step = PRVSTP * growth_factor
            # Limit the time step in the window allowed by the user.
            conductor.time_state.time_step = max(conductor.time_state.time_step, transient_input["STPMIN"])
            conductor.time_state.time_step = min(conductor.time_state.time_step, transient_input["STPMAX"])
            # Land exactly on discrete event times so that neither the
            # spatial-distribution save times (the save condition in
            # conductor_solution requires |t - t_save| < dt/2) nor the edges
            # of square-wave heating windows (the deposited energy depends on
            # resolving them) are stepped across.
            current_time = conductor.time_state.cond_time[-1]
            event_times = []
            if conductor.save_schedule.i_save < len(conductor.save_schedule.Space_save) - 1:
                event_times.append(conductor.save_schedule.Space_save[conductor.save_schedule.i_save])
            for s_comp in conductor.inventory.solids.collection:
                if (
                    s_comp.operations.heat_flux_mode
                    == HeatExcitation.SQUARE_WAVE_IN_TIME_AND_SPACE
                ):
                    event_times.append(s_comp.operations.heat_flux_time_start)
                    event_times.append(s_comp.operations.heat_flux_time_end)
            for event_time in event_times:
                remaining_time = event_time - current_time
                if remaining_time > 1.0e-12:
                    conductor.time_state.time_step = min(conductor.time_state.time_step, remaining_time)
            # Limit the time step if the end of the transient is reached.
            conductor.time_state.time_step = min(
                conductor.time_state.time_step, transient_input["TEND"] - current_time
            )
            error_ratio_msg = (
                f"{error_ratio:.3e}" if error_ratio is not None else "n/a"
            )
            report(
                f"Selected conductor time step is: {conductor.time_state.time_step:.6e} "
                f"(local truncation error ratio {error_ratio_msg}, "
                f"tolerance {tolerance:.1e})\n"
            )
            return

        # Ad hoc to emulate time adaptivity for simulation whith feeder CS3U2.
        # Do not use STPMIN; it is tuned on the AC loss time evolution.
        if transient_input["IADAPTIME"] == 3:
            # Array of times.
            times = np.array([0.0, transient_input["TIME_SHIFT"], transient_input["TIME_SHIFT"]+10.0-1.0, transient_input["TIME_SHIFT"] + 69.0, transient_input["TIME_SHIFT"] + 69.8, transient_input["TIME_SHIFT"] + 69.9, transient_input["TIME_SHIFT"]+ 70.0, transient_input["TIME_SHIFT"] + 70.1, transient_input["TIME_SHIFT"] + 70.15, transient_input["TIME_SHIFT"] + 70.5, transient_input["TIME_SHIFT"] + 71.0,transient_input["TIME_SHIFT"] + 73.0])
            # Adapt the time step according to the simulation time.
            if conductor.time_state.cond_time[-1] >= times[0] and conductor.time_state.cond_time[-1] <= times[1]:
                # Phase in which there is only radiative heat that stabilizes 
                # at time_shift; for the next 9 s there is no magnetic fiel or 
                # current or ac loss.
                conductor.time_state.time_step = 1.0 # s
            elif conductor.time_state.cond_time[-1] >= times[1] and conductor.time_state.cond_time[-1] < times[2]:
                # Some AC loss appears
                conductor.time_state.time_step = 1e-1 # s
            elif conductor.time_state.cond_time[-1] >= times[2] and conductor.time_state.cond_time[-1] < times[3]:
                # Some AC loss appears
                conductor.time_state.time_step = 1e-2 # s
            elif conductor.time_state.cond_time[-1] >= times[3] and conductor.time_state.cond_time[-1] < times[4]:
                conductor.time_state.time_step = 1e-3 # s
            elif conductor.time_state.cond_time[-1] >= times[4] and conductor.time_state.cond_time[-1] < times[5]:
                conductor.time_state.time_step = 1e-4 # s
            elif conductor.time_state.cond_time[-1] >= times[5] and conductor.time_state.cond_time[-1] < times[6]:
                # High and localized AC loss peack
                conductor.time_state.time_step = 1e-5 # s
            elif conductor.time_state.cond_time[-1] >= times[6] and conductor.time_state.cond_time[-1] < times[7]:
                conductor.time_state.time_step = 1e-4 # s
            elif conductor.time_state.cond_time[-1] >= times[7] and conductor.time_state.cond_time[-1] < times[8]:
                conductor.time_state.time_step = 1e-3 # s
            elif conductor.time_state.cond_time[-1] >= times[8] and conductor.time_state.cond_time[-1] < times[9]:
                conductor.time_state.time_step = 5e-3 # s
            elif conductor.time_state.cond_time[-1] >= times[9] and conductor.time_state.cond_time[-1] < times[10]:
                conductor.time_state.time_step = 1e-2 # s
            else:
                conductor.time_state.time_step = 5e-2 # s
                # C * LIMIT THE TIME STEP IF PRINT-OUT OR STORAGE IS REQUIRED
                conductor.time_state.time_step = min(
                    conductor.time_state.time_step, transient_input["TEND"] - conductor.time_state.cond_time[-1])
            return
        
        # crb Differentiate the indexes depending on ischannel (December 16, 2015)
        t_step_comp = np.zeros(conductor.equation_counts.degrees_of_freedom_per_node)
        for ii in range(conductor.inventory.fluids.number):
            # FluidComponent objects (cdp, 08/2020)
            # C * THE FOLLOWING STATEMENTS WOULD CONTROL THE ACCURACY OF MOMENTUM...
            if abs(transient_input["IADAPTIME"]) == 1:  # crb (Jan 20, 2011)
                # (cdp, 08/2020)
                t_step_comp[ii] = conductor.time_state.time_accuracy_eigenvalue / (conductor.time_state.equation_eigenvalues[ii] + TINY)
                t_step_comp[
                    ii + conductor.inventory.fluids.number
                ] = conductor.time_state.time_accuracy_eigenvalue / (
                    conductor.time_state.equation_eigenvalues[
                        ii + conductor.inventory.fluids.number
                    ]
                    + TINY
                )
            elif transient_input["IADAPTIME"] == 2:
                # C * ... BUT ARE SUBSTITUTED BY THESE
                t_step_comp[ii] = 1.0e10
                t_step_comp[
                    ii + conductor.inventory.fluids.number
                ] = 1.0e10
            # endif (iadaptime)
            t_step_comp[
                ii + 2 * conductor.inventory.fluids.number
            ] = conductor.time_state.time_accuracy_eigenvalue / (
                conductor.time_state.equation_eigenvalues[
                    ii + 2 * conductor.inventory.fluids.number
                ]
                + TINY
            )
            # TSTPVH2 = 1.0e+10
            # TSTPPH2 = 1.0e+10
            # TSTPTH2 = 1.0e+10
            # crb (June 26, 2015) # cod (July 23, 2015)
        for ii in range(conductor.inventory.solids.number):
            # SolidComponent objects (cdp, 08/2020)
            t_step_comp[
                ii + conductor.equation_counts.fluid_equations
            ] = conductor.time_state.time_accuracy_eigenvalue / (
                conductor.time_state.equation_eigenvalues[ii + conductor.equation_counts.fluid_equations]
                + TINY
            )

        # C * STORED THE OPTIMAL TIME STEP (FROM ACCURACY POINT OF VIEW)
        OPTSTP = min(t_step_comp)  # cod (July 23, 2015)

        # CL* CONTROL THE TIME STEPPING ALSO BY THE VOLTAGE
        # cl* add following lines
        # cl* August 17, 2000 - start *************************************
        # è associata almodulo elettrico,ignorare per ora
        ##if FFLAG_IOP > 0:
        ##	TSTEP_VOLT = EFIELD_INCR(ICOND)/conductor.time_state.time_step
        ##	TSTEP_VOLT = DBLE(time_accuracy_eigenvalue(ICOND)/TSTEP_VOLT)
        ##	OPTSTP=min(TSTPVB,TSTPVH1,TSTPVH2,TSTPPH1,TSTPPH2,TSTPPB,&# cod (July 23, 2015)
        ##	 &             TSTPTH1,TSTPTH2,TSTPTB,TSTPCO,TSTPJK,TSTEP_VOLT)

        # cl* August 17, 2000 - end ***************************************

        # C * CHANGE THE STEP SMOOTHLY
        if conductor.time_state.time_step < 0.5 * OPTSTP:
            conductor.time_state.time_step = conductor.time_state.time_step * FACTUP
        elif conductor.time_state.time_step > 1.0 * OPTSTP:
            conductor.time_state.time_step = conductor.time_state.time_step * FACTLO
        # endif

        # C * LIMIT THE TIME STEP IN THE WINDOW ALLOWED BY THE USER
        conductor.time_state.time_step = max(conductor.time_state.time_step, transient_input["STPMIN"])
        conductor.time_state.time_step = min(conductor.time_state.time_step, transient_input["STPMAX"])
        # caf June 26, 2015 moved these 2 lines to the end of the subroutine
        # C * LIMIT THE TIME STEP IF PRINT-OUT OR STORAGE IS REQUIRED
        conductor.time_state.time_step = min(
            conductor.time_state.time_step, transient_input["TEND"] - conductor.time_state.cond_time[-1]
        )
        # C --------------
        report(
            f"Selected conductor time step is: {conductor.time_state.time_step} "
            f"(accuracy optimum {OPTSTP:.3e})\n"
        )
        # C --------------
        # caf end *********************************************** June 26, 2015

def evaluate_time_accuracy_eigenvalue(conductor):
    """Compute by bisection the product lambda * delta t that achieves the
    desired relative accuracy of the time-integration scheme (theta method),
    updating ``conductor.time_state.time_accuracy_eigenvalue``.
    """

    TIMACC = 1e-3
    X1 = 1.0
    X2 = 0.0
    RES = 1.0
    while abs(RES) > 1.0e-2 * TIMACC:
        conductor.time_state.time_accuracy_eigenvalue = 0.5 * (X1 + X2)
        Y1 = (1.0 - (1.0 - conductor.theta_method) * conductor.time_state.time_accuracy_eigenvalue) / (
            1.0 + conductor.theta_method * conductor.time_state.time_accuracy_eigenvalue
        )
        Y2 = np.exp(-conductor.time_state.time_accuracy_eigenvalue)
        RES = abs((Y1 / Y2) - 1.0) - TIMACC
        if RES >= 0.0:
            X1 = conductor.time_state.time_accuracy_eigenvalue
        elif RES < 0.0:
            X2 = conductor.time_state.time_accuracy_eigenvalue

_ELEMENT_PIPELINE = (
    build_elmmat,
    build_elamat,
    build_elkmat,
    build_elsmat,
    assemble_system_matrices,
)


def _element_pipeline_is_hooked() -> bool:
    """True when a module-level name of the element-matrix pipeline has been
    replaced (studies and tests wrap build_el*mat / assemble_system_matrices
    on this module to capture Gauss-point, element or band matrices)."""
    return (
        build_elmmat,
        build_elamat,
        build_elkmat,
        build_elsmat,
        assemble_system_matrices,
    ) != _ELEMENT_PIPELINE


def assemble_thermal_hydraulic_system(conductor, qsource):

    """Assembly phase of one transient step: build and assemble all element
    matrices, combine them with the time-integration coefficients, apply
    the boundary conditions (including the hydraulic network port overlay)
    and equilibrate the rows.

    Returns the tuple (system_matrix, known_term_vector,
    row_scaling_factors); the solve and the post-solve bookkeeping are
    performed by the caller -- a plain banded solve in :func:`step`, or the
    bordered field + network solve in
    hydraulics.network.coupling.solve_coupled_conductors_step.

    ##############################################################################
        SUBROUTINE STEP(XCOORD,TMPTCO ,TMPTJK ,PRSSREH1,PRSSREH2,DENSTYH1,
       &                DENSTYH2,TMPTHEH1,TMPTHEH2,PRSSREB,DENSTYB,
       &                TMPTHEB ,VELCTH1 ,VELCTH2 ,VELCTB,BFIELD ,TCSHRE ,
       &                JHFLXC , JHFLXJ ,EXFLXC ,EXFLXJ, REYNOH1 ,REYNOH2,
       &                REYNOB ,FRICTH1 ,FRICTH2,FRICTB, HTCH1, HTCH2   ,
       &                HTCB,HTHB1,HTHB2, TIME     ,GAMMABH1,
       &				  GAMMABH2, NCHKCON, hcjw  ,heqw1,heqw2,htjb,htjh1,htjh2, # crb (January 21, 2018)
       &                icond  ,ncond,
       &				  T ,P ,R , MDOT  ,PIN    ,POUT  ,TIN     ,TOUT    ,EPSI,
       &                tb_prvstp,th1_prvstp,th2_prvstp,    # cab (March 02, 2018) Add all prvstp variables for correct fixed_point iterations
       &                pb_prvstp,ph1_prvstp,ph2_prvstp,
       &                vb_prvstp,vh1_prvstp,vh2_prvstp,
       &                tc_prvstp,tj_prvstp)
    ##############################################################################
    # cod 13/07/2015
    """

    path = conductor.file_paths.external_flow

    # CLUCA ADDNOD = MAXNOD*(ICOND-1)

    # Final matrices (MASMAT, FLXMAT, DIFMAT, SORMAT) initialization.
    system_matrices = SystemMatrices(
        *(
            np.zeros((conductor.band.full_bandwidth, conductor.equation_counts.total_equations))
            for _ in range(4)
        )
    )

    # Stiffness matrix initialization. Not included in dictionary system_matrices to 
    # simplify the code below, make it explicit and clear to read and maintain.
    system_matrix = np.zeros(
        (conductor.band.full_bandwidth,conductor.equation_counts.total_equations)
    )
    row_scaling_factors = np.zeros(conductor.equation_counts.total_equations)
    upwind_weights = np.zeros(conductor.equation_counts.degrees_of_freedom_per_node)
    # known_term_vector terms vector initilaization
    known_term_vector = np.zeros_like(row_scaling_factors)
    
    if conductor.inputs.thermohydraulic_method in ONE_STEP_METHODS:
        # Theta family (backward Euler, Crank-Nicolson, Galerkin) or BDF2
        # (whose fully implicit known term leaves the previous column unread).
        if conductor.time_state.cond_num_step > 1:
            # Copy the load vector at the previous time step in the second column to \
            # correctly apply the theta method (cdp, 10/2020)
            conductor.time_integration.load_vector[:, 1] = conductor.time_integration.load_vector[
                :, 0
            ].copy()
            conductor.time_integration.load_vector[:, 0] = 0.0

    # qsource initialization to zeros (cdp, 07/2020)
    # questa inizializzazione è provvisoria, da capire cosa succede quando ci \
    # sono più conduttori tra di loro a contatto o non in contatto.
    # if numObj == 1:
    # 	qsource = dict_qsource["single_conductor"]

    upwind_weights[:conductor.equation_counts.fluid_equations] = 1.0
    # Fluid temperature rows (alpha_T): historically always 1.0 (the legacy
    # variant below zeroed them for Crank-Nicolson only and is kept as a
    # record). The optional conductor input FLUID_TEMPERATURE_UPWIND_WEIGHT
    # (default 1.0, bit-identical) exposes it as a study parameter.
    # if conductor.inputs["METHOD"] == "CN":
    # 		upwind_weights[2*conductor.inventory.fluids.number:conductor.equation_counts.fluid_equations] = 0.0
    # else it is 1.0 by initialization; as far as SolidComponent are \
    # concerned upwind_weights is always 0 by initialization. (cdp, 08/2020)
    upwind_weights[
        2 * conductor.inventory.fluids.number : conductor.equation_counts.fluid_equations
    ] = conductor.inputs.fluid_temperature_upwind_weight

    # LUMPED/CONSISTENT MASS PARAMETER
    # if LMPMAS:
    # 	ALFA = 1.0/6.0
    # else:
    # 	ALFA = 0.0

    # practical case, I comment the above more general if-else, when needed \
    # remember that LMPMAS came from mandm.for subroutine SETNUM (cdp, 07/2020)
    ALFA = 0.0

    # COMPUTE AND ASSEMBLE THE ELEMENT NON-LINEAR MATRICES AND LOADS

    # Build transport coefficients K', K'' and K'''.
    conductor = build_transport_coefficients(conductor)

    # cl* * * * * * * * * * * * * * * * * * * * * * * * * * * * *
    # cl* add the turn-to-turn coupling
    # qturn1 = interturn(nod1,zcoord,TMPTJK,nnodes(icond),icond)
    # qturn2 = interturn(nod2,zcoord,TMPTJK,nnodes(icond),icond)
    # cl* * * * * * * * * * * * * * * * * * * * * * * * * * * * *

    # ** MATRICES CONSTRUCTION **
    # All Gauss-point (basic) and element matrices are built for every
    # element at once with vectorized builders; the legacy per-element loop
    # is gone.

    number_of_elements = conductor.mesh.number_of_elements
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    ndf2 = conductor.equation_counts.degrees_of_freedom_per_element

    # Gauss-point matrices initialization to zeros for every element;
    # shape (number_of_elements, ndf, ndf).
    gauss_point_matrices = GaussPointMatrices(
        *(np.zeros((number_of_elements, ndf, ndf)) for _ in range(4))
    )
    # Basic source term vector initialization to zeros at every Gauss point.
    source_vector = array_initialization(
        (number_of_elements, ndf, 2), conductor.time_state.cond_num_step
    )
    # Element source term vector initialization to zeros for every element.
    element_load_vector = array_initialization(
        (number_of_elements, ndf2), conductor.time_state.cond_num_step
    )

    # ** FORM THE M, A, K, S MATRICES AND S VECTOR AT EVERY GAUSS POINT,
    # FLUID COMPONENTS EQUATIONS **

    # FORM THE M MATRIX AT EVERY GAUSS POINT (MASS AND CAPACITY)
    # FluidComponent equation: array smart
    gauss_point_matrices.mass_capacity[
        :,
        :conductor.equation_counts.fluid_equations,
        :conductor.equation_counts.fluid_equations,
    ] = np.eye(conductor.equation_counts.fluid_equations)
    # END M MATRIX: fluid components equations

    # Explicit (mdot, p, T) assembly (hydraulics/mass_flow_equations.py):
    # the flux-Jacobian, upwind and fluid-row source builders are replaced
    # by their written-out mass-flow counterparts; every other builder
    # (temperature-row exchange, fluid-solid, solids) is formulation-
    # invariant and shared. The velocity path below is untouched.
    explicit_mass_flow = (
        conductor.hydraulic_formulation is HydraulicFormulation.MASS_FLOW_EXPLICIT
    )

    for fluid_comp_j in conductor.inventory.fluids.collection:

        if explicit_mass_flow:
            gauss_point_matrices.flux_jacobian = build_amat_mass_flow(
                gauss_point_matrices.flux_jacobian,
                fluid_comp_j,
                conductor.equation_index[fluid_comp_j.identifier],
            )
            gauss_point_matrices.diffusion = build_kmat_fluid_mass_flow(
                gauss_point_matrices.diffusion,
                upwind_weights,
                fluid_comp_j,
                conductor,
            )
            gauss_point_matrices.source_jacobian = (
                build_smat_fluid_momentum_mass_flow(
                    gauss_point_matrices.source_jacobian,
                    fluid_comp_j,
                    conductor.equation_index[fluid_comp_j.identifier],
                )
            )
            gauss_point_matrices.source_jacobian = (
                build_smat_fluid_energy_mass_flow(
                    gauss_point_matrices.source_jacobian,
                    fluid_comp_j,
                    conductor.equation_index[fluid_comp_j.identifier],
                )
            )
            continue

        # FORM THE A MATRIX AT EVERY GAUSS POINT (FLUX JACOBIAN)
        gauss_point_matrices.flux_jacobian = build_amat(
            gauss_point_matrices.flux_jacobian,
            fluid_comp_j,
            conductor.equation_index[fluid_comp_j.identifier]
        )

        # FORM THE K MATRIX AT EVERY GAUSS POINT (INCLUDING UPWIND)
        gauss_point_matrices.diffusion = build_kmat_fluid(
            gauss_point_matrices.diffusion,
            upwind_weights,
            fluid_comp_j,
            conductor,
        )

        # FORM THE S MATRIX AT EVERY GAUSS POINT (SOURCE JACOBIAN)
        # Velocity and pressure rows (momentum equation), must be built
        # before the temperature row since the latter reuses the
        # friction-factor diagonal term computed here.
        gauss_point_matrices.source_jacobian = build_smat_fluid_momentum(
            gauss_point_matrices.source_jacobian,
            fluid_comp_j,
            conductor.equation_index[fluid_comp_j.identifier]
        )
        # Temperature row (energy equation).
        gauss_point_matrices.source_jacobian = build_smat_fluid_energy(
            gauss_point_matrices.source_jacobian,
            fluid_comp_j,
            conductor.equation_index[fluid_comp_j.identifier]
        )

    # FORM THE S MATRIX AT EVERY GAUSS POINT (SOURCE JACOBIAN)
    # Therms associated to fluid-fluid interfaces.
    # Velocity and pressure rows (momentum equation).
    if explicit_mass_flow:
        gauss_point_matrices.source_jacobian = (
            build_smat_fluid_interface_momentum_mass_flow(
                gauss_point_matrices.source_jacobian,
                conductor,
            )
        )
    else:
        gauss_point_matrices.source_jacobian = build_smat_fluid_interface_momentum(
            gauss_point_matrices.source_jacobian,
            conductor,
        )
    # Temperature row (energy equation).
    gauss_point_matrices.source_jacobian = build_smat_fluid_interface_energy(
        gauss_point_matrices.source_jacobian,
        conductor,
    )
    # Therms associated to fluid-solid interfaces.
    gauss_point_matrices.source_jacobian = build_smat_fluid_solid_interface(
        gauss_point_matrices.source_jacobian,
        conductor,
    )
    # END S MATRIX: fluid components equations

    # * FORM THE M, A, K, S MATRICES AND S VECTOR AT EVERY GAUSS POINT, SOLID
    # COMPONENTS EQUATIONS *
    for s_comp_idx, s_comp in enumerate(
        conductor.inventory.solids.collection
    ):
        # FORM THE M MATRIX AT EVERY GAUSS POINT (MASS AND CAPACITY)
        # SolidComponent equation.
        gauss_point_matrices.mass_capacity = build_mmat_solid(
            gauss_point_matrices.mass_capacity,
            s_comp,
            conductor.equation_index[s_comp.identifier]
        )
        # END M MATRIX: SolidComponent equation.

        # FORM THE A MATRIX AT EVERY GAUSS POINT (FLUX JACOBIAN)
        # No elements here.
        # END A MATRIX: SolidComponent equation.

        # FORM THE K MATRIX AT EVERY GAUSS POINT (INCLUDING UPWIND)
        gauss_point_matrices.diffusion = build_kmat_solid(
            gauss_point_matrices.diffusion,
            s_comp,
            conductor.equation_index[s_comp.identifier]
        )
        # END K MATRIX: SolidComponent equation.

        # FORM THE S VECTOR AT THE NODAL POINTS (SOURCE)
        source_vector = build_svec(
            source_vector,
            s_comp,
            conductor.equation_index[s_comp.identifier],
            num_step=conductor.time_state.cond_num_step,
            qsource=qsource,
            comp_idx=s_comp_idx,
        )

    # FORM THE S MATRIX AT EVERY GAUSS POINT (SOURCE JACOBIAN)
    gauss_point_matrices.source_jacobian = build_smat_solid_interface(
        gauss_point_matrices.source_jacobian,
        conductor,
    )

    for interface in conductor.interface.env_solid:
        # Convective heating with the external environment (implicit
        # treatment).
        gauss_point_matrices.source_jacobian = build_smat_env_solid_interface(
            gauss_point_matrices.source_jacobian,
            conductor,
            interface,
        )
        # END S MATRIX: solid components equation.

        source_vector = build_svec_env_jacket_interface(
            source_vector,
            conductor,
            interface,
        )
        # END S VECTOR: solid components equation.

    fluid_source_callback = getattr(conductor, "fluid_source_callback", None)
    if fluid_source_callback is not None:
        # Opt-in verification hook (manufactured solutions): nodal source
        # values for the fluid rows, in the units of the respective fluid
        # equation of the resolved formulation (velocity: m/s^2, Pa/s, K/s;
        # mass flow: kg/s^2, Pa/s, K/s). At the first step source_vector is
        # the (previous, present) pair, afterwards the present array.
        source_vector = fluid_source_callback(conductor, source_vector)

    if conductor.hydraulic_formulation is HydraulicFormulation.MASS_FLOW:
        # Similarity transform of the assembled Gauss-point matrices to the
        # (mdot, p, T) fluid unknowns (see hydraulics/formulation.py). The
        # mass-capacity block is invariant (identity on the fluid rows) and
        # the fluid rows of the source vector are identically zero, so both
        # stay untouched.
        transform_gauss_matrices_to_mass_flow(gauss_point_matrices, conductor)
    elif explicit_mass_flow and debug_checks_enabled():
        # Debug-mode assertion of the heat-source consistency
        # q_p = phi rho c_v q_T on the assembled source block
        # (OPENSC2_DEBUG_CHECKS=1).
        check_source_consistency(gauss_point_matrices.source_jacobian, conductor)

    # COMPUTE THE ELEMENT MATRICES AND ASSEMBLE THEM (all elements at once)
    if _element_pipeline_is_hooked():
        # A study or test has wrapped one of the element-matrix builders or
        # the band assembly of this module to capture intermediate matrices:
        # take the explicit route through the element matrices so that the
        # wrappers see them. Bit-identical to the fused route below.
        # Element matrices initialization to zeros for every element;
        # shape (number_of_elements, ndf2, ndf2).
        element_matrices = ElementMatrices(
            *(np.zeros((number_of_elements, ndf2, ndf2)) for _ in range(4))
        )
        # COMPUTE THE MASS AND CAPACITY MATRIX
        # array smart
        element_matrices.mass_capacity = build_elmmat(
            element_matrices.mass_capacity,
            gauss_point_matrices.mass_capacity,
            conductor,
            ALFA,
        )

        # COMPUTE THE CONVECTION MATRIX
        # array smart
        element_matrices.flux_jacobian = build_elamat(
            element_matrices.flux_jacobian,
            gauss_point_matrices.flux_jacobian,
            conductor,
        )

        # COMPUTE THE DIFFUSION MATRIX
        # array smart
        element_matrices.diffusion = build_elkmat(
            element_matrices.diffusion,
            gauss_point_matrices.diffusion,
            conductor,
        )

        # COMPUTE THE SOURCE MATRIX
        # array smart
        element_matrices.source_jacobian = build_elsmat(
            element_matrices.source_jacobian,
            gauss_point_matrices.source_jacobian,
            conductor,
        )

        # ASSEMBLE THE MATRICES (all elements at once)
        system_matrices = assemble_system_matrices(
            system_matrices,
            element_matrices,
            conductor,
        )

    else:
        # Gauss-point matrices straight into the band matrices (mass and
        # capacity, convection, diffusion, source), skipping the element
        # matrices.
        system_matrices = assemble_system_matrices_from_gauss(
            system_matrices,
            gauss_point_matrices,
            conductor,
            ALFA,
        )

    # COMPUTE THE SOURCE VECTOR (ANALYTIC INTEGRATION)
    # array smart
    element_load_vector = build_elslod(
        element_load_vector,
        source_vector,
        conductor,
    )

    # ASSEMBLE THE LOAD VECTOR (all elements at once)
    assemble_syslod(element_load_vector, conductor)

    # ** END MATRICES CONSTRUCTION **

    # ** COMPUTE SYSTEM MATRIX **
    system_matrix = eval_system_matrix(
        system_matrix,
        system_matrices,
        conductor,
    )

    # ADD THE LOAD CONTRIBUTION FROM PREVIOUS STEP
    # array smart
    known_term_vector = build_known_therm_vector(
        known_term_vector,
        system_matrices,
        conductor,
    )

    # IMPOSE BOUNDARY CONDITIONS AT INLET/OUTLET
    for f_comp in conductor.inventory.fluids.collection:

        intial = int(f_comp.coolant.operations.hydraulic_bc_type)
        # Apply boundary conditions according to the absloute value of flag
        # INTIAL.
        known_term_vector,system_matrix = f_comp.apply_th_bc[intial](
            (known_term_vector,system_matrix),
            conductor,
            path,
        )

    # Overlay the hydraulic network port rows (pressure continuity and
    # inflow temperature) on top of the standard boundary conditions.
    if conductor.network_ports:
        known_term_vector, system_matrix = (
            apply_network_port_boundary_conditions(
                conductor, known_term_vector, system_matrix
            )
        )

    # DIAGONAL ROW SCALING

    # SELECT THE MAX FOR EACH ROW
    row_scaling_factors = abs(system_matrix).max(0)
    ind_ASCALING = np.nonzero(row_scaling_factors == 0.0)
    # ind_ASCALING = np.nonzero(row_scaling_factors <= 1e-6)
    if ind_ASCALING[0].size > 0:
        raise ValueError(
            f"""ERROR: row_scaling_factors[ind_ASCALING[0]] =
           {row_scaling_factors[ind_ASCALING[0]]}!\n"""
        )

    # SCALE THE SYSTEM MATRIX
    system_matrix = system_matrix / row_scaling_factors

    # SCALE THE LOAD VECTOR
    known_term_vector = known_term_vector / row_scaling_factors

    return system_matrix, known_term_vector, row_scaling_factors


def step(conductor, environment, qsource, num_step,
         diagnostics: DiagnosticsSink = NULL_DIAGNOSTICS):
    """One transient step of an uncoupled conductor: assemble, one banded
    solve, post-solve bookkeeping.

    Conductors with hydraulic network ports are advanced jointly with the
    network by hydraulics.network.coupling.solve_coupled_conductors_step,
    which wraps the same assemble/finalize phases around the bordered
    solve. ``environment`` and ``num_step`` are kept for call-site
    compatibility (the assembly reads everything it needs from the
    conductor object).
    """
    if conductor.network_ports:
        raise ValueError(
            f"Conductor {conductor.identifier} has hydraulic network ports "
            "and must be advanced through solve_coupled_conductors_step."
        )
    system_matrix, known_term_vector, row_scaling_factors = (
        assemble_thermal_hydraulic_system(conductor, qsource)
    )
    solution = solve_thermal_banded_system(
        conductor, system_matrix, known_term_vector
    )
    finalize_step(conductor, solution, known_term_vector, row_scaling_factors,
                  diagnostics)


def picard_provisional_pass(conductor, qsource):
    """Opt-in Picard pass (studies/mesh_resolution chain E, E2): assemble and
    solve the step with the current (lagged) coefficients, write the
    PROVISIONAL solution into the nodal fields so that the caller can
    re-evaluate the electric state, the properties, the heat-transfer
    coefficients and the sources at T^{n+1,*} before the definitive solve,
    and restore the load-vector history that the assembly shifted. Nothing
    of the time-integration history is advanced (finalize_step is not
    called). Never invoked unless conductor.picard_passes > 0."""
    load_backup = conductor.time_integration.load_vector.copy()
    system_matrix, known_term_vector, row_scaling_factors = (
        assemble_thermal_hydraulic_system(conductor, qsource)
    )
    solution = solve_thermal_banded_system(
        conductor, system_matrix, known_term_vector
    )
    conductor.time_integration.load_vector[:] = load_backup
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    eq_idx = conductor.equation_index
    for f_comp in conductor.inventory.fluids.collection:
        fields = f_comp.coolant.node_fields
        first = solution[eq_idx[f_comp.identifier].velocity::ndf].copy()
        fields.pressure = solution[eq_idx[f_comp.identifier].pressure::ndf].copy()
        fields.temperature = solution[eq_idx[f_comp.identifier].temperature::ndf].copy()
        if conductor.hydraulic_formulation in MASS_FLOW_FORMULATIONS:
            fields.mass_flow_rate = first
            f_comp.coolant._refresh_density_and_velocity_from_mass_flow()
        else:
            fields.velocity = first
            f_comp.coolant._compute_density_and_mass_flow_rates_nodal_gauss(conductor)
    for s_comp in conductor.inventory.solids.collection:
        s_comp.node_fields.temperature = solution[eq_idx[s_comp.identifier]::ndf].copy()


def finalize_step(conductor, solution, known_term_vector,
                  row_scaling_factors,
                  diagnostics: DiagnosticsSink = NULL_DIAGNOSTICS):
    """Post-solve phase of one transient step: local-truncation-error
    estimate, solution history shift, sanity checks, solution norms and
    reorganization of the solution into the component fields.

    ``diagnostics`` receives the state arrays when a sanity check fails
    (ports.diagnostics); the numerics never write files themselves."""

    TINY = 1.0e-5

    old_temperature_gauss = {
        obj.identifier: obj.coolant.gauss_fields.temperature
        for obj in conductor.inventory.fluids.collection
    }
    old_temperature_gauss.update(
        {
            obj.identifier: obj.gauss_fields.temperature
            for obj in conductor.inventory.solids.collection
        }
    )

    # Estimate the local truncation error of this step from the deviation of
    # the solution from its linear extrapolation in time; must run before the
    # solution history is shifted below.
    conductor.time_state.local_truncation_error_ratio = (
        evaluate_local_truncation_error_ratio(conductor, solution)
    )

    # Shift the solution history (one-step methods carry two time levels:
    # the second column is read by the BDF2 known term and by the local
    # truncation error estimator) and store the new solution and the time
    # step that produced it.
    if conductor.inputs.thermohydraulic_method in ONE_STEP_METHODS:
        conductor.time_integration.solution[:, 1] = (
            conductor.time_integration.solution[:, 0]
        )
    conductor.time_integration.solution[:, 0] = solution
    conductor.time_state.previous_time_step = conductor.time_state.time_step

    # Fail fast with a state dump if the solve produced non-finite values;
    # otherwise the NaNs propagate silently into the property evaluations of
    # the next step and the traceback points far away from the origin.
    if not np.all(np.isfinite(solution)):
        bad_equations = np.nonzero(~np.isfinite(solution))[0]
        ndf = conductor.equation_counts.degrees_of_freedom_per_node
        dump_path = diagnostics.dump(
            f"nonfinite_solution_step_{conductor.time_state.cond_num_step}",
            time=conductor.time_state.cond_time[-1],
            time_step=conductor.time_state.time_step,
            solution=solution,
            known_term_vector=known_term_vector,
            row_scaling_factors=row_scaling_factors,
            bad_equations=bad_equations,
        )
        raise RuntimeError(
            f"Non-finite thermal-hydraulic solution at t = "
            f"{conductor.time_state.cond_time[-1]:.6f} s (step {conductor.time_state.cond_num_step}): "
            f"{bad_equations.size} equations affected, first at node "
            f"{bad_equations[0] // ndf} (dof {bad_equations[0] % ndf})."
            + dumped_to(dump_path)
        )

    # COMPUTE THE NORM OF THE SOLUTION AND OF THE SOLUTION CHANGE (START)
    # array smart optimization

    CHG = np.zeros(conductor.equation_counts.total_equations)
    EIG = np.zeros(conductor.equation_counts.total_equations)

    # Evaluate the norm of the solution.
    conductor.solution_norms.solution = eval_sub_array_norm(known_term_vector,conductor)

    # COMPUTE THE NORM OF THE SOLUTION CHANGE, THE EIGENVALUES AND RECOVER THE \
    # VARIABLES FROM THE SYSTEM SOLUTION (START)

    # Those are arrays
    # Solution change
    CHG = known_term_vector - conductor.time_integration.solution[:, 0]
    # Eigenvalues (sort of??)
    EIG = abs(CHG / conductor.time_state.time_step) / (abs(known_term_vector) + TINY)
    # Evaluate the norm of the solution change.
    conductor.solution_norms.change = eval_sub_array_norm(CHG,conductor)
    # Evaluate the eigenvalues of the solution.
    conductor.time_state.equation_eigenvalues = eval_eigenvalues(EIG,conductor)
    # Reorganize thermal hydraulic solution
    reorganize_th_solution(
        conductor,
        old_temperature_gauss,
    )

    # Fail fast if any reconstructed fluid field is non-finite or left the
    # physical domain (the linear solve does not know about positivity, so a
    # rarefaction can drive pressure through zero; CoolProp then fails one
    # call later with a misleading message).
    for f_comp in conductor.inventory.fluids.collection:
        fields = f_comp.coolant.node_fields
        for field_name in ("velocity", "pressure", "temperature"):
            field = getattr(fields, field_name)
            invalid = ~np.isfinite(field)
            if field_name in ("pressure", "temperature"):
                invalid |= field <= 0.0
            if invalid.any():
                bad_nodes = np.nonzero(invalid)[0]
                dump_path = diagnostics.dump(
                    f"nonfinite_{f_comp.identifier}_{field_name}_step_"
                    f"{conductor.time_state.cond_num_step}",
                    time=conductor.time_state.cond_time[-1],
                    velocity=fields.velocity,
                    pressure=fields.pressure,
                    temperature=fields.temperature,
                    bad_nodes=bad_nodes,
                )
                raise RuntimeError(
                    f"Invalid {f_comp.identifier} {field_name} after "
                    f"solution reorganization at t = {conductor.time_state.cond_time[-1]:.6f} s "
                    f"(step {conductor.time_state.cond_num_step}): first at node "
                    f"{bad_nodes[0]} (value {field[bad_nodes[0]]})."
                    + dumped_to(dump_path)
                )
    
    # COMPUTE THE NORM OF THE SOLUTION CHANGE, THE EIGENVALUES AND RECOVER THE \
    # VARIABLES FROM THE SYSTEM SOLUTION (END)


def solve_thermal_banded_system(
    conductor: Conductor,
    system_matrix: np.ndarray,
    known_term: np.ndarray,
) -> np.ndarray:
    """Solve the banded thermal-hydraulic system with LAPACK.

    Replaces the legacy Fortran-translated ``gredub``/``gbacsb`` pair
    (Gaussian reduction + back-substitution without pivoting) with
    ``scipy.linalg.solve_banded``.

    The legacy band storage keeps matrix row ``i`` in storage column ``i``:
    ``system_matrix[half_band + j - i, i] = a[i, j]``. LAPACK band storage
    wants ``ab[half_band + i - j, j] = a[i, j]``, so each diagonal is
    remapped with a shifted slice copy before the solve.

    ``known_term`` may also carry several right-hand-side columns (shape
    ``(n, k)``), all solved with the single factorization -- used by the
    bordered hydraulic-network solve.
    """
    half_band = conductor.band.number_of_subdiagonals
    number_of_equations = known_term.shape[0]
    lapack_band = np.zeros((2 * half_band + 1, number_of_equations))
    for diagonal in range(-half_band, half_band + 1):
        first = max(0, -diagonal)
        last = number_of_equations - max(0, diagonal)
        lapack_band[half_band + diagonal, first:last] = system_matrix[
            half_band - diagonal, first + diagonal : last + diagonal
        ]
    return solve_banded((half_band, half_band), lapack_band, known_term)


def evaluate_local_truncation_error_ratio(
    conductor: Conductor,
    new_solution: np.ndarray,
) -> Union[float, None]:
    """Relative local-truncation-error measure of the step just solved.

    The new solution is compared against its linear extrapolation in time
    from the two previous levels,

        U_predicted = U^n + (dt_n / dt_{n-1}) * (U^n - U^{n-1}),

    whose deviation is proportional to dt^2 times the local curvature of the
    solution in time -- the leading local truncation error of the first-order
    theta methods and a conservative estimate for the second-order ones
    (Crank-Nicolson, BDF2). The deviation is normalized field by field
    (velocity, pressure, temperature of every fluid; temperature of every
    solid) against max(|field|_inf, floor) and measured with the root mean
    square over the nodes (a weighted-RMS norm as used e.g. by SUNDIALS);
    the worst field ratio is returned. The RMS norm keeps a localized
    moving quench front from pinning the time step at its minimum the way
    an infinity norm over 10^4 nodes would, while the magnitude floors keep
    near-zero fields (e.g. stagnant velocity) from degenerating the
    estimate like the legacy eigenvalue estimator did.

    Returns None until two genuine previous solution levels exist (the first
    time step) or when the method does not carry a two-level history.

    Args:
        conductor (Conductor): object with all the information of the conductor.
        new_solution (np.ndarray): solution of the current time step, before
            the solution history is shifted.

    Returns:
        Union[float, None]: the worst per-field relative error, or None.
    """
    history = conductor.time_integration.solution
    if (
        history.shape[-1] < 2
        or conductor.time_state.cond_num_step < 2
        or not conductor.time_state.previous_time_step
    ):
        return None

    step_ratio = conductor.time_state.time_step / conductor.time_state.previous_time_step
    predicted_solution = history[:, 0] + step_ratio * (
        history[:, 0] - history[:, 1]
    )
    deviation = new_solution - predicted_solution

    # Alias
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    eq_idx = conductor.equation_index

    def field_ratio(
        field_index: int, field_name: str, floor: float = None
    ) -> float:
        field_deviation = deviation[field_index::ndf]
        field_magnitude = max(
            np.abs(new_solution[field_index::ndf]).max(),
            FIELD_MAGNITUDE_FLOORS[field_name] if floor is None else floor,
        )
        return float(
            np.sqrt(np.mean(field_deviation ** 2)) / field_magnitude
        )

    def flow_slot_floor(f_comp) -> float:
        """Magnitude floor of the first fluid slot. In the mass-flow
        formulation the slot holds mdot, whose floor is the dimensional
        image rho*A*(1 m/s) of the velocity floor - preserving the
        controller's aggressiveness across formulations and channel sizes."""
        if conductor.hydraulic_formulation in MASS_FLOW_FORMULATIONS:
            return (
                FIELD_MAGNITUDE_FLOORS["velocity"]
                * f_comp.channel.inputs.cross_section
                * float(np.max(f_comp.coolant.node_fields.total_density))
            )
        return None

    worst_ratio = 0.0
    for f_comp in conductor.inventory.fluids.collection:
        for field_name in ("velocity", "pressure", "temperature"):
            worst_ratio = max(
                worst_ratio,
                field_ratio(
                    getattr(eq_idx[f_comp.identifier], field_name),
                    field_name,
                    floor=(
                        flow_slot_floor(f_comp)
                        if field_name == "velocity"
                        else None
                    ),
                ),
            )
    for s_comp in conductor.inventory.solids.collection:
        worst_ratio = max(
            worst_ratio,
            field_ratio(eq_idx[s_comp.identifier], "temperature"),
        )

    return worst_ratio


def eval_sub_array_norm(
    array:np.ndarray,
    conductor:Conductor,
    )->np.ndarray:
    """Function that evaluates the euclidean norm of as many sub arrays as the number of unknowns of the thermal hydraulic problem stored insde input argument array. Being jj the j-th unknown (i.e. CHAN_1 temperature), the sub array is given by sub_arr = array[jj::ndf] if ndf is the number of unknowns (number of degrees of freedom). The euclidean norm is applied to this sub array. The final outcome is an array of eucliean norms with ndf elements.
    This function is used both to evaluate the norm of the solution and the norm of the solution change.

    Args:
        array (np.ndarray): array containing ndf sub arrays (each being the current thermal hydraulic solution or its change wrt the previous solution).
        conductor (Conductor): object with all the information of the conductor.

    Returns:
        np.ndarray: array of eucliean norms with ndf elements.
    """

    # Alias
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    sub_array_norm = np.zeros(ndf)
    # Collection of NamedTuple with fluid equation index (velocity, pressure 
    # and temperaure equations) and of integer for solid equation index.
    eq_idx = conductor.equation_index
    # Evaluate the square of the array.
    array **= 2.0

    # Evaluate the sub arrays euclidean norm.
    # Loop on FluidComponent.
    for f_comp in conductor.inventory.fluids.collection:
        # velocity
        sub_array_norm[eq_idx[f_comp.identifier].velocity] = np.sum(
            array[eq_idx[f_comp.identifier].velocity::ndf]
        )
        # pressure
        sub_array_norm[eq_idx[f_comp.identifier].pressure] = np.sum(
            array[eq_idx[f_comp.identifier].pressure::ndf]
        )
        # temperature
        sub_array_norm[eq_idx[f_comp.identifier].temperature] = np.sum(
            array[eq_idx[f_comp.identifier].temperature::ndf]
        )
    # Loop on SolidComponent.
    for s_comp in conductor.inventory.solids.collection:
        # temperature
        sub_array_norm[eq_idx[s_comp.identifier]] = np.sum(
            array[eq_idx[s_comp.identifier]::ndf]
        )
    
    return np.sqrt(sub_array_norm)

def eval_eigenvalues(
    array:np.ndarray,
    conductor:Conductor,
    )->np.ndarray:
    """
    Function that evaluate an approximation of the eigenvalues of the solution of as many sub arrays as the number of unknowns of the thermal hydraulic problem stored insde input argument array. Being jj the j-th unknown (i.e. CHAN_1 temperature), the sub array is given by sub_arr = array[jj::ndf] if ndf is the number of unknowns (number of degrees of freedom). The eigenvalue is the maximum value of this sub array. The final outcome is an array of eigenvalues with ndf elements.

    Args:
        array (np.ndarray): array containing ndf sub arrays (each being an approximation of the eigenvalues of the thermal hydraulic solution).
        conductor (Conductor): object with all the information of the conductor.
    
    Returns:
        np.ndarray: array of eigenvalues with ndf elements.
    """

    # Alias
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    sub_array = np.zeros(ndf)
    # Collection of NamedTuple with fluid equation index (velocity, pressure 
    # and temperaure equations) and of integer for solid equation index.
    eq_idx = conductor.equation_index
    # COMPUTE THE EIGENVALUES
    for f_comp in conductor.inventory.fluids.collection:
        # velocity
        sub_array[eq_idx[f_comp.identifier].velocity] = (
            array[eq_idx[f_comp.identifier].velocity::ndf]
            ).max()
        # pressure
        sub_array[eq_idx[f_comp.identifier].pressure] = (
            array[eq_idx[f_comp.identifier].pressure::ndf]
            ).max()
        # temperature
        sub_array[eq_idx[f_comp.identifier].temperature] = (
            array[eq_idx[f_comp.identifier].temperature::ndf]
            ).max()
    # Loop on SolidComponent.
    for s_comp in conductor.inventory.solids.collection:
        # temperature
        sub_array[eq_idx[s_comp.identifier]] = (
            array[eq_idx[s_comp.identifier]::ndf]
            ).max()
    
    return sub_array


def eval_array_by_fn(
    array:np.ndarray,
    conductor:Conductor,
    fn: Union[np.sum,np.max],
    )->np.ndarray:
    """Function that evaluates the euclidean norm of as many sub arrays as the number of unknowns of the thermal hydraulic problem stored insde input argument array -if fn is np.sum- or an approximation of the eigenvalues of the solution of as many sub arrays as the number of unknowns of the thermal hydraulic problem stored inside input argument array -if fn is np.sum-.

    Being jj the j-th unknown (i.e. CHAN_1 temperature), the sub array is given by sub_arr = array[jj::ndf] if ndf is the number of unknowns (number of degrees of freedom).

    If fn is np.sum, the euclidean norm is applied to this sub array. The final outcome is an array of eucliean norms with ndf elements. This can be used both to evaluate the norm of the solution and the norm of the solution change.

    If fn is np.max, the eigenvalue is the maximum value of this sub array. The final outcome is an array of eigenvalues with ndf elements.

    Args:
        array (np.ndarray): array containing ndf sub arrays (each being the current thermal hydraulic solution or its change wrt the previous solution -if fn is np.sum- or an approximation of the eigenvalues of the thermal hydraulic solution -if fn is np.max-).
        conductor (Conductor): object with all the information of the conductor.
        fn (Union[np.sum,np.max]): aggregation function (namely np.sum if euclidean norm should be evaluated, np.max if eigenvalues should be evaluated).

    Returns:
        np.ndarray: array of eucliean norms with ndf elements if fn is np.sum; array of eigenvalues with ndf elements if fn is np.max.
    """
    # Alias
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    sub_array = np.zeros(ndf)
    # Collection of NamedTuple with fluid equation index (velocity, pressure 
    # and temperaure equations) and of integer for solid equation index.
    eq_idx = conductor.equation_index

    # Exponent 2 is to evaluate the euclidean norm, exponent 1 is to evaluate 
    # the eigenvalue (the values does not change is powered to 1).
    pow_exp = {
        np.sum: 2.0,
        np.max: 1.0,
    }

    # Evaluate the sub arrays euclidean norm.
    # Loop on FluidComponent.
    for f_comp in conductor.inventory.fluids.collection:
        
        # Power velocity to 2 to evaluate the euclidean norm, to 1 to evaluate 
        # the eigenvalues.
        vv = array[eq_idx[f_comp.identifier].velocity::ndf] ** pow_exp[fn]
        # Power pressure to 2 to evaluate the euclidean norm, to 1 to evaluate 
        # the eigenvalues.
        pp = array[eq_idx[f_comp.identifier].pressure::ndf] ** pow_exp[fn]
        # Power temperature to 2 to evaluate the euclidean norm, to 1 to 
        # evaluate the eigenvalues.
        tt = array[eq_idx[f_comp.identifier].temperature::ndf] ** pow_exp[fn]
    
        # velocity
        sub_array[eq_idx[f_comp.identifier].velocity] = fn(vv)
        # pressure
        sub_array[eq_idx[f_comp.identifier].pressure] = fn(pp)
        # temperature
        sub_array[eq_idx[f_comp.identifier].temperature] = fn(tt)
    # Loop on SolidComponent.
    for s_comp in conductor.inventory.solids.collection:
        # Power temperature to 2 to evaluate the euclidean norm, to 1 to 
        # evaluate the eigenvalues.
        tt = array[eq_idx[s_comp.identifier]::ndf] ** pow_exp[fn]
        # temperature
        sub_array[eq_idx[s_comp.identifier]] = fn(tt)
    
    if fn is np.sum:
        # Return the euclidean norm.
        return np.sqrt(sub_array)
    elif fn is np.max:
        # Return the eigenvalues.
        return sub_array

def reorganize_th_solution(
    conductor:Conductor,
    old_temperature:dict,
    ):
    """
    Function that reorganizes the thermal hydraulic solution into ndf arrays if ndf is the number of unknowns (number of degrees of freedom) according to the following rationale:
        for each FluidComponent object
            * velocity
            * pressure
            * temperature
        for each SolidComponent object
            * temperature
    
    Sub arrays (i.e. CHAN_1 temperature spatial distribution) are given by sub_arr = array[jj::ndf] if jj is the index of the j-th conductor component object (i.e. CHAN_1).

    Attribute f_comp.coolant.node_fields (that stores fluid properties in nodal points) and s_comp.node_fields (that stores solid properties) are updated inplace.

    Args:
        conductor (Conductor): object with all the information of the conductor.
        old_temperature (dict): collection of arrays of the temperature distribution at the previous time step for each conductor component.
    """

    # Alias
    ndf = conductor.equation_counts.degrees_of_freedom_per_node
    sysvar = conductor.time_integration.solution
    # Collection of NamedTuple with fluid equation index (velocity, pressure 
    # and temperaure equations) and of integer for solid equation index.
    eq_idx = conductor.equation_index
    # Reorganize thermal hydraulic solution.
    for f_comp in conductor.inventory.fluids.collection:
        if conductor.hydraulic_formulation in MASS_FLOW_FORMULATIONS:
            # Mass-flow formulation: the first fluid slot holds the native
            # mass flow rate. The velocity written here is provisional
            # (lagged density, exactly the frozen-coefficient state of the
            # step just solved); the definitive v = mdot / (rho_new A)
            # follows in the per-step refresh of conductor_solution.
            f_comp.coolant.node_fields.mass_flow_rate = sysvar[
                eq_idx[f_comp.identifier].velocity::ndf,0
            ].copy()
            f_comp.coolant.node_fields.velocity = (
                f_comp.coolant.node_fields.mass_flow_rate
                / (
                    f_comp.channel.inputs.cross_section
                    * f_comp.coolant.node_fields.total_density
                )
            )
        else:
            # velocity
            f_comp.coolant.node_fields.velocity = sysvar[
                eq_idx[f_comp.identifier].velocity::ndf,0
            ].copy()
        # pressure
        f_comp.coolant.node_fields.pressure = sysvar[
            eq_idx[f_comp.identifier].pressure::ndf,0
        ].copy()
        # temperature
        f_comp.coolant.node_fields.temperature = sysvar[
            eq_idx[f_comp.identifier].temperature::ndf,0
        ].copy()
        # Get temperature change in Gauss points.
        f_comp.coolant.gauss_fields.temperature_change = (
            f_comp.coolant.node_fields.temperature[:-1]
            + f_comp.coolant.node_fields.temperature[1:]
        ) / 2. - old_temperature[f_comp.identifier]
    # Loop on SolidComponent.
    for s_comp in conductor.inventory.solids.collection:
        # temperature
        s_comp.node_fields.temperature = sysvar[
            eq_idx[s_comp.identifier]::ndf,0
        ].copy()
        # Get temperature change in Gauss points.
        s_comp.gauss_fields.temperature_change = (
            s_comp.node_fields.temperature[:-1]
            + s_comp.node_fields.temperature[1:]
        ) / 2. - old_temperature[s_comp.identifier]
