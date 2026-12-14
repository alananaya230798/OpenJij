#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-method adatom exchange driver for OpenJij (H adatoms here; any adatom species
works: set adatom_species, e.g. "F", and the defect files).

Requires the OpenJij modules (oj_device, oj_exchange, oj_parallel, oj_periodic, oj_plot) on
the Python path. Select exactly ONE METHOD below, then run:
    mpirun -np 8 python calc_Hadatom.py [DEFECT_I DEFECT_J N_DIST BASIS METHOD]

The same calculations can be run from an input file: python ../Modules/openjij_run.py input.in
(see the *.in files of this folder). The superposition methods fold the adatoms into the carbons
they bind to (downfold); for rkky it is an option (DOWNFOLD below).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # save figures on clusters without a graphical display
from matplotlib import pyplot as plt
from mpi4py import MPI
from oj_exchange import ReferenceRuns, run_exchange
from oj_plot import plot_dos, plot_frozen_energy, plot_setup, plot_vertices
import sys
import numpy as np
# =====================================================================
# INPUTS -- edit these only
# =====================================================================

# General
system_name = "GNR"
HOME = Path("/home/cluster_mount/J_GNRs")
CC_FILE = "/home/Magnetic_Interactions/OpenJij/CC_40eV.TSCCEQ-Elec"
METHODS = {
    "rkky": "rkky",
    "lkag_sup": "liechtenstein_sup",          # (rkky_sup was removed on 10 Dec 2026)
    "lkag": "liechtenstein",
    "frozen": "frozen",               # frozen-potential energy curve, two-defect DFT device
    "frozen_sup": "frozen_sup",       # same on the superposition
}

# Method
METHOD = "rkky"              # rkky, lkag_sup, lkag, frozen, frozen_sup
BASIS = "pz+dpi+dz2[5]"      # pz1, pz, pz+dz, pz+dpi, pz+dpi+dz2 (dz2 within 5 Ang of the anchors; "pz+dpi+dz2[6]" sets R), full
N_IMP = 5
N_BUFFER = 1
NK = (1, 0, 0)
ALIGN = "vb"
DOWNFOLD = True               # rkky only: True (default) vertex Delta_CC + Sigma_A^up - Sigma_A^dn
                             # (adatom s-d coupling, textbook RKKY), False: Delta_CC only;
                             # lkag_sup / frozen_sup always fold; DFT methods never fold

# Vertex regions (all methods): disjoint, never overlapping
REGION = "disjoint"            # disjoint (default), radius, square, atom_mask
REGION_ASSIGN = "nearest"           # None -> 'dominant' (rkky, lkag_sup) / 'nearest' (DFT devices)
REGION_WEIGHT = "delta"        # 'delta' (||H_up-H_dn|| per atom, eV) or 'mulliken' (|m_a|, muB)
REGION_WMIN = 1e-3             # threshold: 1e-3 eV (1 meV, recommended) for 'delta';
                               # fast option: REGION_WEIGHT='mulliken' with 1e-3 muB
DFT_RADIUS = 8.0               # only for REGION = 'radius' / 'square'
SPARSITY_ATOL = 1e-6           # eliminate_zeros tolerance for every H/S read
LONGITUDINAL = False           # lkag, lkag_sup: also the same-spin kernel P (run.result.P_meV)
FROZEN_REGION = "j"            # frozen methods: region whose exchange field is rotated
N_ANGLES = 8                   # frozen methods: angles in (0, pi) (harmonics 1..N_ANGLES)
VERTEX_PROJECTION = "lp"       # 'lp' (default: Local Projection, region block + half of the bonds
                               # crossing its surface), 'block' (region block only) or 'atomic'
                               # (atomic on-site blocks, TB2J-style; not with folded adatoms)
VERTEX_FIELD = "region"        # single-defect methods (rkky, lkag_sup, frozen_sup):
                               # 'region' (default: whole region rotates, LKAG/DFT definition) or
                               # 'own' (own single-defect field, textbook RKKY); DFT methods: region

# Magnetic reference
# lkag / frozen (two-defect DFT files): 'FM', 'AFM' or 'both' (two independent runs)
LKAG_REFERENCE = "both"
# rkky / lkag_sup / frozen_sup (superposition of the single-defect files): 'FM', 'AFM'
# (defect j reversed), 'auto' (FM on the same sublattice, AFM on opposite ones) or 'both'.
# NOTE: with 'both' the two runs are independent; combine them yourself:
#   J' = (J_FM + J_AFM)/2 (bilinear, compare with the DFT energies),
#   B_eff = (J_FM - J_AFM)/4 (non-Heisenberg part). Check first that both references are
#   valid states (same sign; e.g. H0-H1 at 19.9 Ang: FM -7.76, AFM +13.00, DFT +14.12 meV).
SUP_REFERENCE = "both"
FSM_CORRECTION = True          # remove the fixed-spin-moment splitting of the two-defect files
PERIODIC = False               # True: periodic DFT cell with its k grid (no electrodes)
TIME_REVERSAL = True           # periodic mode: fold k and -k exactly
KGRID = None                   # periodic mode: None -> kgrid_Monkhorst_Pack of the DFT file
TEMPERATURE_CHECK = "error"    # contour T vs ElectronicTemperature: 'error', 'warn', 'off'

# Electrode
PRISTINE_FILE = HOME / "Elec/siesta/siesta.fdf"
TRANSPORT_AXIS = 0          # Documentation: direction A; controlled by builder
SEMI_L = "-A"               # Documentation: controlled by builder
SEMI_R = "+A"               # Documentation: controlled by builder
LEAD_ETA = 1e-5
SELF_ENERGY_MODE = "compute+write"

# Defects
DEFECT_I = "H0"
DEFECT_J = "H0"
N_DIST = 1
defect_type="adatom"
adatom_species="H"

defect_dict = {
    "H0": { "file": HOME / f"{system_name}_H0/siesta/siesta.fdf", "l": "H0"},
    "H1": { "file": HOME / f"{system_name}_H1/siesta/siesta.fdf", "l": "H1"},
    "H2": { "file": HOME / f"{system_name}_H2/siesta/siesta.fdf", "l": "H2"},
    "H3": {"file": HOME / f"{system_name}_H3/siesta/siesta.fdf", "l": "H3"},
}

# Two-defect DFT Hamiltonian templates. Change these to your actual directories.
# Supported placeholders: {defect_i}, {defect_j}, {n_dist}, {system_name}
# FM / AFM: spin-polarized FM / AFM two-H device.
DEVICE_FILES = {
    "FM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf"),
    "AFM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf"),
}

# Optional command-line arguments
if len(sys.argv) == 6:
    DEFECT_I, DEFECT_J, n_dist_arg, BASIS, METHOD = sys.argv[1:]
    try:
        N_DIST = int(n_dist_arg)
    except ValueError as exc:
        raise SystemExit(f"Invalid N_DIST: {n_dist_arg}") from exc

elif len(sys.argv) != 1:
    raise SystemExit( "Usage: python H_adatom_exchange_run.py [DEFECT_I DEFECT_J N_DIST BASIS]")

# Output
IS_DFT_DEVICE = METHOD in ("lkag", "frozen")
EFFECTIVE_DOWNFOLD = False if IS_DFT_DEVICE else (DOWNFOLD if METHOD == "rkky" else True)

folder = Path("Examples/HydrogenAdatomInGNR") / f"{BASIS}_{METHOD}"
results_name = f"Results_{DEFECT_I}_{DEFECT_J}_n{N_DIST}"
results_name += f"_{REGION}"

if REGION in ("radius", "square"):
    results_name += f"{DFT_RADIUS:.2f}"
if EFFECTIVE_DOWNFOLD:
    results_name += "_downfold"
if METHOD == "lkag" and PERIODIC:
    results_name += "_periodic"
if METHOD in ("lkag", "frozen") and LKAG_REFERENCE == "AFM":
    results_name += "_AFMref"
if METHOD in ("frozen", "frozen_sup"):
    results_name += f"_rot{FROZEN_REGION}"
if METHOD in ("rkky", "lkag_sup", "frozen_sup") and SUP_REFERENCE.upper() in ("AFM", "AUTO"):
    results_name += "_AFMref" if SUP_REFERENCE.upper() == "AFM" else "_autoref"
results_name += {"lp": "_lp", "atomic": "_atomic"}.get(VERTEX_PROJECTION, "")   # as run_exchange
if METHOD in ("rkky", "lkag_sup", "frozen_sup"):
    results_name += f"_{VERTEX_FIELD}"


SAVE_DOS = False                      # DOS computed with all MPI ranks inside run_exchange
DOS_ENERGIES = np.linspace(-0.25, 0.25, 51)   # eV around E_F (was -0.25..25 eV)
SAVE_PDF = False
PLOT_DPI = 200

# =====================================================================
# End of inputs
# =====================================================================

def save_fig(fig, name, plot_dir):
    fig.savefig(plot_dir / f"{name}.png", dpi=PLOT_DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(plot_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if METHOD not in METHODS:
        raise ValueError(f"METHOD must be one of {list(METHODS)}")
    if DEFECT_I not in defect_dict or DEFECT_J not in defect_dict:
        raise ValueError(f"Unknown defect; choose from {list(defect_dict)}")
    if N_DIST < 0:
        raise ValueError("N_DIST must be nonnegative")

    method = METHODS[METHOD]

    # Resolve only the two-defect files needed by the selected method.
    required = []
    if METHOD in ("lkag", "frozen"):
        required = {"FM": ["FM"], "AFM": ["AFM"], "both": ["FM", "AFM"]}[LKAG_REFERENCE]

    device_files = {}
    for state in required:
        file = Path(DEVICE_FILES[state].format(
            defect_i=DEFECT_I, defect_j=DEFECT_J,
            n_dist=N_DIST, system_name=system_name,
        ))
        if not file.is_file():
            raise FileNotFoundError(f"Missing {state} two-defect device for {METHOD}: {file}. Update DEVICE_FILES to match your SIESTA directories.")
        device_files[state] = str(file)

    inputs = {
        "system_name": system_name,
        "PRISTINE_FILE": str(PRISTINE_FILE),
        "DEVICE_FILES": device_files,
        "DEFECT_FILES": { label: str(data["file"]) for label, data in defect_dict.items()},}

    if rank == 0:
        print(f"Method: {METHOD}; defects: {DEFECT_I}/{DEFECT_J}; "
              f"separation: {N_DIST}; basis: {BASIS}; downfold: {EFFECTIVE_DOWNFOLD}", flush=True)

    run = run_exchange(
        method=method,
        basis=BASIS,
        n_dist=N_DIST,
        defect_i=DEFECT_I,
        defect_j=DEFECT_J,
        inputs=inputs,
        cc_file=CC_FILE,
        folder=folder,
        results_name=results_name,
        N_imp=N_IMP,
        N_buffer=N_BUFFER,
        defect_type=defect_type,
        adatom_species=adatom_species,
        downfold=EFFECTIVE_DOWNFOLD,
        region=REGION,
        # for dft device
        radius=DFT_RADIUS,
        region_assign=REGION_ASSIGN,
        region_weight=REGION_WEIGHT,
        region_wmin=REGION_WMIN,
        vertex_projection=VERTEX_PROJECTION,
        vertex_field=VERTEX_FIELD if METHOD in ("rkky", "lkag_sup", "frozen_sup") else "region",
        temperature_check=TEMPERATURE_CHECK,
        sparsity_atol=SPARSITY_ATOL,
        builder_kwargs={"axis": TRANSPORT_AXIS},
        **(dict(reference=LKAG_REFERENCE, periodic=PERIODIC, time_reversal=TIME_REVERSAL,
                kgrid=KGRID) if METHOD == "lkag" else {}),
        **(dict(reference=LKAG_REFERENCE) if METHOD == "frozen" else {}),
        **(dict(reference=SUP_REFERENCE) if METHOD in ("rkky", "lkag_sup", "frozen_sup") else {}),
        longitudinal=LONGITUDINAL and METHOD in ("lkag", "lkag_sup"),
        frozen_region=FROZEN_REGION,
        n_angles=N_ANGLES,
        fsm_correction=FSM_CORRECTION,
        align=ALIGN,
        nk=NK,
        lead_eta=LEAD_ETA,
        self_energy_mode=SELF_ENERGY_MODE,
        orbital_resolved=True,
        dos_energies=DOS_ENERGIES if (SAVE_DOS and not (METHOD == "lkag" and PERIODIC)) else None,
        write_results=True,
        verbose=True,
        comm=comm,
    )

    # Nonroot MPI ranks return None and never generate duplicate figures.
    if run is None:
        return
    if isinstance(run, ReferenceRuns):         # reference = 'both': two independent runs
        print(run.summary(), flush=True)
        for r in (run.FM, run.AFM):
            make_plots(r)
        return
    make_plots(run)


def make_plots(run):
    # Save only THIS method's plots next to THIS method's numerical results.
    plot_dir = run.results_dir / "Plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    save_fig(plot_setup(run)[0], "01_device_setup", plot_dir)
    if run.method in ("frozen", "frozen_sup"):
        save_fig(plot_frozen_energy(run)[0], "07_frozen_energy", plot_dir)
    for k, fig in enumerate(plot_vertices(run)):
        save_fig(fig, f"02_delta_{'ij'[k]}", plot_dir)

    # This function returns a data dict but creates a Matplotlib figure.
    #plot_orbital_contributions(run.results_dir)
    #save_fig(plt.gcf(), "03_orbital_contributions", plot_dir)
    #save_fig(plot_exchange_kernel(run.results_dir), "04_exchange_kernel", plot_dir)
    #save_fig(plot_atomic_contributions(run.results_dir), "05_atomic_contributions", plot_dir)
    
    if SAVE_DOS and run.dos is not None:
        fig, _curves = plot_dos(run,energies=DOS_ENERGIES )          # plots the curves computed in parallel
        save_fig(fig, "06_reference_DOS", plot_dir)

    (plot_dir / "summary.txt").write_text(run.summary() + "\n")
    print(run.summary(), flush=True)
    print(f"Figures saved in {plot_dir}", flush=True)


if __name__ == "__main__":
    main()

