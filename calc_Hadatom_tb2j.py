#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TB2J vs periodic OpenJij (LKAG) for two H adatoms, same inputs as calc_Hadatom.py.

For one defect pair this script runs:
  1. OpenJij periodic LKAG with the on-site vertex (vertex='onsite'), the TB2J definition.
  2. TB2J on the SAME reduced sisl Hamiltonian, k grid, regions and temperature (tb2j_bridge).
  3. Optionally OpenJij periodic LKAG with the full region vertex (vertex='full'), the
     OpenJij default, which also keeps the inter-atomic Delta inside each region.

Outputs (folder Examples/HydrogenAdatomInGNR/<BASIS>_tb2j/):
  Results_<i>_<j>_n<n>_disjoint_periodic_onsite/   OpenJij run (as calc_Hadatom.py) + Plots/
      TB2J/                                         TB2J's own files (exchange.out, TB2J.pickle, ...)
      TB2J/pairs_openjij_convention.csv             atom-pair contributions (a in I, b in J, R)
      TB2J/tb2j_vs_openjij.json                     the J values and settings
  Results_<i>_<j>_n<n>_disjoint_periodic/           OpenJij full-vertex run (RUN_FULL)

Run:
    mpirun -np 8 python calc_Hadatom_tb2j.py                 # OpenJij uses all ranks, TB2J rank 0
    python calc_Hadatom_tb2j.py H0 H0 3 pz                   # DEFECT_I DEFECT_J N_DIST BASIS
"""
from pathlib import Path
import contextlib
import csv
import io
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")  # save figures on clusters without a graphical display
from matplotlib import pyplot as plt
import numpy as np

try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD
except ImportError:                     # serial run without mpi4py
    COMM = None

from Exchange_Workflow import run_exchange
from plot_dependencies import plot_setup, plot_vertices
import tb2j_bridge as TB

# =====================================================================
# INPUTS -- edit these only
# =====================================================================
system_name = "GNR"
HOME = Path("/home/cluster_mount/J_GNRs")
CC_FILE = "/home/Magnetic_Interactions/OpenJij/CC_40eV.TSCCEQ-Elec"

BASIS = "pz+dz"                # pz, pz+dz, pz+dpi, pz+dpi+dz2, ...
ALIGN = "vb"
TRANSPORT_AXIS = 0

# Regions (periodic mode: disjoint, nearest defect, minimum image)
REGION_WEIGHT = "delta"        # 'delta' (||Delta_aa||_F per atom, eV) or 'mulliken' (|m_a|, muB)
REGION_WMIN = 0.05             # TB2J cost grows with the number of spins: keep the regions small
SPARSITY_ATOL = 1e-6

# Periodic LKAG
LKAG_REFERENCE = "FM"          # 'FM' or 'AFM' (the two-defect DFT file used)
TIME_REVERSAL = True           # fold k and -k exactly (OpenJij only; TB2J uses the full grid)
KGRID = None                   # None -> kgrid_Monkhorst_Pack of the DFT file (must be odd, Gamma-centred)
TEMPERATURE_CHECK = "error"    # contour T vs ElectronicTemperature: 'error', 'warn', 'off'

# TB2J
TB2J_SMEARING_K = None         # None -> temperature of the contour (same as OpenJij)
TB2J_NZ = None                 # None -> 200 below 80 K, else 100 (Ozaki contour points)
TB2J_COMPACT = True            # Green's functions only on the magnetic orbitals (same numbers, faster)
RUN_FULL = True                # also the OpenJij full-vertex periodic run

# Defects
DEFECT_I = "H0"
DEFECT_J = "H0"
N_DIST = 3
defect_type = "adatom"
adatom_species = "H"
defect_dict = {
    "H0": {"file": HOME / f"{system_name}_H0/siesta/siesta.fdf"},
    "H1": {"file": HOME / f"{system_name}_H1/siesta/siesta.fdf"},
    "H2": {"file": HOME / f"{system_name}_H2/siesta/siesta.fdf"},
    "H3": {"file": HOME / f"{system_name}_H3/siesta/siesta.fdf"},
}
PRISTINE_FILE = HOME / "Elec/siesta/siesta.fdf"
DEVICE_FILES = {
    "FM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf"),
    "AFM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf"),
}

# Optional command-line arguments
if len(sys.argv) == 5:
    DEFECT_I, DEFECT_J, n_dist_arg, BASIS = sys.argv[1:]
    N_DIST = int(n_dist_arg)
elif len(sys.argv) != 1:
    raise SystemExit("Usage: python calc_Hadatom_tb2j.py [DEFECT_I DEFECT_J N_DIST BASIS]")

folder = Path("Examples/HydrogenAdatomInGNR") / f"{BASIS}_tb2j"
base_name = f"Results_{DEFECT_I}_{DEFECT_J}_n{N_DIST}_disjoint_periodic"
if LKAG_REFERENCE == "AFM":
    base_name += "_AFMref"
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


def make_plots(run):
    plot_dir = run.results_dir / "Plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    save_fig(plot_setup(run), "01_device_setup", plot_dir)
    for k, fig in enumerate(plot_vertices(run)):
        save_fig(fig, f"02_delta_{'ij'[k]}", plot_dir)
    (plot_dir / "summary.txt").write_text(run.summary() + "\n")


def periodic_run(vertex, results_name, inputs):
    return run_exchange(
        method="liechtenstein", basis=BASIS, n_dist=N_DIST, defect_i=DEFECT_I, defect_j=DEFECT_J,
        inputs=inputs, cc_file=CC_FILE, folder=folder, results_name=results_name,
        defect_type=defect_type, adatom_species=adatom_species, downfold=False,
        region="disjoint", region_weight=REGION_WEIGHT, region_wmin=REGION_WMIN,
        vertex=vertex, temperature_check=TEMPERATURE_CHECK, sparsity_atol=SPARSITY_ATOL,
        builder_kwargs={"axis": TRANSPORT_AXIS}, reference=LKAG_REFERENCE, periodic=True,
        time_reversal=TIME_REVERSAL, kgrid=KGRID, align=ALIGN, orbital_resolved=True,
        write_results=True, verbose=True, comm=COMM)


def write_pairs(res, run, path):
    """Atom-pair contributions -2 raw_ab(R) (OpenJij convention, meV), a in I, b in J."""
    g = run.obj.H.geometry
    I, J = (set(np.unique(g.o2a(o)).tolist()) for o in run.obj.orbs)
    sign = -1.0 if LKAG_REFERENCE == "AFM" else 1.0
    rows = [(a, b, R, -2.0 * sign * v, res.J[(R, a, b)])
            for (R, a, b), v in res.raw.items() if a in I and b in J]
    rows.sort(key=lambda r: -abs(r[3]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["atom_i", "atom_j", "R", "J_openjij_convention_meV", "J_tb2j_convention_meV",
                    "m_i_tb2j", "m_j_tb2j", "distance_Ang"])
        for a, b, R, jo, jt in rows:
            d = np.linalg.norm(g.xyz[b] + np.asarray(R) @ g.cell - g.xyz[a])
            w.writerow([a, b, "%d %d %d" % tuple(R), f"{jo:.8f}", f"{jt:.8f}",
                        f"{res.spin[a]:.4f}", f"{res.spin[b]:.4f}", f"{d:.4f}"])
    return len(rows)


def main():
    rank = COMM.Get_rank() if COMM is not None else 0
    file = Path(DEVICE_FILES[LKAG_REFERENCE].format(defect_i=DEFECT_I, defect_j=DEFECT_J,
                                                    n_dist=N_DIST, system_name=system_name))
    if not file.is_file():
        raise FileNotFoundError(f"Missing {LKAG_REFERENCE} two-defect file: {file}")
    inputs = {"system_name": system_name, "PRISTINE_FILE": str(PRISTINE_FILE),
              "DEVICE_FILES": {LKAG_REFERENCE: str(file)},
              "DEFECT_FILES": {k: str(v["file"]) for k, v in defect_dict.items()}}

    # 1. OpenJij, on-site vertex (TB2J definition); all MPI ranks
    on = periodic_run("onsite", base_name + "_onsite", inputs)

    # 2. TB2J on rank 0 (serial), on the Hamiltonian and regions of run 1
    out = None
    if rank == 0:
        make_plots(on)
        tb_dir = on.results_dir / "TB2J"
        tb_dir.mkdir(parents=True, exist_ok=True)
        print("\n========== TB2J ==========", flush=True)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            out = TB.tb2j_from_run(on, smearing_K=TB2J_SMEARING_K, nz=TB2J_NZ,
                                   output_path=str(tb_dir), compact=TB2J_COMPACT)
        t_tb2j = time.time() - t0
        (tb_dir / "tb2j_stdout.txt").write_text(log.getvalue())
        n_pairs = write_pairs(out["tb2j"], on, tb_dir / "pairs_openjij_convention.csv")
        print(f"Spins:              {out['n_spins']} atoms (regions of the OpenJij run)")
        print(f"Contour:            Ozaki, nz = {out['nz']}, smearing {out['smearing_K']:g} K")
        print(f"J TB2J:             {out['J_tb2j']:+.6f} meV   ({t_tb2j:.0f} s, {n_pairs} pair terms)")
        print(f"J OpenJij onsite:   {out['J_openjij']:+.6f} meV")
        print(f"Relative difference:{abs(out['J_tb2j'] / out['J_openjij'] - 1):.2e}")
        print("========================================", flush=True)
    if COMM is not None:
        COMM.Barrier()

    # 3. OpenJij, full region vertex; all MPI ranks
    full = periodic_run("full", base_name, inputs) if RUN_FULL else None

    if rank == 0:
        if full is not None:
            make_plots(full)
        summary = dict(
            defect_i=DEFECT_I, defect_j=DEFECT_J, n_dist=N_DIST, basis=BASIS,
            reference=LKAG_REFERENCE, region_weight=REGION_WEIGHT, region_wmin=REGION_WMIN,
            kgrid=list(on.obj.kgrid), time_reversal_openjij=TIME_REVERSAL,
            distance_Ang=float(on.obj.anchor_distance), n_spins=out["n_spins"],
            tb2j_smearing_K=out["smearing_K"], tb2j_nz=out["nz"], tb2j_seconds=round(t_tb2j, 1),
            J_tb2j_meV=out["J_tb2j"], J_openjij_onsite_meV=out["J_openjij"],
            J_openjij_full_meV=None if full is None else full.J_meV,
            openjij_onsite_results=str(on.results_dir),
            openjij_full_results=None if full is None else str(full.results_dir),
            convention="J = (E_FM - E_AFM)/2, J < 0 ferromagnetic (OpenJij); "
                       "TB2J J_ab in TB2J/exchange.out uses E = -sum J_ab e_a.e_b (J > 0 FM)")
        (on.results_dir / "TB2J" / "tb2j_vs_openjij.json").write_text(json.dumps(summary, indent=2))

        print("\n========== TB2J vs OpenJij (periodic) ==========")
        print(f"Pair:               {DEFECT_I}-{DEFECT_J}, n = {N_DIST}, d = {summary['distance_Ang']:.3f} Ang, "
              f"basis {BASIS}, {LKAG_REFERENCE} reference")
        print(f"TB2J:               {out['J_tb2j']:+.6f} meV")
        print(f"OpenJij onsite:     {out['J_openjij']:+.6f} meV")
        if full is not None:
            print(f"OpenJij full:       {full.J_meV:+.6f} meV  (inter-atomic Delta inside the regions included)")
        print(f"Saved:              {on.results_dir / 'TB2J'}")
        print("========================================", flush=True)


if __name__ == "__main__":
    main()
