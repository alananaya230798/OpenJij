#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Basis-set convergence of the two-defect LKAG (H adatoms, 11-AGNR, n = 3).

Results go to basis_set_convergence/ (JSON, CSV, markdown table).
For every pair and basis: J of the two-defect DFT device (LKAG) with the AUTOMATIC
magnetic reference (Lieb's sublattice rule: anchors on the same sublattice -> FM DFT file,
opposite sublattices -> AFM DFT file), the deviation from the reference basis (REF_BASIS),
the number of device orbitals (and of the full DFT file) and the wall time. Rows are appended to a JSON file as soon as they
finish, so an interrupted run resumes where it stopped (the full basis is the slow one).

    mpirun -np 8 python calc_basis_Hadatoms.py           # run / resume
    python calc_basis_Hadatoms.py --table                # only print the table from the JSON

Basis names (oj_device.parse_basis):
    pz | 
    pz+dpi (pz, dxz, dyz) | 
    pz+dpi+dz2[R] (dz2 within R Ang of the anchors)
    pz+dz (pz, dxz, dyz, dz2 everywhere) | 
    full (whole SZP basis = "All")
"""
import json
import sys
import time
import warnings
from pathlib import Path
OPENJIJ = (Path(__file__).resolve().parent / "../Modules").resolve()   # folder with the oj_*.py modules
sys.path.insert(0, str(OPENJIJ))

warnings.filterwarnings("ignore", message=".*too many matches.*")

# =====================================================================
# INPUTS -- edit these only
# =====================================================================
HOME = Path("/home/cluster_mount/J_GNRs")
CC_FILE = "/home/Magnetic_Interactions/OpenJij/ComplexContour/CC_40eV.TSCCEQ-Elec"
system_name = "GNR"
N_DIST = 3
PAIRS = [("H0", "H0"), ("H0", "H1")]
BASES = [
         "pz", 
         "pz+dpi",
         "pz+dpi+dz2[0]", 
         "pz+dpi+dz2[5]", 
         "pz+dz",
         "pz+dpi+sigma[5]",
         "full"]   

REF_BASIS = "full"

LABELS = {"pz": "pz", "pz+dpi": "pz+dπ", "pz+dz": "pz+dπ+dz² (all)", "full": "full SZP"}
METHOD = "liechtenstein"     # two-defect DFT device (LKAG)
# reference: chosen per pair by auto_reference() below (run_exchange's reference='auto' exists only
# for the superposition methods, so for the DFT device the script picks the FM or AFM file itself)
SELF_ENERGY_MODE = "compute"
REGION_ASSIGN = "nearest"              # DFT devices
REGION_WMIN = 1e-3                     # eV
SPARSITY_ATOL = 1e-6

INPUTS = dict(
    system_name=system_name,
    DEFECT_FILES={"H0": str(HOME / f"{system_name}_H0/siesta/siesta.fdf"),
                  "H1": str(HOME / f"{system_name}_H1/siesta/siesta.fdf"),
                  "H2": str(HOME / f"{system_name}_H2/siesta/siesta.fdf"),
                  "H3": str(HOME / f"{system_name}_H3/siesta/siesta.fdf"),
                 },
    PRISTINE_FILE=str(HOME / "Elec/siesta/siesta.fdf"),
    DEVICE_FILES={"FM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf"),
                  "AFM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf")})

RESULTS = Path("../Results/HydrogenAdatomInGNR") / f"Basis_set_convergence"   # run_exchange folders                                            # summary JSON/CSV/md
OUT = RESULTS / f"basis_Hadatoms_n{N_DIST}.json"

# =====================================================================

def label(b):
    if b in LABELS:
        return LABELS[b]
    if b.startswith("pz+dpi+dz2"):
        return "pz+dπ+dz²" + b[len("pz+dpi+dz2"):].replace("]", " Å]")
    return b


def _dft_orbitals(pair):
    """Orbitals of the full SZP two-defect DFT Hamiltonian (FM file)."""
    import sisl
    f = INPUTS["DEVICE_FILES"]["FM"].format(defect_i=pair[0], defect_j=pair[1], n_dist=N_DIST)
    return sisl.get_sile(f).read_geometry().no


def auto_reference(pair):
    """'FM' or 'AFM' for a pair of H adatoms by Lieb's rule (same as reference='auto' of the
    superposition methods): FM if the two carbons under the H atoms are on the same sublattice
    of the bipartite carbon network, AFM otherwise. Read from the FM two-defect DFT file."""
    import numpy as np
    import sisl
    import oj_device as ojd
    f = INPUTS["DEVICE_FILES"]["FM"].format(defect_i=pair[0], defect_j=pair[1], n_dist=N_DIST)
    g = sisl.get_sile(f).read_geometry()
    ads = ojd.detect_adatoms(f, species="H", expect=2)
    carbons = np.flatnonzero(np.asarray(g.atoms.Z) == 6)
    anchors = [int(carbons[np.argmin(np.linalg.norm(g.xyz[carbons] - g.xyz[a.index], axis=1))]) for a in ads]
    si, sj = ojd.host_sublattices(g, anchors)
    return "FM" if si == sj else "AFM"


def run_folder(pair, basis):
    """One results folder per basis and pair: run_exchange writes <folder>/<results_name> (one reference)."""
    tag = basis.replace("+", "_").replace("[", "").replace("]", "A")       # pz_dpi_dz25A
    return RESULTS / tag, f"{pair[0]}_{pair[1]}_n{N_DIST}"


def key(pair, basis):
    return f"{pair[0]}-{pair[1]}|{basis}"

def load():
    RESULTS.mkdir(parents=True, exist_ok=True)
    return json.loads(OUT.read_text()) if OUT.is_file() else {}

def table(rows):
    """Markdown table; deviations relative to REF_BASIS of the same pair."""
    lines = []
    
    for pair in PAIRS:
        ref = rows.get(key(pair, REF_BASIS))
        refname = ref.get("reference", "?") if ref else "?"
        lines.append(f"\n### {pair[0]}–{pair[1]}, n = {N_DIST}, reference {refname} (auto)")
        lines.append(f"| Basis | orbitals (device / DFT file) | J (meV) | Δ vs {label(REF_BASIS)} | in-gap count | time (s) |")
        lines.append("|---|---|---|---|---|---|")
        for b in BASES:
            r = rows.get(key(pair, b))
            if r is None:
                lines.append(f"| {label(b)} | – | – | – | – | – |")
                continue
            if "error" in r:
                lines.append(f"| {label(b)} | failed: {r['error'][:60]} ||||| ")
                continue
            dev = ("–" if ref is None or "error" in ref or b == REF_BASIS
                   else f"{100 * (r['J'] / ref['J'] - 1):+.2f} %")
            gap = {True: "ok", False: "levels misplaced"}.get(r.get("in_gap_ok"), "–")
            lines.append(f"| {label(b)} | {r['n_orbitals']} / {r.get('n_orbitals_dft', '?')} | "
                         f"{r['J']:+.4f} | {dev} | {gap} | {r['seconds']:.0f} |")
    return "\n".join(lines)


if "--table" in sys.argv:
    print(table(load()))
    raise SystemExit

from oj_exchange import run_exchange         


try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
except ImportError:
    comm = None
rank = comm.Get_rank() if comm is not None else 0

rows = load() if rank == 0 else None
if comm is not None:
    rows = comm.bcast(rows, root=0)

REFS = {}
for pair in PAIRS:
    REFS[pair] = auto_reference(pair) if rank == 0 else None
    if comm is not None:
        REFS[pair] = comm.bcast(REFS[pair], root=0)
    if rank == 0:
        print(f"{pair[0]}-{pair[1]}: anchors on the {'same' if REFS[pair] == 'FM' else 'opposite'} "
              f"sublattice -> {REFS[pair]} reference", flush=True)

for pair in PAIRS:
    for basis in BASES:
        k = key(pair, basis)
        if k in rows and "error" not in rows[k]:
            if rank == 0:
                print(f"SKIPPING: {k} (already completed)", flush=True)
            continue
        if rank == 0:
            print(f"\n===== {pair[0]}-{pair[1]}  n={N_DIST}  basis {basis} =====", flush=True)
        if comm is not None:
            comm.Barrier()
        t0 = time.perf_counter()
        folder, results_name = run_folder(pair, basis)
        try:
            run = run_exchange(METHOD, basis=basis, n_dist=N_DIST,
                               defect_i=pair[0], defect_j=pair[1], 
                               inputs=INPUTS,
                               cc_file=CC_FILE, reference=REFS[pair],
                               region="disjoint", region_assign=REGION_ASSIGN,
                               region_wmin=REGION_WMIN, sparsity_atol=SPARSITY_ATOL,
                               orbital_resolved=False,
                               folder=str(folder),
                               results_name=results_name,
                               write_results=True,
                               self_energy_mode=SELF_ENERGY_MODE,
                               # a basis scan must also run the small bases, whose in-gap H levels can be
                               # misplaced: report it (in_gap_ok in the table) instead of stopping (default 'error')
                               in_gap_check="warn",
                               verbose=(rank == 0), comm=comm)
            row = None
            if rank == 0:
                row = dict(pair=f"{pair[0]}-{pair[1]}", basis=basis, reference=REFS[pair],
                           J=run.J_meV,                    # J = (E_FM - E_AFM)/2 in both references
                           n_orbitals=int(run.H.no),
                           n_orbitals_dft=int(_dft_orbitals(pair)),
                           n_atoms=int(run.H.na),
                           n_region=[int(len(o)) for o in run.obj.orbs],
                           mu_eV=float(run.mu),        # contour end (own Fermi level of the DFT file)
                           in_gap_ok=bool(run.fermi.ok) if run.fermi is not None else None,
                           seconds=time.perf_counter() - t0,
                           results_dir=str(run.results_dir))
        except Exception as exc:                     # keep going; the row is retried next run
            row = dict(pair=f"{pair[0]}-{pair[1]}", basis=basis,
                       error=f"{type(exc).__name__}: {exc}")
            if rank == 0:
                print("FAILED:", row["error"], flush=True)
        if rank == 0:
            rows[k] = row
            OUT.write_text(json.dumps(rows, indent=2))
        if comm is not None:
            rows = comm.bcast(rows, root=0)

if rank == 0:
    print(table(rows))
    Path(OUT.with_suffix(".md")).write_text(table(rows) + "\n")
    import csv
    with open(OUT.with_suffix(".csv"), "w", newline="") as fh:
        cols = ["pair", "basis", "reference", "J", "n_orbitals", "n_orbitals_dft",
                "n_atoms", "n_region", "seconds", "error"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    print(f"\nsaved {OUT}, .csv and .md in {RESULTS}/")