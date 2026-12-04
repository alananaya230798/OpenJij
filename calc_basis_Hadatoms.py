#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Basis-set convergence of the two-defect LKAG (H adatoms, 11-AGNR, n = 3).

Results go to basis_set_convergence/ (JSON, CSV, markdown table).
For every pair and basis: J with the FM and the AFM reference (run_exchange,
reference='both'), their mean, the deviation from the full SZP basis, the number of
device orbitals (and of the full DFT file) and the wall time. Rows are appended to a JSON file as soon as they
finish, so an interrupted run resumes where it stopped (the full basis is the slow one).

    mpirun -np 8 python calc_basis_table.py           # run / resume
    python calc_basis_table.py --table                # only print the table from the JSON

Basis names (J_dependencies.parse_basis):
    pz | pz+dpi (pz, dxz, dyz) | pz+dpi+dz2[R] (dz2 within R Ang of the anchors)
    pz+dz (pz, dxz, dyz, dz2 everywhere) | full (whole SZP basis = "All")
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*too many matches.*")

# =====================================================================
# INPUTS -- edit these only
# =====================================================================
HOME = Path("/home/cluster_mount/J_GNRs")
CC_FILE = "/home/Magnetic_Interactions/OpenJij/CC_40eV.TSCCEQ-Elec"
system_name = "GNR"
N_DIST = 3
PAIRS = [("H0", "H0"), ("H0", "H1"), ("H1", "H0")]
BASES = ["pz", "pz+dpi",
         "pz+dpi+dz2[0]", "pz+dpi+dz2[3]", "pz+dpi+dz2[5]", "pz+dpi+dz2[7]",
         "pz+dz"]
LABELS = {"pz": "pz", "pz+dpi": "pz+dπ", "pz+dz": "pz+dπ+dz² (all)"}
REGION_ASSIGN = "nearest"              # DFT devices
REGION_WMIN = 1e-3                     # eV
SPARSITY_ATOL = 1e-6
OUT_DIR = Path("basis_set_convergence")
OUT = OUT_DIR / f"basis_Hadatoms_n{N_DIST}.json"

INPUTS = dict(
    system_name=system_name,
    DEFECT_FILES={"H0": str(HOME / f"{system_name}_H0/siesta/siesta.fdf"),
                  "H1": str(HOME / f"{system_name}_H1/siesta/siesta.fdf")},
    PRISTINE_FILE=str(HOME / "Elec/siesta/siesta.fdf"),
    DEVICE_FILES={"FM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf"),
                  "AFM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf")},
)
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


def key(pair, basis):
    return f"{pair[0]}-{pair[1]}|{basis}"


def load():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return json.loads(OUT.read_text()) if OUT.is_file() else {}


def table(rows):
    """Markdown table; deviations relative to the full basis of the same pair/reference."""
    lines = []
    for pair in PAIRS:
        ref = rows.get(key(pair, "full"))
        lines.append(f"\n### {pair[0]}–{pair[1]}, n = {N_DIST}")
        lines.append("| Basis | orbitals (device / DFT file) | J_FM (meV) | ΔFM | J_AFM (meV) | ΔAFM "
                     "| J_mean (meV) | Δmean | time (s) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for b in BASES:
            r = rows.get(key(pair, b))
            if r is None:
                lines.append(f"| {label(b)} | – | – | – | – | – | – | – | – |")
                continue
            if "error" in r:
                lines.append(f"| {label(b)} | failed: {r['error'][:60]} |||||||| ")
                continue

            def dev(name):
                if ref is None or "error" in ref or b == "full":
                    return "–"
                return f"{100 * (r[name] / ref[name] - 1):+.2f} %"
            lines.append(f"| {label(b)} | {r['n_orbitals']} / {r.get('n_orbitals_dft', '?')} | {r['J_FM']:+.4f} | {dev('J_FM')} | "
                         f"{r['J_AFM']:+.4f} | {dev('J_AFM')} | {r['J_mean']:+.4f} | "
                         f"{dev('J_mean')} | {r['seconds']:.0f} |")
    return "\n".join(lines)


if "--table" in sys.argv:
    print(table(load()))
    raise SystemExit

from Exchange_Workflow import run_exchange         

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
except ImportError:
    comm = None
rank = comm.Get_rank() if comm is not None else 0

rows = load() if rank == 0 else None
if comm is not None:
    rows = comm.bcast(rows, root=0)

for pair in PAIRS:
    for basis in BASES:
        k = key(pair, basis)
        if k in rows and "error" not in rows[k]:
            continue
        if rank == 0:
            print(f"\n===== {pair[0]}-{pair[1]}  n={N_DIST}  basis {basis} =====", flush=True)
        if comm is not None:
            comm.Barrier()
        t0 = time.perf_counter()
        try:
            run = run_exchange("liechtenstein", basis=basis, n_dist=N_DIST,
                               defect_i=pair[0], defect_j=pair[1], inputs=INPUTS,
                               cc_file=CC_FILE, reference="both",
                               region="disjoint", region_assign=REGION_ASSIGN,
                               region_wmin=REGION_WMIN, sparsity_atol=SPARSITY_ATOL,
                               orbital_resolved=False, write_results=False,
                               verbose=(rank == 0), comm=comm)
            row = None
            if rank == 0:
                row = dict(pair=f"{pair[0]}-{pair[1]}", basis=basis,
                           J_FM=run.J_FM, J_AFM=run.J_AFM, J_mean=run.J_mean,
                           n_orbitals=int(run.FM.H.no),
                           n_orbitals_dft=int(_dft_orbitals(pair)),
                           n_atoms=int(run.FM.H.na),
                           n_region=[int(len(o)) for o in run.FM.obj.orbs],
                           seconds=time.perf_counter() - t0)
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
        cols = ["pair", "basis", "J_FM", "J_AFM", "J_mean", "n_orbitals", "n_orbitals_dft",
                "n_atoms", "n_region", "seconds", "error"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    print(f"\nsaved {OUT}, .csv and .md in {OUT_DIR}/")
