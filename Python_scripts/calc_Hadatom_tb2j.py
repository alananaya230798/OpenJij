#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TB2J benchmark of OpenJij LKAG for two H adatoms: periodic (both vertices, cell by cell)
and device (both vertices), with a summary table and timings.

For every pair and basis:
  1. OpenJij periodic LKAG, vertex_projection='atomic' (TB2J's definition), cell_resolved=True
  2. TB2J on the SAME reduced sisl Hamiltonian, k grid, regions and temperature as run 1
     (oj_periodic TB2J bridge; rank 0 only)
  3. OpenJij periodic LKAG, vertex_projection='lp' (OpenJij default, Local Projection), cell_resolved=True
  4. OpenJij device LKAG (electrodes), vertex_projection='atomic' and 'lp'
The magnetic reference is chosen per pair by Lieb's sublattice rule (FM for anchors on the
same sublattice, AFM otherwise)

What the comparisons isolate (J = (E_FM - E_AFM)/2, J < 0 FM):
  TB2J vs periodic atomic       TB2J's band window (E <= E_F + 5.1 eV) and its contour
  periodic total vs J_ij(R=0)   periodic images (sum over R != 0)
  periodic J_ij(0) vs device    boundary, alignment and k sampling (should be ~0)
  atomic vs lp                  inter-atomic Delta inside each region and the half bonds
                                crossing the region surfaces (Local Projection)

Outputs (RESULTS = ../Results/HydrogenAdatomInGNR/tb2j_benchmark):
  tb2j_benchmark_n<n>.json / .csv / .md     summary rows (written after every pair; resumes)
  <basis>/<i>_<j>_n<n>/
      periodic_atomic/   OpenJij run (+ TB2J/ : TB2J's own files and pairs_openjij_convention.csv)
      periodic_lp/     OpenJij run
      device_atomic/     OpenJij run
      device_lp/       OpenJij run
      cells.csv          J per cell R: OpenJij atomic, OpenJij lp, TB2J (i-j, i-i, j-j)
      summary.json       this pair's numbers and timings

Run:
    mpirun -np 8 python calc_Hadatom_tb2j.py      # OpenJij on all ranks, TB2J on rank 0
    python calc_Hadatom_tb2j.py --table           # only print the summary table
"""
from pathlib import Path
import contextlib
import csv
import io
import json
import sys
import time
import warnings

OPENJIJ = (Path(__file__).resolve().parent / "../Modules").resolve()   # folder with the oj_*.py modules
sys.path.insert(0, str(OPENJIJ))
warnings.filterwarnings("ignore", message=".*too many matches.*")

import numpy as np

# =====================================================================
# INPUTS -- edit these only
# =====================================================================
system_name = "GNR"
HOME = Path("/home/cluster_mount/J_GNRs")
CC_FILE = "/home/Magnetic_Interactions/OpenJij/ComplexContour/CC_40eV.TSCCEQ-Elec"

N_DIST = 3
PAIRS = [("H0", "H0"), ("H0", "H1")]
BASES =  ["pz+dpi+dz2[5]"]                
REFERENCE = "auto"            

# Regions (disjoint; nearest defect; minimum image in the periodic cell)
REGION_WEIGHT = "delta"        # 'delta' (||Delta_aa||_F per atom, eV) or 'mulliken' (|m_a|, muB)
REGION_WMIN = 1e-3             # TB2J cost grows with the number of spins (~n^2)
SPARSITY_ATOL = 1e-6
ALIGN = "vb"
TRANSPORT_AXIS = 0

# Periodic LKAG
TIME_REVERSAL = True           # fold k and -k exactly (OpenJij only; TB2J uses the full grid)
KGRID = None                   # None -> k grid of the DFT file (odd, Gamma-centred)
TEMPERATURE_CHECK = "error"    # contour T vs ElectronicTemperature: 'error', 'warn', 'off'
RUN_DEVICE = True              # also the device (electrode) runs, both vertices

# TB2J
TB2J_SMEARING_K = None         # None -> temperature of the contour (same as OpenJij)
TB2J_NZ = None                 # None -> 200 below 80 K, else 100 (Ozaki poles)
TB2J_COMPACT = True            # Green's functions only on the magnetic orbitals (same numbers, faster)

INPUTS = dict(
    system_name=system_name,
    PRISTINE_FILE=str(HOME / "Elec/siesta/siesta.fdf"),
    DEFECT_FILES={k: str(HOME / f"{system_name}_{k}/siesta/siesta.fdf") for k in ("H0", "H1", "H2", "H3")},
    DEVICE_FILES={"FM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf"),
                  "AFM": str(HOME / "J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf")})

RESULTS = (Path(__file__).resolve().parent / "../Results/HydrogenAdatomInGNR" / "tb2j_benchmark").resolve()
OUT = RESULTS / f"tb2j_benchmark_n{N_DIST}.json"
# =====================================================================
# End of inputs
# =====================================================================

def basis_tag(basis):
    return basis.replace("+", "_").replace("[", "").replace("]", "A")      # pz_dpi_dz25A

def pair_dir(pair, basis):
    return RESULTS / basis_tag(basis) / f"{pair[0]}_{pair[1]}_n{N_DIST}"

def key(pair, basis):
    return f"{pair[0]}-{pair[1]}|{basis}"

def load():
    RESULTS.mkdir(parents=True, exist_ok=True)
    return json.loads(OUT.read_text()) if OUT.is_file() else {}

def auto_reference(pair):
    """'FM' or 'AFM' by Lieb's sublattice rule for two H adatoms (same as calc_basis_Hadatoms.py)."""
    if REFERENCE != "auto":
        return REFERENCE
    import sisl
    import oj_device as ojd
    f = INPUTS["DEVICE_FILES"]["FM"].format(defect_i=pair[0], defect_j=pair[1], n_dist=N_DIST)
    g = sisl.get_sile(f).read_geometry()
    ads = ojd.detect_adatoms(f, species="H", expect=2)
    carbons = np.flatnonzero(np.asarray(g.atoms.Z) == 6)
    anchors = [int(carbons[np.argmin(np.linalg.norm(g.xyz[carbons] - g.xyz[a.index], axis=1))]) for a in ads]
    si, sj = ojd.host_sublattices(g, anchors)
    return "FM" if si == sj else "AFM"


def lkag(pair, basis, ref, vertex, periodic, comm):
    """One OpenJij LKAG run; returns (run, seconds). Periodic runs are split by cell."""
    name = f"{'periodic' if periodic else 'device'}_{vertex}"
    t0 = time.perf_counter()
    kw = dict(time_reversal=TIME_REVERSAL, kgrid=KGRID, cell_resolved=True) if periodic else {}
    run = run_exchange(
        "liechtenstein", basis=basis, n_dist=N_DIST, defect_i=pair[0], defect_j=pair[1],
        inputs=INPUTS, cc_file=CC_FILE, folder=str(pair_dir(pair, basis)), results_name=name,
        defect_type="adatom", adatom_species="H", downfold=False,
        region="disjoint", region_assign="nearest", region_weight=REGION_WEIGHT, region_wmin=REGION_WMIN,
        vertex_projection=vertex, temperature_check=TEMPERATURE_CHECK, sparsity_atol=SPARSITY_ATOL,
        builder_kwargs={"axis": TRANSPORT_AXIS}, reference=ref, periodic=periodic, align=ALIGN,
        orbital_resolved=False, write_results=True, verbose=False, comm=comm, **kw)
    return run, time.perf_counter() - t0


def tb2j_cells(res, run, ref):
    """TB2J pair data summed per cell, OpenJij convention (meV): i-j (flipped for the AFM
    reference, as region_J), and the self images i-i, j-j (never flipped: a defect and its copy
    are parallel). R = 0 of i-i, j-j: intra-region binding = half the ordered sum (each pair is
    listed twice)."""
    g = run.obj.H.geometry
    I, J = (set(np.unique(g.o2a(o)).tolist()) for o in run.obj.orbs)
    sgn = -1.0 if ref == "AFM" else 1.0
    out = {"ij": {}, "ii": {}, "jj": {}}
    for (R, a, b), v in res.raw.items():
        r = int(R[TRANSPORT_AXIS])
        for name, A, B, f in (("ij", I, J, sgn), ("ii", I, I, 1.0), ("jj", J, J, 1.0)):
            if a in A and b in B:
                out[name][r] = out[name].get(r, 0.0) - 2.0 * f * v
    for name in ("ii", "jj"):
        if 0 in out[name]:
            out[name][0] *= 0.5
    return out


def write_pairs(res, run, ref, path):
    """Atom-pair contributions between the regions, -2 raw_ab(R) (OpenJij convention, meV)."""
    g = run.obj.H.geometry
    I, J = (set(np.unique(g.o2a(o)).tolist()) for o in run.obj.orbs)
    sign = -1.0 if ref == "AFM" else 1.0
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


def write_cells(path, on, lp, tb):
    """cells.csv: one row per R; R = 0 of the self columns is the intra-region binding."""
    r1, r2 = on.result, lp.result
    Rs = [int(x) for x in r1.cell_R]
    order = sorted(range(len(Rs)), key=lambda m: (abs(Rs[m]), Rs[m]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["R", "d_ij_Ang",
                    "ij_atomic", "ij_lp", "ij_tb2j",
                    "ii_atomic", "ii_lp", "ii_tb2j",
                    "jj_atomic", "jj_lp", "jj_tb2j", "note"])
        for m in order:
            R = Rs[m]
            w.writerow([R, f"{r1.cell_distance[m]:.4f}"]
                       + [f"{x:.8f}" for n, key_ in enumerate(("ij", "ii", "jj"))
                          for x in (r1.J_cell_meV[n, m], r2.J_cell_meV[n, m], tb[key_].get(R, 0.0))]
                       + ["ii/jj: intra-region binding (comparison only)" if R == 0 else ""])

def table(rows):
    """Markdown summary (meV, s)."""
    lines = []
    for basis in BASES:
        lines.append(f"\n### basis {basis}, n = {N_DIST}, regions >= {REGION_WMIN * 1000:g} meV")
        lines.append("| pair | ref | spins | TB2J | periodic atomic | J_ij(0) atomic | images | device atomic "
                     "| periodic lp | J_ij(0) lp | device lp | TB2J vs atomic | atomic vs lp "
                     "| t OpenJij (s) | t TB2J (s) |")
        lines.append("|" + "---|" * 15)
        for pair in PAIRS:
            r = rows.get(key(pair, basis))
            if r is None:
                lines.append(f"| {pair[0]}-{pair[1]} |" + " – |" * 14)
                continue
            if "error" in r:
                lines.append(f"| {pair[0]}-{pair[1]} | failed: {r['error'][:70]} |" + "|" * 13)
                continue
            f = lambda x: "–" if x is None else f"{x:+.5f}"
            pct = lambda a, b: "–" if a is None or b is None else f"{100 * (a / b - 1):+.2f} %"
            lines.append(
                f"| {r['pair']} | {r['reference']} | {r['n_spins']} | {f(r['J_tb2j'])} | {f(r['J_periodic_atomic'])} "
                f"| {f(r['J0_atomic'])} | {f(r['images_atomic'])} | {f(r['J_device_atomic'])} "
                f"| {f(r['J_periodic_lp'])} | {f(r['J0_lp'])} | {f(r['J_device_lp'])} "
                f"| {pct(r['J_tb2j'], r['J_periodic_atomic'])} | {pct(r['J_periodic_atomic'], r['J_periodic_lp'])} "
                f"| {r['t_openjij']:.0f} | {r['t_tb2j']:.0f} |")
    lines.append("\nJ in meV, J = (E_FM - E_AFM)/2 (J < 0 FM). images = sum over R != 0 of the periodic "
                 "atomic run; J_ij(0) = direct pair; cells.csv in each pair folder has all R. The R = 0 "
                 "self entries (intra-region binding, comparison only) differ strongly from TB2J's: TB2J "
                 "keeps only the bands below E_F + 5.1 eV, which matters for neighbouring atoms.")
    return "\n".join(lines)


if "--table" in sys.argv:
    print(table(load()))
    raise SystemExit

from oj_exchange import run_exchange
import oj_periodic as TB          # periodic LKAG helpers + TB2J bridge

try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD
except (ImportError, RuntimeError):     # serial run without mpi4py (or without an MPI library)
    COMM = None
rank = COMM.Get_rank() if COMM is not None else 0

rows = load() if rank == 0 else None
if COMM is not None:
    rows = COMM.bcast(rows, root=0)

for basis in BASES:
    for pair in PAIRS:
        k = key(pair, basis)
        if k in rows and "error" not in rows[k]:
            continue
        ref = auto_reference(pair) if rank == 0 else None
        if COMM is not None:
            ref = COMM.bcast(ref, root=0)
        if rank == 0:
            print(f"\n===== {pair[0]}-{pair[1]}  n={N_DIST}  basis {basis}  {ref} reference =====", flush=True)
        row = None
        try:
            T = {}
            # 1. periodic, on-site vertex (TB2J's definition)
            on, T["periodic_atomic"] = lkag(pair, basis, ref, "atomic", True, COMM)
            # 2. TB2J on the Hamiltonian and regions of run 1 (rank 0)
            out, tb = None, None
            if rank == 0:
                tb_dir = on.results_dir / "TB2J"
                tb_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    out = TB.tb2j_from_run(on, smearing_K=TB2J_SMEARING_K, nz=TB2J_NZ,
                                           output_path=str(tb_dir), compact=TB2J_COMPACT)
                T["tb2j"] = time.perf_counter() - t0
                (tb_dir / "tb2j_stdout.txt").write_text(log.getvalue())
                write_pairs(out["tb2j"], on, ref, tb_dir / "pairs_openjij_convention.csv")
                tb = tb2j_cells(out["tb2j"], on, ref)
            if COMM is not None:
                COMM.Barrier()
            # 3. periodic, lp vertex
            lp, T["periodic_lp"] = lkag(pair, basis, ref, "lp", True, COMM)
            # 4. device (electrodes), both vertices
            dev_on = dev_lp = None
            if RUN_DEVICE:
                dev_on, T["device_atomic"] = lkag(pair, basis, ref, "atomic", False, COMM)
                dev_lp, T["device_lp"] = lkag(pair, basis, ref, "lp", False, COMM)

            if rank == 0:
                write_cells(pair_dir(pair, basis) / "cells.csv", on, lp, tb)
                R_on, R_lp = list(on.result.cell_R), list(lp.result.cell_R)
                J0_on = float(on.result.J_cell_meV[0, R_on.index(0)])
                J0_lp = float(lp.result.J_cell_meV[0, R_lp.index(0)])
                row = dict(
                    pair=f"{pair[0]}-{pair[1]}", basis=basis, reference=ref, n_dist=N_DIST,
                    region_wmin=REGION_WMIN, n_spins=out["n_spins"], kgrid=list(on.obj.kgrid),
                    distance_Ang=float(on.obj.anchor_distance),
                    J_tb2j=out["J_tb2j"], J_tb2j_cell0=tb["ij"].get(0),
                    J_periodic_atomic=on.J_meV, J0_atomic=J0_on, images_atomic=on.J_meV - J0_on,
                    J_periodic_lp=lp.J_meV, J0_lp=J0_lp, images_lp=lp.J_meV - J0_lp,
                    J_device_atomic=None if dev_on is None else dev_on.J_meV,
                    J_device_lp=None if dev_lp is None else dev_lp.J_meV,
                    intra_atomic=[float(on.result.J_cell_meV[n, R_on.index(0)]) for n in (1, 2)],
                    intra_tb2j=[tb["ii"].get(0), tb["jj"].get(0)],
                    tb2j_smearing_K=out["smearing_K"], tb2j_nz=out["nz"],
                    seconds={k_: round(v, 1) for k_, v in T.items()},
                    t_openjij=sum(v for k_, v in T.items() if k_ != "tb2j"), t_tb2j=T["tb2j"],
                    results_dir=str(pair_dir(pair, basis)))
                (pair_dir(pair, basis) / "summary.json").write_text(json.dumps(row, indent=2))
                print(f"TB2J {out['J_tb2j']:+.6f} | periodic atomic {on.J_meV:+.6f} (R=0 {J0_on:+.6f}) | "
                      f"periodic lp {lp.J_meV:+.6f} | device atomic "
                      f"{'–' if dev_on is None else f'{dev_on.J_meV:+.6f}'} | device lp "
                      f"{'–' if dev_lp is None else f'{dev_lp.J_meV:+.6f}'} meV", flush=True)
                TB.cell_table(on)
        except Exception as exc:                     # keep going; the row is retried next run
            row = dict(pair=f"{pair[0]}-{pair[1]}", basis=basis, error=f"{type(exc).__name__}: {exc}")
            if rank == 0:
                print("FAILED:", row["error"], flush=True)
        if rank == 0:
            rows[k] = row
            OUT.write_text(json.dumps(rows, indent=2))
        if COMM is not None:
            rows = COMM.bcast(rows, root=0)

if rank == 0:
    print(table(rows))
    OUT.with_suffix(".md").write_text(table(rows) + "\n")
    cols = ["pair", "basis", "reference", "n_spins", "distance_Ang", "J_tb2j", "J_tb2j_cell0",
            "J_periodic_atomic", "J0_atomic", "images_atomic", "J_device_atomic",
            "J_periodic_lp", "J0_lp", "images_lp", "J_device_lp",
            "intra_atomic", "intra_tb2j", "t_openjij", "t_tb2j", "seconds", "error"]
    with open(OUT.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    print(f"\nsaved {OUT}, .csv and .md in {RESULTS}/")