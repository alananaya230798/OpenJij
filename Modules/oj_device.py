"""oj_device - OpenJij module 1: devices, defects, regions and the device DOS.

Everything needed to go from DFT files (SIESTA .fdf/.TSHS, read with sisl) to the device
on which the exchange is computed:

  Hamiltonians and bases  read_hamiltonian (sparsity cleanup, fixed-spin-moment correction),
                          prepare_spin_basis / prune_ham (pz, pz+dpi, pz+dpi+dz2[R],
                          pz+dpi+sigma[R], local radius from the puckering [opt], ...)
  Defects                 Adatom (one adatom or a group, any element), Heteroatom
                          (substitution, one atom or a cluster), detect_adatoms /
                          detect_heteroatoms, auto_spec, load_defects
  Vertex regions          partition (disjoint regions, 'nearest' / 'dominant' assignment,
                          weight ||H_up - H_dn||_aa or Mulliken |m_a|), mulliken_moments
  Electrodes              recursive_leads_from_hamiltonians (sisl RecursiveSI, Lopez Sancho
                          et al., J. Phys. F 15, 851 (1985)), align_defect_to_electrodes
  Adatom downfolding      prepare_adatom_downfold / adatom_self_energy (Loewdin partitioning)
  Builders                PristineTiled ('rkky'), Superposition (explicit check),
                          SuperpositionDyson ('rkky_sup', 'liechtenstein_sup', 'frozen_sup'),
                          DFTDevice ('liechtenstein', 'frozen')
  Device DOS              compute_dos / dos_curves / calculate_dos_embedding / dos_dyson:
                          the same A = zS - H - Sigma as the exchange (tests of the device)

Conventions: energies in eV from the Fermi level of each DFT run; Delta = H_up - H_dn;
spin index 0 = up. Indices: 'original' = full DFT file, 'pruned' = basis-reduced, 'device'
= built device (pruned_index / map helpers translate between them).
"""
from __future__ import annotations
import glob
import json
import numpy as np
import os
import re
import sisl
import traceback
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse import eye
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = ['DFTDevice', 'DYSON_METHODS', 'Device', 'DysonSystem', 'METHOD_ALIASES', 'PristineTiled', 'REGION_MODES', 'Superposition', 'SuperpositionDyson', 'atom_delta_weights', 'build_on_root', 'canonical_method', 'check_protected', 'check_vertex', 'compute_dos', 'dos_curves', 'dos_dyson', 'electrode_tiling', 'format_moment_report', 'load_dos', 'map_single_defect_vertex', 'moments_or_none', 'mulliken_moments', 'nonmagnetic', 'onsite_vertex', 'partition', 'region_moment_report']


# ============================================================================
# Hamiltonians, orbital bases, vertices, electrodes, adatom downfolding, alignment, device DOS
# ============================================================================
# ---------------------------------------------------------------------------
# Reading DFT Hamiltonians (one place, so every matrix gets the same sparsity)
# ---------------------------------------------------------------------------
SPARSITY_ATOL = 1e-6   # elements with |H_up|, |H_dn| (eV) and |S| all <= atol are removed

def set_sparsity_atol(atol):
    """Set the default tolerance of read_hamiltonian.
    0 removes only exact zeros; None removes nothing."""
    global SPARSITY_ATOL
    SPARSITY_ATOL = None if atol is None else float(atol)
    return SPARSITY_ATOL

# Fixed spin moment (SIESTA Spin.Fix / Spin.Total): every spin channel is written with
# its own Fermi level as zero, H_s - Ef_s S, so H_up - H_dn carries the uniform field
# (Ef_dn - Ef_up) S (8.1 meV in the FM two-H-adatom files) on EVERY orbital: it is the
# Lagrange multiplier of the constraint, not an exchange field. read_hamiltonian removes
# it, H_s -> H_s + (Ef_s - (Ef_up + Ef_dn)/2) S, with Fermi_up / Fermi_dn of the SIESTA
# output next to the file. In a gapped reference (Ef_up, Ef_dn in the gaps) the
# occupations do not change; the vertices no longer contain the constraint field, the
# device matches the nonmagnetic electrodes, and the region weights are not inflated.
FSM_CORRECTION = True

FSM_LOG = {}            # file -> (Ef_up, Ef_dn) of the corrected files

def set_fsm_correction(on: bool = True):
    """Switch the fixed-spin-moment correction of read_hamiltonian (default on)."""
    global FSM_CORRECTION
    FSM_CORRECTION = bool(on)
    return FSM_CORRECTION

def fixed_spin_fermi_levels(file):
    """(Ef_up, Ef_dn) in eV from the SIESTA output next to `file` (siesta.out, else the
    first *.out) when it reports two Fermi levels (fixed spin moment); None otherwise."""
    import glob
    from pathlib import Path
    d = Path(str(file)).expanduser().resolve().parent
    out = d / "siesta.out"
    if not out.is_file():
        outs = sorted(glob.glob(str(d / "*.out")))
        if not outs:
            return None
        out = Path(outs[0])
    up = dn = None
    pat_up = re.compile(r"Fermi_up\s*=\s*([-+0-9.EeDd]+)")
    pat_dn = re.compile(r"Fermi_dn\s*=\s*([-+0-9.EeDd]+)")
    with open(out, errors="ignore") as fh:
        for line in fh:
            if "Fermi_" not in line:
                continue
            m = pat_up.search(line)
            if m:
                up = float(m.group(1).replace("D", "E").replace("d", "e"))
            m = pat_dn.search(line)
            if m:
                dn = float(m.group(1).replace("D", "E").replace("d", "e"))
    return None if (up is None or dn is None) else (up, dn)

def read_hamiltonian(file, atol="default", fsm="default"):
    """Read a SIESTA/TranSiesta Hamiltonian and drop negligible stored elements.

    sisl's eliminate_zeros removes a stored (i, j) element only if ALL components
    (every spin of H, in eV, and S) are <= atol. The same tolerance is used for every
    file (pristine, single-defect and two-defect), so differences such as
    V = H_def - H_0 contain no artificial entries larger than atol.
    atol: 'default' -> SPARSITY_ATOL, None -> keep the file as read.
    fsm : 'default' -> FSM_CORRECTION; True removes the uniform spin splitting of a
          fixed-spin-moment file (two Fermi levels in its SIESTA output, see
          FSM_CORRECTION); files with one Fermi level are not changed.
    """
    atol = SPARSITY_ATOL if atol == "default" else atol
    fsm = FSM_CORRECTION if fsm == "default" else bool(fsm)
    H = sisl.get_sile(str(file)).read_hamiltonian()
    if atol is not None:
        H.eliminate_zeros(atol=float(atol))
    if fsm and H.spin.is_polarized and not H.spin.is_noncolinear:
        ef = fixed_spin_fermi_levels(file)
        if ef is not None and ef[0] != ef[1]:
            up, dn = ef
            H.shift([0.5 * (up - dn), 0.5 * (dn - up)])
            FSM_LOG[str(file)] = (up, dn)
    return H

def find_C_with_outofplane_H(struct, cutoff=1.2, z_thresh=0.3):
    """Find carbons bonded to H atoms that are displaced in z."""
    defect_idx = []
    for i, atom in enumerate(struct.atoms):
        if atom.symbol == "C":
            neighbors = struct.close(i, R=cutoff)
            for j in neighbors:
                if struct.atoms[j].symbol == "H":
                    dz = struct.xyz[j, 2] - struct.xyz[i, 2]
                    if abs(dz) > z_thresh:  # out of plane
                        defect_idx.append(i)
                        break
    return sorted(set(defect_idx))

def get_Delta_orbital_atoms(
    H,
    Delta,
    orbital="pz",
    orb_host=None,
    zeta=None,
):
    """
    Calculate orbital-resolved diagonal spin splitting per atom.

    Parameters
    ----------
    H : sisl.Hamiltonian
        Host Hamiltonian.

    Delta : scipy sparse matrix or ndarray
        Full host-space Delta, or compact Delta.

    orbital : str
        'pz1'    : first pz zeta
        'pz2'    : second pz zeta
        'pz'     : all pz
        'dxy'    : dxy
        'dyz'    : dyz
        'dz2'    : dz2
        'dxz'    : dxz
        'dx2-y2' : dx2-y2
        'dz'     : dyz + dz2 + dxz
        'd'      : all five d orbitals
        'pz+dz'  : pz + dyz + dz2 + dxz

    orb_host : ndarray, optional
        Host orbital indices corresponding to compact Delta.

    zeta : int, optional
        Select a particular zeta for orbital types other
        than pz1/pz2. None includes all zeta functions.

    Returns
    -------
    values : ndarray, shape (H.na,)
        Orbital-resolved diagonal spin splitting per atom.
    """

    orbital_types = {
        "s": {(0, 0)},
        "px+py": {(1, 1),(1,-1)},
        "pz": {(1, 0)},
        "dxy": {(2, -2)},
        "dyz": {(2, -1)},
        "dz2": {(2, 0)},
        "dxz": {(2, 1)},
        "dx2-y2": {(2, 2)},
        "dz": {(2, -1),(2,0), (2, 1)}, # dz2 important for adatoms
        "d": {(2, m) for m in range(-2, 3)},
    }
    diag = np.asarray(Delta.diagonal()).real
    if orb_host is not None:
        orb_host = np.asarray(orb_host, dtype=int)
        if len(diag) != len(orb_host):
            raise ValueError("Delta and orb_host mismatch")
        diag_host = np.zeros(H.no, dtype=float)
        diag_host[orb_host] = diag
    else:
        if len(diag) != H.no:
            raise ValueError("For compact Delta, provide orb_host")
        diag_host = diag
    tokens = orbital.lower().replace(" ", "").split("+")
    selection = []
    for token in tokens:
        if token in ("pz1", "pz2"):
            # pz with specified zeta
            selection.append((orbital_types["pz"], int(token[-1])))
        elif token in orbital_types:
            selection.append((orbital_types[token], zeta))
        else:
            raise ValueError(f"Unknown orbital: {token}")
    # 3. Calculate contribution per atom
    values = np.zeros(H.na)
    for ia in range(H.na):
        atom = H.atoms[ia]
        global_orbs = np.asarray( H.a2o(ia, all=True), dtype=int)
        selected = set()
        for symmetries, selected_zeta in selection:
            for io, orb in enumerate(atom.orbitals):
                if (orb.l, orb.m) not in symmetries:
                    continue
                orb_zeta = getattr(orb, "zeta",getattr(orb, "Z", None))
                if (selected_zeta is not None and orb_zeta != selected_zeta):
                    continue
                selected.add(io)
        if selected:
            local_idx = np.array(sorted(selected), dtype=int)
            values[ia] = np.sum(diag_host[global_orbs[local_idx]])
    return values

# ---------------------------------------------------------------------------
# Orbital bases
# ---------------------------------------------------------------------------
# 'pz1'          first-zeta pz on every heavy atom
# 'pz'           all pz
# 'pz+dz'        pz + dxz + dyz + dz2
# 'pz+dpi'       pz + dxz + dyz (the pi-like d orbitals)
# Local bases: pz + dxz + dyz everywhere (odd under the ribbon plane: the pi system) plus a
# LOCAL SET of plane-even orbitals on the heavy atoms near each defect anchor:
# 'pz+dpi+dz2'   local set {dz2}
# 'pz+dpi+sigma' local set {2s, 2px, 2py, dz2} (the sigma-like orbitals of the sp3 anchor)
#                '[R]' sets the radius R (Ang, in-plane distance from the anchor), default
#                DZ2_RADIUS; '[opt]' takes R per defect from the puckering: the largest
#                in-plane distance from the anchor of a heavy atom whose local
#                pyramidalization exceeds PUCKER_TOL degrees ('[opt:1]' sets it; see
#                pyramidalization: the tilt of an atom's bonds out of the plane of its
#                neighbours, 0 for sp2, 19.47 deg for sp3). H on the 11-AGNR: anchor 14.1,
#                first shell 2.6-2.8, then <= 1.3 deg decaying with noise; 0.5 deg gives
#                R = 3.84 Ang (anchor + 4 shells) in the single- and two-defect files.
#   Physics: in a flat sp2 host the plane-even orbitals (s, px, py, dz2, dxy, dx2-y2) are
#   decoupled from the pi orbitals by the mirror symmetry z -> -z, so pz + dxz + dyz is
#   exact there. An adatom makes its host carbon sp3 and puckers the lattice (here up to
#   0.48 Ang): the mirror symmetry is broken locally and the C-H bond needs plane-even
#   orbitals. Two-defect H-adatom tests (11-AGNR, n_dist = 3, FM and AFM references,
#   against the full SZP basis): pz + dxz + dyz alone is 24-67 % off; dz2 alone (any R)
#   2.4-3.6 %; s + px + py without dz2 1.2-4.6 %; the sigma set within 3 Ang 0.3-3.2 %
#   (H0-H1 0.3-0.6 %), converged in R from the third neighbour shell (2.84 Ang): R = 2.6
#   is 0.3-0.6 % from the converged J, R = 3, 3.84 ('[opt]'), 5 agree to 0.15 %; dxy and
#   dx2-y2 change nothing (7 Dec 2026, tests/Sigma_basis_tests.ipynb). The rest is the edge H
#   atoms, which these bases do not keep (their 2p orbitals couple to the edge pi system).
#   rkky (pristine G0) does not depend on the local set at all: in the flat host G0 never
#   connects a local orbital to the other defect.
# 'full'         every atom and orbital
BASES = ("pz1", "pz", "pz+dz", "pz+dpi", "pz+dpi+dz2", "pz+dpi+sigma", "full")

# (l, m) of the local set of each local basis (sisl real harmonics: p m=-1 py, 0 pz, 1 px;
# d m=-2 dxy, -1 dyz, 0 dz2, 1 dxz, 2 dx2-y2)
LOCAL_SETS = {"pz+dpi+dz2": frozenset({(2, 0)}),
              "pz+dpi+sigma": frozenset({(0, 0), (1, -1), (1, 1), (2, 0)})}

DZ2_RADIUS = 5.0          # Ang; between the 4.92 and 5.11 Ang neighbour shells of graphene
PUCKER_TOL = 0.5          # degrees; '[opt]': atoms whose pyramidalization exceeds this
OPT_RADIUS_MAX = 12.0     # Ang; '[opt]' ignores puckered atoms farther than this

_LOCAL_RE = re.compile(r"(pz\+dpi\+(?:dz2|sigma))(?:\[(opt(?::[0-9]*\.?[0-9]+)?|[0-9]*\.?[0-9]+)\])?")

def parse_basis(basis):
    """(name, radius) of a basis string. radius is None for the global bases; for the local
    bases ('pz+dpi+dz2', 'pz+dpi+sigma') a float (Ang) or ('opt', tol) for '[opt]' (tol in
    degrees of pyramidalization, default PUCKER_TOL)."""
    b = str(basis).lower().replace(" ", "")
    m = _LOCAL_RE.fullmatch(b)
    if m:
        name, r = m.group(1), m.group(2)
        if r is None:
            return name, DZ2_RADIUS
        if r.startswith("opt"):
            return name, ("opt", float(r.split(":")[1]) if ":" in r else PUCKER_TOL)
        return name, float(r)
    if b == "all":
        b = "full"
    if b not in BASES:
        raise ValueError(f"Invalid basis '{basis}'. Use one of {BASES}, 'pz+dpi+dz2[R]', "
                         "'pz+dpi+sigma[R]' or '[opt]' in place of R")
    return b, None

def is_local_basis(basis) -> bool:
    """True for the local bases 'pz+dpi+dz2[...]' and 'pz+dpi+sigma[...]'."""
    return parse_basis(basis)[0] in LOCAL_SETS

def local_set(basis) -> frozenset:
    """(l, m) of the local set of a local basis (empty for the other bases)."""
    return LOCAL_SETS.get(parse_basis(basis)[0], frozenset())

def host_basis(basis) -> str:
    """Basis to prune the pristine cell with: a local basis needs its local set everywhere
    in the host (the builders remove it away from the anchors and in the electrodes).
    'pz+dpi+dz2' -> 'pz+dz' (same orbitals); 'pz+dpi+sigma' -> itself, with the local set
    on every atom (prune_ham calls _basis_orbitals with local=True)."""
    name = parse_basis(basis)[0]
    if name == "pz+dpi+dz2":
        return "pz+dz"
    return name

def find_dz2_centres(H, z_thresh: float = 0.3, bond: float = 1.6):
    """Automatic centres of the local dz2 set (atom indices of H): the heavy atom bonded to
    every out-of-plane adatom (H, ...) and every heavy atom that is not carbon."""
    g = H.geometry if hasattr(H, "geometry") else H
    Z = np.asarray(g.atoms.Z)
    heavy = np.flatnonzero(np.isin(Z, (5, 6, 7, 8, 9)))
    if heavy.size == 0:
        return []
    zp = np.median(g.xyz[heavy, 2])
    cen = set(int(a) for a in heavy if Z[a] != 6)
    for a in np.flatnonzero(~np.isin(Z, (5, 6, 7, 8, 9))):
        if abs(g.xyz[a, 2] - zp) <= z_thresh:
            continue                                    # in-plane (edge passivation)
        d = np.linalg.norm(g.xyz[heavy] - g.xyz[a], axis=1)
        if d.min() <= bond:
            cen.add(int(heavy[np.argmin(d)]))
    return sorted(cen)

def plane_displacements(geometry):
    """Out-of-plane displacement (Ang) of every heavy atom from the ribbon plane: a robust
    least-squares plane z = a x + b y + c through the heavy atoms (atoms more than 0.05 Ang
    off are excluded and the plane refitted, so the puckered region does not tilt it).
    Returns (heavy atom indices, displacements)."""
    g = geometry.geometry if hasattr(geometry, "geometry") else geometry
    heavy = _heavy(g)
    xyz = np.asarray(g.xyz)[heavy]
    A = np.c_[xyz[:, 0], xyz[:, 1], np.ones(len(heavy))]
    keep = np.ones(len(heavy), bool)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], xyz[keep, 2], rcond=None)
        d = xyz[:, 2] - A @ coef
        new = np.abs(d) < 0.05
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    return heavy, d / np.sqrt(1.0 + coef[0] ** 2 + coef[1] ** 2)

def _xy_dist(xyz, cxyz, periodic=None):
    """In-plane distances (n_atoms, n_centres); periodic=(axis, L): minimum image along
    that axis (periodic cells)."""
    d = np.asarray(xyz)[:, None, :2] - np.asarray(cxyz)[None, :, :2]
    if periodic is not None and int(periodic[0]) < 2:
        ax, L = int(periodic[0]), float(periodic[1])
        d[..., ax] -= L * np.round(d[..., ax] / L)
    return np.linalg.norm(d, axis=2)

def pyramidalization(geometry, bond: float = 1.75):
    """Local puckering of every heavy atom: the mean angle (degrees) between its bonds and
    the plane through its three bonded neighbours (heavy atoms and passivating H; adatoms are
    not neighbours, so the anchor of an adatom is measured on its three carbons). 0 for a
    planar sp2 atom, 19.47 for an ideal sp3 atom; a uniformly bent or tilted ribbon gives
    ~0, unlike the displacement from a global plane. Neighbours across the cell boundary
    are found through the images of the periodic directions (nsc > 1). Atoms with other
    than three neighbours get 0. Returns (heavy atom indices, angles)."""
    g = geometry.geometry if hasattr(geometry, "geometry") else geometry
    xyz = np.asarray(g.xyz)
    heavy = _heavy(g)
    ok = ~adatom_mask(g)
    shifts = [np.zeros(3)]
    for ax in range(3):
        if int(g.nsc[ax]) > 1:
            shifts = [s + k * np.asarray(g.cell[ax]) for s in shifts for k in (-1, 0, 1)]
    ext = np.concatenate([xyz[ok] + s for s in shifts])
    tree = cKDTree(ext)
    ang = np.zeros(len(heavy))
    for k, a in enumerate(heavy):
        nb = [b for b in tree.query_ball_point(xyz[a], bond)
              if np.linalg.norm(ext[b] - xyz[a]) > 1e-3]
        if len(nb) != 3:
            continue
        p = ext[nb]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n)
        u = p - xyz[a]
        u /= np.linalg.norm(u, axis=1)[:, None]
        ang[k] = float(np.degrees(np.arcsin(np.clip(np.abs(u @ n), 0, 1))).mean())
    return heavy, ang

def pucker_radii(geometry, centres, tol: float = PUCKER_TOL, periodic=None) -> List[float]:
    """'[opt]' radius of each centre: the largest in-plane distance from the centre of a
    heavy atom whose pyramidalization exceeds `tol` degrees, each puckered atom assigned
    to its nearest centre; puckered atoms farther than OPT_RADIUS_MAX from every centre are
    ignored. 0 for a flat defect (the centre only).
    periodic=(axis, L): minimum-image distances along that axis (periodic cell)."""
    g = geometry.geometry if hasattr(geometry, "geometry") else geometry
    centres = [int(c) for c in np.atleast_1d(centres)]
    heavy, ang = pyramidalization(g)
    disp = heavy[ang > tol]
    radii = [0.0] * len(centres)
    if disp.size == 0 or not centres:
        return radii
    dist = _xy_dist(np.asarray(g.xyz)[disp], np.asarray(g.xyz)[centres], periodic)
    near = np.argmin(dist, axis=1)
    for k, (dk, nk) in enumerate(zip(dist, near)):
        if dk[nk] <= OPT_RADIUS_MAX:
            radii[nk] = max(radii[nk], float(dk[nk]))
    return radii

# (l, m) of s, px, py: on an edge carbon without its passivating H (the bases drop the edge
# H atoms) they form an sp2 dangling bond at E_F, so local sets with them skip edge carbons
_SP2_SIGMA = frozenset({(0, 0), (1, -1), (1, 1)})

def edge_carbons(geometry, bond: float = 1.25) -> set:
    """Heavy atoms bonded (< bond Ang) to an in-plane passivating H (not an adatom)."""
    g = geometry.geometry if hasattr(geometry, "geometry") else geometry
    Z = np.asarray(g.atoms.Z)
    edge_h = np.flatnonzero((Z == 1) & ~adatom_mask(g))
    heavy = _heavy(g)
    if edge_h.size == 0 or heavy.size == 0:
        return set()
    d = np.linalg.norm(np.asarray(g.xyz)[heavy][:, None, :] - np.asarray(g.xyz)[edge_h][None, :, :], axis=2)
    return {int(a) for a in heavy[(d < bond).any(axis=1)]}

def local_atoms_radii(H, radius=DZ2_RADIUS, centres=None, periodic=None, lset=None):
    """Heavy atoms of H (indices of H) carrying the local set, and the radius used for each
    centre. radius: float (Ang, in-plane distance from a centre) or ('opt', tol) (radius
    of each centre from the puckering, pucker_radii). centres: atom indices of H; None ->
    find_dz2_centres(H) (the heavy atom under each adatom, non-carbon heavy atoms).
    periodic=(axis, L): minimum-image distances along that axis (periodic cell).
    lset: the local set; if it holds s, px or py the edge carbons are skipped (their H is
    not in the basis: dangling sp2 bond). Needs the geometry WITH the edge H atoms."""
    g = H.geometry if hasattr(H, "geometry") else H
    centres = find_dz2_centres(g) if centres is None else [int(c) for c in np.atleast_1d(centres)]
    if len(centres) == 0:
        return set(), []
    if isinstance(radius, tuple):
        radii = pucker_radii(g, centres, radius[1], periodic)
    else:
        radii = [float(radius)] * len(centres)
    heavy = np.isin(np.asarray(g.atoms.Z), (5, 6, 7, 8, 9))
    d = _xy_dist(g.xyz, g.xyz[centres], periodic)
    inside = (d <= np.asarray(radii)[None, :] + 1e-6).any(axis=1)
    local = set(np.flatnonzero(heavy & inside).tolist())
    if lset is not None and set(lset) & _SP2_SIGMA:
        local -= edge_carbons(g)
    return local, radii

def local_dz2_atoms(H, radius=DZ2_RADIUS, centres=None, lset=None):
    """Heavy atoms of H (indices of H) carrying the local set (radius: Ang or ('opt', tol)).
    Name kept from the dz2-only version; see local_atoms_radii."""
    return local_atoms_radii(H, radius, centres, lset=lset)[0]

def format_radius(radius) -> str:
    """'5 Ang' or 'opt (pyramidalization > 0.5 deg)'."""
    if isinstance(radius, tuple):
        return f"opt (pyramidalization > {radius[1]:g} deg)"
    return f"{radius:g} Ang"

def _is_dz2(orb):
    return orb.l == 2 and orb.m == 0

def _in_set(orb, lset) -> bool:
    """True if the orbital's (l, m) is in the local set lset."""
    return (int(orb.l), int(orb.m)) in lset

def _heavy(g):
    return np.flatnonzero(np.isin(np.asarray(g.atoms.Z), (5, 6, 7, 8, 9)))

def map_atoms_xy(geom_from, anchor_from, geom_to, anchor_to, atoms, tol=0.1):
    """Map atoms of geom_from onto geom_to by the in-plane translation anchor_from ->
    anchor_to (same rule as the defect -> host mapping). Returns {atom_from: atom_to} for
    the atoms found within tol (Ang)."""
    atoms = np.asarray(sorted(int(a) for a in atoms), dtype=int)
    if atoms.size == 0:
        return {}
    shift = geom_to.xyz[anchor_to, :2] - geom_from.xyz[anchor_from, :2]
    d, idx = cKDTree(geom_to.xyz[:, :2]).query(geom_from.xyz[atoms, :2] + shift)
    out = {int(a): int(i) for a, dd, i in zip(atoms, d, idx) if dd <= tol}
    if int(anchor_from) in set(atoms.tolist()):
        out[int(anchor_from)] = int(anchor_to)       # the anchors define the translation
    return out

def dz2_atoms_from_host(geom_def, def_anchor, host, host_anchor, tol=0.1,
                        lset=LOCAL_SETS["pz+dpi+dz2"]):
    """ORIGINAL heavy atoms of a defect file that land (map_atoms_xy) on host atoms carrying
    the local set `lset` (default dz2). With a local basis this makes the defect file and the
    host (device) agree atom by atom, whatever small relaxation the defect file has near the
    radius."""
    gh = host.geometry if hasattr(host, "geometry") else host
    host_loc = {int(ia) for ia in _heavy(gh) if any(_in_set(o, lset) for o in gh.atoms[ia].orbitals)}
    if not host_loc:
        return set()
    m = map_atoms_xy(geom_def, def_anchor, gh, host_anchor, _heavy(geom_def), tol)
    return {a for a, h in m.items() if h in host_loc}

def trim_local(H, keep_atoms=(), lset=LOCAL_SETS["pz+dpi+dz2"]):
    """Remove the local-set orbitals (lset: (l, m), default dz2) of every heavy atom of H
    except keep_atoms (indices of H). Used for the local bases: host cells (local set kept
    near the device anchors) and electrodes (none). Other orbitals and non-heavy atoms are
    untouched."""
    keep_atoms = set(int(a) for a in keep_atoms)
    heavy = np.isin(np.asarray(H.atoms.Z), (5, 6, 7, 8, 9))
    groups = defaultdict(list)
    removed = 0
    for ia in range(H.na):
        orbs = H.atoms[ia].orbitals
        if heavy[ia] and ia not in keep_atoms:
            sel = tuple(io for io, o in enumerate(orbs) if not _in_set(o, lset))
        else:
            sel = tuple(range(len(orbs)))
        removed += len(orbs) - len(sel)
        groups[sel].append(ia)
    if removed == 0:
        return H.copy()
    H_new = H.copy()
    for sel, atoms in groups.items():
        if len(sel) != H.atoms[atoms[0]].no:
            H_new = H_new.sub_orbital(atoms=atoms, orbitals=list(sel))
    H_new.reduce()
    return H_new

def trim_dz2(H, keep_atoms=()):
    """trim_local for the dz2 local set (kept for existing scripts)."""
    return trim_local(H, keep_atoms, LOCAL_SETS["pz+dpi+dz2"])

def has_local(H, lset=LOCAL_SETS["pz+dpi+dz2"]) -> bool:
    """True if every heavy atom of H carries every orbital of the local set lset."""
    heavy = _heavy(H.geometry)
    return all(lset <= {(int(o.l), int(o.m)) for o in H.atoms[ia].orbitals} for ia in heavy)

def has_dz2(H) -> bool:
    """True if every heavy atom of H carries a dz2 orbital."""
    return has_local(H, LOCAL_SETS["pz+dpi+dz2"])

def _basis_orbitals(atom, name, local):
    """Indices of the orbitals of one heavy atom kept by basis `name` (local: the atom
    carries the local set of a local basis)."""
    pz = [io for io, o in enumerate(atom.orbitals) if o.l == 1 and o.m == 0]
    dpi = [io for io, o in enumerate(atom.orbitals) if o.l == 2 and o.m in (-1, 1)]
    dz2 = [io for io, o in enumerate(atom.orbitals) if _is_dz2(o)]
    if name == "pz":
        return pz
    if name == "pz+dz":
        return sorted(pz + dpi + dz2)
    if name == "pz+dpi":
        return sorted(pz + dpi)
    if name in LOCAL_SETS:
        loc = [io for io, o in enumerate(atom.orbitals) if _in_set(o, LOCAL_SETS[name])] if local else []
        return sorted(set(pz + dpi + loc))
    raise ValueError(name)

def prepare_spin_basis(H, basis="pz", remove_atoms=(), keep_orbitals=(), extra_basis="s",
                       dz2_centres=None, dz2_atoms=None):
    """
    Prepare a spin-polarized Hamiltonian with the same basis convention as prune_ham.

    Parameters
    ----------
    H : sisl.Hamiltonian
        Spin-polarized Hamiltonian from SIESTA/TranSiesta.
    basis : str
        'pz1', 'pz', 'pz+dz', 'pz+dpi', 'full', or a local basis 'pz+dpi+dz2[R]',
        'pz+dpi+sigma[R]' (R in Ang, or 'opt' / 'opt:tol': radius from the puckering).
    remove_atoms : sequence of int
        Original atom indices to remove (e.g., H atoms for RKKY/downfolding).
    keep_orbitals : sequence of int or dict
        Additional original atom indices to retain. A dict maps each index to
        an orbital label ('s', 'p', 'pz', 's+pz', 'all'); a sequence uses extra_basis.
    extra_basis : str
        Orbital label for extra atoms supplied as a sequence.
    dz2_centres : sequence of int, optional
        Local bases only: ORIGINAL atom indices around which the local set (dz2, or
        s + px + py + dz2 for sigma) is kept (the defect anchors). None ->
        find_dz2_centres(H) (heavy atom under each out-of-plane adatom, and non-carbon
        heavy atoms). The builders pass the spec anchors.
    dz2_atoms : sequence of int, optional
        Local bases only: explicit ORIGINAL atom indices carrying the local set
        (overrides dz2_centres). The builders use it to match a defect file to its host
        (dz2_atoms_from_host).

    Returns
    -------
    H_new : sisl.Hamiltonian
    original_indices : ndarray
        Original atom index for each atom in H_new (in the same order).
    """
    basis, dz2_radius = parse_basis(basis)
    if basis not in LOCAL_SETS:
        local_dz2 = set()
    elif dz2_atoms is not None:
        local_dz2 = set(int(a) for a in dz2_atoms)
    else:
        local_dz2 = local_dz2_atoms(H, dz2_radius, dz2_centres, LOCAL_SETS[basis])

    # Original atoms to remove, including adatoms explicitly downfolded elsewhere.
    removed = np.asarray(list(remove_atoms), dtype=int)
    if np.any((removed < 0) | (removed >= H.na)):
        raise IndexError(f"Invalid atom index in remove_atoms. Valid range: 0 to {H.na - 1}")
    removed = set(removed.tolist())

    # NEW: optional extra atoms, indexed in the ORIGINAL SP Hamiltonian.
    if keep_orbitals is None:
        extra = {}
    elif isinstance(keep_orbitals, dict):
        extra = {int(ia): label.lower().replace(" ", "")
                 for ia, label in keep_orbitals.items()}
    else:
        indices = [int(ia) for ia in keep_orbitals]
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate atom indices in keep_orbitals")
        extra = {ia: extra_basis.lower().replace(" ", "") for ia in indices}

    valid_extra = ("s", "p", "pz", "s+pz", "all")
    # heavy atoms take the basis orbitals; an adatom listed in keep_orbitals takes its own
    # label instead, whatever its species (H, F, O, N, ...)
    base_atoms = set(np.flatnonzero(np.isin(H.atoms.Z, (5, 6, 7, 8, 9))).tolist()) - set(extra)
    if basis == "full" and extra:
        # 'full' keeps every atom and orbital, adatoms included: keep_orbitals only
        # identifies atoms that are kept anyway. A partial label cannot be honoured.
        for ia, label in extra.items():
            if not 0 <= ia < H.na:
                raise IndexError(f"Invalid atom index in keep_orbitals: {ia}")
            if label not in valid_extra:
                raise ValueError(f"Invalid orbital selection '{label}' for atom {ia}")
            if ia in removed:
                raise ValueError(f"Atom {ia} is in both remove_atoms and keep_orbitals")
        partial = {ia: lab for ia, lab in extra.items() if lab != "all"}
        if partial:
            warnings.warn(f"basis='full' keeps all orbitals; keep_orbitals labels {partial} "
                          "are ignored")
        extra = {}
    for ia, label in extra.items():
        if not 0 <= ia < H.na:
            raise IndexError(f"Invalid atom index in keep_orbitals: {ia}")
        if label not in valid_extra:
            raise ValueError(f"Invalid orbital selection '{label}' for atom {ia}")
        if ia in removed:
            raise ValueError(f"Atom {ia} is in both remove_atoms and keep_orbitals")
        if basis == "full" or ia in base_atoms:
            raise ValueError(f"Atom {ia} is already selected by basis='{basis}'")

    # NEW: preserve the original atom ordering; never append extra atoms at the end.
    original_indices = np.array([
        ia for ia in range(H.na)
        if ia not in removed and
        (basis == "full" or ia in base_atoms or ia in extra)
    ], dtype=int)
    if original_indices.size == 0:
        raise ValueError("No atoms remain after selection")

    if basis == "full":
        H_new = H.copy() if not removed else H.sub(original_indices)
        return H_new, original_indices

    H_new = H.sub(original_indices)
    groups = defaultdict(list)
    expected_no = 0
    for ia in range(H_new.na):
        atom = H_new.atoms[ia]
        original_ia = int(original_indices[ia])
        pz = [io for io, orb in enumerate(atom.orbitals)
              if orb.l == 1 and orb.m == 0]

        # NEW: select orbitals on explicitly retained adatoms by label.
        if original_ia in extra:
            label = extra[original_ia]
            selected = [
                io for io, orb in enumerate(atom.orbitals)
                if label == "all"
                or (label == "s" and orb.l == 0)
                or (label == "p" and orb.l == 1)
                or (label == "pz" and orb.l == 1 and orb.m == 0)
                or (label == "s+pz" and
                    (orb.l == 0 or (orb.l == 1 and orb.m == 0)))
            ]
        elif basis == "pz1":
            first = [io for io in pz if getattr(
                atom.orbitals[io], "zeta", getattr(atom.orbitals[io], "Z", 1)
            ) == 1]
            selected = first[:1]
        else:
            selected = _basis_orbitals(atom, basis, original_ia in local_dz2)

        if not selected:
            raise ValueError(f"No matching orbitals on original atom {original_ia}")
        groups[tuple(selected)].append(ia)
        expected_no += len(selected)

    for orbital_indices, atoms in groups.items():
        H_new = H_new.sub_orbital(atoms=atoms, orbitals=list(orbital_indices))
    H_new.reduce()
    if H_new.no != expected_no:
        raise RuntimeError("Orbital selection failed")
    return H_new, original_indices

def map_spin_to_host(
    H_host,
    H_defect,
    host_anchor,
    defect_anchor,
    tol=0.1,
    allow_species_mismatch=False,):
    """
    Match defect atoms and orbitals to the host.

    Alignment is a translation in XY using the two anchors.
    Orbital order and orbital labels must match.

    Parameters
    ----------
    H_host : sisl.Hamiltonian
        Hamiltonian from SIESTA/TranSiesta.
    H_defect : sisl.Hamiltonian
        Spin-polarized Hamiltonian from SIESTA/TranSiesta.
    host_anchor : int
        Atomic index of host atom to be anchor
    defect_anchor: int
         Atomic index of defect atom to be anchor

    Returns
    -------
    atom_mapping : dict
        {defect_atom_index: pristine_atom_index}
    orb_mapping : dict
        {defect_orbital_index: pristine_orbital_index}
    """

    xyz_h = H_host.geometry.xyz
    xyz_d = H_defect.geometry.xyz

    if not (0 <= host_anchor < H_host.na):
        raise IndexError("Invalid host_anchor")
    if not (0 <= defect_anchor < H_defect.na):
        raise IndexError("Invalid defect_anchor")

    shift = xyz_h[host_anchor, :2] - xyz_d[defect_anchor, :2]
    # 3D shift (anchor on anchor): breaks the tie between an adatom and the atom under it,
    # which share the same in-plane position (heavy adatoms, e.g. C, O or F on top)
    shift3 = xyz_h[host_anchor] - xyz_d[defect_anchor]
    tree = cKDTree(xyz_h[:, :2])
    atom_map = {}
    orbital_map = {}
    used_host = set()

    # Anchor first, then all remaining atoms
    order = [defect_anchor] + [ ia for ia in range(H_defect.na) if ia != defect_anchor ]
    for d in order:
        if d == defect_anchor:
            h = host_anchor
        else:
            pos = xyz_d[d, :2] + shift
            candidates = tree.query_ball_point(pos, tol)
            candidates = [ h for h in candidates if h not in used_host]
            if not allow_species_mismatch:
                candidates = [  h for h in candidates if H_host.atoms.Z[h] == H_defect.atoms.Z[d]]
            if not candidates:
                raise ValueError( f"Could not map defect atom {d}. Check geometry, species, tolerance or removed adatoms.")
            h = min(candidates, key=lambda j: np.linalg.norm(xyz_h[j] - (xyz_d[d] + shift3)))
        if h in used_host:
            raise ValueError(f"Host atom {h} mapped twice")
        if (not allow_species_mismatch and H_host.atoms.Z[h] != H_defect.atoms.Z[d]):
            raise ValueError(f"Species mismatch: defect atom {d} Z={H_defect.atoms.Z[d]} host atom {h} Z={H_host.atoms.Z[h]}")
        # Compare orbital labels, not just orbital counts
        def_names = [ orb.name()  for orb in H_defect.atoms[d].orbitals]
        host_names = [orb.name()  for orb in H_host.atoms[h].orbitals]
        if def_names != host_names:
            raise ValueError( f"Orbital basis mismatch at defect {d},host {h}:\n{def_names}\n{host_names}" )
        atom_map[d] = h
        used_host.add(h)
        od = np.asarray( H_defect.a2o(d, all=True), dtype=int)
        oh = np.asarray( H_host.a2o(h, all=True), dtype=int)
        for a, b in zip(od, oh):
            orbital_map[int(a)] = int(b)
    return atom_map, orbital_map

def _square_region_atoms(xyz, anchor, half_side):
    """Atom indices inside an axis-aligned xy square centred on anchor.

    ``half_side`` is the distance from the centre to each edge, in angstrom.
    All z coordinates are ignored (works for planar sheets with adatoms).
    """
    if half_side is None or half_side <= 0:
        raise ValueError("radius (square half-side) must be positive in Angstrom")
    xyz = np.asarray(xyz)
    delta_xy = np.abs(xyz[:, :2] - xyz[int(anchor), :2])
    return np.flatnonzero(np.all(delta_xy <= half_side, axis=1))

def extract_single_Delta(
    H_host,
    H_polarized_file,
    host_anchor,
    defect_anchor,
    basis="pz",
    region="all",
    tol=0.1,
    adatom_atoms=(),
    allow_species_mismatch=False,
    Delta_file=None,
    return_full=False,
    calculation_folder=None,
    keep_orbitals=(),        # NEW: retained adatom atoms (original indices)
    extra_basis="s",         # NEW: orbital label for listed adatoms
    radius=3.5,             # Angstrom; radius or square half-side
    atom_mask=None,         # NEW: original SP atom indices for region='atom_mask'
    dz2_atoms=None,         # local basis: ORIGINAL atoms with the local set (None: from the host)
    verbose=False,          # print the selection (the builders report the vertices)
):
    """
    Extract Delta = H_up - H_down and map it to host orbitals.

    The structural mapping and tolerance checks are unchanged.
    Magnetic region options:
        'all'       : all orbitals of the prepared SP Hamiltonian
        'radius'    : orbitals on atoms within radius of defect_anchor
        'square'    : atoms inside xy square centred on defect_anchor
        'atom_mask' : orbitals on original SP atoms listed in atom_mask

    keep_orbitals and adatom_atoms use ORIGINAL SP atom indices.
    The radius is centered on defect_anchor, which is usually the carbon
    bonded to H. The mask also uses ORIGINAL SP atom indices.
    """
    region = region.lower()
    if region not in ("all", "radius", "square", "atom_mask"):
        raise ValueError("region must be 'all', 'radius', 'square', or 'atom_mask'")

    # 1. Read the spin-polarized Hamiltonian
    H_sp = read_hamiltonian(H_polarized_file)
    if not H_sp.spin.is_polarized:
        raise ValueError("A collinear spin-polarized Hamiltonian is required")

    # 2. Apply basis selection (NEW: optionally retain adatom orbitals)
    if is_local_basis(basis) and dz2_atoms is None:
        # local set exactly on the atoms that land on host atoms carrying it
        dz2_atoms = dz2_atoms_from_host(H_sp.geometry, defect_anchor, H_host, host_anchor, tol,
                                        lset=local_set(basis))
    H_def, original_atoms = prepare_spin_basis(
        H_sp, basis=basis, remove_atoms=adatom_atoms,
        keep_orbitals=keep_orbitals, extra_basis=extra_basis, dz2_atoms=dz2_atoms,
    )
    positions = np.flatnonzero(original_atoms == defect_anchor)
    if len(positions) != 1:
        raise ValueError("defect_anchor was removed by basis selection")
    defect_anchor_new = int(positions[0])

    # 3. Map ALL retained atoms/orbitals to the host as before.
    atom_map, orbital_map = map_spin_to_host(
        H_host, H_def,
        host_anchor=host_anchor,
        defect_anchor=defect_anchor_new,
        tol=tol,
        allow_species_mismatch=allow_species_mismatch,
    )

    # 4. Compute real-space, central-cell Delta (unchanged)
    H_local = H_def.copy()
    H_local.set_nsc([1, 1, 1])
    H_up = H_local.Hk(spin=0, format="csr")
    H_down = H_local.Hk(spin=1, format="csr")
    D = (H_up - H_down).tocsr()
    D.eliminate_zeros()

    # 5. Per-atom magnetic strength (unchanged; retained for diagnostics)
    scores = np.zeros(H_def.na)
    for ia in range(H_def.na):
        orb = np.asarray(H_def.a2o(ia, all=True), dtype=int)
        block = D[orb, :][:, orb].toarray()
        scores[ia] = np.linalg.norm(block, ord="fro")

    # 6. NEW: choose magnetic region without changing matrix/orbital ordering.
    if region == "all":
        selected_atoms = np.arange(H_def.na)
    elif region == "radius":
        if radius is None or radius <= 0:
            raise ValueError("radius must be a positive distance in Angstrom")
        xyz = np.asarray(H_def.geometry.xyz)
        dist = np.linalg.norm(xyz - xyz[defect_anchor_new], axis=1)
        selected_atoms = np.flatnonzero(dist <= radius)
    elif region == "square":
        selected_atoms = _square_region_atoms(H_def.geometry.xyz, defect_anchor_new, radius)
    else:  # region == 'atom_mask'
        if atom_mask is None:
            raise ValueError("atom_mask must be provided for region='atom_mask'")
        mask = np.asarray(atom_mask, dtype=int).ravel()
        if np.any((mask < 0) | (mask >= H_sp.na)):
            raise IndexError("atom_mask contains indices outside the original SP Hamiltonian")
        missing = np.setdiff1d(mask, original_atoms)
        if missing.size:
            raise ValueError(
                f"atom_mask includes atoms removed by basis selection: {missing.tolist()}"
            )
        selected_atoms = np.flatnonzero(np.isin(original_atoms, mask))

    if len(selected_atoms) == 0:
        raise ValueError("No magnetic atoms selected")

    # 7. Orbital selection and mapping (unchanged)
    orb_def = np.concatenate([
        np.asarray(H_def.a2o(int(a), all=True), dtype=int)
        for a in selected_atoms
    ])
    orb_host = np.array([orbital_map[int(o)] for o in orb_def], dtype=int)
    Delta = D[orb_def, :][:, orb_def].tocsr()

    # 8. Sparse embedding into the complete host space (unchanged)
    Delta_full = None
    if return_full:
        D_coo = Delta.tocoo()
        Delta_full = sparse.coo_matrix(
            (D_coo.data, (orb_host[D_coo.row], orb_host[D_coo.col])),
            shape=(H_host.no, H_host.no),
        ).tocsr()

    # 9. Save compact result (unchanged)
    if calculation_folder is not None and Delta_file is None:
        Delta_file = os.path.join(  calculation_folder, "Deltas", f"Delta.npz" )
    if Delta_file is not None:
        from oj_parallel import save_local_delta
        save_local_delta(
            Delta_file, Delta, orb_host,
            atom_idx=np.array([atom_map[int(a)] for a in selected_atoms], dtype=int),
            defect_atom_idx=original_atoms[selected_atoms],
            scores=scores, basis=basis, region=region)

    # 10. Report
    if verbose:
        print(f"\nBasis: {basis}")
        print(f"Region: {region}")
        if region == "radius":
            print(f"Radius: {radius:.3f} Angstrom")
        elif region == "square":
            print(f"Square half-side: {radius:.3f} Angstrom")
        print(f"Total defect atoms: {H_def.na}")
        print(f"Selected magnetic atoms: {len(selected_atoms)}")
        print(f"Selected orbitals: {len(orb_host)}")
        print(f"Delta shape: {Delta.shape}")
        print(f"max |Delta_ab| (largest element): {np.max(np.abs(Delta)):.6f} eV")

    return Delta, orb_host, Delta_full

# updated version of prune hamiltonian

def prune_ham(
    H_PRISTINE_FILE,
    basis="pz",
    align="none",
    shift_eV=0.0,
    verbose=True,
    extra_atoms=None,
    extra_basis="s",       #
):
    """
    Read and project a DFT Hamiltonian.

    Parameters
    ----------
    basis : str
        'pz1'    : first pz orbital (zeta=1)
        'pz'     : all pz orbitals
        'pz+dz'  : all pz, dxz, dyz, dz2 orbitals
        'pz+dpi' : all pz, dxz, dyz orbitals
        'pz+dpi+dz2[R]' / 'pz+dpi+sigma[R]' (R or 'opt') : the pristine cell has no
                   anchor; it is returned WITH the local set (dz2; s, px, py, dz2) on every
                   atom: the builders keep it only near the device anchors and remove it
                   from the electrodes (trim_local).
        'full'   : retain all atoms and orbitals

    align : str
        'none'   : no energy shift
        'manual' : apply shift_eV
        'VB'     : align the valence band
        'CB'     : align the conduction band

    shift_eV : float
        Energy shift for align='manual'.

    extra_atoms : list, dict or None
        Atom indices of additional atoms to retain.
        A list uses extra_basis for all atoms.
        A dict maps each atom index to its orbital selection.
        Ex: extra_atoms={1: "s", 2: "s+pz"}

    extra_basis : str
        's'    : all s orbitals
        'p'    : all px, py, pz orbitals
        'pz'   : all pz orbitals
        's+pz' : all s and pz orbitals
        'all'  : all orbitals

    Returns
    -------
    H_0 : sisl.Hamiltonian
        Selected and optionally shifted Hamiltonian.
    H_0_DFT : sisl.Hamiltonian
        Original Hamiltonian.
    eshift : float
        Energy shift applied to H_0, in eV.
    """

    # 1. Read Hamiltonian
    H_0_DFT = read_hamiltonian(H_PRISTINE_FILE)
    basis_in = basis
    basis = host_basis(basis)            # local basis -> local set everywhere (trimmed by the builders)
    align = align.lower()
    valid_align = ("none", "manual", "vb", "cb")
    if align not in valid_align:
        raise ValueError(f"align must be one of {valid_align}")
    # 2. Select atoms and orbitals
    elements = {5: "B", 6: "C", 7: "N", 8: "O", 9: "F"}

    if extra_atoms is None:
        extra_selection = {}
    elif isinstance(extra_atoms, dict):
        extra_selection = {int(ia): label.lower().replace(" ", "") for ia, label in extra_atoms.items()}
    else:
        indices = np.atleast_1d(extra_atoms).tolist()
        # Reject repeated indices
        if len(indices) != len(set(indices)):
            raise ValueError("extra_atoms contains duplicate atom indices.")

        extra_selection = { int(ia): extra_basis.lower().replace(" ", "")for ia in indices}

    # Validate additional atoms and orbital labels
    valid_extra_basis = ("s", "p", "pz", "s+pz", "all")

    for ia, label in extra_selection.items():
        if ia < 0 or ia >= H_0_DFT.na:
            raise ValueError(f"Invalid extra atom index: {ia}")
        if label not in valid_extra_basis:
            raise ValueError(f"Invalid orbital selection '{label}' for atom {ia}. Choose from {valid_extra_basis}")
    if basis == "full":
        # No atom or orbital pruning
        H_0 = H_0_DFT.copy()
        #  all atoms are already included
        if extra_selection:
            raise ValueError("extra_atoms cannot be used with basis='full' all atoms and orbitals are already retained.")
    else:
        keep_atoms = np.flatnonzero( np.isin(H_0_DFT.atoms.Z, list(elements)))

        # NEW: reject extra atoms already retained by the base selection
        overlap = np.intersect1d(keep_atoms, list(extra_selection))
        if len(overlap):
            raise ValueError( f"Additional atom indices already included in the base selection: {overlap.tolist()}")
        # reserve the original atomic ordering
        keep_atoms = np.sort(np.concatenate((keep_atoms, np.array(list(extra_selection), dtype=int))))

        if len(keep_atoms) == 0:
            raise ValueError("No atoms selected.")
        H_0 = H_0_DFT.sub(keep_atoms)
        # Group atoms with identical selected local orbital indices
        orbital_groups = defaultdict(list)
        expected_no = 0
        for ia in range(H_0.na):
            atom = H_0.atoms[ia]
            # Retrieve the original atom index
            original_ia = int(keep_atoms[ia])
            # pz : l=1, m=0
            pz_idx = [io for io, orb in enumerate(atom.orbitals)if orb.l == 1 and orb.m == 0]
            # dz : dxz, dyz, dz2
            # l=2, m=-1, 0, +1
            # Additional atoms use their own orbital selection
            if original_ia in extra_selection:
                label = extra_selection[original_ia]
                selected = [
                    io for io, orb in enumerate(atom.orbitals)
                    if (
                        label == "all"
                        or (label == "s" and orb.l == 0)
                        or (label == "p" and orb.l == 1)
                        or (label == "pz" and orb.l == 1 and orb.m == 0)
                        or (
                            label == "s+pz"
                            and (
                                orb.l == 0
                                or (orb.l == 1 and orb.m == 0)
                            )
                        )
                    )
                ]
            elif basis == "pz1":
                first_pz = [io for io in pz_idx if getattr(atom.orbitals[io], "zeta",getattr(atom.orbitals[io], "Z", None)) == 1]
                if not first_pz:
                    raise ValueError( f"No zeta=1 pz orbital for atom {ia}")
                # Prefer the non-polarization orbital
                first_pz.sort( key=lambda io: bool(getattr(atom.orbitals[io], "P", False)))
                selected = [first_pz[0]]
            else:
                selected = _basis_orbitals(atom, basis, True)
            if not selected:
                raise ValueError(f"No matching orbitals for atom {original_ia} Z={atom.Z}")
            orbital_groups[tuple(selected)].append(ia)
            expected_no += len(selected)
        # Retain orbitals with the same local indices in one operation
        for orb_indices, atom_indices in orbital_groups.items():
            H_0 = H_0.sub_orbital(atoms=atom_indices,orbitals=list(orb_indices),)
        H_0.reduce()
        if H_0.no != expected_no:
            raise RuntimeError(f"Expected {expected_no} orbitals, got {H_0.no}")
    # 3. Energy alignment
    # Local bases: the band edges are taken from the electrode basis (local set removed,
    # pz + dxz + dyz). With s, px, py on every carbon and no edge H, the pruned cell has
    # sp2 dangling bonds at E_F that would be taken as the band edge; the shift is then
    # applied to the full host cell (one uniform H -> H + shift S).
    eshift = 0.0
    H_edge = H_0
    if align in ("vb", "cb") and is_local_basis(basis_in):
        H_edge = trim_local(H_0, (), LOCAL_SETS[parse_basis(basis_in)[0]])
    if align == "none":
        print("No shift applied")
    elif align == "manual":
        eshift = float(shift_eV)
    elif align == "vb":
        tmp = H_0_DFT.eigh()
        en_dft = tmp[tmp < 0].max()
        tmp = H_edge.eigh()
        en_tb = tmp[tmp < 0].max()
        eshift = en_dft - en_tb
    elif align == "cb":
        tmp = H_0_DFT.eigh()
        en_dft = tmp[tmp > 0].min()
        tmp = H_edge.eigh()
        en_tb = tmp[tmp > 0].min()
        eshift = en_dft - en_tb
    # Apply shift correctly, including overlap matrix
    H_0.shift(eshift)

    # 4. Report
    if verbose:
        print(f"\nBasis selection: {basis}" + (f" (host of '{basis_in}')" if basis != str(basis_in).lower().replace(" ", "") else ""))
        print(f"Alignment: {align}")
        print(f"Energy shift: {eshift:.6f} eV")
        # Show additional atom selections
        if extra_selection:
            print(f"Additional atoms (original indices): {extra_selection}")
        # Report elements of additional atoms
        report_elements = {
            **elements,
            **{
                int(Z): str(H_0.atoms[np.where(H_0.atoms.Z == Z)[0][0]].Z)
                for Z in np.unique(H_0.atoms.Z)
                if int(Z) not in elements
            }
        }

        for Z, symbol in report_elements.items():
            idx = np.where(H_0.atoms.Z == Z)[0]
            if len(idx) == 0:
                continue
            atom = H_0.atoms[int(idx[0])]
            print(f"\n{symbol}: {len(idx)} atoms")
            print("Orbitals on representative atom:")
            for io, orb in enumerate(atom.orbitals):
                print(f"  {io}: {orb.name()}")
        print("\nFinal Hamiltonian")
        print(f"Atoms: {H_0.na}")
        print(f"Orbitals: {H_0.no}")
    return H_0, H_0_DFT, eshift

ORBITAL_CLASSES = ("C-pz", "adatom", "d", "other")

# height (Ang) above/below the ribbon plane beyond which an atom is an adatom (orbital classes)
ADATOM_HEIGHT = 0.8

def adatom_mask(geometry, height: float = ADATOM_HEIGHT):
    """Atoms that are adatoms: H atoms out of the plane of the ribbon (not the in-plane
    edge passivation) and any atom more than `height` Ang from the median plane of the
    heavy atoms (F, O, ... on top of a carbon; puckered carbons stay below 0.8 Ang)."""
    Z = np.asarray(geometry.atoms.Z)
    z = np.asarray(geometry.xyz)[:, 2]
    heavy = np.isin(Z, (5, 6, 7, 8, 9))
    z0 = np.median(z[heavy]) if heavy.any() else np.median(z)
    off = np.abs(z - z0)
    return ((Z == 1) & (off > 0.3)) | (off > height)

def orbital_class_labels(geometry, orbitals):
    """Class index of every orbital: 0 C-pz (pz of a heavy atom), 1 adatom (any orbital
    of an adatom, any species: adatom_mask), 2 d, 3 other. Returns (labels, names of the
    classes present). Results written before called the adatom class 'H'."""
    orbitals = np.asarray(orbitals, dtype=int)
    atoms = geometry.o2a(orbitals)
    is_adatom = adatom_mask(geometry)
    labels = np.full(len(orbitals), 3, dtype=int)
    for k, (o, a) in enumerate(zip(orbitals, atoms)):
        a = int(a)
        orb = geometry.atoms[a].orbitals[int(o - geometry.firsto[a])]
        name = orb.name()
        if is_adatom[a] or geometry.atoms.Z[a] == 1:
            labels[k] = 1
        elif "pz" in name:
            labels[k] = 0
        elif getattr(orb, "l", -1) == 2 or name.lstrip("0123456789").startswith("d"):
            labels[k] = 2
    present = [c for c in range(len(ORBITAL_CLASSES)) if np.any(labels == c)]
    remap = {c: i for i, c in enumerate(present)}
    return np.array([remap[c] for c in labels], dtype=int), tuple(ORBITAL_CLASSES[c] for c in present)

def monkhorst_pack_grid(H_ref, nk=(1, 1, 1), axes=("x", "y", "z"), trs=False):
    """Construct an sisl Monkhorst-Pack grid and normalized integration weights.
    Parameters
    ----------
    H_ref : sisl.Hamiltonian
        Parent for the Brillouin-zone sampling.
    nk : sequence of integers
        Grid counts. A zero means no sampling on that axis (Gamma only),
        and is converted to 1 for sisl. E.g. (15, 9, 0) -> (15, 9, 1).
    axes : sequence of strings
        Labels assigned to the entries of nk. For example, axes=('y','x','z')
        swaps the first two entries. Default is Cartesian/reduced x,y,z order.
    trs : bool
        Time-reversal symmetry reduction. False is the safe default for
        arbitrary spin-polarized or symmetry-broken calculations.

    Returns
    -------
    kpoints : ndarray, shape (N, 3)
        Reduced reciprocal coordinates used by sisl.Hk/Sk.
    weights : ndarray, shape (N,)
        Normalized Brillouin-zone quadrature weights.

    Notes
    -----
    A zero in nk is NOT a zero k-point; it requests Gamma-only sampling.
    """
    nk = tuple(int(v) for v in nk)
    axes = tuple(str(v).lower() for v in axes)
    if len(nk) != 3 or len(axes) != 3 or set(axes) != {'x', 'y', 'z'}:
        raise ValueError("nk and axes must have 3 entries; axes must be a permutation of x,y,z")
    if any(v < 0 for v in nk):
        raise ValueError("nk entries must be nonnegative")
    counts = [1, 1, 1]
    for count, axis in zip(nk, axes):
        counts['xyz'.index(axis)] = max(1, count)
    bz = sisl.MonkhorstPack(H_ref, counts, trs=trs)
    kpoints = np.asarray(bz.k, dtype=float)
    weights = np.asarray(bz.weight, dtype=float)
    if kpoints.ndim != 2 or kpoints.shape[1] != 3 or weights.shape != (len(kpoints),):
        raise ValueError("Unexpected MonkhorstPack k/weight shapes")
    if not np.all(np.isfinite(weights)) or weights.sum() <= 0:
        raise ValueError("Invalid MonkhorstPack weights")
    return kpoints, weights / weights.sum()

def recursive_leads_from_hamiltonians(
    H_device,
    HamL,
    semi_L,
    HamR,
    semi_R,
    left_orbs=None,
    right_orbs=None,
    eta=1e-5,
    polarized_leads=False,
):
    """
    Construct left/right RecursiveSI self-energies.
    Parameters
    ----------
    H_device : sisl.Hamiltonian
        Device Hamiltonian.
    HamL, HamR : sisl.Hamiltonian
        Left and right electrode Hamiltonians.
    semi_L, semi_R : str
        Electrode semi-infinite directions, e.g. "-B", "+B".
    left_orbs, right_orbs : array-like or None
        Device orbitals coupled to each electrode.
        If None, use the original convention:
            left  -> first nl device orbitals
            right -> last nr device orbitals
        where nl, nr are the dimensions of the corresponding
        RecursiveSI self-energy matrices.
    eta : float
        Broadening parameter for RecursiveSI.
    polarized_leads : bool
        Whether electrodes are spin polarized.
    Returns
    -------
    provider : callable(z, k, spin)
        Returns [(left_indices, SigmaL), (right_indices, SigmaR)].
    """
    # Construct RecursiveSI only once
    RSI_L = sisl.RecursiveSI(HamL, semi_L, eta=eta)
    RSI_R = sisl.RecursiveSI(HamR, semi_R, eta=eta)
    # Total number of device orbitals
    no = H_device.no
    def provider(z, k, spin=None):
        # Spin is only needed for magnetic electrodes
        # NEW: only pass a spin index to electrodes that have two channels.
        kwL = {"spin": (0 if spin is None else int(spin))} if polarized_leads and HamL.spin.is_polarized else {}
        kwR = {"spin": (0 if spin is None else int(spin))} if polarized_leads and HamR.spin.is_polarized else {}
        # Calculate electrode self-energies at energy z and k-point
        SigmaL = RSI_L.self_energy(z, k=k, **kwL)
        SigmaR = RSI_R.self_energy(z, k=k, **kwR)
        # Number of orbitals in each electrode coupling block
        nl = SigmaL.shape[0]
        nr = SigmaR.shape[0]
        #  First/last block convention by default
        il = (np.arange(nl) if left_orbs is None else np.asarray(left_orbs, dtype=int))
        ir = ( np.arange(no - nr, no) if right_orbs is None else np.asarray(right_orbs, dtype=int))
        # Ensure that the embedding dimensions agree
        if len(il) != nl or len(ir) != nr:
            raise ValueError("Electrode orbital indices do not match self-energy dimensions")
        return [(il, SigmaL), (ir, SigmaR)]
    return provider

def check_electrode_interfaces(H_device, HamL, HamR, left_orbs=None,
                               right_orbs=None, tol=0.2):
    """Check that the device terminal orbitals match the two electrode cells.

    The orbital arrays must be in electrode order. No atoms are reordered or
    appended to the device; a missing/incompatible terminal cell raises an error.
    Returns (left_orbs, right_orbs) in device indexing.
    """
    nl, nr = HamL.no, HamR.no
    li = (np.arange(nl, dtype=int) if left_orbs is None
          else np.asarray(left_orbs, dtype=int))
    ri = (np.arange(H_device.no - nr, H_device.no, dtype=int)
          if right_orbs is None else np.asarray(right_orbs, dtype=int))

    if li.shape != (nl,) or ri.shape != (nr,):
        raise ValueError("Electrode interfaces must have the electrode orbital counts")
    if (np.any(li < 0) or np.any(ri < 0)
            or np.any(li >= H_device.no) or np.any(ri >= H_device.no)
            or len(np.unique(li)) != len(li) or len(np.unique(ri)) != len(ri)
            or np.intersect1d(li, ri).size):
        raise ValueError("Invalid or overlapping left/right electrode orbitals")

    def orbital_identity(H, io):
        ia = int(H.geometry.o2a(int(io)))
        local = int(io) - int(H.geometry.a2o(ia))
        atom = H.atoms[ia]
        return int(atom.Z), atom.orbitals[local].name(), H.geometry.xyz[ia]

    for side, elec, device_orbs in (("left", HamL, li), ("right", HamR, ri)):
        xyz_dev, xyz_elec = [], []
        for io, jo in enumerate(device_orbs):
            z_ref, name_ref, r_ref = orbital_identity(elec, io)
            z_dev, name_dev, r_dev = orbital_identity(H_device, jo)
            if z_ref != z_dev or name_ref != name_dev:
                raise ValueError(
                    f"{side} interface orbital {io}: electrode ({z_ref}, {name_ref}) "
                    f"!= device ({z_dev}, {name_dev}) at device orbital {jo}"
                )
            xyz_elec.append(r_ref)
            xyz_dev.append(r_dev)

        xyz_elec, xyz_dev = np.asarray(xyz_elec), np.asarray(xyz_dev)
        # Allow a rigid translation, but not reordered/distorted terminal atoms.
        delta = xyz_dev - xyz_elec
        mismatch = np.linalg.norm(delta - delta.mean(axis=0), axis=1).max()
        if mismatch > tol:
            raise ValueError(
                f"{side} electrode/device positions differ by {mismatch:.4f} Ang "
                f"after translation (tolerance {tol:.4f} Ang)"
            )
    return li, ri

def _lead_embedding(n, terms):
    """Sparse device-sized sum of lead self-energies, from orbital-index blocks."""
    if not terms:
        return sparse.csc_matrix((n, n), dtype=complex)
    rows, cols, vals = [], [], []
    for idx, sigma in terms:
        idx = np.asarray(idx, dtype=int)
        if idx.ndim != 1 or len(set(idx.tolist())) != len(idx):
            raise ValueError("Lead orbital indices must be unique 1D indices")
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise IndexError("Lead orbital indices outside the device")
        if sparse.issparse(sigma):
            part = sigma.tocoo()
        else:
            part = sparse.coo_matrix(np.asarray(sigma, dtype=complex))
        if part.shape != (len(idx), len(idx)):
            raise ValueError("Lead self-energy shape does not match orbital indices")
        rows.append(idx[part.row])
        cols.append(idx[part.col])
        vals.append(part.data)
    return sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n), dtype=complex
    ).tocsc()

def report_rows(rows):
    """rows: [(label, value)]; label padded as in the builder reports."""
    for label, value in rows:
        print(f"{label + ':':20s}{value}")

def kpoint_text(kvals, kw=None, nk=None, trs=False):
    """'Gamma only' or the number of k points of the grid (and the TRS folding)."""
    kvals = np.atleast_2d(kvals)
    if len(kvals) == 1 and np.allclose(kvals, 0):
        return "Gamma only (1)"
    txt = f"{len(kvals)}" + (f" (Monkhorst-Pack nk={tuple(nk)})" if nk is not None else "")
    return txt + (", time-reversal folding" if trs else "")

def get_R0_block(H, dim):
    """Return R=(0,0,0) block of a sisl Hamiltonian component."""
    no = H.no
    isc0 = H.geometry.sc_index([0, 0, 0])
    M = H.tocsr(dim=dim)
    return M[:, isc0 * no:(isc0 + 1) * no].tocsr()

def select_retained_orbitals(H, adatom_idx, basis="pz", dz2_centres=None, dz2_atoms=None):
    """
    Select retained orbitals in the ORIGINAL full DFT indexing (all atoms except the
    adatom(s) `adatom_idx`: one index or a sequence, of any species).
    pz1  : first-zeta pz
    pz   : all pz
    pz+dz: all pz + d orbitals with m=-1,0,1
    pz+dpi: all pz + dxz + dyz
    pz+dpi+dz2[R]  : pz + dxz + dyz, dz2 within R of the anchors (dz2_centres; None ->
           find_dz2_centres(H), which contains the heavy atom bonded to the adatom)
    pz+dpi+sigma[R]: pz + dxz + dyz, s + px + py + dz2 within R of the anchors
           (R may be ('opt', tol): radius from the puckering)
    all  : all orbitals except those of the adatom
    """
    name, radius = parse_basis(basis)
    basis = "all" if name == "full" else name
    lset = LOCAL_SETS.get(name, frozenset())
    if name not in LOCAL_SETS:
        local = set()
    elif dz2_atoms is not None:
        local = set(int(a) for a in dz2_atoms)
    else:
        local = local_dz2_atoms(H, radius, dz2_centres, lset)
    g = H.geometry
    retained_orbs = []
    excluded = {int(a) for a in np.atleast_1d(adatom_idx)}

    for ia in range(g.na):
        if ia in excluded:
            continue

        atom = g.atoms[ia]
        atom_orbs = g.a2o(ia, all=True)

        for io, orb in zip(atom_orbs, atom.orbitals):

            pz = (orb.l == 1 and orb.m == 0)
            dpi = (orb.l == 2 and orb.m in (-1, 1))
            dz2 = _is_dz2(orb)

            if basis == "all":
                keep = True
            elif basis == "pz1":
                keep = pz and orb.zeta == 1
            elif basis == "pz":
                keep = pz
            elif basis == "pz+dz":
                keep = pz or dpi or dz2
            elif basis == "pz+dpi":
                keep = pz or dpi
            else:                                   # local bases
                keep = pz or dpi or (ia in local and _in_set(orb, lset))

            if keep:
                retained_orbs.append(int(io))

    return np.asarray(retained_orbs, dtype=int)

def prepare_adatom_downfold(H, adatom_idx, Z=None, basis="pz", dz2_atoms=None, verbose=False):
    """
    Prepare the local downfolding matrices of one adatom or a group of adatoms (any
    species, any number of orbitals): all their orbitals A are folded together into the
    retained orbitals C they couple to (Loewdin partitioning, P.-O. Loewdin, J. Chem.
    Phys. 19, 1396 (1951); exact at every z):
        Sigma_A(z) = (H_CA - z S_CA) (z S_AA - H_AA)^(-1) (H_AC - z S_AC).
    Folding a group together keeps the adatom-adatom blocks (e.g. an H dimer).

    H          : full spin-polarized sisl Hamiltonian
    adatom_idx : index (or sequence of indices) of the adatom(s) to eliminate (full DFT file)
    Z          : expected atomic number or symbol of the adatom (checked); None -> any
    basis      : pz1, pz, pz+dz, pz+dpi, pz+dpi+dz2[R], full

    Returns local blocks and original orbital indices. The dictionary keys keep their
    historical names ('h_orbs' = adatom orbitals, blocks '*_CH', '*_HC', '*_HH' =
    carbon-adatom, adatom-carbon, adatom-adatom), so saved downfolding files stay valid.
    """
    if verbose:
        print("Preparing adatom downfolding", flush=True)

    if not H.spin.is_polarized:
        raise ValueError("A collinear spin-polarized H is required.")

    idx = [int(a) for a in np.atleast_1d(adatom_idx)]
    Zs = [int(H.geometry.atoms[a].Z) for a in idx]
    if Z is not None:
        Zexp = int(Z) if isinstance(Z, (int, np.integer)) else int(sisl.PeriodicTable().Z(str(Z)))
        for a, Zat in zip(idx, Zs):
            if Zat != Zexp:
                raise ValueError(f"atom {a} has Z={Zat}, expected the adatom Z={Zexp}.")
    Zat = Zs[0] if len(set(Zs)) == 1 else tuple(Zs)
    h = np.concatenate([np.asarray(H.geometry.a2o(a, all=True), dtype=int) for a in idx])
    orb_all = select_retained_orbitals(H, idx, basis, dz2_atoms=dz2_atoms)

    # R=0 Hamiltonian and overlap
    Hu = get_R0_block(H, 0) #up
    Hd = get_R0_block(H, 1) #dn

    if H.non_orthogonal:
        if verbose:
            print("Overlap matrix was found")
        S = get_R0_block(H, H.dim - 1)
    else:
        if verbose:
            print("No overlap matrix was found")
        S = eye(H.no, format="csr")

    def block(M, rows, cols):
        return M[rows, :][:, cols].toarray()

    # Keep only orbitals directly coupled to this adatom.
    # This makes Sigma_A small, even for a large ribbon.
    active = np.zeros(len(orb_all), dtype=bool)

    for M in (Hu, Hd, S):
        active |= np.any(block(M, orb_all, h) != 0, axis=1)
        active |= np.any(block(M, h, orb_all) != 0, axis=0)

    orb = orb_all[active]

    if len(orb) == 0:
        raise ValueError("No retained orbitals couple to the adatom.")


    if verbose:
        print(f"Total retained orbitals: {len(orb_all)}")
        print(f"Orbitals coupled to adatom: {len(orb)}")
        print(f"Adatom orbitals: {len(h)} (Z={Zat})", flush=True)

    data = {
        "basis": basis,
        "Z": Zat,
        "c_orbs": orb,
        "h_orbs": h,
        "S_CC": block(S, orb, orb),
        "S_CH": block(S, orb, h),
        "S_HC": block(S, h, orb),
        "S_HH": block(S, h, h),
    }

    for spin, Hs in enumerate((Hu, Hd)):
        data[spin] = {
            "H_CC": block(Hs, orb, orb),
            "H_CH": block(Hs, orb, h),
            "H_HC": block(Hs, h, orb),
            "H_HH": block(Hs, h, h),
        }
    return data

def adatom_self_energy(z, data, spin):
    """Self-energy of a downfolded adatom (any species) on its coupled orbitals."""
    d = data[spin]
    A = d["H_CH"] - z * data["S_CH"]
    B = z * data["S_HH"] - d["H_HH"]
    C = d["H_HC"] - z * data["S_HC"]
    # Gcc=(zScc - Hcc -Simga_h)
    #sigma_h=(Hch-zSch)(zS_hh-H_hh)-1(Hhc-zHhc)
    # A (B-1 C)
    return A @ np.linalg.solve(B, C)

def effective_delta(z, Delta_CC, data):
    """Spin splitting including the adatom downfolding."""
    Sigma_up = adatom_self_energy(z, data, 0)
    Sigma_dn = adatom_self_energy(z, data, 1)
    return Delta_CC + (Sigma_up - Sigma_dn), (Sigma_up - Sigma_dn)

def test_downfold(data, z=0.2 + 0.05j):
    nc = len(data["c_orbs"])
    for spin in (0, 1):
        d = data[spin]
        A = z * data["S_CC"] - d["H_CC"]
        B = z * data["S_CH"] - d["H_CH"]
        C = z * data["S_HC"] - d["H_HC"]
        D = z * data["S_HH"] - d["H_HH"]
        # Green function before eliminating H
        M = np.block([[A, B], [C, D]])
        # Gcc Gch
        # Ghc Ghc
        G_full = np.linalg.inv(M)[:nc, :nc]
        # Green function after eliminating the adatom
        Sigma = adatom_self_energy(z, data, spin)
        G_eff = np.linalg.inv(A - Sigma)
        error = np.linalg.norm(G_full - G_eff) / np.linalg.norm(G_full)
        print(f"Spin {spin}: relative error = {error:.3e}")
        assert error < 1e-10
    print("Downfolding test passed")

def check_adatom_supercell_blocks(H, adatom_idx, basis="pz"):
    """Print the norms of the adatom-host blocks in every supercell (any adatom)."""
    g = H.geometry
    no = H.no

    h = np.concatenate([np.asarray(g.a2o(a, all=True), dtype=int) for a in np.atleast_1d(adatom_idx)])
    c = select_retained_orbitals(H, adatom_idx, basis)

    Hu = H.tocsr(dim=0)
    Hd = H.tocsr(dim=1)
    S = H.tocsr(dim=H.dim - 1) if H.non_orthogonal else None

    for R in g.sc_off:
        isc = int(g.sc_index(R))
        hc = isc * no + c
        hh = isc * no + h
        print(f"\nR = {tuple(R)}")
        for name, M in (("Hu", Hu), ("Hd", Hd), ("S", S)):
            if M is None:
                continue
            H_HC = M[h, :][:, hc].toarray()
            H_HH = M[h, :][:, hh].toarray()
            print(f"{name}: "f"||HC|| = {np.linalg.norm(H_HC):.6f}, "  f"||HH|| = {np.linalg.norm(H_HH):.6f}" )


def align_defect_to_electrodes(
    H_def,
    H_0,
    axis=0,
    tol=0.2,
    max_offset_difference=0.01,
    verbose=True,
):
    """
    Align a pruned defect Hamiltonian to a pristine electrode.

    Works with nonmagnetic or collinear spin-polarized Hamiltonians.
    Extra adatom orbitals may be retained in H_def.

    Parameters
    ----------
    H_def : sisl.Hamiltonian
        Pruned device Hamiltonian, optionally containing adatoms.
        May be nonmagnetic or spin-polarized.
    H_0 : sisl.Hamiltonian
        Pruned, already aligned electrode Hamiltonian.
        May be nonmagnetic or spin-polarized.
        Assumes one electrode unit cell.
    axis : int
        Transport lattice-vector index.
    tol : float
        Maximum geometrical mismatch in Angstrom.
    max_offset_difference : float
        Maximum allowed difference between left and right
        fitted energy offsets, in eV.
    verbose : bool
        Print alignment diagnostics.

    Returns
    -------
    H_aligned : sisl.Hamiltonian
        Aligned copy of H_def.
    dev_eshift : float
        Common energy shift applied, in eV.
    info : dict
        Alignment diagnostics and electrode-interface indices.
    """

    # 1. Identify atoms compatible with the pristine electrode.
    # Do not assume that adatoms are absent or stored
    # in any particular position in the atomic ordering.
    def orbital_signature(atom):
        return (
            int(atom.Z),
            tuple((orb.l, orb.m) for orb in atom.orbitals)
        )

    ref_keys = [
        orbital_signature(H_0.atoms[ia])
        for ia in range(H_0.na)
    ]

    ref_key_set = set(ref_keys)

    candidate_atoms = np.array([
        ia for ia in range(H_def.na)
        if orbital_signature(H_def.atoms[ia]) in ref_key_set
    ], dtype=int)

    if len(candidate_atoms) < 2 * H_0.na:
        raise ValueError(
            "Not enough electrode-compatible atoms to "
            "identify both terminal regions."
        )

    # 2. Find the leftmost and rightmost electrode-sized regions.
    # Select spatially, not by the original atom indices.
    direction = np.asarray(H_0.cell[axis], dtype=float)
    direction /= np.linalg.norm(direction)

    xyz_def = np.asarray(H_def.geometry.xyz)
    xyz_ref = np.asarray(H_0.geometry.xyz)

    projection = xyz_def @ direction
    ordered = candidate_atoms[
        np.argsort(projection[candidate_atoms], kind="stable")
    ]

    left_candidates = ordered[:H_0.na]
    right_candidates = ordered[-H_0.na:]

    # 3. Match each terminal atom with its corresponding
    # electrode atom, preserving the electrode orbital ordering.
    def match_region(candidates, side):
        xyz = xyz_def[candidates]

        # A rigid translation does not affect matching.
        ref_centered = xyz_ref - xyz_ref.mean(axis=0)
        def_centered = xyz - xyz.mean(axis=0)

        cost = cdist(ref_centered, def_centered)

        for i, key in enumerate(ref_keys):
            for j, ia in enumerate(candidates):
                if orbital_signature(H_def.atoms[int(ia)]) != key:
                    cost[i, j] = 1e6

        rows, cols = linear_sum_assignment(cost)

        mismatch = cost[rows, cols].max()

        if mismatch > tol:
            raise ValueError(
                f"{side} electrode geometry mismatch: "
                f"{mismatch:.4f} Ang > tolerance {tol:.4f} Ang. "
                "Check terminal cell selection or relaxation."
            )

        # Atoms are now ordered like the pristine electrode.
        atoms = candidates[cols]

        ref_orbs = np.concatenate([
            np.asarray(H_0.a2o(int(ia), all=True), dtype=int)
            for ia in rows
        ])

        def_orbs = np.concatenate([
            np.asarray(H_def.a2o(int(ia), all=True), dtype=int)
            for ia in atoms
        ])

        if len(ref_orbs) != len(def_orbs):
            raise ValueError(f"{side} electrode orbital mismatch.")

        return atoms, ref_orbs, def_orbs, mismatch

    left_atoms, ref_L, orb_L, geom_L = match_region(
        left_candidates, "Left"
    )

    right_atoms, ref_R, orb_R, geom_R = match_region(
        right_candidates, "Right"
    )

    # 4. Get central-cell Hamiltonian matrices.
    # Keep only R=0 couplings for the alignment comparison.
    H_ref_local = H_0.copy()
    H_ref_local.set_nsc([1, 1, 1])

    H_def_local = H_def.copy()
    H_def_local.set_nsc([1, 1, 1])

    # NEW: allow both reference and device to be spin-polarized.
    polarized_ref = H_0.spin.is_polarized
    polarized = H_def.spin.is_polarized

    # unpolarized matrices take no spin argument in recent sisl
    H_ref_up = (H_ref_local.Hk(spin=0, format="csr") if polarized_ref
                else H_ref_local.Hk(format="csr"))
    H_up = H_def_local.Hk(spin=0, format="csr") if polarized else H_def_local.Hk(format="csr")

    if polarized_ref:
        H_ref_dn = H_ref_local.Hk(spin=1, format="csr")
    else:
        H_ref_dn = H_ref_up

    if polarized:
        H_dn = H_def_local.Hk(spin=1, format="csr")
    else:
        H_dn = H_up

    # NEW: compare the spin averages for energy alignment.
    H_ref_mat = 0.5 * (H_ref_up + H_ref_dn)
    H_avg = 0.5 * (H_up + H_dn)

    S_ref = H_ref_local.Sk(format="csr")
    S_def = H_def_local.Sk(format="csr")

    # 5. Fit the energy shift independently on both sides.
    # Use spin-averaged onsite energies.
    def fit_offset(ref_orbs, def_orbs):
        h_ref = H_ref_mat.diagonal()[ref_orbs]
        h_def = H_avg.diagonal()[def_orbs]
        s_def = S_def.diagonal()[def_orbs]

        delta = h_ref - h_def

        dev_eshift = (
            np.vdot(s_def, delta).real
            / np.vdot(s_def, s_def).real
        )

        residual = delta - dev_eshift * s_def
        rms = np.sqrt(np.mean(np.abs(residual)**2))

        spin_split = (
            H_up.diagonal()[def_orbs]
            - H_dn.diagonal()[def_orbs]
        )

        # NEW: compare device and electrode spin splitting.
        ref_spin_split = (
            H_ref_up.diagonal()[ref_orbs]
            - H_ref_dn.diagonal()[ref_orbs]
        )

        spin_mismatch = np.max(
            np.abs(spin_split - ref_spin_split)
        )

        return (
            float(dev_eshift),
            float(rms),
            float(np.max(np.abs(spin_split))),
            float(spin_mismatch),  # NEW
        )

    # NEW: also retrieve the spin mismatch.
    shift_L, rms_L, spin_L, spin_mismatch_L = fit_offset(
        ref_L, orb_L
    )
    shift_R, rms_R, spin_R, spin_mismatch_R = fit_offset(
        ref_R, orb_R
    )

    # 6. Check whether one common shift is justified.
    if abs(shift_L - shift_R) > max_offset_difference:
        raise ValueError(
            "Left and right electrode offsets disagree: "
            f"{shift_L:.6f} vs {shift_R:.6f} eV. "
            "The terminal regions may not be pristine-like."
        )

    dev_eshift = 0.5 * (shift_L + shift_R)

    # 7. Check complete intra-cell Hamiltonian and overlap blocks.
    # Diagnostics beyond the diagonal onsite energies.
    def block_residual(ref_orbs, def_orbs):
        hr = H_ref_mat[ref_orbs, :][:, ref_orbs].toarray()
        hd = H_avg[def_orbs, :][:, def_orbs].toarray()

        sr = S_ref[ref_orbs, :][:, ref_orbs].toarray()
        sd = S_def[def_orbs, :][:, def_orbs].toarray()

        dh = hr - (hd + dev_eshift * sd)

        return (
            float(np.max(np.abs(dh))),
            float(np.max(np.abs(sr - sd))),
        )

    dh_L, ds_L = block_residual(ref_L, orb_L)
    dh_R, ds_R = block_residual(ref_R, orb_R)

    # 8. Apply one common shift to the entire device.
    # This preserves H_up - H_down for spin-independent overlap.
    H_aligned = H_def.copy()
    H_aligned.shift(dev_eshift)

    H0_up = (H_0.Hk(k=[0, 0, 0], spin=0, format="csr") if polarized_ref
             else H_0.Hk(k=[0, 0, 0], format="csr"))

    if polarized_ref:
        H0_dn = H_0.Hk(k=[0, 0, 0], spin=1, format="csr")
        dH0 = H0_up - H0_dn
        max_spin_elec = np.max(np.abs(dH0.data)) if dH0.nnz else 0.0
    else:
        max_spin_elec = 0.0
    # NEW: maximum spin splitting within each terminal block
    def max_spin_block(orbitals):
        dH = (H_up - H_dn)[orbitals, :][:, orbitals].tocsr()
        return float(np.max(np.abs(dH.data))) if dH.nnz else 0.0

    max_spin_L = max_spin_block(orb_L)
    max_spin_R = max_spin_block(orb_R)

    # 9. Return diagnostics and explicit interface indices.
    info = {
        "shift_left": shift_L,
        "shift_right": shift_R,
        "dev_eshift": dev_eshift,
        "left_atoms": left_atoms,
        "right_atoms": right_atoms,
        "left_orbs": orb_L,
        "right_orbs": orb_R,
        "rms_onsite_left": rms_L,
        "rms_onsite_right": rms_R,
        "spin_splitting_left": spin_L,
        "spin_splitting_right": spin_R,
        "spin_mismatch_left": spin_mismatch_L,    # NEW
        "spin_mismatch_right": spin_mismatch_R,   # NEW
        "max_dH_left": dh_L,
        "max_dH_right": dh_R,
        "max_dS_left": ds_L,
        "max_dS_right": ds_R,
        "geometry_left": geom_L,
        "geometry_right": geom_R,
    }

    if verbose:
        print("\n========== Electrode alignment ==========")
        print(f"Left offset:       {shift_L:+.6f} eV")
        print(f"Right offset:      {shift_R:+.6f} eV")
        print(f"Common shift:      {dev_eshift:+.6f} eV")
        print(f"Left-right diff:   {abs(shift_L-shift_R)*1000:.3f} meV")

        print("\n========== Spin polarization ==========")
        print(f"Electrode max |Hup-Hdn|:  {max_spin_elec*1000:.3f} meV")
        print(f"Device left max splitting:  {max_spin_L*1000:.3f} meV")
        print(f"Device right max splitting: {max_spin_R*1000:.3f} meV")

        print("\n========== Terminal onsite diagnostics ==========")
        print(f"Left RMS residual:  {rms_L*1000:.3f} meV")
        print(f"Right RMS residual: {rms_R*1000:.3f} meV")
        print(f"Left max splitting: {spin_L*1000:.3f} meV")
        print(f"Right max splitting:{spin_R*1000:.3f} meV")

        # NEW: spin polarization matching diagnostics
        print("\n========== Spin polarization matching ==========")
        print(f"Electrode spin polarized: {polarized_ref}")
        print(f"Device spin polarized:    {polarized}")
        print(f"Left spin mismatch:  {spin_mismatch_L*1000:.3f} meV")
        print(f"Right spin mismatch: {spin_mismatch_R*1000:.3f} meV")

        print("\n========== Intra-cell matrix comparison after alignment==========")
        print(f"Left max |dH|:      {dh_L*1000:.3f} meV")
        print(f"Right max |dH|:     {dh_R*1000:.3f} meV")
        print(f"Left max |dS|:      {ds_L:.3e}")
        print(f"Right max |dS|:     {ds_R:.3e}")

        print("\n========== Geometry mismatch ==========")
        print(f"Left:  {geom_L:.4f} Ang")
        print(f"Right: {geom_R:.4f} Ang")
        print(f"Interface orbitals: L={len(orb_L)}, R={len(orb_R)}")
        print("========================================\n")

    return H_aligned, dev_eshift, info

def calculate_dos_embedding(
    method,
    H_ref,
    HamL,
    semi_L,
    HamR,
    semi_R,
    energies,
    nk=(1, 0, 0),
    axes=("x", "y", "z"),
    trs=False,
    left_orbs=None,
    right_orbs=None,
    spin_independent_leads=False,
    eta=0.01,
    lead_eta=1e-5,
    orbitals=None,
    rhs_batch=128,
    return_orbital_dos=False,
    include_leads=True,
    verbose=False,
    comm=None,
):
    """Calculate the device DOS using the SAME A=zS-H-Sigma as calculate_exchange.

    method='rkky': one nonmagnetic DOS channel.
    method='liechtenstein': H_ref up/down; physically nonmagnetic leads allowed.
       spin_independent_leads=True: reuse lead spin 0 for both channels.
       spin_independent_leads=False: use lead spins 0 and 1 separately.

    energies is a 1D REAL energy grid in eV
    eta > 0: retarded broadening in z=E+1j*eta.

    DOS for selected orbitals is -Im diag(G S)/pi, integrated over k.
    With orbitals=None ALL device orbitals are included (total device DOS).
    For large devices select a few orbitals for a faster local DOS test.
    Set include_leads=False to obtain the isolated (unembedded) device DOS
    for comparison, using exactly the same device Hamiltonian and k-grid.
    No dense device Green's-function inverse is constructed; LU is solved
    in column batches instead (rhs_batch columns per solve).
    comm: optional MPI communicator; the energies are distributed over the
    ranks and the DOS is reduced to rank 0, which returns the dict (the other
    ranks return None).

    Output dict:
      'energies'       (nE,)
      'spins'          ('0',) for rkky or ('up','down') for liechtenstein
      'dos'            (nspin,nE), sum over selected device orbitals [states/eV]
      'orbital_dos'    (nspin,nE,nselected) if requested, else None
      'orbitals'       indices of selected device orbitals
      'kpoints','k_weights'  Monkhorst-Pack grid and weights
      'is_total'       True only if all device orbitals were selected
    """
    method = method.lower().strip()
    if method not in ("rkky", "liechtenstein"):
        raise ValueError("method must be 'rkky' or 'liechtenstein'")
    if method == "liechtenstein" and not H_ref.spin.is_polarized:
        raise ValueError("Liechtenstein requires a spin-polarized device")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive")
    if rhs_batch < 1:
        raise ValueError("rhs_batch must be >= 1")
    E = np.asarray(energies, dtype=float)
    if E.ndim != 1 or E.size == 0:
        raise ValueError("energies must be a nonempty real 1D array")

    allowed = ("+A", "-A", "+B", "-B", "+C", "-C")
    if semi_L not in allowed or semi_R not in allowed or semi_L[1] != semi_R[1]:
        raise ValueError("Electrodes must use valid directions on the same axis")
    open_axis = "ABC".index(semi_L[1])
    if len(nk) != 3 or len(axes) != 3 or set(a.lower() for a in axes) != set("xyz"):
        raise ValueError("nk and axes must have three entries, and axes must be x/y/z")

    if np.any(np.asarray(nk, dtype=int) < 0):
        raise ValueError("nk entries must be nonnegative")

    counts = {a.lower(): max(1, int(v)) for a, v in zip(axes, nk)}
    if counts["xyz"[open_axis]] > 1:
        raise ValueError("Cannot sample k along the open transport direction")
    for side, elec in (("left", HamL), ("right", HamR)):
        if elec.nsc[open_axis] != 3:
            raise ValueError(f"{side} electrode requires nsc=3 along transport")
        for axis, axis_name in enumerate("xyz"):
            if counts[axis_name] > 1 and elec.nsc[axis] != 3:
                raise ValueError(f"{side} electrode requires nsc=3 along sampled {axis_name}")

    # Like calculate_exchange: open the device only along transport.
    if H_ref.nsc[open_axis] != 1:
        H_ref = H_ref.copy()
        H_ref.set_nsc([1 if a == open_axis else None for a in range(3)])

    n = H_ref.no
    if orbitals is None:
        selected = np.arange(n, dtype=int)
    else:
        selected = np.asarray(orbitals, dtype=int)
        if (selected.ndim != 1 or not selected.size
                or np.any(selected < 0) or np.any(selected >= n)
                or len(np.unique(selected)) != len(selected)):
            raise ValueError("orbitals must be a nonempty array of unique device indices")

    # Exactly the same electrode self-energy provider and block embedding.
    self_energy = None
    if include_leads:
        self_energy = recursive_leads_from_hamiltonians(
            H_device=H_ref,
            HamL=HamL, semi_L=semi_L,
            HamR=HamR, semi_R=semi_R,
            left_orbs=left_orbs, right_orbs=right_orbs,
            eta=lead_eta,
            polarized_leads=(HamL.spin.is_polarized or HamR.spin.is_polarized),
        )
    kvals, kw = monkhorst_pack_grid(H_ref, nk=nk, axes=axes, trs=trs)

    spins = (0,) if method == "rkky" else (0, 1)
    dos = np.zeros((len(spins), len(E)), dtype=float)
    orb_dos = (np.zeros((len(spins), len(E), len(selected)), dtype=float)
               if return_orbital_dos else None)

    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    for ik, kvec in enumerate(kvals):
        Sk = sparse.csc_matrix(H_ref.Sk(k=kvec, format="csr"), dtype=complex)
        # Match calculate_exchange: an unpolarized RKKY reference has no spin argument.
        if method == "rkky" and not H_ref.spin.is_polarized:
            Hks = [sparse.csc_matrix(H_ref.Hk(k=kvec, format="csr"), dtype=complex)]
        else:
            Hks = [sparse.csc_matrix(
                H_ref.Hk(k=kvec, spin=spin, format="csr"), dtype=complex
            ) for spin in spins]

        for ie in range(rank, len(E), size):          # energies distributed over the ranks
            z = E[ie] + 1j * eta

            # RKKY: spin 0 lead reference. Liechtenstein: shared spin 0
            # or independently evaluated lead spin channels.
            shared = None
            if include_leads and method == "liechtenstein" and spin_independent_leads:
                shared = _lead_embedding(n, self_energy(z, kvec, 0))

            for ispin, (spin, Hk) in enumerate(zip(spins, Hks)):
                if not include_leads:
                    sigma = sparse.csc_matrix((n, n), dtype=complex)
                elif shared is not None:
                    sigma = shared
                else:
                    lead_spin = spin if method == "liechtenstein" else 0
                    sigma = _lead_embedding(n, self_energy(z, kvec, lead_spin))

                # IDENTICAL construction to exchange.factor():
                A = (z * Sk - Hk - sigma).tocsc()
                lu = splu(A)

                # diag(G @ S): solve A X = S[:, selected] in small batches.
                # Only requested orbital columns are calculated.
                for first in range(0, len(selected), rhs_batch):
                    last = min(first + rhs_batch, len(selected))
                    ids = selected[first:last]
                    rhs = Sk[:, ids].toarray()
                    X = lu.solve(rhs)
                    local_dos = -np.imag(X[ids, np.arange(len(ids))]) / np.pi
                    dos[ispin, ie] += kw[ik] * local_dos.sum()
                    if orb_dos is not None:
                        orb_dos[ispin, ie, first:last] += kw[ik] * local_dos

                if verbose:
                    print(f"k={ik+1}/{len(kvals)} E={ie+1}/{len(E)} "
                          f"spin={spin} DOS={dos[ispin, ie]:.6g}")

    if comm is not None and size > 1:
        from mpi4py import MPI
        tot = np.zeros_like(dos) if rank == 0 else None
        comm.Reduce(dos, tot, op=MPI.SUM, root=0)
        dos = tot
        if orb_dos is not None:
            tot_o = np.zeros_like(orb_dos) if rank == 0 else None
            comm.Reduce(orb_dos, tot_o, op=MPI.SUM, root=0)
            orb_dos = tot_o
        if rank != 0:
            return None
    return dict(energies=E, spins=("0",) if method == "rkky" else ("up", "down"),
                dos=dos, orbital_dos=orb_dos, orbitals=selected,
                kpoints=kvals, k_weights=kw,
                is_total=(orbitals is None), include_leads=include_leads)

def get_orbital_names(H, orbital_indices):
    geom = H.geometry
    orbital_indices = np.asarray(orbital_indices, dtype=int)
    atoms = np.asarray(geom.o2a(orbital_indices), dtype=int)
    first_orbs = np.asarray(geom.a2o(atoms), dtype=int)
    names = [
        geom.atoms[int(a)].orbitals[int(o - first)].name()
        for o, a, first in zip(orbital_indices, atoms, first_orbs)
    ]
    return np.asarray(names, dtype=str)


# ============================================================================
# Defect specifications: adatoms (single or groups) and heteroatoms
# ============================================================================
# Atoms retained by prune_ham / prepare_spin_basis for basis != 'full'.
HEAVY_Z = (5, 6, 7, 8, 9)

# Host is pristine: the defect atoms are not in the host, adatoms are removed.
PRISTINE_METHODS = ("rkky",)

# Host contains the defects: adatom orbitals are kept explicitly.
EXPLICIT_METHODS = ("liechtenstein",)

ADATOM_ORBITALS = ("s", "p", "pz", "s+pz", "all")

_PT = sisl.PeriodicTable()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _as_Z(value) -> int:
    """Atomic number from an int or an element symbol."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    return int(_PT.Z(str(value).strip()))

def _symbol(Z: int) -> str:
    return str(sisl.Atom(int(Z)).symbol)

@lru_cache(maxsize=32)
def _read_geometry_cached(path: str, mtime_ns: int):
    return sisl.get_sile(path).read_geometry()

def read_geometry(file) -> "sisl.Geometry":
    """Read (and cache) a geometry; the cache is invalidated if the file changes."""
    path = Path(file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DFT file not found: {path}")
    return _read_geometry_cached(str(path), path.stat().st_mtime_ns)

def _check_method(method: str) -> str:
    method = method.lower().strip()
    if method not in PRISTINE_METHODS + EXPLICIT_METHODS:
        raise ValueError(f"Unknown method '{method}'. "
                         f"Use one of {PRISTINE_METHODS + EXPLICIT_METHODS}")
    return method

def _check_index(geometry, index: int, label: str) -> None:
    if not 0 <= index < geometry.na:
        raise IndexError(f"{label}: atom index {index} outside 0..{geometry.na - 1}")

def _transport_direction(geometry, axis: int) -> np.ndarray:
    a = np.asarray(geometry.cell[axis], dtype=float)
    return a / np.linalg.norm(a)

# Covalent radii (Angstrom, Cordero et al. 2008) of common adatoms and host atoms.
_COVALENT_RADIUS = {1: 0.31, 3: 1.28, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
                    11: 1.66, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}

def default_bond_cutoff(species, host=6) -> float:
    """Bond cutoff (Angstrom) between an adatom and its host atom: 1.3 for H (the value
    used so far), otherwise 1.25 x the sum of the covalent radii (C-F 1.66, C-O 1.78)."""
    Z = _as_Z(species)
    if Z == 1:
        return 1.3
    ra = _COVALENT_RADIUS.get(Z)
    if ra is None:
        try:
            ra = float(_PT.radius(Z, method="calc"))
        except Exception:
            ra = 1.0
    return 1.25 * (ra + _COVALENT_RADIUS.get(_as_Z(host), 0.76))

def bonded_host_atom(geometry, index: int, bond_cutoff: Optional[float] = None,
                     label: str = "") -> int:
    """Unique heavy atom (B, C, N, O, F) bonded to `index`, as a unit-cell index.
    bond_cutoff None -> default_bond_cutoff of the species of `index`."""
    if bond_cutoff is None:
        bond_cutoff = default_bond_cutoff(int(geometry.atoms.Z[index]))
    idx, rij = geometry.close(index, R=bond_cutoff, ret_rij=True)
    idx = np.asarray(geometry.asc2uc(idx), dtype=int)
    hosts = sorted({int(j) for j, r in zip(idx, rij)
                    if int(j) != index and geometry.atoms.Z[int(j)] in HEAVY_Z})
    if len(hosts) != 1:
        raise ValueError(
            f"{label}: atom {index} must bind exactly one heavy atom within "
            f"{bond_cutoff} Å, found {hosts}. Adjust bond_cutoff.")
    return hosts[0]

# ---------------------------------------------------------------------------
# Resolved defect: everything read from the DFT file
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ResolvedDefect:
    label: str
    kind: str
    file: Path
    anchor: int                     # atom index (DFT file) used for placement
    defect_atoms: Tuple[int, ...]   # adatom, or substituted atoms
    Z: Tuple[int, ...]
    anchor_xyz: np.ndarray
    center: np.ndarray              # defect center (DFT file coordinates)

    @property
    def center_offset(self) -> np.ndarray:
        """Vector from anchor to center; used for defect-defect distances."""
        return self.center - self.anchor_xyz

    def __str__(self) -> str:
        atoms = ", ".join(f"{_symbol(z)}{a}" for a, z in zip(self.defect_atoms, self.Z))
        return (f"{self.label} [{self.kind}] atoms: {atoms}; anchor: {self.anchor}; "
                f"file: {self.file}")

# ---------------------------------------------------------------------------
# Shared behaviour of all defect specs
# ---------------------------------------------------------------------------
class _DefectBase:
    """Methods shared by Adatom and Heteroatom (no dataclass fields here)."""

    kind = "defect"

    def resolve(self, geometry=None) -> ResolvedDefect:  # pragma: no cover
        raise NotImplementedError

    def adatoms(self) -> Dict[int, str]:
        """{adatom index: retained orbitals} in this spec's file."""
        return {}

    # Host placement --------------------------------------------------------
    def locate_host_site(self, host_cell_geometry, axis: int = 0,
                         tol: float = 0.3) -> int:
        """Atom index in one PRUNED pristine cell matching the defect anchor.

        Valid when the defect and pristine files share the same frame up to
        integer translations along the transport axis (same ribbon width and
        vacuum placement). Only in-plane (x, y) positions are compared, so a
        puckered adatom carbon is still matched. Raises otherwise; then set
        host_site explicitly.
        """
        if self.host_site is not None:
            return int(self.host_site)
        r = self.resolve()
        cell = np.asarray(host_cell_geometry.cell, dtype=float)
        frac = r.anchor_xyz @ np.linalg.inv(cell)
        frac[axis] -= np.floor(frac[axis])
        target = frac @ cell
        xyz = np.asarray(host_cell_geometry.xyz, dtype=float)
        best = []
        for ia in range(host_cell_geometry.na):
            d = min(np.linalg.norm((xyz[ia] + s * cell[axis] - target)[:2])
                    for s in (-1, 0, 1))
            best.append((d, ia))
        best.sort()
        d0, ia0 = best[0]
        if d0 > tol:
            raise ValueError(
                f"{self.label}: no pristine site within {tol} Å of the anchor "
                f"(closest atom {ia0} at {d0:.3f} Å). The defect and pristine "
                "frames are probably shifted; set host_site explicitly.")
        if len(best) > 1 and best[1][0] <= tol:
            raise ValueError(f"{self.label}: ambiguous pristine site "
                             f"({best[0]}, {best[1]}); lower tol or set host_site.")
        return int(ia0)

    def host_anchor(self, host_cell_geometry, cell: int, axis: int = 0,
                    tol: float = 0.3) -> int:
        """Anchor index in a host built as H_0.tile(N, axis), placed in `cell`."""
        site = self.locate_host_site(host_cell_geometry, axis=axis, tol=tol)
        return int(cell) * host_cell_geometry.na + site

    # Arguments for extract_single_Delta -----------------------------------
    def delta_kwargs(self, method: str, companions: Iterable["_DefectBase"] = ()) -> dict:
        """Keyword arguments for extract_single_Delta.

        companions: other specs living in the SAME DFT file (two-defect
        device). Their adatoms are removed/kept together with this one.
        """
        method = _check_method(method)
        group = _same_file_group(self, companions)
        adatoms = keep_orbitals_for(group)
        kwargs = dict(defect_anchor=self.resolve().anchor)
        if method in PRISTINE_METHODS:
            # Pristine host: adatoms do not exist there, and a substituted
            # atom sits on a host carbon (species mismatch is expected).
            kwargs.update(adatom_atoms=tuple(adatoms), keep_orbitals={},
                          allow_species_mismatch=self.kind == "heteroatom")
        else:
            # Host contains the defects: keep adatom orbitals explicitly.
            kwargs.update(adatom_atoms=(), keep_orbitals=adatoms,
                          allow_species_mismatch=False)
        return kwargs

def _same_file_group(spec, companions) -> List[_DefectBase]:
    group = [spec] + [c for c in companions if c is not spec]
    files = {Path(s.file).expanduser().resolve() for s in group}
    if len(files) != 1:
        raise ValueError("Companion defects must come from the same DFT file: "
                         + ", ".join(str(f) for f in files))
    return group

def keep_orbitals_for(specs: Iterable[_DefectBase]) -> Dict[int, str]:
    """keep_orbitals dict for prepare_spin_basis from specs of one DFT file."""
    keep: Dict[int, str] = {}
    for spec in specs:
        for ia, orbs in spec.adatoms().items():
            if ia in keep and keep[ia] != orbs:
                raise ValueError(f"Adatom {ia} requested with orbitals "
                                 f"'{keep[ia]}' and '{orbs}'")
            keep[ia] = orbs
    return keep

# ---------------------------------------------------------------------------
# Adatom
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Adatom(_DefectBase):
    """Adatom (any element: H, F, O, ...) bonded to a heavy atom of the ribbon, or a group
    of adatoms treated as ONE magnetic defect (e.g. an H dimer): one vertex region, the
    adatoms folded together (downfold) or kept explicitly.

    label     : name used in folders/results.
    file      : full DFT file (fdf/TSHS) where `index` is defined.
    index     : adatom index in the FULL, unpruned DFT file, or a sequence of indices
                (group). `indices` holds all of them; `index` is the first (the anchor is
                its bonded host atom, the centre the mean of the host atoms).
    species   : element symbol or Z (checked against the file).
    host_site : optional pristine-cell site of the bonded atom (RKKY);
                found automatically if None.
    orbitals  : adatom orbitals kept for liechtenstein (all of them by
                default; a heavy adatom such as F or O keeps its own orbitals, not the
                basis of the ribbon). With downfold=True all its orbitals are folded.
    bond_cutoff : Angstrom; None -> default_bond_cutoff(species) (1.3 for H).
    """
    label: str
    file: Union[str, Path]
    index: int
    species: Union[str, int] = "H"
    host_site: Optional[int] = None
    orbitals: str = "all"
    bond_cutoff: Optional[float] = None

    kind = "adatom"

    def __post_init__(self):
        object.__setattr__(self, "file", Path(self.file).expanduser())
        indices = tuple(int(i) for i in np.atleast_1d(self.index))
        if not indices or len(set(indices)) != len(indices):
            raise ValueError(f"{self.label}: adatom indices must be unique and nonempty")
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "index", indices[0])
        object.__setattr__(self, "species", _as_Z(self.species))
        orbitals = str(self.orbitals).lower().replace(" ", "")
        if orbitals not in ADATOM_ORBITALS:
            raise ValueError(f"{self.label}: orbitals must be one of {ADATOM_ORBITALS}")
        object.__setattr__(self, "orbitals", orbitals)

    def resolve(self, geometry=None) -> ResolvedDefect:
        g = read_geometry(self.file) if geometry is None else geometry
        hosts, Zs = [], []
        for ia in self.indices:
            _check_index(g, ia, self.label)
            Z = int(g.atoms.Z[ia])
            if Z != self.species:
                raise ValueError(f"{self.label}: atom {ia} is {_symbol(Z)}, "
                                 f"expected {_symbol(self.species)}")
            hosts.append(bonded_host_atom(g, ia, self.bond_cutoff, self.label))
            Zs.append(Z)
        xyz = np.asarray(g.xyz[hosts[0]], dtype=float)
        centre = np.asarray(g.xyz[hosts], dtype=float).mean(axis=0)
        return ResolvedDefect(self.label, self.kind, self.file, hosts[0],
                              self.indices, tuple(Zs), xyz, centre)

    def adatoms(self) -> Dict[int, str]:
        return {ia: self.orbitals for ia in self.indices}

# ---------------------------------------------------------------------------
# Heteroatom
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Heteroatom(_DefectBase):
    """Substitutional defect made of one or several atoms (e.g. 2B).

    label     : name used in folders/results.
    file      : full DFT file where `indices` are defined.
    indices   : substituted atom index or list of indices (FULL DFT file).
    Z         : atomic number/symbol, one value or one per index (checked).
    anchor    : atom index (one of `indices`) used for placement;
                default indices[0].
    host_site : optional pristine-cell site of the anchor (RKKY);
                found automatically if None.
    """
    label: str
    file: Union[str, Path]
    indices: Union[int, Sequence[int]]
    Z: Optional[Union[int, str, Sequence[Union[int, str]]]] = None
    anchor: Optional[int] = None
    host_site: Optional[int] = None

    kind = "heteroatom"

    def __post_init__(self):
        object.__setattr__(self, "file", Path(self.file).expanduser())
        indices = tuple(int(i) for i in np.atleast_1d(self.indices))
        if not indices or len(set(indices)) != len(indices):
            raise ValueError(f"{self.label}: indices must be unique and nonempty")
        object.__setattr__(self, "indices", indices)
        if self.Z is not None:
            Z = [_as_Z(z) for z in np.atleast_1d(np.asarray(self.Z, dtype=object))]
            if len(Z) == 1:
                Z = Z * len(indices)
            if len(Z) != len(indices):
                raise ValueError(f"{self.label}: {len(Z)} Z values for {len(indices)} indices")
            object.__setattr__(self, "Z", tuple(Z))
        anchor = indices[0] if self.anchor is None else int(self.anchor)
        if anchor not in indices:
            raise ValueError(f"{self.label}: anchor {anchor} is not in indices {indices}")
        object.__setattr__(self, "anchor", anchor)

    def resolve(self, geometry=None) -> ResolvedDefect:
        g = read_geometry(self.file) if geometry is None else geometry
        actual = []
        for k, ia in enumerate(self.indices):
            _check_index(g, ia, self.label)
            z = int(g.atoms.Z[ia])
            if self.Z is not None and z != self.Z[k]:
                raise ValueError(f"{self.label}: atom {ia} is {_symbol(z)}, "
                                 f"expected {_symbol(self.Z[k])}")
            if z == 6:
                raise ValueError(f"{self.label}: atom {ia} is carbon, not a heteroatom")
            if z not in HEAVY_Z:
                raise ValueError(f"{self.label}: {_symbol(z)} is removed by the "
                                 f"basis pruning (kept Z: {HEAVY_Z})")
            actual.append(z)
        xyz = np.asarray(g.xyz[list(self.indices)], dtype=float)
        return ResolvedDefect(self.label, self.kind, self.file, self.anchor,
                              self.indices, tuple(actual),
                              np.asarray(g.xyz[self.anchor], dtype=float),
                              xyz.mean(axis=0))

DefectSpec = Union[Adatom, Heteroatom]

# ---------------------------------------------------------------------------
# Automatic detection (two-defect devices, first look at a new file)
# ---------------------------------------------------------------------------
def detect_adatoms(file, species="H", z_thresh=0.3, bond_cutoff=None, axis=0,
                   expect: Optional[int] = None, prefix: Optional[str] = None,
                   orbitals="all", group_cutoff: Optional[float] = None) -> List[Adatom]:
    """Out-of-plane adatoms (any element) of a DFT file, sorted along the transport axis.

    In-plane atoms of the same species (edge passivation) are excluded by
    requiring |z_adatom - z_host| > z_thresh. bond_cutoff None ->
    default_bond_cutoff(species) (1.3 Ang for H).
    group_cutoff : None (default) -> one defect per adatom; a distance (Ang) -> adatoms
                   whose host atoms are closer than it form ONE defect (Adatom group).
    """
    g = read_geometry(file)
    Zs = _as_Z(species)
    found = []
    for ia in np.flatnonzero(g.atoms.Z == Zs):
        ia = int(ia)
        try:
            host = bonded_host_atom(g, ia, bond_cutoff, f"atom {ia}")
        except ValueError:
            continue
        if abs(g.xyz[ia, 2] - g.xyz[host, 2]) > z_thresh:
            found.append((ia, host))
    direction = _transport_direction(g, axis)
    found.sort(key=lambda p: float(g.xyz[p[1]] @ direction))
    groups = [[p] for p in found]
    if group_cutoff is not None:                 # single-linkage grouping of the hosts
        groups = []
        for p in found:
            near = [grp for grp in groups
                    if min(np.linalg.norm(g.xyz[p[1]] - g.xyz[q[1]]) for q in grp) < group_cutoff]
            merged = [p] + [q for grp in near for q in grp]
            groups = [grp for grp in groups if grp not in near] + [merged]
        groups.sort(key=lambda grp: min(float(g.xyz[q[1]] @ direction) for q in grp))
    if expect is not None and len(groups) != expect:
        raise ValueError(f"Expected {expect} {_symbol(Zs)} adatom defects in {file}, "
                         f"found {len(groups)}: {[[ia for ia, _ in grp] for grp in groups]}")
    prefix = prefix if prefix is not None else f"{_symbol(Zs)}"
    return [Adatom(f"{prefix}{k}", file,
                   tuple(ia for ia, _ in sorted(grp, key=lambda q: float(g.xyz[q[1]] @ direction))),
                   species=Zs, orbitals=orbitals, bond_cutoff=bond_cutoff)
            for k, grp in enumerate(groups)]

def detect_heteroatoms(file, Z=5, group_cutoff=3.0, axis=0,
                       expect: Optional[int] = None,
                       prefix: Optional[str] = None) -> List[Heteroatom]:
    """Substituted atoms grouped into defects, sorted along the transport axis.

    Atoms with the given Z closer than `group_cutoff` (Å, periodic images
    included) form one defect, e.g. a boron pair -> one '2B' Heteroatom.
    The anchor of each group is its first atom along the transport axis.
    """
    g = read_geometry(file)
    Zlist = [_as_Z(z) for z in np.atleast_1d(np.asarray(Z, dtype=object))]
    atoms = [int(ia) for ia in np.flatnonzero(np.isin(g.atoms.Z, Zlist))]
    parent = {ia: ia for ia in atoms}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ia in atoms:
        near = np.asarray(g.asc2uc(g.close(ia, R=group_cutoff)), dtype=int)
        for ja in near:
            if int(ja) in parent:
                parent[find(int(ja))] = find(ia)
    groups: Dict[int, List[int]] = {}
    for ia in atoms:
        groups.setdefault(find(ia), []).append(ia)

    direction = _transport_direction(g, axis)
    proj = lambda ia: float(g.xyz[ia] @ direction)
    ordered = sorted((sorted(grp, key=proj) for grp in groups.values()),
                     key=lambda grp: proj(grp[0]))
    if expect is not None and len(ordered) != expect:
        raise ValueError(f"Expected {expect} heteroatom defects in {file}, "
                         f"found {len(ordered)}: {ordered}")
    specs = []
    for k, grp in enumerate(ordered):
        tag = "".join(f"{n if n > 1 else ''}{_symbol(z)}" for z, n in
                      zip(*np.unique(g.atoms.Z[grp], return_counts=True)))
        label = f"{prefix if prefix is not None else tag}{k}"
        specs.append(Heteroatom(label, file, grp, Z=[int(g.atoms.Z[i]) for i in grp]))
    return specs

# ---------------------------------------------------------------------------
# Registry and legacy conversion
# ---------------------------------------------------------------------------
_TYPES = {"adatom": Adatom, "heteroatom": Heteroatom}

def load_defects(config: Dict[str, dict], base_dir=None) -> Dict[str, DefectSpec]:
    """Build {label: spec} from a dict (e.g. loaded from YAML/JSON).

    Example:
        {"H0":   {"type": "adatom", "file": "H/siesta.fdf", "index": 112},
         "2B-1": {"type": "heteroatom", "file": "2B/siesta.fdf",
                  "indices": [40, 51], "Z": "B", "anchor": 40, "host_site": 15}}
    Relative paths are resolved against base_dir.
    """
    specs = {}
    for label, entry in config.items():
        entry = dict(entry)
        kind = str(entry.pop("type", "")).lower()
        if kind not in _TYPES:
            raise ValueError(f"{label}: 'type' must be one of {tuple(_TYPES)}")
        path = Path(entry.pop("file")).expanduser()
        if base_dir is not None and not path.is_absolute():
            path = Path(base_dir) / path
        specs[label] = _TYPES[kind](label=label, file=path, **entry)
    return specs

def from_legacy_heteroatom(label: str, entry: dict, Z=5) -> Heteroatom:
    """Convert an old defect_dict entry {'idx', 'file', 'boron_ordinal'}.

    All atoms with atomic number Z in the file form the defect, the anchor is
    the `boron_ordinal`-th of them (old behaviour) and 'idx' is the host site.
    """
    Zn = _as_Z(Z)
    g = read_geometry(entry["file"])
    indices = [int(i) for i in np.flatnonzero(g.atoms.Z == Zn)]
    if not indices:
        raise ValueError(f"{label}: no {_symbol(Zn)} atoms in {entry['file']}")
    ordinal = int(entry.get("boron_ordinal", 0))
    if not 0 <= ordinal < len(indices):
        raise ValueError(f"{label}: boron_ordinal={ordinal} but {entry['file']} "
                         f"has {len(indices)} {_symbol(Zn)} atom(s): {indices}")
    anchor = indices[ordinal]
    return Heteroatom(label, entry["file"], indices, Z=Zn, anchor=anchor,
                      host_site=entry.get("idx"))

def auto_spec(label: str, file, kind: str = "adatom", host_site: Optional[int] = None,
              **detect_kwargs) -> DefectSpec:
    """Spec of the single defect in `file`, detected automatically (expect=1)."""
    from dataclasses import replace
    if kind == "adatom":
        spec = detect_adatoms(file, expect=1, **detect_kwargs)[0]
    elif kind == "heteroatom":
        spec = detect_heteroatoms(file, expect=1, **detect_kwargs)[0]
    else:
        raise ValueError("kind must be 'adatom' or 'heteroatom'")
    return replace(spec, label=label, host_site=host_site)

# ---------------------------------------------------------------------------
# Small utilities used by the drivers
# ---------------------------------------------------------------------------
def pruned_index(original_atoms, atom: int) -> int:
    """Index after pruning of an atom given in the full DFT file."""
    pos = np.flatnonzero(np.asarray(original_atoms) == int(atom))
    if len(pos) != 1:
        raise ValueError(f"Atom {atom} was removed by the basis pruning")
    return int(pos[0])

def defect_distance(host_geometry, host_anchors, resolved) -> float:
    """Center-to-center distance of two placed defects (Å).

    host_anchors : host atom indices where the two anchors are placed.
    resolved     : the two ResolvedDefect objects.
    """
    ri = host_geometry.xyz[host_anchors[0]] + resolved[0].center_offset
    rj = host_geometry.xyz[host_anchors[1]] + resolved[1].center_offset
    return float(np.linalg.norm(rj - ri))

def describe(file, axis=0, z_thresh=0.3) -> None:
    """Print adatom and heteroatom candidates of a DFT file."""
    g = read_geometry(file)
    print(f"{file}: {g.na} atoms, species "
          + ", ".join(f"{_symbol(z)}x{n}" for z, n in
                      zip(*np.unique(g.atoms.Z, return_counts=True))))
    adatom_idx = set()
    for z in np.unique(g.atoms.Z):                 # adatoms of every species (H, F, O, ...)
        if int(z) == 6:
            continue
        for spec in detect_adatoms(file, species=int(z), z_thresh=z_thresh, axis=axis):
            adatom_idx.update(spec.indices)
            print(" ", spec.resolve())
    others = [int(z) for z in np.unique(g.atoms.Z) if z in HEAVY_Z and z != 6]
    if others:
        for spec in detect_heteroatoms(file, Z=others, axis=axis):
            if not set(spec.indices) & adatom_idx:      # out-of-plane adatoms are not substitutions
                print(" ", spec.resolve())


# ============================================================================
# Vertex regions and Mulliken moments
# ============================================================================
# Vertex projection: which matrix elements of the exchange field X = H_up - H_dn belong to the
# vertex of region i (8 Dec 2026; Martinez-Carracedo et al., arXiv:2309.02558, eqs 13, 97-99):
#   'lp'     Local Projection (default): V_i = P_i X P_i + 1/2 (P_i X Q_i + Q_i X P_i)
#            = (P_i X + X P_i)/2. Bonds inside the region whole, bonds crossing its surface half
#            to each side (Mulliken rule). Complete (V_i + V_j + V_rest = X): a global rotation
#            costs nothing, and additive: LP(region) = sum of the atomic LPs of its atoms, so
#            J_ij = sum_{a in i, b in j} J_ab exactly. The vertex lives on the region plus one
#            bond shell (its support); the supports of i and j share the half i-j bonds.
#   'block'  P_i X P_i (eq. 99 with A = region; called 'full' before 8 Dec 2026): bonds that
#            cross a region surface belong to no region and never rotate (sum rule violated by
#            their weight; <= 0.5 % of J with the default regions, tests/LP_vertex_tests).
#   'atomic' atomic on-site blocks sum_a P_a X P_a (TB2J's on-site projection; 'onsite' before
#            8 Dec 2026). Drops every inter-atomic bond, also inside the region (C-H bond of
#            an adatom): J -13 to -28 %, sum rule broken by 70-2500 % for H adatoms.
VERTEX_MODES = ("lp", "block", "atomic")
VERTEX_ALIASES = {"full": "block", "onsite": "atomic", "local": "lp", "local_projection": "lp"}
VERTEX_TEXT = {
    "lp": "Local Projection: region block + 1/2 of the bonds crossing its surface",
    "block": "region block P X P (bonds crossing the surface dropped)",
    "atomic": "atomic on-site blocks only (TB2J-like)",
}
# Share of the field on surface bonds above which a run warns (region boundary matters)
SURFACE_WARN = 0.10

REGION_MODES = ("disjoint", "radius", "square", "atom_mask")

REMOVED_ALL = ("region='all' was removed: overlapping vertices double count the "
               "exchange (sum_a Delta_i(a) m_j(a) is cancelled by the double-counting "
               "energy). Use region='disjoint' (default), or 'radius'/'square'/'atom_mask' "
               "with non-overlapping regions.")

def check_region(region: str) -> str:
    region = str(region).lower()
    if region == "all":
        raise ValueError(REMOVED_ALL)
    if region not in REGION_MODES:
        raise ValueError(f"region must be one of {REGION_MODES}")
    return region

# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def atom_delta_weights(H) -> np.ndarray:
    """||(H_up - H_dn)_aa||_F (eV) per atom of a spin-polarized sisl Hamiltonian (R=0)."""
    if not H.spin.is_polarized:
        raise ValueError("a collinear spin-polarized Hamiltonian is required")
    Hl = H.copy()
    Hl.set_nsc([1, 1, 1])
    D = (Hl.Hk(spin=0, format="csr") - Hl.Hk(spin=1, format="csr")).tocsr()
    g = H.geometry
    w = np.zeros(g.na)
    for a in range(g.na):
        o = g.a2o(a, all=True)
        blk = D[o][:, o]
        w[a] = float(np.sqrt(np.sum(np.abs(blk.data) ** 2))) if blk.nnz else 0.0
    return w

def _moments_from_dm(fdf) -> np.ndarray:
    import sisl
    DM = sisl.get_sile(str(fdf)).read_density_matrix(order=["DM"])
    m = np.asarray(DM.mulliken("atom"))
    if m.ndim != 2 or m.shape[0] < 2:
        raise ValueError("density matrix is not spin polarized")
    return np.asarray(m[1], dtype=float)

def _find_output(fdf) -> Optional[Path]:
    d = Path(fdf).expanduser().resolve().parent
    for name in ("siesta.out",):
        if (d / name).is_file():
            return d / name
    outs = sorted(glob.glob(str(d / "*.out")))
    return Path(outs[0]) if outs else None

def mulliken_moments(fdf, na: Optional[int] = None, out_file=None, column: int = 2,
                     verbose: bool = False) -> tuple:
    """Mulliken spin moment per atom of the calculation behind `fdf`.

    Returns (moments, source). siesta.out (or *.out) next to the fdf is read with
    stdoutSileSiesta.read_charge('mulliken'); the final step is taken and `column`
    is the spin column (2 for spin-polarized SIESTA >= 5.2 output, as read by
    ``read_charge('mulliken')[0][:, 2]``). The result is cross-checked with the
    density matrix when both exist (total moment within 0.05 mu_B). Without an
    output file, or if it cannot be parsed, the DM is used.
    """
    import sisl
    out = Path(out_file) if out_file is not None else _find_output(fdf)
    from_out = None
    if out is not None and out.is_file():
        try:
            q = sisl.io.siesta.stdoutSileSiesta(str(out)).read_charge("mulliken")
            arr = q[-1] if isinstance(q, (list, tuple)) else q
            arr = np.asarray(arr, dtype=float)
            if arr.ndim == 3:            # (steps, na, ncol)
                arr = arr[-1]
            m = arr[:, column]
            if na is not None and len(m) != na:
                raise ValueError(f"{len(m)} atoms in {out.name}, expected {na}")
            from_out = m
        except Exception as exc:          # pragma: no cover - depends on the output
            warnings.warn(f"Mulliken charges of {out} not usable ({exc}); using the DM")
    m_dm = None
    try:
        m_dm = _moments_from_dm(fdf)
    except Exception as exc:
        if from_out is None:
            raise ValueError(f"No Mulliken moments for {fdf}: no usable output file and "
                             f"density matrix failed ({exc})")
    if from_out is not None:
        if m_dm is not None and abs(from_out.sum() - m_dm.sum()) > 0.05:
            warnings.warn(f"{out.name}: total Mulliken moment {from_out.sum():.3f} differs "
                          f"from the DM ({m_dm.sum():.3f}); check `column`")
        return from_out, str(out)
    return m_dm, "density matrix"

def moments_or_none(fdf, na: Optional[int] = None, column: int = 2, required: bool = False):
    """mulliken_moments, or (zeros, 'unavailable') with a warning when there is neither an
    output file nor a density matrix (only allowed when the moments are not the weight)."""
    try:
        return mulliken_moments(fdf, na=na, column=column)
    except Exception as exc:
        if required:
            raise
        warnings.warn(f"No Mulliken moments for {fdf} ({exc}); the region report is skipped")
        if na is None:
            import sisl
            na = sisl.get_sile(str(fdf)).read_geometry().na
        return np.zeros(na), "unavailable"

# ---------------------------------------------------------------------------
# Partition
# ---------------------------------------------------------------------------
def partition(xyz, centers, weights, assign: str = "dominant", w_min: float = 1e-4,
              protected: Optional[Sequence] = None,
              names: Optional[Sequence[str]] = None, periodic=None, **removed):
    """Disjoint regions on a set of atoms.

    xyz      : (na, 3) atom positions (device frame)
    centers  : (K, 3) impurity centres
    weights  : (K, na) own weight of every impurity on every atom ('dominant', or
               'nearest' with own clouds) or (na,) one total weight ('nearest')
    protected: per impurity, atoms that must belong to it (e.g. carbons coupled to a
               downfolded adatom); they are kept whatever their weight, and an error
               is raised if they are assigned elsewhere.
    periodic : None, or (axis, length): distances use the minimum image along that
               lattice axis (periodic two-defect cells, Periodic_Exchange.py).
    Returns (labels, kept): labels[a] = impurity of atom a (assignment), kept[k] =
    sorted atom indices of region k.
    """
    if "r_cut" in removed or "rcut" in removed:
        raise TypeError("r_cut was removed: regions have no distance cutoff (J is not "
                        "converged until the whole cell is included); use w_min")
    if removed:
        raise TypeError(f"unexpected arguments {sorted(removed)}")
    xyz = np.asarray(xyz, dtype=float)
    C = np.atleast_2d(np.asarray(centers, dtype=float))
    K, na = len(C), len(xyz)
    W = np.asarray(weights, dtype=float)
    if W.ndim == 1:
        if assign == "dominant":
            raise ValueError("assign='dominant' needs one weight array per impurity")
        W = np.broadcast_to(W, (K, na))
    if W.shape != (K, na):
        raise ValueError(f"weights must have shape ({K}, {na})")
    diff = xyz[None, :, :] - C[:, None, :]
    if periodic is not None:
        ax, L = int(periodic[0]), float(periodic[1])
        diff[..., ax] = (diff[..., ax] + L / 2) % L - L / 2          # minimum image
    dist = np.linalg.norm(diff, axis=2)                                # (K, na)
    nearest = np.argmin(dist, axis=0)
    if assign == "nearest":
        labels = nearest
    elif assign == "dominant":
        labels = np.argmax(W, axis=0)
        top = np.sort(W, axis=0)
        tie = (top[-1] <= 0) | (np.abs(top[-1] - top[-2]) <= 1e-12 * np.maximum(top[-1], 1e-300)) \
            if K > 1 else (top[-1] <= 0)
        labels = np.where(tie, nearest, labels)
    else:
        raise ValueError("assign must be 'dominant' or 'nearest'")
    rows = np.arange(na)
    keep = W[labels, rows] >= w_min
    kept = []
    names = [f"impurity {k}" for k in range(K)] if names is None else list(names)
    prot = [np.asarray(p, dtype=int) for p in (protected or [()] * K)]
    for k in range(K):
        sel = set(np.flatnonzero(keep & (labels == k)).tolist())
        p = prot[k]
        if p.size:
            wrong = p[labels[p] != k]
            if wrong.size:
                raise ValueError(
                    f"{names[k]} ({'ij'[k] if K == 2 else k}): {wrong.size} atoms coupled to its downfolded adatom are "
                    f"assigned to another impurity (closest at "
                    f"{dist[k, wrong].min():.2f} Ang). The impurities are closer than the "
                    "downfolding range allows: increase the distance or use downfold=False.")
            sel |= set(p.tolist())
        kept.append(np.array(sorted(sel), dtype=int))
    for k in range(K):
        for l in range(k + 1, K):
            if np.intersect1d(kept[k], kept[l]).size:          # cannot happen; guard
                raise RuntimeError("partition produced overlapping regions")
    return labels, kept

def check_protected(region_atoms, protected_atoms, label: str, other_atoms=()) -> None:
    """Raise if atoms coupled to a downfolded adatom are outside its region (any mode)."""
    p = set(np.asarray(protected_atoms, dtype=int).tolist())
    missing = sorted(p - set(np.asarray(region_atoms, dtype=int).tolist()))
    if missing:
        raise ValueError(f"{label}: {len(missing)} atoms coupled to the downfolded adatom are "
                         "outside its vertex region; enlarge the region (or downfold=False)")
    clash = sorted(p & set(np.asarray(other_atoms, dtype=int).tolist()))
    if clash:
        raise ValueError(f"{label}: atoms coupled to the downfolded adatom belong to the other "
                         "impurity's region; the impurities are too close for downfolding")

def check_disjoint(orbs_i, orbs_j, what: str = "vertex") -> None:
    n = np.intersect1d(np.asarray(orbs_i), np.asarray(orbs_j)).size
    if n:
        raise ValueError(f"The two {what} regions share {n} orbitals. Overlapping regions "
                         "double count the exchange and are not allowed; use "
                         "region='disjoint' or smaller regions.")

# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def region_moment_report(moments: Dict[str, np.ndarray], regions) -> dict:
    """Mulliken moment of every source inside every region.

    moments : {source label: per-atom moments in the SAME atom indexing as regions}
    regions : list of atom-index arrays (one per impurity)
    """
    rep = {}
    for name, m in moments.items():
        m = np.asarray(m, dtype=float)
        tot = float(m.sum())
        rep[name] = dict(total=tot, regions=[float(m[np.asarray(r, dtype=int)].sum())
                                             for r in regions])
    return rep

def format_moment_report(rep: dict, labels=("i", "j")) -> str:
    lines = []
    for name, r in rep.items():
        parts = ", ".join(f"region {labels[k]} {v:+.3f}" for k, v in enumerate(r["regions"]))
        lines.append(f"  {name}: total {r['total']:+.3f} muB; {parts} muB")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Vertex blocks
# ---------------------------------------------------------------------------
def check_vertex(vertex: str) -> str:
    """Canonical vertex projection: 'lp', 'block' or 'atomic' (old names 'full' -> 'block',
    'onsite' -> 'atomic' are accepted)."""
    v = VERTEX_ALIASES.get(str(vertex).lower().strip(), str(vertex).lower().strip())
    if v not in VERTEX_MODES:
        raise ValueError(f"vertex must be one of {VERTEX_MODES} (aliases {VERTEX_ALIASES}), "
                         f"not {vertex!r}")
    return v

def lp_weights(rows, cols, inside):
    """LP weight of the elements (rows, cols): 1 inside the region, 1/2 on a bond crossing its
    surface, 0 outside. inside: boolean mask over the index space."""
    a, b = inside[rows], inside[cols]
    return np.where(a & b, 1.0, np.where(a | b, 0.5, 0.0))

def lp_vertex(X, region, block=None, tol: float = 0.0):
    """Local Projection of the field X on a region (see VERTEX_MODES):
    V = P X P + 1/2 (P X Q + Q X P) = (P X + X P)/2.

    X      : (n, n) exchange field (sparse or dense), the index space of `region`
    region : orbital indices of the region (in X's index space)
    block  : optional (len(region), len(region)) block that replaces P X P (the own
             single-defect vertex of vertices='own'); the crossing bonds come from X
    tol    : |X_ab| <= tol is not a bond (keeps the support from growing on numerical noise)
    Returns dict(D, support, region, pos, Xr, Xc, share):
      D       (len(support),)*2 CSR, the LP vertex on its support (sorted orbitals)
      pos     positions of the region orbitals inside the support
      Xr, Xc  F[region, support], F[support, region] (CSR) of the field F = X with its region
              block replaced by `block`: V = (P F + F P)/2; the pieces of the
              orbital-resolved LP kernel (oj_exchange.lp_orbital_contribution)
      share   ||crossing bonds||_F / ||region block||_F (surface diagnostic)"""
    region = np.unique(np.asarray(region, dtype=int))
    M = sparse.coo_matrix(X)
    n = M.shape[0]
    inside = np.zeros(n, dtype=bool)
    inside[region] = True
    keep = (np.abs(M.data) > tol) & (inside[M.row] | inside[M.col])
    r, c, v = M.row[keep], M.col[keep], M.data[keep]
    if block is not None:                       # F = X - P X P + block
        Bk = sparse.coo_matrix(block)
        out_ = ~(inside[r] & inside[c])
        r = np.concatenate([r[out_], region[Bk.row]])
        c = np.concatenate([c[out_], region[Bk.col]])
        v = np.concatenate([v[out_], Bk.data])
    w = lp_weights(r, c, inside)
    support = np.union1d(region, np.union1d(r, c)).astype(int)
    loc = np.full(n, -1, dtype=int)
    loc[support] = np.arange(len(support))
    nb, nr = len(support), len(region)
    D = sparse.coo_matrix((w * v, (loc[r], loc[c])), shape=(nb, nb)).tocsr()
    pos = loc[region]
    rloc = np.full(n, -1, dtype=int)
    rloc[region] = np.arange(nr)
    rows_in, cols_in = inside[r], inside[c]
    Xr = sparse.coo_matrix((v[rows_in], (rloc[r[rows_in]], loc[c[rows_in]])), shape=(nr, nb)).tocsr()
    Xc = sparse.coo_matrix((v[cols_in], (loc[r[cols_in]], rloc[c[cols_in]])), shape=(nb, nr)).tocsr()
    cross = w < 1.0
    share = (float(np.sqrt(np.sum(np.abs(v[cross]) ** 2)))
             / max(float(np.sqrt(np.sum(np.abs(v[~cross]) ** 2))), 1e-300))
    return dict(D=D, support=support, region=region, pos=pos, Xr=Xr, Xc=Xc, share=share)

def surface_share(X, region, tol: float = 0.0) -> float:
    """||bonds of X crossing the surface of `region`||_F / ||P X P||_F."""
    return lp_vertex(X, region, tol=tol)["share"]

def onsite_vertex(D, atoms):
    """Keep only the atomic on-site blocks of a vertex (TB2J-style exchange field;
    vertex='atomic').

    D     : (n, n) vertex on n orbitals (sparse or dense)
    atoms : (n,) atom index of every orbital
    Returns a CSR matrix with D[a, b] = 0 whenever the orbitals a and b belong to
    different atoms. 'block' keeps the whole region block, 'lp' (default) adds half of the
    bonds crossing the region surface. With 'atomic', the sum over atom pairs equals TB2J's
    J_OpenJij(I, J) = -2 sum_{a in I, b in J, R} sign(m_a m_b) J^TB2J_ab(R).
    """
    from scipy import sparse
    atoms = np.asarray(atoms)
    M = sparse.coo_matrix(D)
    keep = atoms[M.row] == atoms[M.col]
    return sparse.csr_matrix((M.data[keep], (M.row[keep], M.col[keep])), shape=M.shape)

atomic_vertex = onsite_vertex          # vertex='atomic' (name since 8 Dec 2026)


# ============================================================================
# Builders: devices of the single-defect and two-defect methods
# ============================================================================
# Every builder returns a Device (or a DysonSystem): the open device Hamiltonian, the two
# electrodes and their interface orbitals, the two magnetic vertices (Delta_i, orb_i,
# Delta_j, orb_j) and the defect positions:
#     device = builder.build(method)
#     result = calculate_exchange(**device.exchange_kwargs(method), energies=En, ...)
# The builder defines where the data come from; the method defines the kernel.
#   method              builder             propagator               vertices (default 'region')
#   rkky                SuperpositionDyson  pristine G0              carbon blocks of Delta^sup per region
#   rkky_sup            SuperpositionDyson  H0 + V_i + V_j (Dyson)   + linear adatom term (downfold)
#   liechtenstein_sup   SuperpositionDyson  H0 + U_i,s + U_j,s       + Sigma_A^up - Sigma_A^dn (downfold)
#   liechtenstein       DFTDevice           two-defect DFT (FM/AFM)  Delta of that device in each region
#   frozen / frozen_sup as liechtenstein / liechtenstein_sup, rotation of one region (oj_exchange)
# The three single-defect methods are the successive approximations of ONE assembled pair
# model, H^s = H0 + sum_x [V_x + s Delta_x / 2] (8 Dec 2026, docs/derivations.pdf):
#   liechtenstein_sup  exact in Delta, small rotation angles (force theorem, frozen fields);
#   rkky_sup           its weak-field limit: second order in Delta around the spin-averaged
#                      superposition G_V (chemical scattering V_x resummed);
#   rkky               rkky_sup without the chemical scattering (V_x -> 0, G_V -> G0).
# Downfolded adatoms (Loewdin partitioning, exact): G of the carbons carries Sigma_A; the
# vertex carries the adatom's splitting as seen from the carbons. Expanding the explicit-
# adatom kernel to the order of each method gives
#   liechtenstein_sup  Delta_CC + Sigma_A^up(z) - Sigma_A^dn(z)          (all orders, exact)
#   rkky_sup           Delta_CC + dCA g R + P g dAC + P g dAA g R        (first order, exact
#                      at second order; P, g, R of the spin-averaged blocks)
#   rkky               Delta_CC only: G0 does not couple the adatom to the carbons, so the
#                      adatom enters only through the splitting it induced on them.
# PristineTiled (pristine G0, own vertices, optional 'dressed' adatom vertex) is kept for
#   direct use and tests; run_exchange no longer uses it.
# Superposition: H_s = H_0 + sum_d [V_d + s s_d Delta_d / 2], V_d = (H_up + H_dn)/2 - H_0 of
#   defect d after aligning its single-defect file to the host on the end cells of its
#   supercell; s = +1 (up) / -1 (down); s_d = -1 reverses defect d (AFM reference).
#   No two-defect DFT calculation is needed for a given distance.
# DFTDevice: two-defect DFT Hamiltonian (FM or AFM file), pruned and aligned to the
#   electrodes; adatoms explicit.
# Vertex regions: region='disjoint' (default) assigns every atom to one defect ('dominant':
#   larger own single-defect weight, default of the single-defect builders; 'nearest':
#   Voronoi, the only rule of DFTDevice) and keeps it if its weight >= w_min (eV of
#   ||Delta_aa||_F, or muB of |m_a|); no distance cutoff. Overlapping vertices are refused
#   (they double count). With downfolding, the carbons coupled to an adatom must lie in its
#   own region. The Mulliken moment captured by each region is reported.
# Short names accepted everywhere
METHOD_ALIASES = {"lkag": "liechtenstein", "lkag_sup": "liechtenstein_sup"}

# Kernel of calculate_exchange used for each method (same kernel, other reference)
KERNEL = {"rkky": "rkky", "liechtenstein": "liechtenstein", "frozen": "liechtenstein",
          "rkky_sup": "rkky", "liechtenstein_sup": "liechtenstein", "frozen_sup": "liechtenstein"}

def canonical_method(method: str) -> str:
    """Lower-case method name with the aliases ('lkag', 'lkag_sup') resolved."""
    m = str(method).lower().strip()
    return METHOD_ALIASES.get(m, m)

# ===========================================================================
# Hamiltonian utilities
# ===========================================================================
def _check_open_axes(H, axis: int, tol: float = 1e-6, label: str = "") -> None:
    """Raise if H couples to periodic images along a non-transport axis."""
    sc_off = np.asarray(H.geometry.lattice.sc_off)
    no = H.no
    bad = [ax for ax in range(3) if ax != axis and H.nsc[ax] > 1]
    if not bad:
        return
    for dim in range(H.dim):
        M = H.tocsr(dim).tocsc()
        for isc, off in enumerate(sc_off):
            if any(off[ax] != 0 for ax in bad):
                block = M[:, isc * no:(isc + 1) * no]
                if block.nnz and np.max(np.abs(block.data)) > tol:
                    raise ValueError(
                        f"{label}: couplings to periodic images along axis "
                        f"{bad} (offset {tuple(off)}); the ribbon must be "
                        "isolated in the non-transport directions.")

def nonmagnetic(H, tol: float = 1e-3, label: str = "Hamiltonian"):
    """Spin average of a polarized H, after checking it is nonmagnetic.

    Unpolarized Hamiltonians are returned unchanged. Raises if
    max |H_up - H_down| > tol (eV) anywhere, including periodic couplings.
    """
    if not H.spin.is_polarized:
        return H
    up, dn = H.tocsr(0), H.tocsr(1)
    diff = (up - dn).tocsr()
    split = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    if split > tol:
        raise ValueError(f"{label} is magnetic: max |H_up - H_down| = "
                         f"{split * 1000:.3f} meV > {tol * 1000:.3f} meV")
    S = H.tocsr(H.dim - 1) if H.non_orthogonal else None
    return sisl.Hamiltonian.fromsp(H.geometry, 0.5 * (up + dn), S=S)

def electrode_tiling(H0, axis: int = 0, max_tile: int = 10) -> int:
    """Smallest tiling of H0 with nsc <= 3 along the transport axis."""
    for n in range(1, max_tile + 1):
        if H0.tile(n, axis).nsc[axis] <= 3:
            return n
    raise ValueError(f"H0 still couples beyond nearest cells after {max_tile} tiles")

REFERENCES = ("FM", "AFM", "AUTO")

def reference_signs(reference) -> Tuple[int, int]:
    """Orientation (s_i, s_j) of the two single-defect moments in a superposed reference.

    'FM'  -> (+1, +1): both moments as in their single-defect files.
    'AFM' -> (+1, -1): defect j reversed (spin channels of its file swapped, so
             Delta_j -> -Delta_j and its adatom blocks are swapped too; V_j is unchanged).
    'auto' is resolved by the builder (host_sublattices): None here.
    """
    ref = str(reference).upper()
    if ref not in REFERENCES:
        raise ValueError("reference must be 'FM', 'AFM' or 'auto' (run_exchange also accepts 'both')")
    return None if ref == "AUTO" else ((1, 1) if ref == "FM" else (1, -1))

def host_sublattices(geometry, atoms, bond: float = 1.7) -> List[int]:
    """Sublattice (0 / 1) of `atoms` in the bipartite network of heavy atoms of `geometry`
    (bonds shorter than `bond` Ang; periodic images ignored). Raises if the network is not
    bipartite or the atoms are not connected."""
    from collections import deque
    g = geometry
    heavy = np.flatnonzero(np.isin(np.asarray(g.atoms.Z), (5, 6, 7, 8, 9)))
    pos = {int(a): k for k, a in enumerate(heavy)}
    pairs = cKDTree(np.asarray(g.xyz)[heavy]).query_pairs(bond, output_type="ndarray")
    nb = [[] for _ in heavy]
    for a, b in pairs:
        nb[a].append(b); nb[b].append(a)
    start = pos[int(atoms[0])]
    color = np.full(len(heavy), -1, dtype=int)
    color[start] = 0
    queue = deque([start])
    while queue:
        a = queue.popleft()
        for b in nb[a]:
            if color[b] < 0:
                color[b] = 1 - color[a]; queue.append(b)
            elif color[b] == color[a]:
                raise ValueError("the host network is not bipartite: reference='auto' needs "
                                 "a bipartite host (graphene, GNRs); give 'FM' or 'AFM'")
    out = []
    for a in atoms:
        c = color[pos[int(a)]]
        if c < 0:
            raise ValueError(f"atom {a} is not connected to atom {atoms[0]}")
        out.append(int(c))
    return out

def lieb_reference(specs, geometry=None, bond: float = 1.7) -> dict:
    """reference='auto' of a two-defect file (liechtenstein, frozen, periodic): the magnetic
    ground state from Lieb's theorem for the bipartite host (E. H. Lieb, Phys. Rev. Lett.
    62, 1201 (1989); citation from memory, not checked). An sp3 adatom removes one pz
    orbital from the sublattice of its host carbon; a group of adatoms that removes n_A
    orbitals from A and n_B from B leaves |n_A - n_B| zero modes on the other sublattice and
    the spin S = |n_A - n_B| / 2. The ground state of two defects has the total spin
    |n_i + n_j| / 2 with n = n_A - n_B: imbalances of the SAME sign couple FM, of OPPOSITE
    sign AFM (single adatoms: same sublattice -> FM, opposite -> AFM, the rule of the
    superposition builders).

    specs    : the two Adatom specs of the file (detect_adatoms(..., expect=2)).
    geometry : geometry of the file (read from the specs if None).
    Returns dict(reference='FM'|'AFM', rule=str, imbalance=(n_i, n_j),
                 sublattices=([..], [..]) of the bonded host atoms).
    Raises for heteroatoms (no sublattice vacancy: give 'FM' or 'AFM'), for a defect with
    no imbalance (n_A = n_B: no Lieb moment) and for a non-bipartite host."""
    specs = tuple(specs)
    if len(specs) != 2:
        raise ValueError("reference='auto' needs exactly two defects")
    for sp in specs:
        if sp.kind != "adatom":
            raise ValueError(f"{sp.label}: reference='auto' uses Lieb's sublattice rule for sp3 "
                             "defects (adatoms); for heteroatoms give reference='FM' or 'AFM'")
    g = read_geometry(specs[0].file) if geometry is None else geometry
    hosts = [[bonded_host_atom(g, ia, sp.bond_cutoff, sp.label) for ia in sp.indices]
             for sp in specs]
    flat = host_sublattices(g, [a for h in hosts for a in h], bond)
    subs = (flat[:len(hosts[0])], flat[len(hosts[0]):])
    n = tuple(int(sum(1 if c == 0 else -1 for c in sl)) for sl in subs)
    for sp, nk in zip(specs, n):
        if nk == 0:
            raise ValueError(f"{sp.label}: its adatoms sit equally on both sublattices "
                             "(n_A = n_B): Lieb's rule gives no moment; give 'FM' or 'AFM'")
    same = (n[0] > 0) == (n[1] > 0)
    ref = "FM" if same else "AFM"
    if all(len(h) == 1 for h in hosts):
        rule = ("auto: anchors on the " + ("same" if same else "opposite")
                + f" sublattice (Lieb) -> {ref}")
    else:
        rule = (f"auto: sublattice imbalance n_A - n_B = {n[0]:+d} (i), {n[1]:+d} (j) "
                f"(Lieb) -> {ref}")
    return dict(reference=ref, rule=rule, imbalance=n, sublattices=subs)

def _semi(axis: int) -> Tuple[str, str]:
    letter = "ABC"[axis]
    return f"-{letter}", f"+{letter}"

def _section(title: str) -> None:
    """Section header, same style as align_defect_to_electrodes."""
    print(f"\n========== {title} ==========", flush=True)

def _close() -> None:
    print("========================================", flush=True)

def _banner(builder: str, method: str) -> None:
    """Title of a builder report (one per build)."""
    t = f" BUILDER: {builder}  (method {method}) "
    print("\n" + "#" * 12 + t + "#" * max(4, 60 - len(t)), flush=True)

def _weight_text(weight: str, w_min: float) -> str:
    """Region threshold, stating the norm used."""
    if weight == "delta":
        return f"||Delta_aa||_F >= {1000 * w_min:g} meV"
    return f"|m_a| >= {w_min:g} muB (Mulliken)"

NORM_NOTE = ("max |Delta_ab| = largest matrix element of the vertex; "
             "||Delta_aa||_F = Frobenius norm of the on-site block of atom a")

def _spin_splitting(H) -> float:
    """max |H_up - H_down| over all matrix elements (0 for an unpolarized H)."""
    if not H.spin.is_polarized:
        return 0.0
    diff = (H.tocsr(0) - H.tocsr(1)).tocsr()
    return float(np.max(np.abs(diff.data))) if diff.nnz else 0.0

def _max_abs(D) -> float:
    D = D.toarray() if sparse.issparse(D) else np.asarray(D)
    return float(np.max(np.abs(D))) if D.size else 0.0

def _report_vertices(region_text: str, vertex_sets: dict, labels=("i", "j")) -> None:
    """Vertices of every method: orbitals, max |Delta_ab| (largest element), overlap."""
    _section("Vertices")
    print(f"{'Region:':26s}{region_text}")
    print(f"{'Norms:':26s}{NORM_NOTE}")
    for name, (Ds, os_) in vertex_sets.items():
        for k, (D, o) in enumerate(zip(Ds, os_)):
            print(f"{name + ' ' + labels[k] + ':':26s}{len(o):5d} orbitals, "
                  f"max |Delta_ab| {_max_abs(D):.4f} eV")
        print(f"{name + ' overlap:':26s}{np.intersect1d(os_[0], os_[1]).size:5d} orbitals")

def _supercell_ends(g, H_mats, S_def, shift, amap, shift_xy, host_mats, S_host, host_geom,
                    axis: int, cell_length: float, electrode_atoms=None) -> dict:
    """Electrode-region check of a single-defect Hamiltonian (after its energy alignment).

    Returns, for 'left' and 'right', the end cell of the supercell, and for
    'left_electrode' / 'right_electrode' the atoms of the supercell placed in the
    electrode cells of the device (electrode_atoms = (host atoms left, right)).

    g, H_mats, S_def : pruned single-defect geometry and central-cell matrices
    shift            : energy alignment of the file (H -> H + shift * S)
    amap, shift_xy   : single-defect atom -> host atom (-1: outside), in-plane translation
    host_mats, S_host, host_geom : pristine host (central-cell matrices)
    The end cells are the heavy atoms within one pristine cell length of the two
    ends of the supercell along the transport axis: the parts next to the
    electrodes, where the spin cloud and the defect potential must have decayed.
    """
    a = np.asarray(g.cell[axis], dtype=float)
    a /= np.linalg.norm(a)
    heavy = np.isin(g.atoms.Z, (5, 6, 7, 8, 9))
    proj = g.xyz @ a
    lo, hi = proj[heavy].min(), proj[heavy].max()
    D = (H_mats[0] - H_mats[1]).tocsr()
    S_eff = S_def if S_def is not None else sparse.identity(D.shape[0], format="csr")
    avg = (0.5 * (H_mats[0] + H_mats[1]) + shift * S_eff).tocsr()
    out = {}
    regions = [("left", heavy & (proj < lo + cell_length - 1e-6)),
               ("right", heavy & (proj > hi - cell_length + 1e-6))]
    if electrode_atoms is not None:
        for side, host_atoms in zip(("left", "right"), electrode_atoms):
            regions.append((f"{side}_electrode", heavy & np.isin(amap, np.asarray(host_atoms))))
    for side, mask in regions:
        atoms = np.flatnonzero(mask)
        if len(atoms) == 0:
            out[side] = dict(n_atoms=0, n_outside=0, spin=0.0, dH=np.nan, dS=np.nan, mismatch=np.nan)
            continue
        o = np.concatenate([g.a2o(x, all=True) for x in atoms])
        rows = D[o]
        spin = float(np.max(np.abs(rows.data))) if rows.nnz else 0.0
        mapped = atoms[amap[atoms] >= 0]
        dH = dS = mism = np.nan
        if len(mapped):
            od = np.concatenate([g.a2o(x, all=True) for x in mapped])
            oh = np.concatenate([host_geom.a2o(amap[x], all=True) for x in mapped])
            if len(od) == len(oh):
                dH = float(np.max(np.abs(avg[od][:, od].toarray() - host_mats[0][oh][:, oh].toarray())))
                if S_def is not None and S_host is not None:
                    dS = float(np.max(np.abs(S_def[od][:, od].toarray() - S_host[oh][:, oh].toarray())))
            mism = float(np.max(np.linalg.norm(g.xyz[mapped, :2] + shift_xy
                                               - host_geom.xyz[amap[mapped], :2], axis=1)))
        out[side] = dict(n_atoms=len(atoms), n_outside=int(len(atoms) - len(mapped)),
                         spin=spin, dH=dH, dS=dS, mismatch=mism)
    return out

def _check_messages(what: str, e: dict, tol: float, overlap_tol: float) -> list:
    """Warnings for one region: spin splitting / |dH| above tol (eV), |dS| above overlap_tol."""
    msgs = []
    if e["spin"] > tol:
        msgs.append(f"{what}: spin splitting {1000 * e['spin']:.3f} meV (> {1000 * tol:.1f} meV); "
                    "the spin cloud has not decayed there")
    if not np.isnan(e["dH"]) and e["dH"] > tol:
        msgs.append(f"{what}: |dH| {1000 * e['dH']:.3f} meV after the energy alignment "
                    f"(> {1000 * tol:.1f} meV)")
    if not np.isnan(e["dS"]) and e["dS"] > overlap_tol:
        msgs.append(f"{what}: |dS| {e['dS']:.3e} (> {overlap_tol:.1e})")
    return msgs

def _warn(msgs, verbose: bool) -> None:
    """Print (verbose) and raise every warning; given also without the report."""
    for m in msgs:
        if verbose:
            print("WARNING: " + m, flush=True)

        #warnings.warn(m)


def _fmt(e: dict) -> str:
    dH = "n/a" if np.isnan(e["dH"]) else f"{1000 * e['dH']:.3f} meV"
    dS = "n/a" if np.isnan(e["dS"]) else f"{e['dS']:.3e}"
    return f"max |Hup-Hdn| {1000 * e['spin']:.3f} meV, max |dH| {dH}, max |dS| {dS}"

def _report_defect_electrodes(entries, tails: dict, tol: float, overlap_tol: float,
                              verbose: bool = True) -> list:
    """Electrode regions of the single-defect Hamiltonians: report (verbose) and warnings.

    entries: [(label, regions of _supercell_ends)]. The electrode cells of the device are
    pristine; what matters is that each single-defect Hamiltonian, after its energy
    alignment, has decayed in the part placed in the electrode cells (if any) and in the
    end cells of its supercell, next to the electrodes.
    """
    if verbose:
        _section("Electrode regions (single-defect Hamiltonians)")
        for k, (label, reg) in enumerate(entries):
            print(f"Defect {'ij'[k]} ({label})")
            for side in ("left", "right"):
                e = reg.get(f"{side}_electrode")
                if e is None or e["n_atoms"] == 0:
                    print(f"  {side} electrode cells:".ljust(26) + "no atom of the supercell there (pristine)")
                else:
                    print(f"  {side} electrode cells:".ljust(26) + _fmt(e))
                    print(f"{'':26s}{e['n_atoms']} atoms of the supercell in the electrode cells")
                e = reg[side]
                print(f"  {side} supercell end:".ljust(26) + _fmt(e))
                print(f"{'':26s}{e['n_atoms']} atoms, {e['n_outside']} outside the device, "
                      f"geometry mismatch {e['mismatch']:.4f} Ang")
        print("Vertex splitting on electrode orbitals (max |Delta_ab|)")
        for name, vals in tails.items():
            print(f"  {name}:".ljust(26) + ", ".join(f"{'ij'[k]} {1000 * v:.3f} meV" for k, v in enumerate(vals)))
    msgs = []
    for k, (label, reg) in enumerate(entries):
        for side in ("left", "right"):
            msgs += _check_messages(f"defect {'ij'[k]} ({label}), {side} end of its single-defect "
                                    "supercell", reg[side], tol, overlap_tol)
            e = reg.get(f"{side}_electrode")
            if e is not None and e["n_atoms"]:
                msgs += _check_messages(f"defect {'ij'[k]} ({label}), part of its single-defect "
                                        f"supercell in the {side} electrode cells", e, tol, overlap_tol)
    msgs += [f"vertex {'ij'[k]} of {name}: splitting {1000 * v:.3f} meV on electrode orbitals "
             f"(> {1000 * tol:.1f} meV)" for name, vals in tails.items()
             for k, v in enumerate(vals) if v > tol]
    _warn(msgs, verbose)
    return msgs

def _electrode_regions(H, HamL, HamR, left_orbs, right_orbs) -> dict:
    """Device cells coupled to the electrodes vs the electrodes (intra-cell, after alignment).

    spin: max |H_up - H_down| on the rows of the interface orbitals (all couplings);
    dH, dS: max difference between the device block of the interface orbitals and the
    central-cell block of the electrode (spin average for a polarized device).
    """
    mats, S = _R0_blocks(H)
    avg = (0.5 * (mats[0] + mats[1])).tocsr()
    diff = (mats[0] - mats[1]).tocsr()
    out = {}
    for side, orbs, elec in (("left", left_orbs, HamL), ("right", right_orbs, HamR)):
        o = np.asarray(orbs, dtype=int)
        e_mats, e_S = _R0_blocks(elec)
        e_avg = (0.5 * (e_mats[0] + e_mats[1])).toarray()
        rows = diff[o]
        spin = float(np.max(np.abs(rows.data))) if rows.nnz else 0.0
        dH = float(np.max(np.abs(avg[o][:, o].toarray() - e_avg))) if e_avg.shape[0] == len(o) else np.nan
        dS = (float(np.max(np.abs(S[o][:, o].toarray() - e_S.toarray())))
              if S is not None and e_S is not None and e_S.shape[0] == len(o) else np.nan)
        out[side] = dict(spin=spin, dH=dH, dS=dS, n_orbitals=len(o))
    return out

def _vertex_tails(vertex_sets: dict, left_orbs, right_orbs) -> dict:
    """max |Delta| of every vertex on electrode-interface orbitals."""
    elec = np.union1d(np.asarray(left_orbs), np.asarray(right_orbs))
    tails = {}
    for name, (Ds, os_) in vertex_sets.items():
        vals = []
        for D, o in zip(Ds, os_):
            mask = np.isin(np.asarray(o), elec)
            if mask.any():
                Dd = D.toarray() if sparse.issparse(D) else np.asarray(D)
                vals.append(float(np.max(np.abs(Dd[mask]))))
            else:
                vals.append(0.0)
        tails[name] = vals
    return tails

def _report_electrode_regions(results: dict, tails: dict, tol: float, overlap_tol: float,
                              verbose: bool = True, note: Optional[str] = None) -> list:
    """Electrode regions of every reference device: report (verbose) and warnings."""
    if verbose:
        _section("Electrode regions")
        print("(device cells coupled to the electrodes, after the energy alignment;")
        print(" compared with the central cell of the electrode)")
        for name, res in results.items():
            print(f"{name} (interface orbitals: L={res['left']['n_orbitals']}, "
                  f"R={res['right']['n_orbitals']})")
            for side in ("left", "right"):
                print(f"  {side}:".ljust(26) + _fmt(res[side]))
        print("Vertex splitting on electrode orbitals (max |Delta_ab|)")
        for name, vals in tails.items():
            print(f"  {name}:".ljust(26) + ", ".join(f"{'ij'[k]} {1000 * v:.3f} meV" for k, v in enumerate(vals)))
        if note:
            print(note)
    msgs = [m for name, res in results.items() for side in ("left", "right")
            for m in _check_messages(f"{name}, {side} electrode region", res[side], tol, overlap_tol)]
    msgs += [f"vertex {'ij'[k]} of {name}: splitting {1000 * v:.3f} meV on electrode orbitals "
             f"(> {1000 * tol:.1f} meV)" for name, vals in tails.items()
             for k, v in enumerate(vals) if v > tol]
    _warn(msgs, verbose)
    return msgs

def _R0_blocks(H):
    """Central-cell matrices: ([H_up, H_down] or [H, H], S or None)."""
    Hl = H.copy()
    Hl.set_nsc([1, 1, 1])
    mats = ([Hl.tocsr(0).tocsr(), Hl.tocsr(1).tocsr()] if Hl.spin.is_polarized
            else [Hl.tocsr(0).tocsr()] * 2)
    S = Hl.tocsr(Hl.dim - 1).tocsr() if Hl.non_orthogonal else None
    return mats, S

def _reindex(M, index, n):
    """Sparse matrix M re-indexed by index (old -> new) into an n x n matrix."""
    C = M.tocoo()
    return sparse.coo_matrix((C.data, (index[C.row], index[C.col])),
                             shape=(n, n)).tocsr()

# ===========================================================================
# Device
# ===========================================================================

class _PlotMixin:
    """plot_setup / plot_vertices directly from a built object (Device, DysonSystem)."""

    def plot_setup(self, method: Optional[str] = None, **kwargs):
        """Device, vertex regions (with Mulliken moments), electrodes and anchors."""
        from oj_plot import plot_setup
        return plot_setup(self, method=method, **kwargs)

    def plot_vertices(self, method: Optional[str] = None, **kwargs):
        """Spin splitting of the two vertices, zoomed around the defects (window=10 Ang)."""
        from oj_plot import plot_vertices
        return plot_vertices(self, method=method, **kwargs)

class _BuilderPlotMixin:
    """The same plots from a builder, using its last build (builder.build(...) first)."""

    def _last_build(self):
        obj = getattr(self, "built", None)
        if obj is None:
            raise RuntimeError("Nothing built yet: call builder.build(method) first")
        return obj

    def plot_setup(self, method: Optional[str] = None, **kwargs):
        return self._last_build().plot_setup(method=method, **kwargs)

    def plot_vertices(self, method: Optional[str] = None, **kwargs):
        return self._last_build().plot_vertices(method=method, **kwargs)

@dataclass(eq=False)
class Device(_PlotMixin):
    """Everything calculate_exchange needs for one defect pair."""
    kind: str
    methods: Tuple[str, ...]
    H: "sisl.Hamiltonian"                  # main reference (NM for rkky, SP otherwise)
    HamL: "sisl.Hamiltonian"
    HamR: "sisl.Hamiltonian"
    semi_L: str
    semi_R: str
    left_orbs: np.ndarray
    right_orbs: np.ndarray
    defects: Tuple[ResolvedDefect, ResolvedDefect]
    anchors: Tuple[int, int]               # device atom indices of the anchors
    Deltas: List[sparse.csr_matrix]
    orbs: List[np.ndarray]
    distance: float                        # center-center (Angstrom)
    anchor_distance: float                 # anchor-anchor (Angstrom)
    H_nm: Optional["sisl.Hamiltonian"] = None   # nonmagnetic reference if separate
    info: Dict = field(default_factory=dict)
    nm_tol: float = 1e-3
    # Vertices per method: {method: (Deltas, orbs)}. Deltas/orbs above are the
    # set of the method the device was built for (used by the plots).
    vertex_sets: Dict = field(default_factory=dict)
    # Extra calculate_exchange arguments of 'rkky' with downfolded adatoms
    # (downfold, adatom_i/j, mapped_c_orbs_i/j); empty without downfolding.
    downfold_kwargs: Dict = field(default_factory=dict)
    # Vertex projection applied by oj_exchange.project_vertices: {'vertex': name,
    # 'block_sets': the block vertices as built, method: [lp_vertex dicts of i, j]}
    vertex_data: Dict = field(default_factory=dict)

    def _check(self, method: str) -> str:
        method = canonical_method(method)
        if method not in self.methods:
            raise ValueError(f"{self.kind} device supports {self.methods}, not '{method}'")
        return method

    def vertices(self, method: str):
        """(Deltas, orbs) used by `method`."""
        method = canonical_method(method)
        if method in self.vertex_sets:
            return self.vertex_sets[method]
        return self.Deltas, self.orbs

    def reference(self, method: str):
        """Reference Hamiltonian for the propagators of `method`."""
        method = self._check(method)
        if KERNEL[method] == "liechtenstein":
            if not self.H.spin.is_polarized:
                raise ValueError("liechtenstein needs a spin-polarized reference")
            return self.H
        if self.H_nm is not None:
            return self.H_nm
        return nonmagnetic(self.H, self.nm_tol, f"{self.kind} reference")

    def exchange_kwargs(self, method: str, distance: str = "anchor") -> dict:
        """Device-dependent keyword arguments of calculate_exchange."""
        if distance not in ("anchor", "center"):
            raise ValueError("distance must be 'anchor' or 'center'")
        H_ref = self.reference(method)
        method = canonical_method(method)
        Deltas, orbs = self.vertices(method)
        no, nl, nr = H_ref.no, self.HamL.no, self.HamR.no
        # Pass None for the default first/last-block convention, so existing
        # result folders (config.json) remain compatible.
        default = (np.array_equal(self.left_orbs, np.arange(nl))
                   and np.array_equal(self.right_orbs, np.arange(no - nr, no)))
        extra = dict(self.downfold_kwargs) if method == "rkky" else {}
        lp = self.vertex_data.get(method)
        if lp is not None:                     # projection applied (oj_exchange.project_vertices)
            extra.update(regions=tuple(d["region"] for d in lp),
                         vertex_projection=self.vertex_data.get("vertex", "block"))
            if self.vertex_data.get("vertex") == "lp":
                extra["lp_fields"] = tuple((d["Xr"], d["Xc"], d["pos"]) for d in lp)
        return dict(
            # calculate_exchange knows the kernels 'rkky' (one propagator) and 'liechtenstein'
            method=KERNEL[method], H_ref=H_ref,
            Delta_i=Deltas[0], orb_i=orbs[0],
            Delta_j=Deltas[1], orb_j=orbs[1],
            HamL=self.HamL, semi_L=self.semi_L,
            HamR=self.HamR, semi_R=self.semi_R,
            left_orbs=None if default else self.left_orbs,
            right_orbs=None if default else self.right_orbs,
            distance=self.anchor_distance if distance == "anchor" else self.distance,
            **extra,
        )

    def summary(self) -> str:
        lines = [f"{self.kind} device: {self.H.na} atoms, {self.H.no} orbitals, "
                 f"spin {'polarized' if self.H.spin.is_polarized else 'unpolarized'}",
                 f"  methods: {', '.join(self.methods)}",
                 f"  electrodes: {self.HamL.no} + {self.HamR.no} orbitals ({self.semi_L}/{self.semi_R})"]
        sets = self.vertex_sets or {self.methods[0]: (self.Deltas, self.orbs)}
        for m, (Ds, os_) in sets.items():
            lines.append(f"  vertices for {m}:")
            for d, a, D, o in zip(self.defects, self.anchors, Ds, os_):
                mx = float(np.max(np.abs(D.data))) if D.nnz else 0.0
                lines.append(f"    {d.label}: anchor atom {a}, {len(o)} vertex orbitals, "
                             f"max|Delta| = {mx:.4f} eV")
        lines.append(f"  distance: {self.anchor_distance:.3f} Ang (anchors), "
                     f"{self.distance:.3f} Ang (centers)")
        for k, v in self.info.items():
            if np.isscalar(v) or isinstance(v, (tuple, str)):
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)

    def write_geometry(self, filename) -> None:
        self.H.geometry.write(str(filename))

def _distances(geometry, anchors, resolved):
    xyz = geometry.xyz
    anchor = float(np.linalg.norm(xyz[anchors[1]] - xyz[anchors[0]]))
    ri = xyz[anchors[0]] + resolved[0].center_offset
    rj = xyz[anchors[1]] + resolved[1].center_offset
    return float(np.linalg.norm(rj - ri)), anchor

def build_on_root(builder, method: str, comm=None) -> Device:
    """Build on MPI rank 0 and broadcast; errors are re-raised on ALL ranks.

    Avoids the deadlock where rank 0 fails while other ranks wait in bcast.
    """
    if comm is None or comm.Get_size() == 1:
        return builder.build(method)
    device, error = None, None
    if comm.Get_rank() == 0:
        try:
            device = builder.build(method)
        except Exception:
            error = traceback.format_exc()
    device, error = comm.bcast((device, error), root=0)
    if error:
        raise RuntimeError("Device build failed on rank 0:\n" + error)
    return device

# ===========================================================================
# Pristine tiled host (RKKY)
# ===========================================================================
def _report_local_basis(basis, radii, labels=("i", "j"), n_atoms=None) -> None:
    """One line on the local set of a local basis: radius per defect and atom count."""
    name, R = parse_basis(basis)
    if name not in LOCAL_SETS or not radii:
        return
    names = {(0, 0): "s", (1, -1): "py", (1, 1): "px", (2, 0): "dz2"}
    order = [(0, 0), (1, 1), (1, -1), (2, 0)]
    lset = ", ".join(names[lm] for lm in order if lm in LOCAL_SETS[name])
    rr = ", ".join(f"{l}: {r:.2f}" for l, r in zip(labels, radii))
    extra = f", {n_atoms} heavy atoms" if n_atoms is not None else ""
    print(f"Local set:          {{{lset}}} within R of each anchor, R = {format_radius(R)} "
          f"-> {rr} Ang{extra}")


class PristineTiled(_BuilderPlotMixin):
    """Pristine host tiled along the transport axis; vertices from single defects.

    H0        : pruned, energy-aligned pristine cell (prune_ham output);
                unpolarized, or polarized with negligible splitting.
    defects   : (spec_i, spec_j), Adatom/Heteroatom from defects.py.
    n_dist    : cells between the two anchors.
    basis     : basis used to prune H0 ('pz', 'pz1', 'pz+dz', 'pz+dpi', 'pz+dpi+dz2[R]',
                'pz+dpi+sigma[R]', R in Ang or 'opt'). For a local basis H0 must carry the
                local set everywhere (prune_ham does it); the host keeps it within R of the
                device anchors (R of each single-defect file for 'opt'), the electrodes none.
    N_imp     : None -> automatic layout from the defect supercell sizes.
                int  -> legacy layout N = 2*(N_imp+N_buffer)+1+n_dist,
                        anchor i in cell N_imp+N_buffer (current scripts).
    N_buffer  : extra pristine cells between defect supports and electrodes.
    n_tile    : electrode cells; None -> smallest with nsc <= 3.
    region    : vertex region. 'disjoint' (default): every device atom is assigned to
                one impurity (assign) and kept if its weight >= w_min (regions.py; no
                distance cutoff); 'radius' / 'square' (radius = sphere
                radius / xy half-side, Ang) / 'atom_mask'. Overlapping regions are
                rejected for every mode ('all' was removed: it double counts).
    assign    : 'dominant' (default; larger own single-defect weight) or 'nearest'
                (closest impurity centre, Voronoi).
    weight    : 'delta' (||H_up - H_dn|| per atom, eV, default) or 'mulliken' (|m_a|, muB).
    w_min     : weight threshold (eV for 'delta', muB for 'mulliken'). Recommended:
                1e-3 eV (default of run_exchange); fast option 'mulliken' with 1e-3 muB.
    mulliken_column : spin column of read_charge('mulliken') in siesta.out.
                The Mulliken moment captured by every region is always reported
                (siesta.out next to the fdf, else the density matrix).
    downfold  : LEGACY (PristineTiled itself): True -> vertex Delta + Sigma_A^up - Sigma_A^dn
                on the carbons coupled to each adatom, with the bare G0. This 'dressed
                vertex' is not a term of any expansion of the pair model (G0 has no
                carbon-adatom coupling, so the second-order term has no adatom part) and
                run_exchange('rkky') no longer uses it (8 Dec 2026). The single-defect
                Hamiltonian is first shifted into the host energy frame, H -> H + delta*S,
                with delta fitted on the carbons far from the defect (align_radius).
                Superposition builders: see SuperpositionDyson.
    ends_tol  : spin splitting and |dH| (eV) allowed in the end cells of each
                single-defect supercell and in the electrode regions of the device
                (after the energy alignment); above it a warning is given.
    overlap_tol : the same for |dS|.
    """

    kind = "pristine_tiled"
    methods = ("rkky",)

    def __init__(self, H0, defects, n_dist: int, basis: str = "pz", axis: int = 0,
                 N_imp: Optional[int] = None, N_buffer: int = 1,
                 n_tile: Optional[int] = None, tol: float = 0.25,
                 site_tol: float = 0.3, region: str = "disjoint", radius: float = 3.5,
                 atom_mask=None, nm_tol: float = 1e-3, verbose: bool = True,
                 downfold: bool = False, align_radius: Optional[float] = None,
                 ends_tol: float = 5*1e-3, overlap_tol: float = 1e-3,
                 assign: Optional[str] = None, weight: str = "delta", w_min: float = 1e-3,
                 mulliken_column: int = 2):
        if len(defects) != 2:
            raise ValueError("defects must contain two specs (i, j)")
        if int(n_dist) < 0:
            raise ValueError("n_dist must be >= 0")
        self.h0_polarized = H0.spin.is_polarized
        self.h0_splitting = _spin_splitting(H0)
        self.H0 = nonmagnetic(H0, nm_tol, "Pristine host H0")
        _check_open_axes(self.H0, axis, label="Pristine host H0")
        self.specs = tuple(defects)
        self.n_dist = int(n_dist)
        self.basis, self.axis = basis, int(axis)
        self.local_dz2 = is_local_basis(basis)          # any local basis (dz2 or sigma)
        self.lset = local_set(basis)
        self.local_radii = []
        if self.local_dz2 and not has_local(self.H0, self.lset):
            raise ValueError(f"basis '{basis}' needs the pristine cell with its local set on every "
                             "atom: prune it with prune_ham(..., basis='%s')" % basis)
        self.N_imp, self.N_buffer = N_imp, int(N_buffer)
        self.n_tile = electrode_tiling(self.H0, axis) if n_tile is None else int(n_tile)
        self.tol, self.site_tol = tol, site_tol
        self.region, self.radius, self.atom_mask = check_region(region), radius, atom_mask
        self.assign = "dominant" if assign is None else str(assign)
        if self.assign not in ("dominant", "nearest"):
            raise ValueError("assign must be 'dominant' or 'nearest'")
        if weight not in ("delta", "mulliken"):
            raise ValueError("weight must be 'delta' or 'mulliken'")
        self.weight, self.w_min = weight, float(w_min)
        self.mulliken_column = int(mulliken_column)
        self.nm_tol, self.verbose = nm_tol, verbose
        self.downfold, self.align_radius = bool(downfold), align_radius
        if self.downfold and type(self) is PristineTiled:
            warnings.warn("PristineTiled(downfold=True) is the legacy 'dressed vertex' rkky "
                          "(Sigma_A^up - Sigma_A^dn with the bare G0), not a term of the pair "
                          "expansion; run_exchange('rkky') uses the strict bare RKKY (no adatom "
                          "vertex) on the superposition system.", stacklevel=2)
        self.ends_tol, self.overlap_tol = ends_tol, overlap_tol

    # -- layout ------------------------------------------------------------
    def _support_atoms(self, spec, geometry, anchor):
        """Atoms (full DFT file) whose extent the device must contain."""
        heavy = np.flatnonzero(np.isin(geometry.atoms.Z, (5, 6, 7, 8, 9)))
        return np.union1d(heavy, np.asarray(list(spec.adatoms()), dtype=int))

    def _extent_cells(self, spec) -> Tuple[int, int]:
        """Cells needed left/right of the anchor cell for this defect."""

        r = spec.resolve()
        g = read_geometry(spec.file)
        atoms = self._support_atoms(spec, g, r.anchor)
        a = np.asarray(self.H0.cell[self.axis], dtype=float)
        length = np.linalg.norm(a)
        proj = (g.xyz[atoms] - r.anchor_xyz) @ (a / length)
        span = proj.max() - proj.min()
        if span > 0:
            frac = (r.anchor_xyz @ (a / length) - (g.xyz[atoms] @ (a / length)).min()) / span
            if not 0.2 <= frac <= 0.8 and self.verbose:
                warnings.warn(f"{spec.label}: anchor is near the edge of its DFT "
                              "supercell; Delta tails on one side may be truncated.")
        left = int(np.ceil(max(0.0, -proj.min()) / length - 1e-6))
        right = int(np.ceil(max(0.0, proj.max()) / length - 1e-6))
        return left, right

    def layout(self) -> Dict[str, int]:
        """Number of cells N and anchor cells (c_i, c_j)."""
        if self.N_imp is not None:
            c_i = int(self.N_imp) + self.N_buffer
            N = 2 * (int(self.N_imp) + self.N_buffer) + 1 + self.n_dist
        else:
            (li, ri), (lj, rj) = (self._extent_cells(s) for s in self.specs)
            margin = self.n_tile + self.N_buffer
            c_i = margin + max(li, lj - self.n_dist)
            N = c_i + self.n_dist + max(rj, ri - self.n_dist) + margin + 1
        return dict(N=N, c_i=c_i, c_j=c_i + self.n_dist, n_tile=self.n_tile)

    def _electrode_atoms(self, lay):
        """Host atoms of the left and right electrode cells of the tiled device."""
        na0, nt = self.H0.na, self.n_tile
        return (np.arange(nt * na0), np.arange((lay["N"] - nt) * na0, lay["N"] * na0))

    def _host(self, lay):
        H = self.H0.tile(lay["N"], self.axis)
        H.set_nsc([1, 1, 1])
        anchors = [spec.host_anchor(self.H0.geometry, cell=c, axis=self.axis,
                                    tol=self.site_tol)
                   for spec, c in zip(self.specs, (lay["c_i"], lay["c_j"]))]
        if self.local_dz2:
            H = trim_local(H, self._dz2_device_atoms(H, anchors, lay), self.lset)
        return H, anchors

    def _dz2_device_atoms(self, H, anchors, lay):
        """Local basis: device atoms that carry the local set. They are the atoms within R
        (xy) of the anchor IN EACH SINGLE-DEFECT FILE ('opt': R from the puckering of that
        file), mapped onto the device; the defect files then take the local set on the atoms
        that land on these (dz2_atoms_from_host), so host and defects agree atom by atom."""
        import sisl

        _, R = parse_basis(self.basis)
        keep = set()
        self.local_radii = []
        for spec, a in zip(self.specs, anchors):
            r = spec.resolve()
            g = sisl.get_sile(str(spec.file)).read_geometry()
            loc, radii = local_atoms_radii(g, R, [r.anchor], lset=self.lset)
            self.local_radii.append(radii[0])
            m = map_atoms_xy(g, r.anchor, H.geometry, a, loc, self.tol)
            missing = sorted(set(loc) - set(m))
            if missing:
                raise ValueError(f"{spec.label}: atoms within the local radius {radii[0]:.2f} Ang "
                                 f"could not be mapped onto the device (file atoms {missing[:5]})")
            keep |= set(m.values())
        elec = np.concatenate(self._electrode_atoms(lay))
        if keep & set(elec.tolist()):
            raise ValueError("the local-basis region reaches the electrode cells; increase N_buffer")
        self.local_count = len(keep)
        return keep

    def _electrodes(self):
        elec = self.H0.tile(self.n_tile, self.axis)
        if self.local_dz2:              # no anchor in the electrodes: pz + dxz + dyz
            elec = trim_local(elec, (), self.lset)
        return elec, elec.copy()

    # -- downfolding ---------------------------------------------------------
    def _map_single(self, spec, H, host_anchor) -> dict:
        """Single-defect file mapped onto the device and aligned to the host.

        The adatom is removed (as in rkky). Returns the full and pruned
        Hamiltonians, the atom map (pruned -> device atom), the central-cell
        matrices, the energy shift (fitted on the far carbons) and its residual.
        """

        r = spec.resolve()
        H_full = read_hamiltonian(spec.file)
        # Pruned single-defect Hamiltonian without the adatom: mapping and alignment
        dz2 = (dz2_atoms_from_host(H_full.geometry, r.anchor, H, host_anchor, self.tol,
                                   lset=self.lset) if self.local_dz2 else None)
        H_def, orig = prepare_spin_basis(H_full, basis=self.basis,
                                            remove_atoms=tuple(spec.adatoms()), dz2_atoms=dz2)
        g, gh = H_def.geometry, H.geometry
        a_def = pruned_index(orig, r.anchor)
        shift_xy = gh.xyz[host_anchor, :2] - g.xyz[a_def, :2]
        tree = cKDTree(gh.xyz[:, :2])
        amap = np.full(g.na, -1, dtype=int)
        for a in range(g.na):
            d, h = tree.query(g.xyz[a, :2] + shift_xy)
            if d <= self.tol:
                amap[a] = int(h)
        amap[a_def] = int(host_anchor)

        # Energy shift: on-site energies of far carbons must match the host
        mats, S_def = _R0_blocks(H_def)
        host_diag = _R0_blocks(H)[0][0].diagonal()
        dist = np.linalg.norm(g.xyz - g.xyz[a_def], axis=1)
        carbons = np.array([a for a in range(g.na) if amap[a] >= 0 and g.atoms.Z[a] == 6])
        rad = np.median(dist[carbons]) if self.align_radius is None else self.align_radius
        far = carbons[dist[carbons] >= rad]
        if len(far) < 2:
            raise ValueError(f"{spec.label}: too few carbons for the energy alignment")
        o_def = np.concatenate([g.a2o(a, all=True) for a in far])
        o_host = np.concatenate([gh.a2o(amap[a], all=True) for a in far])
        if len(o_def) != len(o_host):
            raise ValueError(f"{spec.label}: orbital basis differs from the host")
        h_def = 0.5 * (mats[0].diagonal() + mats[1].diagonal())[o_def]
        s_def = S_def.diagonal()[o_def] if S_def is not None else np.ones(len(o_def))
        delta = host_diag[o_host] - h_def
        shift = float(np.vdot(s_def, delta).real / np.vdot(s_def, s_def).real)
        rms = float(np.sqrt(np.mean((delta - shift * s_def) ** 2)))
        return dict(H_full=H_full, H_def=H_def, orig=orig, amap=amap, mats=mats, S_def=S_def,
                    shift=shift, rms=rms, shift_xy=shift_xy, dz2_atoms=dz2)

    def _downfold_data(self, spec, H, host_anchor, m=None):
        """Aligned downfolding data of one adatom, and its carbons on the device.

        Returns (adatom data of prepare_adatom_downfold, device orbitals of
        the coupled carbons in the same order, energy shift, fit residual).
        """

        if spec.kind != "adatom":
            raise ValueError(f"{spec.label}: downfold=True needs adatom defects")
        m = self._map_single(spec, H, host_anchor) if m is None else m
        H_full, orig, amap, shift, rms = m["H_full"], m["orig"], m["amap"], m["shift"], m["rms"]
        if not H_full.spin.is_polarized:
            raise ValueError(f"{spec.label}: single-defect file must be spin polarized")
        gh = H.geometry

        # Adatom blocks of the shifted single-defect Hamiltonian (any adatom species)
        H_al = H_full.copy()
        H_al.shift(shift)                                   # H -> H + shift * S
        hdata = prepare_adatom_downfold(H_al, spec.indices, Z=spec.species, basis=self.basis,
                                        dz2_atoms=m.get("dz2_atoms"))

        # Coupled carbons: single-defect orbitals -> device orbitals (same order)
        mapped = []
        gf = H_full.geometry
        for o in np.asarray(hdata["c_orbs"], dtype=int):
            ia = int(gf.o2a(o))
            name = gf.atoms[ia].orbitals[int(o - gf.firsto[ia])].name()
            h = amap[pruned_index(orig, ia)]
            if h < 0:
                raise ValueError(f"{spec.label}: carbon coupled to the adatom is outside the device")
            names = [orb.name() for orb in gh.atoms[h].orbitals]
            if name not in names:
                raise ValueError(f"{spec.label}: orbital {name} missing on device atom {h}")
            mapped.append(int(gh.firsto[h] + names.index(name)))
        return hdata, np.array(mapped, dtype=int), shift, rms

    # -- reports ---------------------------------------------------------------
    def _region_text(self) -> str:
        if self.region == "square":
            return f"square (half-side = {self.radius:.2f} Ang)"
        if self.region == "disjoint":
            return f"disjoint ({self.assign}, {_weight_text(self.weight, self.w_min)})"
        return self.region + (f" (R = {self.radius:.2f} Ang)" if self.region == "radius" else "")

    # -- disjoint regions ----------------------------------------------------------
    def _centres(self, geom, anchors):
        return np.array([np.asarray(geom.xyz[a]) + r.center_offset
                         for a, r in zip(anchors, (s.resolve() for s in self.specs))])

    def _own_moments(self, spec, n_atoms):
        m, src = moments_or_none(spec.file, na=n_atoms, column=self.mulliken_column,
                                    required=self.weight == "mulliken")
        return np.asarray(m, dtype=float), src

    def _disjoint(self, geom, anchors, clouds, protected=None):
        """Disjoint regions on the device atoms from the own clouds of both defects.

        clouds: per defect dict(dev=device atom of every cloud atom (-1 outside),
                delta=||Delta|| per cloud atom, moment=Mulliken moment per cloud atom,
                extra_moment=moment of atoms not on the device (e.g. a removed adatom))
        Returns (regions in device atoms, labels, moment report).
        """
        na = geom.na
        W = np.zeros((len(clouds), na))
        M = np.zeros((len(clouds), na))
        for k, c in enumerate(clouds):
            ok = c["dev"] >= 0
            w = c["delta"] if self.weight == "delta" else np.abs(c["moment"])
            W[k, c["dev"][ok]] = w[ok]
            M[k, c["dev"][ok]] = c["moment"][ok]
        labels, kept = partition(geom.xyz, self._centres(geom, anchors), W,
                                    assign=self.assign, w_min=self.w_min,
                                    protected=protected, names=[c["label"] for c in clouds])
        rep = region_moment_report(
            {f"defect {'ij'[k]} ({c['label']}, {c['moment_source']})": M[k] for k, c in enumerate(clouds)},
            kept)
        for k, c in enumerate(clouds):      # moment of atoms not on the device (removed adatom)
            name = list(rep)[k]
            rep[name]["total"] += float(c.get("extra_moment", 0.0))
            rep[name]["regions"][k] += float(c.get("extra_moment", 0.0))
            rep[name]["off_device"] = float(c.get("extra_moment", 0.0))
        return kept, labels, rep

    def _report_host(self, lay, H, device_anchors, dist, adist, left_orbs, right_orbs) -> None:
        """Pristine host, device layout and defect placement."""
        _section("Pristine host")
        print(f"Cell:               {self.H0.na} atoms, {self.H0.no} orbitals (basis {self.basis})")
        print(f"Spin polarized:     {self.h0_polarized} (max |Hup-Hdn|: {1000 * self.h0_splitting:.3f} meV"
              + (", spin averaged)" if self.h0_polarized else ")"))
        nsc = self.H0.tile(self.n_tile, self.axis).nsc[self.axis]
        print(f"Electrode tiling:   {self.n_tile} cell(s), nsc along transport: {nsc}")

        _section("Device layout")
        layout = ("automatic" if self.N_imp is None
                  else f"N_imp={self.N_imp}, N_buffer={self.N_buffer}")
        print(f"Layout:             {layout}")
        print(f"Cells:              N={lay['N']}, anchor cells c_i={lay['c_i']}, c_j={lay['c_j']}")
        print(f"Device:             {H.na} atoms, {H.no} orbitals")
        print(f"Interface orbitals: L={len(left_orbs)}, R={len(right_orbs)}")
        if self.local_dz2:
            _report_local_basis(self.basis, self.local_radii, n_atoms=getattr(self, "local_count", None))

        _section("Defect placement")
        for k, (spec, a) in enumerate(zip(self.specs, device_anchors)):
            r = spec.resolve()
            site = spec.locate_host_site(self.H0.geometry, axis=self.axis, tol=self.site_tol)
            print(f"Defect {'ij'[k]}:           {r.label} ({r.kind}), anchor {r.anchor} in its file "
                  f"-> host site {site} -> device atom {a}")
        print(f"Distance:           {adist:.3f} Ang (anchors), {dist:.3f} Ang (centers)")

    @staticmethod
    def _report_downfold(labels, data) -> None:
        """Aligned adatom blocks of PristineTiled(downfold=True)."""
        _section("Adatom downfolding")
        for k, (label, (hdata, mapped, shift, rms)) in enumerate(zip(labels, data)):
            h_up = np.real(np.diag(hdata[0]["H_HH"])).mean()
            h_dn = np.real(np.diag(hdata[1]["H_HH"])).mean()
            print(f"Defect {'ij'[k]} ({label}):".ljust(20)
                  + f"shift {shift:+.6f} eV, RMS residual {1000 * rms:.3f} meV")
            sym = sisl.Atom(int(hdata.get("Z", 1))).symbol
            print(f"{'':20s}{len(hdata['h_orbs'])} {sym} orbital(s), {len(mapped)} coupled carbon orbital(s), "
                  f"adatom on-site (mean) up {h_up:+.3f} / down {h_dn:+.3f} eV")

    # -- build ---------------------------------------------------------------
    def _clouds(self, maps):
        """Own clouds of the two single-defect files on the device (for regions/reports)."""
        clouds = []
        for spec, m in zip(self.specs, maps):
            orig = np.asarray(m["orig"], dtype=int)
            mom_all, src = self._own_moments(spec, m["H_full"].na)
            removed = np.setdiff1d(np.arange(m["H_full"].na), orig)
            clouds.append(dict(label=spec.label, dev=np.asarray(m["amap"], dtype=int),
                               delta=atom_delta_weights(m["H_def"]), moment=mom_all[orig],
                               moment_source=src, orig=orig, file_total=float(mom_all.sum()),
                               extra_moment=float(mom_all[removed].sum()) if removed.size else 0.0))
        return clouds

    def _region_report(self, geom, clouds, region_atoms, extra_in_region=None):
        """Mulliken moment of every own cloud inside every (device-atom) region.

        extra_in_region: count the moment of atoms that are not device atoms (the
        adatom: removed, folded or explicit) in the defect's own region; default:
        True if downfold."""
        extra_in_region = self.downfold if extra_in_region is None else extra_in_region
        M = []
        for c in clouds:
            v = np.zeros(geom.na)
            ok = c["dev"] >= 0
            v[c["dev"][ok]] = c["moment"][ok]
            M.append(v)
        rep = region_moment_report(
            {f"defect {'ij'[k]} ({c['label']}, {c['moment_source']})": M[k]
             for k, c in enumerate(clouds)}, region_atoms)
        for k, (name, c) in enumerate(zip(list(rep), clouds)):
            rep[name]["off_device"] = c["extra_moment"]       # adatom (folded, explicit or dropped)
            rep[name]["total"] = c.get("file_total", rep[name]["total"] + c["extra_moment"])
            if extra_in_region:
                rep[name]["regions"][k] += c["extra_moment"]  # adatom in its own vertex
        return rep

    def build(self, method: str = "rkky") -> Device:
        method = canonical_method(method)
        if method not in self.methods:
            raise ValueError(f"PristineTiled supports {self.methods}; use SuperpositionDyson "
                             "(rkky_sup, liechtenstein_sup) or DFTDevice (liechtenstein)")

        lay = self.layout()
        H, anchors = self._host(lay)
        g = H.geometry
        # Single-defect files on the device (alignment, supercell ends, clouds)
        maps = [self._map_single(spec, H, a) for spec, a in zip(self.specs, anchors)]
        data = None
        protected = None
        if self.downfold:
            data = [self._downfold_data(spec, H, a, m)
                    for spec, a, m in zip(self.specs, anchors, maps)]
            protected = [np.unique(g.o2a(d[1])) for d in data]
        clouds = self._clouds(maps)
        if self.region == "disjoint":
            kept, _, _ = self._disjoint(g, anchors, clouds, protected)
            region_kw = []
            for k, c in enumerate(clouds):
                inv = {int(dv): a for a, dv in enumerate(c["dev"]) if dv >= 0}
                mask = [int(c["orig"][inv[int(a)]]) for a in kept[k] if int(a) in inv]
                if not mask:
                    raise ValueError(f"{c['label']}: empty disjoint region; lower w_min")
                region_kw.append(dict(region="atom_mask", atom_mask=mask))
        else:
            region_kw = [dict(region=self.region, radius=self.radius, atom_mask=self.atom_mask)] * 2
        Deltas, orbs = [], []
        for spec, host_anchor, kw in zip(self.specs, anchors, region_kw):
            D, orb, _ = extract_single_Delta(
                H_host=H, H_polarized_file=str(spec.file), host_anchor=host_anchor,
                basis=self.basis, tol=self.tol, **kw, **spec.delta_kwargs("rkky"))
            Deltas.append(sparse.csr_matrix(D))
            orbs.append(np.asarray(orb, dtype=int))
        # No method may use overlapping vertices (static part + downfolded carbons)
        eff = [np.union1d(o, d[1]) if data else o for o, d in zip(orbs, data or [None, None])]
        check_disjoint(eff[0], eff[1], "rkky vertex")
        if data:
            for k in range(2):
                check_protected(np.unique(g.o2a(eff[k])), protected[k], self.specs[k].label,
                                   other_atoms=np.unique(g.o2a(eff[1 - k])))
        region_atoms = [np.unique(g.o2a(o)) for o in eff]
        moment_report = self._region_report(g, clouds, region_atoms)
        HamL, HamR = self._electrodes()
        resolved = tuple(s.resolve() for s in self.specs)
        dist, adist = _distances(H.geometry, anchors, resolved)
        nl = HamL.no
        info = dict(layout=tuple(lay.values()), n_dist=self.n_dist, downfold=self.downfold,
                    built_method=method, region_text=self._region_text(), basis=self.basis)
        # Supercell-end check of the single-defect files
        host_mats, S_host = _R0_blocks(H)
        cell_length = float(np.linalg.norm(self.H0.cell[self.axis]))
        elec_atoms = self._electrode_atoms(lay)
        ends = [_supercell_ends(m["H_def"].geometry, m["mats"], m["S_def"], m["shift"], m["amap"],
                                m["shift_xy"], host_mats, S_host, H.geometry, self.axis, cell_length,
                                electrode_atoms=elec_atoms)
                for m in maps]
        info["ends_max_splitting_meV"] = tuple(
            (round(1000 * e["left"]["spin"], 3), round(1000 * e["right"]["spin"], 3)) for e in ends)
        downfold_kwargs = {}
        info["region_moments_muB"] = moment_report
        if self.downfold:
            downfold_kwargs = dict(downfold=True,
                                   adatom_i=data[0][0], adatom_j=data[1][0],
                                   mapped_c_orbs_i=data[0][1], mapped_c_orbs_j=data[1][1])
            info["downfold_energy_shifts_eV"] = tuple(round(d[2], 6) for d in data)
            info["downfold_align_rms_meV"] = tuple(round(1000 * d[3], 3) for d in data)
        dev = Device(self.kind, self.methods, H, HamL, HamR, *_semi(self.axis),
                     np.arange(nl), np.arange(H.no - nl, H.no), resolved,
                     tuple(anchors), Deltas, orbs, dist, adist,
                     info=info, nm_tol=self.nm_tol, downfold_kwargs=downfold_kwargs)
        tails = _vertex_tails({"rkky": (Deltas, orbs)}, dev.left_orbs, dev.right_orbs)
        entries = [(s_.label, e) for s_, e in zip(self.specs, ends)]
        if not self.verbose:          # warnings also without the report
            _report_defect_electrodes(entries, tails, self.ends_tol, self.overlap_tol, verbose=False)
        if self.verbose:
            _banner("PristineTiled", method)
            self._report_host(lay, H, anchors, dist, adist, dev.left_orbs, dev.right_orbs)
            _report_defect_electrodes(entries, tails, self.ends_tol, self.overlap_tol)
            _report_vertices(self._region_text(), {"rkky": (Deltas, orbs)})
            print("Mulliken moment per region:\n" + format_moment_report(moment_report))
            if self.downfold:
                self._report_downfold([s.label for s in self.specs], data)
            _close()
        self.built = dev
        return dev

# ===========================================================================
# Superposition of single-defect perturbations
# ===========================================================================
class Superposition(PristineTiled):
    """Pristine host + scalar and spin perturbations of two single defects.

    Additional parameters (see PristineTiled for the others)
    ----------------------------------------------------------
    embed_radius : Angstrom around each anchor where V and Delta are embedded;
                   None -> the whole single-defect supercell.
    align        : energy alignment H -> H + delta*S of each single-defect file
                   (least-squares fit of the on-site energies to the host):
                   'ends' (default) fit on the carbons of the two END CELLS of the
                          single-defect supercell (one electrode length, n_tile
                          pristine cells, at each end along the transport axis):
                          the parts that face the electrodes, so the defect
                          Hamiltonian is matched to the electrode level;
                   'far'  (testing) fit on the carbons beyond align_radius from
                          the anchor (None -> farthest half of the mapped carbons);
                   'none' or a float (eV) -> manual shift.
    align_radius : distance used by align='far' only.
    delta_scale  : multiplies every Delta (device and vertices); 1e-3 gives
                   the weak-coupling limit (LKAG -> RKKY check).
    region, radius, atom_mask, assign, weight, w_min : vertex region (see
                   PristineTiled; 'disjoint' by default). Regions must lie inside the
                   embedding and may not overlap.
    vertices     : vertices of 'rkky', 'rkky_sup', 'liechtenstein_sup', 'frozen_sup'
                   (oj_exchange.VERTEX_MODELS prints the same text in every run):
                   'region' (default) TOTAL splitting s_i Delta_i + s_j Delta_j of the
                            superposed device inside each (disjoint) region: everything
                            inside a region rotates rigidly, the partner's tail too
                            ('regional rotation'). This is the LKAG definition (the
                            local moment is the total field at a site) and the one of
                            the two-defect DFT device; for the second-order methods it
                            is the weak-coupling limit of liechtenstein_sup (same
                            vertices, delta_scale -> 0) and depends on the reference
                            through the sign of the partner's tail.
                   'own'    OWN splitting s_k Delta_k of each single-defect file on its
                            region: each defect rotates its own field ('independent
                            insertions', the textbook RKKY vertex); the partner's tail
                            stays collinear (LKAG: inside G_up, G_dn) or is dropped
                            (second order: it is not part of any vertex).
    reference    : magnetic reference of the superposed device: 'FM' (default,
                   both moments as in their single-defect files) or 'AFM' (defect j
                   reversed: H_up <-> H_dn of its file, so Delta_j -> -Delta_j; the
                   scalar part V_j is unchanged). The vertices are the signed fields of
                   this reference ('region': [s_i Delta_i + s_j Delta_j] in each region,
                   'own': s_k Delta_k); with 'AFM' the kernel is -J, so the prefactor
                   sign must be flipped (run_exchange does it), as for the AFM
                   two-defect DFT device. rkky_sup with 'own' vertices does not depend
                   on the reference; rkky_sup with 'region' vertices only through the
                   partner tails in the vertices; liechtenstein_sup through G_up, G_dn
                   and the vertices. 'auto' (adatoms only): FM for anchors on the same
                   sublattice of the host, AFM for opposite sublattices (Lieb's rule for
                   the ground state of sp3 defects in graphene and GNRs).
    ends_tol, overlap_tol : warning thresholds of the supercell-end and
                   electrode-region checks (see PristineTiled).
                   NOTE: this explicit builder solves with calculate_exchange,
                   which refuses overlapping Liechtenstein regions; overlapping
                   'own' vertices need SuperpositionDyson.

    Methods 'rkky_sup' and 'liechtenstein_sup'.
    """

    kind = "superposition"
    methods = ("rkky_sup", "liechtenstein_sup")

    def __init__(self, H0, defects, n_dist: int, basis: str = "pz",
                 embed_radius: Optional[float] = None, align="ends",
                 align_radius: Optional[float] = None, delta_scale: float = 1.0,
                 align_warn: float = 0.01, vertices: str = "region",
                 reference: str = "FM", **kwargs):
        super().__init__(H0, defects, n_dist, basis=basis, **kwargs)
        self.embed_radius = embed_radius
        self.align, self.align_radius = align, align_radius
        self.delta_scale, self.align_warn = float(delta_scale), align_warn
        if vertices not in ("own", "region"):
            raise ValueError("vertices must be 'own' or 'region'")
        self.vertices = vertices
        self.spin_signs = reference_signs(reference)
        self.reference = str(reference).upper()
        self.reference_rule = None
        if self.reference == "AUTO" and any(sp.kind != "adatom" for sp in self.specs):
            raise ValueError("reference='auto' (sublattice rule) is only defined for adatoms; "
                             "give 'FM' or 'AFM' for heteroatoms")

    def _resolve_reference(self, host_geometry, host_anchors) -> None:
        """reference='auto': sp3 defects (adatoms) on a bipartite host follow Lieb's
        sublattice rule, so the ground state is FM for anchors on the same sublattice and
        AFM for anchors on opposite sublattices; that state is used as the reference."""
        if self.spin_signs is not None and self.reference != "AUTO":
            return
        si, sj = host_sublattices(host_geometry, [int(a) for a in host_anchors])
        same = si == sj
        self.spin_signs = (1, 1) if same else (1, -1)
        self.reference_rule = ("auto: anchors on the " + ("same" if same else "opposite")
                               + " sublattice (Lieb) -> " + ("FM" if same else "AFM"))
        self.reference = "AUTO"

    @property
    def reference_used(self) -> str:
        """'FM' or 'AFM' (after the build for reference='auto')."""
        if self.spin_signs is None:
            return "AUTO (unresolved)"
        return "FM" if self.spin_signs == (1, 1) else ("AFM" if self.spin_signs[0] != self.spin_signs[1] else "FM")

    def _support_atoms(self, spec, geometry, anchor):
        atoms = super()._support_atoms(spec, geometry, anchor)
        if self.embed_radius is None:
            return atoms
        d = np.linalg.norm(geometry.xyz[atoms] - geometry.xyz[anchor], axis=1)
        return atoms[d <= self.embed_radius]

    # -- one defect -----------------------------------------------------------
    def _prepare(self, spec, Hhost_geom, host_anchor):
        """Prune, map, align one defect; return a dict of local data."""

        r = spec.resolve()
        H_full = read_hamiltonian(spec.file)
        if not H_full.spin.is_polarized:
            warnings.warn(f"{spec.label}: unpolarized defect Hamiltonian, Delta = 0")
        keep = spec.adatoms()
        dz2 = (dz2_atoms_from_host(H_full.geometry, r.anchor, Hhost_geom, host_anchor, self.tol,
                                   lset=self.lset) if self.local_dz2 else None)
        H_def, orig = prepare_spin_basis(H_full, basis=self.basis, keep_orbitals=keep,
                                            dz2_atoms=dz2)
        g = H_def.geometry
        anchor = pruned_index(orig, r.anchor)
        adatoms = [pruned_index(orig, a) for a in keep]
        defect_atoms = {pruned_index(orig, a) for a in r.defect_atoms}

        # Map non-adatom atoms by in-plane translation (anchor on host_anchor)
        hx = np.asarray(Hhost_geom.xyz)
        shift = hx[host_anchor, :2] - g.xyz[anchor, :2]
        tree = cKDTree(hx[:, :2])
        amap = np.full(g.na, -1, dtype=int)
        used = set()
        for a in range(g.na):
            if a in adatoms:
                continue
            if a == anchor:
                h = host_anchor
            else:
                dist, h = tree.query(g.xyz[a, :2] + shift)
                if dist > self.tol:
                    continue                      # outside the device
                h = int(h)
            if h in used:
                raise ValueError(f"{spec.label}: host atom {h} mapped twice")
            if (Hhost_geom.atoms.Z[h] != g.atoms.Z[a] and a not in defect_atoms):
                raise ValueError(f"{spec.label}: species mismatch at defect atom {a} "
                                 f"(Z={g.atoms.Z[a]}) / host atom {h} "
                                 f"(Z={Hhost_geom.atoms.Z[h]})")
            dn = [o.name() for o in g.atoms[a].orbitals]
            hn = [o.name() for o in Hhost_geom.atoms[h].orbitals]
            if dn != hn:
                raise ValueError(f"{spec.label}: orbital basis mismatch at defect atom "
                                 f"{a} / host atom {h}: {dn} vs {hn}")
            amap[a] = h
            used.add(h)
        mapped = np.flatnonzero(amap >= 0)
        mismatch = np.linalg.norm(g.xyz[mapped, :2] + shift - hx[amap[mapped], :2], axis=1)
        dz = float(np.median(hx[amap[mapped], 2] - g.xyz[mapped, 2]))
        ad_xyz = {a: g.xyz[a] + np.array([shift[0], shift[1], dz]) for a in adatoms}

        # Embedding and vertex regions (pruned defect atom indices)
        dist = np.linalg.norm(g.xyz - g.xyz[anchor], axis=1)
        if self.embed_radius is None:
            embed = set(mapped.tolist())
            lost = [a for a in range(g.na) if amap[a] < 0 and a not in adatoms]
            if lost:
                warnings.warn(f"{spec.label}: {len(lost)} atoms of the defect "
                              "supercell lie outside the device and are not embedded")
        else:
            inside = set(np.flatnonzero(dist <= self.embed_radius).tolist()) - set(adatoms)
            missing = sorted(a for a in inside if amap[a] < 0)
            if missing:
                raise ValueError(f"{spec.label}: atoms {missing} within embed_radius "
                                 "fall outside the device; enlarge the device")
            embed = inside
        embed |= set(adatoms)
        if self.region == "disjoint":
            vertex = None                 # set by _finalize_vertices (needs both defects)
        elif self.region == "radius":
            vertex = set(np.flatnonzero(dist <= self.radius).tolist())
        elif self.region == "square":
            vertex = set(_square_region_atoms(g.xyz, anchor, self.radius).tolist())
        elif self.region == "atom_mask":
            vertex = {pruned_index(orig, a) for a in np.atleast_1d(self.atom_mask)}
        else:
            raise ValueError(REMOVED_ALL if self.region == "all" else
                             f"region must be one of {REGION_MODES}")
        outside = sorted(vertex - embed) if vertex is not None else []
        if outside:
            raise ValueError(f"{spec.label}: vertex atoms {outside} are not embedded; "
                             "increase embed_radius or reduce the vertex region")
        return dict(spec=spec, r=r, H=H_def, orig=orig, anchor=anchor, amap=amap, n_full=H_full.na,
                    adatoms=adatoms, ad_xyz=ad_xyz, embed=embed, vertex=vertex,
                    dist=dist, mapped=mapped, shift_xy=shift,
                    map_stats=dict(n_atoms=g.na, n_mapped=len(mapped),
                                   n_outside=int(np.sum(amap < 0)) - len(adatoms),
                                   max_mismatch=float(mismatch.max()) if len(mismatch) else 0.0))

    # -- vertices of both defects ------------------------------------------------
    def _sup_clouds(self, data):
        """Own clouds (pruned single-defect atoms -> host atoms) of the prepared defects."""
        clouds = []
        for d in data:
            spec = d["spec"]
            mom_all, src = moments_or_none(spec.file, na=d["n_full"], column=self.mulliken_column,
                                              required=self.weight == "mulliken")
            orig = np.asarray(d["orig"], dtype=int)
            dev = np.asarray(d["amap"], dtype=int).copy()
            outside = np.array([a not in d["embed"] for a in range(len(dev))])
            dev[outside] = -1
            ad = [int(pruned_index(orig, a)) for a in spec.adatoms()]
            mom = mom_all[orig]
            clouds.append(dict(label=spec.label, dev=dev, delta=atom_delta_weights(d["H"]),
                               moment=mom, moment_source=src, orig=orig, file_total=float(mom_all.sum()),
                               extra_moment=float(mom[ad].sum()) if ad else 0.0))
        return clouds

    @staticmethod
    def _coupled_host_atoms(d):
        """Host atoms of the heavy atoms coupled (H or S) to the adatoms of a prepared defect."""
        Hd, gd = d["H"], d["H"].geometry
        mats, S = _R0_blocks(Hd)
        coupled = set()
        for a in d["adatoms"]:
            h = gd.a2o(a, all=True)
            for M in list(mats) + ([S] if S is not None else []):
                Mc = M.tocsr()
                rows = np.unique(np.concatenate([Mc[:, h].nonzero()[0], Mc[h, :].nonzero()[1]]))
                coupled.update(int(o) for o in rows)
        heavy_atoms = {int(gd.o2a(o)) for o in coupled} - set(d["adatoms"])
        host = [int(d["amap"][a]) for a in heavy_atoms if d["amap"][a] >= 0]
        if len(host) != len(heavy_atoms):
            raise ValueError(f"{d['spec'].label}: the adatom couples to atoms outside the device")
        return np.array(sorted(host), dtype=int)

    def _finalize_vertices(self, data, hg, host_anchors, protected=None):
        """Disjoint vertex regions (region='disjoint') and the Mulliken report (any region)."""
        clouds = self._sup_clouds(data)
        if self.region == "disjoint":
            kept, _, _ = self._disjoint(hg, host_anchors, clouds, protected)
            for k, (d, c) in enumerate(zip(data, clouds)):
                region = set(int(a) for a in kept[k])
                d["vertex"] = {a for a in range(len(c["dev"])) if c["dev"][a] in region} \
                    | set(d["adatoms"])
                if not d["vertex"] - set(d["adatoms"]):
                    raise ValueError(f"{c['label']}: empty disjoint region; lower w_min")
        region_atoms = [np.array(sorted({int(d["amap"][a]) for a in d["vertex"] if d["amap"][a] >= 0}))
                        for d in data]
        if protected is not None:
            for k in range(2):
                check_protected(region_atoms[k], protected[k], data[k]["spec"].label,
                                   other_atoms=region_atoms[1 - k])
        if np.intersect1d(region_atoms[0], region_atoms[1]).size:
            check_disjoint(region_atoms[0], region_atoms[1], "vertex (atoms)")
        # adatom moment counted in its own vertex when the adatom is part of it
        # (explicit in Superposition, folded with downfold in SuperpositionDyson)
        in_vertex = getattr(self, "adatom_in_vertex", True)
        return self._region_report(hg, clouds, region_atoms, extra_in_region=in_vertex)

    def _align_shift(self, d, H_host_mats, host_o2dev, def_o2dev, H_mats, S_def):
        """Energy shift of one defect Hamiltonian relative to the host (eV)."""
        d["align_stats"] = None
        if isinstance(self.align, (int, float, np.floating)):
            return float(self.align), np.nan
        if str(self.align).lower() == "none":
            return 0.0, np.nan
        g = d["H"].geometry
        heavy = np.array([a for a in d["mapped"] if g.atoms.Z[a] == 6], dtype=int)
        if not len(heavy):
            raise ValueError(f"{d['spec'].label}: no mapped carbon atoms for alignment")
        mode = str(self.align).lower()
        if mode == "ends":
            # end cells of the supercell: one electrode length at each end
            a = np.asarray(g.cell[self.axis], dtype=float)
            a /= np.linalg.norm(a)
            proj = g.xyz @ a
            hv = np.isin(g.atoms.Z, (5, 6, 7, 8, 9))
            lo, hi = proj[hv].min(), proj[hv].max()
            rad = self.n_tile * float(np.linalg.norm(self.H0.cell[self.axis]))
            far = heavy[(proj[heavy] < lo + rad - 1e-6) | (proj[heavy] > hi - rad + 1e-6)]
            if len(far) < 2:
                raise ValueError(f"{d['spec'].label}: the end cells of the supercell are not "
                                 "mapped onto the device; use align='far' or a manual shift")
        elif mode == "far":
            rad = (np.median(d["dist"][heavy]) if self.align_radius is None
                   else self.align_radius)
            far = heavy[d["dist"][heavy] >= rad]
            if len(far) < 2:
                raise ValueError(f"{d['spec'].label}: too few atoms beyond align_radius")
        else:
            raise ValueError("align must be 'ends', 'far', 'none' or a float (eV)")
        orbs = np.concatenate([g.a2o(a, all=True) for a in far])
        h_def = 0.5 * (H_mats[0].diagonal() + H_mats[1].diagonal())[orbs]
        s_def = (S_def.diagonal()[orbs] if S_def is not None else np.ones(len(orbs)))
        h_ref = H_host_mats.diagonal()[def_o2dev[orbs]]
        delta = h_ref - h_def
        shift = float(np.vdot(s_def, delta).real / np.vdot(s_def, s_def).real)
        rms = float(np.sqrt(np.mean((delta - shift * s_def) ** 2)))
        d["align_stats"] = dict(mode=mode, n_far=len(far), radius=float(rad),
                                max_residual=float(np.max(np.abs(delta - shift * s_def))))
        if rms > self.align_warn:
            warnings.warn(f"{d['spec'].label}: alignment residual {rms * 1000:.1f} meV; "
                          "alignment region of the defect supercell is not pristine-like")
        return shift, rms

    def _ends_of(self, d, H_mats, S_def, shift, host_mats, S_host, host_geom) -> dict:
        """Electrode-region check of one prepared single-defect Hamiltonian."""
        return _supercell_ends(d["H"].geometry, H_mats, S_def, shift, d["amap"], d["shift_xy"],
                               host_mats, S_host, host_geom, self.axis,
                               float(np.linalg.norm(self.H0.cell[self.axis])),
                               electrode_atoms=self._electrode_atoms(self.layout()))

    # -- reports ---------------------------------------------------------------
    def _report_superposition(self, data, shifts, rmss, max_deltas, embed_overlap,
                              adatom_mode, tails=None) -> None:
        """Alignment, mapping, embedding and spin polarization of the superposition."""
        _section("Single-defect energy alignment")
        mode = str(self.align).lower()
        if mode == "ends":
            print(f"Alignment:          H -> H + delta*S, fit on the carbons of the supercell end cells "
                  f"({self.n_tile} pristine cell(s) at each end, facing the electrodes)")
        elif mode == "far":
            print("Alignment:          H -> H + delta*S, fit on the carbons far from the anchor (testing)")
        else:
            print(f"Alignment:          {self.align} (manual, no fit)")
        for k, (d, sh, rms) in enumerate(zip(data, shifts, rmss)):
            st = d.get("align_stats")
            where = ("" if not st else
                     f" ({st['n_far']} carbons within {st['radius']:.2f} Ang of the ends)" if st["mode"] == "ends"
                     else f" ({st['n_far']} carbons beyond {st['radius']:.2f} Ang)")
            print(f"Defect {'ij'[k]} ({d['r'].label}):".ljust(20) + f"delta {sh:+.6f} eV"
                  + (f", RMS residual {1000 * rms:.3f} meV, max {1000 * st['max_residual']:.3f} meV"
                     + where if st else ""))

        _section("Mapping onto the host")
        for k, d in enumerate(data):
            m = d["map_stats"]
            print(f"Defect {'ij'[k]} ({d['r'].label}):".ljust(20)
                  + f"{m['n_mapped']}/{m['n_atoms']} atoms mapped, {m['n_outside']} outside the device, "
                  f"max in-plane mismatch {m['max_mismatch']:.4f} Ang")
            if d["adatoms"]:
                print(f"{'':20s}adatoms {adatom_mode}: {len(d['adatoms'])}")

        _section("Embedding")
        er = "whole single-defect supercell" if self.embed_radius is None else f"{self.embed_radius:.2f} Ang"
        print(f"Embedding region:   {er}")
        for k, d in enumerate(data):
            print(f"Defect {'ij'[k]} ({d['r'].label}):".ljust(20) + f"{len(d['embed'])} atoms embedded")
        print(f"Overlap of the two embeddings: {embed_overlap} orbitals (perturbations added there)")

        _section("Spin polarization")
        print(f"Pristine host:      max |Hup-Hdn| {1000 * self.h0_splitting:.3f} meV (largest element)")
        for k, (d, mx) in enumerate(zip(data, max_deltas)):
            print(f"Defect {'ij'[k]} ({d['r'].label}):".ljust(20) + f"max |Hup-Hdn| {1000 * mx:.3f} meV "
                  f"in its single-defect file (delta_scale {self.delta_scale:g})")
        print(f"{'Reference:':20s}{self.reference_used} (s_i, s_j) = {self.spin_signs}"
              + (": defect j reversed (spin channels of its file swapped)"
                 if self.reference_used == "AFM" else ": both moments as in their single-defect files")
              + (f"; {self.reference_rule}" if self.reference_rule else ""))

        _report_defect_electrodes([(d["r"].label, d["ends"]) for d in data], tails or {},
                                  self.ends_tol, self.overlap_tol)

    # -- build ---------------------------------------------------------------
    def build(self, method: str = "liechtenstein_sup") -> Device:
        method = canonical_method(method)
        if method not in self.methods:
            raise ValueError(f"Superposition supports {self.methods}")
        lay = self.layout()
        Hhost, host_anchors = self._host(lay)
        hg = Hhost.geometry
        self._resolve_reference(hg, host_anchors)
        data = [self._prepare(s, hg, a) for s, a in zip(self.specs, host_anchors)]
        moment_report = self._finalize_vertices(data, hg, host_anchors)

        # Device atom order: host atoms, each adatom right after its host atom
        inserts: Dict[int, List[Tuple[int, int]]] = {}
        for k, d in enumerate(data):
            for a in d["adatoms"]:
                bonded = d["amap"][d["anchor"]]
                inserts.setdefault(int(bonded), []).append((k, a))
        atoms, xyz, host_a2dev = [], [], np.empty(hg.na, dtype=int)
        ad_a2dev: Dict[Tuple[int, int], int] = {}
        for ia in range(hg.na):
            host_a2dev[ia] = len(atoms)
            atoms.append(hg.atoms[ia]); xyz.append(hg.xyz[ia])
            for k, a in inserts.get(ia, []):
                ad_a2dev[(k, a)] = len(atoms)
                atoms.append(data[k]["H"].geometry.atoms[a]); xyz.append(data[k]["ad_xyz"][a])
        lattice = sisl.Lattice(hg.cell, nsc=[1, 1, 1])
        geom = sisl.Geometry(np.array(xyz), atoms=atoms, lattice=lattice)
        n = geom.no

        # Host matrices in device orbital indexing
        host_o2dev = np.concatenate([geom.firsto[host_a2dev[ia]] + np.arange(hg.atoms[ia].no)
                                     for ia in range(hg.na)])
        host_mats, S_host = _R0_blocks(Hhost)
        H0_dev = _reindex(host_mats[0], host_o2dev, n)
        S0_dev = None if S_host is None else _reindex(S_host, host_o2dev, n)
        avg_sum = sparse.csr_matrix((n, n))
        diff_sum = sparse.csr_matrix((n, n))
        dS_sum = sparse.csr_matrix((n, n))
        touched_all = np.zeros(n, dtype=int)
        Deltas, orbs, shifts, rmss, anchors = [], [], [], [], []
        Deltas_own = []

        for k, d in enumerate(data):
            Hd, gd = d["H"], d["H"].geometry
            H_mats, S_def = _R0_blocks(Hd)
            if (S_def is None) != (S0_dev is None):
                raise ValueError(f"{d['spec'].label}: host and defect overlap conventions differ")
            # Defect orbital -> device orbital (-1: not in the device)
            def_o2dev = np.full(Hd.no, -1, dtype=int)
            emb_orb = np.zeros(Hd.no, dtype=bool)
            for a in range(gd.na):
                if a in d["adatoms"]:
                    dev_atom = ad_a2dev[(k, a)]
                elif d["amap"][a] >= 0:
                    dev_atom = host_a2dev[d["amap"][a]]
                else:
                    continue
                o = gd.a2o(a, all=True)
                def_o2dev[o] = geom.firsto[dev_atom] + np.arange(len(o))
                emb_orb[o] = a in d["embed"]
            shift, rms = self._align_shift(d, H0_dev, host_o2dev, def_o2dev, H_mats, S_def)
            d["max_delta"] = self.delta_scale * _max_abs(H_mats[0] - H_mats[1])
            d["ends"] = self._ends_of(d, H_mats, S_def, shift, host_mats, S_host, hg)
            S_eff = S_def if S_def is not None else sparse.identity(Hd.no, format="csr")
            sk = self.spin_signs[k]                 # reference: -1 reverses this defect
            H_up = H_mats[0] + shift * S_eff
            H_dn = H_mats[1] + shift * S_eff
            if sk < 0:
                H_up, H_dn = H_dn, H_up

            def embed(M):
                """Defect matrix entries inside the embedding, in device indices."""
                C = M.tocoo()
                keep = ((def_o2dev[C.row] >= 0) & (def_o2dev[C.col] >= 0)
                        & (emb_orb[C.row] | emb_orb[C.col]))
                return sparse.coo_matrix((C.data[keep], (def_o2dev[C.row[keep]],
                                                         def_o2dev[C.col[keep]])),
                                         shape=(n, n)).tocsr()

            dev_emb = np.zeros(n, dtype=bool)
            dev_emb[def_o2dev[emb_orb & (def_o2dev >= 0)]] = True
            dev_img = np.zeros(n, dtype=bool)
            dev_img[def_o2dev[def_o2dev >= 0]] = True

            def host_part(M):
                """Host entries replaced by the defect (same positions)."""
                C = M.tocoo()
                keep = dev_img[C.row] & dev_img[C.col] & (dev_emb[C.row] | dev_emb[C.col])
                return sparse.coo_matrix((C.data[keep], (C.row[keep], C.col[keep])),
                                         shape=(n, n)).tocsr()

            up, dn = embed(H_up), embed(H_dn)
            avg_sum = avg_sum + 0.5 * (up + dn) - host_part(H0_dev)
            diff_sum = diff_sum + (up - dn)
            if S0_dev is not None:
                dS_sum = dS_sum + embed(S_def) - host_part(S0_dev)
            touched_all += dev_emb

            # Vertex orbitals of this defect, device indices
            vorb = np.concatenate([gd.a2o(a, all=True) for a in sorted(d["vertex"])])
            orbs.append(def_o2dev[vorb].astype(int))
            # 'own' vertex: the splitting of this single-defect calculation
            D_own = (H_mats[0] - H_mats[1]).tocsr()[vorb][:, vorb].tocsr()
            D_own.eliminate_zeros()
            Deltas_own.append((sk * self.delta_scale) * D_own)   # signed (reference frame)
            shifts.append(shift); rmss.append(rms)
            anchors.append(int(host_a2dev[host_anchors[k]]))

        overlap = int(np.sum(touched_all > 1))
        if overlap:
            warnings.warn(f"Embedding regions overlap on {overlap} orbitals; the "
                          "perturbations are added there (superposition approximation)")
        check_disjoint(orbs[0], orbs[1], "superposition vertex")

        # Electrodes and interfaces (host cells, device indexing)
        HamL, HamR = self._electrodes()
        na0, nt = self.H0.na, self.n_tile
        left_atoms = np.arange(nt * na0)
        right_atoms = np.arange((lay["N"] - nt) * na0, lay["N"] * na0)
        to_orbs = lambda at: np.concatenate([geom.firsto[host_a2dev[a]] + np.arange(hg.atoms[a].no)
                                             for a in at])
        left_orbs, right_orbs = to_orbs(left_atoms), to_orbs(right_atoms)
        if np.any(touched_all[np.union1d(left_orbs, right_orbs)]):
            raise ValueError("Embedded perturbation reaches the electrode cells; "
                             "increase N_buffer/N_imp or set embed_radius")

        Hs = 0.5 * self.delta_scale * diff_sum
        # vertices='region': TOTAL spin splitting of the superposed device inside each
        # vertex region (includes the tail of the other defect), like Delta of a
        # two-defect DFT device. vertices='own': OWN splitting of each single-defect
        # calculation (Deltas_own), kept for testing.
        D_total = (self.delta_scale * diff_sum).tocsr()
        for o in orbs:
            D_loc = D_total[o][:, o].tocsr()
            D_loc.eliminate_zeros()
            Deltas.append(D_loc)
        H_nm_mat = (H0_dev + avg_sum).tocsr()
        S_dev = None if S0_dev is None else (S0_dev + dS_sum).tocsr()
        H_sp = sisl.Hamiltonian.fromsp(geom, [(H_nm_mat + Hs).tocsr(), (H_nm_mat - Hs).tocsr()],
                                       S=S_dev)
        H_nm = sisl.Hamiltonian.fromsp(geom, H_nm_mat, S=S_dev)

        resolved = tuple(d["r"] for d in data)
        dist, adist = _distances(geom, anchors, resolved)
        # Deltas: total splitting in each region; Deltas_own: own single-defect splitting
        chosen = (Deltas_own if self.vertices == "own" else Deltas, orbs)
        vertex_sets = {"rkky_sup": chosen, "liechtenstein_sup": chosen}
        dev = Device(self.kind, self.methods, H_sp, HamL, HamR, *_semi(self.axis),
                     left_orbs, right_orbs, resolved, tuple(anchors),
                     *vertex_sets[method], dist, adist, H_nm=H_nm,
                     info=dict(layout=tuple(lay.values()), n_dist=self.n_dist,
                               energy_shifts_eV=tuple(round(s, 6) for s in shifts),
                               align_rms_meV=tuple(round(1000 * r, 3) for r in rmss),
                               embedding_overlap_orbitals=overlap,
                               delta_scale=self.delta_scale,
                               vertices=self.vertices, reference=self.reference_used,
                               reference_rule=self.reference_rule, spin_signs=self.spin_signs,
                               region_moments_muB=moment_report, built_method=method,
                               region_text=self._region_text(), basis=self.basis),
                     nm_tol=self.nm_tol, vertex_sets=vertex_sets)
        tails = _vertex_tails({m: vertex_sets[m] for m in self.methods}, left_orbs, right_orbs)
        if not self.verbose:          # warnings also without the report
            _report_defect_electrodes([(d["r"].label, d["ends"]) for d in data], tails,
                                      self.ends_tol, self.overlap_tol, verbose=False)
        if self.verbose:
            _banner("Superposition", method)
            self._report_host(lay, H_sp, anchors, dist, adist, left_orbs, right_orbs)
            self._report_superposition(
                data, shifts, rmss, [d["max_delta"] for d in data], overlap,
                "inserted (explicit adatoms)", tails=tails)
            _report_vertices(self._region_text() + f"; vertices='{self.vertices}' (both methods)",
                             {method: vertex_sets[method]})
            print("Mulliken moment per region:\n" + format_moment_report(moment_report))
            _close()
        self.built = dev
        return dev

# ===========================================================================
# Single-defect vertices mapped onto a device
# ===========================================================================
def map_single_defect_vertex(spec, H_device, device_anchor: int, basis: str = "pz",
                             region: str = "disjoint", radius: float = 7.5, atom_mask=None,
                             tol: float = 0.25, partner_atoms=(), exclude_orbs=(),
                             verbose: bool = True, device_atoms=None, w_min: float = 0.0):
    """OWN Delta = H_up - H_down of one single-defect SP calculation, on a device.

    The single-defect Hamiltonian is pruned to `basis` keeping the adatom
    orbitals (spec.adatoms()), translated so that its anchor sits on
    `device_anchor`, and matched atom by atom and orbital by orbital:
    heavy atoms by in-plane position, adatoms by 3D position onto the explicit
    adatom of the device (no downfolding).

    region       : 'disjoint' (the atoms of the single-defect file that land on
                   `device_atoms`, the disjoint region of this defect on the device, and
                   whose ||Delta|| >= w_min), 'radius' (sphere around the anchor), 'square'
                   (xy square centred on anchor, radius = half-side), or 'atom_mask'
                   (atom indices of the FULL single-defect file).
    partner_atoms: device atoms of the OTHER defect; a species mismatch is
                   allowed only there (e.g. B of the partner on a carbon of
                   this file).
    exclude_orbs : device orbitals removed from the vertex (electrode
                   interfaces); the discarded |Delta| is reported.

    Returns Delta (compact csr), orb (device orbital indices), info (dict).
    """

    r = spec.resolve()
    H_full = read_hamiltonian(spec.file)
    if not H_full.spin.is_polarized:
        raise ValueError(f"{spec.label}: single-defect file must be spin polarized")
    dz2 = (dz2_atoms_from_host(H_full.geometry, r.anchor, H_device, device_anchor, tol,
                               lset=local_set(basis)) if is_local_basis(basis) else None)
    H_def, orig = prepare_spin_basis(H_full, basis=basis, keep_orbitals=spec.adatoms(),
                                        dz2_atoms=dz2)
    g = H_def.geometry
    anchor = pruned_index(orig, r.anchor)
    dist = np.linalg.norm(g.xyz - g.xyz[anchor], axis=1)
    region = check_region(region)
    if region == "disjoint":
        if device_atoms is None:
            raise ValueError("region='disjoint' needs device_atoms (the region on the device)")
        wanted = np.arange(g.na)          # filtered after the mapping
    elif region == "radius":
        wanted = np.flatnonzero(dist <= radius)
    elif region == "square":
        wanted = _square_region_atoms(g.xyz, anchor, radius)
    elif region == "atom_mask":
        wanted = np.array(sorted(pruned_index(orig, a) for a in np.atleast_1d(atom_mask)))
    gd = H_device.geometry
    shift = np.asarray(gd.xyz[device_anchor]) - np.asarray(g.xyz[anchor])
    Zd = np.asarray(gd.atoms.Z)
    heavy_dev = np.flatnonzero(np.isin(Zd, (5, 6, 7, 8, 9)))
    light_dev = np.flatnonzero(~np.isin(Zd, (5, 6, 7, 8, 9)))
    tree_h = cKDTree(gd.xyz[heavy_dev, :2])
    tree_l = cKDTree(gd.xyz[light_dev]) if len(light_dev) else None
    tree_all = cKDTree(gd.xyz)
    partner = set(int(a) for a in partner_atoms)
    ad_set = {pruned_index(orig, ia) for ia in spec.adatoms()}

    amap, unmapped, used = {}, [], {}
    for a in wanted:
        a = int(a)
        za = int(g.atoms.Z[a])
        if a == anchor:
            h = int(device_anchor)
        elif a in ad_set:
            # adatoms (any species, also heavy ones such as F or O sitting on top of
            # a carbon) are matched in 3D, never by their in-plane position
            d, k = tree_all.query(g.xyz[a] + shift)
            if d > tol:
                unmapped.append(a); continue
            h = int(k)
        elif za in (5, 6, 7, 8, 9):
            d, k = tree_h.query(g.xyz[a, :2] + shift[:2])
            if d > tol:
                unmapped.append(a); continue
            h = int(heavy_dev[k])
        else:
            if tree_l is None:
                unmapped.append(a); continue
            d, k = tree_l.query(g.xyz[a] + shift)
            if d > tol:
                unmapped.append(a); continue
            h = int(light_dev[k])
        if h in used:
            raise ValueError(f"{spec.label}: device atom {h} matched by atoms "
                             f"{used[h]} and {a}; lower tol")
        if Zd[h] != za and h not in partner:
            raise ValueError(f"{spec.label}: species mismatch, single-defect atom {a} "
                             f"(Z={za}) on device atom {h} (Z={Zd[h]})")
        dn = [o.name() for o in g.atoms[a].orbitals]
        hn = [o.name() for o in gd.atoms[h].orbitals]
        if dn != hn:
            raise ValueError(f"{spec.label}: orbital mismatch at single-defect atom {a} / "
                             f"device atom {h}: {dn} vs {hn}")
        amap[a] = h
        used[h] = a
    adatoms = {pruned_index(orig, ia) for ia in spec.adatoms()}
    missing_ad = sorted(adatoms - set(amap))
    if missing_ad:
        raise ValueError(f"{spec.label}: adatom {missing_ad} has no partner in the device "
                         f"within {tol} Å (relaxation differences? increase tol)")
    if unmapped and region != "disjoint":
        raise ValueError(f"{spec.label}: {len(unmapped)} vertex atoms are outside the "
                         f"device or not matched within {tol} Å: {unmapped[:10]}...")
    if region == "disjoint":
        allowed = set(int(a) for a in np.asarray(device_atoms, dtype=int))
        w = atom_delta_weights(H_def)
        amap = {a: h for a, h in amap.items()
                if h in allowed and (w[a] >= w_min or a in adatoms)}
        missing_ad = sorted(adatoms - set(amap))
        if missing_ad:
            raise ValueError(f"{spec.label}: the adatom is outside its disjoint region")

    mats, _ = _R0_blocks(H_def)
    D = (mats[0] - mats[1]).tocsr()
    atoms = sorted(amap)
    d_orb = np.concatenate([g.a2o(a, all=True) for a in atoms])
    v_orb = np.concatenate([gd.a2o(amap[a], all=True) for a in atoms])
    excl = np.isin(v_orb, np.asarray(exclude_orbs, dtype=int))
    D_full = D[d_orb][:, d_orb]
    dropped_max = 0.0
    if np.any(excl):
        Dx = D_full.tocsr()
        dropped = Dx[np.flatnonzero(excl)]
        dropped_max = float(np.max(np.abs(dropped.data))) if dropped.nnz else 0.0
    keep = ~excl
    D_loc = D_full.tocsr()[np.flatnonzero(keep)][:, np.flatnonzero(keep)].tocsr()
    D_loc.eliminate_zeros()
    orb = v_orb[keep].astype(int)

    # Fraction of the single-defect splitting captured by the vertex
    norm_all = sparse.linalg.norm(D) if D.nnz else 1.0
    captured = float(sparse.linalg.norm(D_loc) / norm_all) if norm_all else 1.0
    info = dict(label=spec.label, region=region, n_atoms=len(atoms),
                n_unmapped=len(unmapped), n_interface_orbitals_dropped=int(excl.sum()),
                max_dropped_meV=1000 * dropped_max, captured_fraction=captured)
    if verbose:
        print(f"{spec.label}: single-defect vertex, region '{region}': {len(atoms)} atoms, "
              f"{len(orb)} orbitals, ||Delta|| captured {100 * captured:.2f}%"
              + (f", {len(unmapped)} atoms outside the device" if unmapped else "")
              + (f", {int(excl.sum())} interface orbitals dropped "
                 f"(max |Delta| {1000 * dropped_max:.3f} meV)" if excl.any() else ""),
              flush=True)
    if dropped_max > 1.0e-3:
        warnings.warn(f"{spec.label}: |Delta| up to {1000 * dropped_max:.2f} meV on the "
                      "electrode interfaces was dropped; the device is too short for "
                      "this single-defect vertex")
    return D_loc, orb, info

# ===========================================================================
# Two-defect DFT device
# ===========================================================================
class DFTDevice(_BuilderPlotMixin):
    """Two-defect DFT device (spin-polarized FM or AFM file), pruned and aligned to the
    pristine electrodes. Used by 'liechtenstein' (LKAG) and 'frozen' (frozen-potential
    energy curve): both take G_up, G_dn of this one Hamiltonian, and the vertices
    Delta = H_up - H_dn of the same device in two disjoint regions. Adatoms are explicit
    (no downfolding).

    file           : spin-polarized two-defect file.
    H0             : pruned, aligned pristine cell (electrodes).
    defects        : (spec_i, spec_j) in the device file, or None to detect them
                     (defect_type 'adatom'/'heteroatom', expect=2, i = left). A spec may
                     hold several atoms (adatom group or substituted cluster).
    region, radius, atom_mask : vertex region: 'disjoint' (default: every device atom goes
                     to the NEAREST defect centre and is kept if its weight >= w_min; no
                     distance cutoff), 'radius', 'square' (xy half-side = radius) or
                     'atom_mask'; never overlapping (overlap = double counting).
    weight, w_min  : weight of region='disjoint': 'delta' (||Delta_aa||_F of the on-site
                     block of H_up - H_dn per atom, eV) or 'mulliken' (|m_a|, muB).
    assign         : only 'nearest' (the own clouds are unknown in a two-defect device).
    ends_tol, overlap_tol : warnings when, in the electrode regions of the device after
                     the alignment, the spin splitting or |dH| exceeds ends_tol (eV) or
                     |dS| exceeds overlap_tol.
    """

    kind = "dft"

    def __init__(self, file=None, H0=None, basis: str = "pz", defects=None,
                 defect_type: str = "adatom", species="H", Z=5,
                 z_thresh: float = 0.3, group_cutoff: float = 3.0, axis: int = 0,
                 n_tile: Optional[int] = None, tol: float = 0.1,
                 region: str = "disjoint", radius: float = 7.5, atom_mask=None,
                 align_tol: float = 0.2, max_offset_difference: float = 0.01,
                 nm_tol: float = 1e-3, verbose: bool = True, ends_tol: float = 1e-3,
                 overlap_tol: float = 1e-4, assign: Optional[str] = None,
                 weight: str = "delta", w_min: float = 1e-3,
                 mulliken_column: int = 2, adatom_group_cutoff: Optional[float] = None):
        if assign not in (None, "nearest"):
            raise ValueError("DFTDevice only supports assign='nearest' (Voronoi): the own "
                             "clouds of the two defects are not known in a two-defect device")
        if weight not in ("delta", "mulliken"):
            raise ValueError("weight must be 'delta' or 'mulliken'")
        if file is None or H0 is None:
            raise ValueError("DFTDevice needs the spin-polarized two-defect `file` and H0")
        self.weight, self.w_min = weight, float(w_min)
        self.mulliken_column = int(mulliken_column)
        self.file = Path(file)
        self.H0 = nonmagnetic(H0, nm_tol, "Pristine host H0")
        self.lset = local_set(basis)
        self.local_radii = []
        if is_local_basis(basis):
            # local basis: the local set only near the anchors, never at the electrode
            # interfaces (the pristine electrodes carry pz + dxz + dyz)
            self.H0 = trim_local(self.H0, (), self.lset)
        self.basis, self.axis = basis, int(axis)
        self.n_tile = electrode_tiling(self.H0, axis) if n_tile is None else int(n_tile)
        if defects is None:
            if defect_type == "adatom":
                defects = detect_adatoms(self.file, species=species, z_thresh=z_thresh,
                                         axis=axis, expect=2, group_cutoff=adatom_group_cutoff)
            elif defect_type == "heteroatom":
                defects = detect_heteroatoms(self.file, Z=Z, group_cutoff=group_cutoff,
                                             axis=axis, expect=2)
            else:
                raise ValueError("defect_type must be 'adatom' or 'heteroatom'")
        if len(defects) != 2:
            raise ValueError("Two defects are required")
        for s in defects:
            if Path(s.file).resolve() != self.file.resolve():
                raise ValueError(f"{s.label}: spec file differs from the device file")
        self.specs = tuple(defects)
        self.tol, self.region, self.radius, self.atom_mask = tol, check_region(region), radius, atom_mask
        self.align_tol, self.max_offset_difference = align_tol, max_offset_difference
        self.nm_tol, self.verbose = nm_tol, verbose
        self.ends_tol, self.overlap_tol = ends_tol, overlap_tol
        self.methods = ("liechtenstein", "frozen")

    # -- helpers ----------------------------------------------------------------
    def _load(self, keep, HamL):
        """Read, prune to the basis and align the device file to the electrode HamL."""
        H_full = read_hamiltonian(self.file)
        if not H_full.spin.is_polarized:
            raise ValueError(f"{self.file} is not spin polarized")
        local = None
        if is_local_basis(self.basis):
            # local set within R of both anchors ('opt': R of each anchor from the puckering
            # of the device file itself)
            local, self.local_radii = local_atoms_radii(
                H_full, parse_basis(self.basis)[1], [s.resolve().anchor for s in self.specs],
                lset=self.lset)
            self.local_count = len(local)
        H_dev, orig = prepare_spin_basis(H_full, basis=self.basis, keep_orbitals=keep,
                                         dz2_atoms=local)
        # align_defect_to_electrodes calls Hk(spin=...) on the electrode, which
        # recent sisl rejects for unpolarized matrices: give it a polarized copy.
        elec = HamL if HamL.spin.is_polarized else HamL.transform(spin="polarized")
        H_al, shift, info = align_defect_to_electrodes(
            H_dev, elec, axis=self.axis, tol=self.align_tol,
            max_offset_difference=self.max_offset_difference, verbose=False)
        _check_open_axes(H_al, self.axis, label="device")
        H_al.set_nsc([1, 1, 1])
        return H_full, H_al, orig, shift, info

    def _nearest_regions(self, geom, anchors, weights, w_min=None, exclude_orbs=(),
                         delta_weights=None):
        """Voronoi (nearest centre) regions on the device atoms, with w_min.

        Atoms of the electrode interfaces (exclude_orbs) never belong to a vertex: the
        lead self-energies sit there. The largest ||Delta_aa||_F dropped there is kept
        in self._dropped and reported (warning above ends_tol: the device is too short).
        """
        centres = np.array([np.asarray(geom.xyz[a]) + r.center_offset
                            for a, r in zip(anchors, (s.resolve() for s in self.specs))])
        w = np.array(weights, dtype=float)
        excl = np.unique(geom.o2a(np.asarray(exclude_orbs, dtype=int))) if len(exclude_orbs) else []
        if len(excl):
            if delta_weights is not None:
                self._dropped = float(np.max(np.asarray(delta_weights)[excl]))
            w[excl] = -1.0                              # below any w_min: never kept
        _, kept = partition(geom.xyz, centres, w,
                            assign="nearest", w_min=self.w_min if w_min is None else w_min)
        if len(excl):
            kept = [np.setdiff1d(k, excl) for k in kept]
        return kept

    # -- build ------------------------------------------------------------------
    def build(self, method: str = "liechtenstein") -> Device:
        method = canonical_method(method)
        if method not in self.methods:
            raise ValueError(f"DFTDevice supports {self.methods}")
        elec = self.H0.tile(self.n_tile, self.axis)
        HamL, HamR = elec, elec.copy()
        keep = keep_orbitals_for(self.specs)
        resolved = tuple(s.resolve() for s in self.specs)
        self._dropped = None
        H_full, H_sp, orig, shift, info = self._load(keep, HamL)
        anchors = [pruned_index(orig, r.anchor) for r in resolved]
        dist, adist = _distances(H_sp.geometry, anchors, resolved)
        dev = Device(self.kind, self.methods, H_sp, HamL, HamR, *_semi(self.axis),
                     np.asarray(info["left_orbs"], dtype=int),
                     np.asarray(info["right_orbs"], dtype=int),
                     resolved, tuple(anchors), [], [], dist, adist,
                     info=dict(energy_shift_eV=round(float(shift), 6),
                               original_atoms=orig, basis=self.basis),
                     nm_tol=self.nm_tol)

        # Vertices: Delta = H_up - H_dn of the device in two disjoint regions
        g_sp = H_sp.geometry
        moments, src = moments_or_none(self.file, na=H_full.na, column=self.mulliken_column,
                                       required=self.weight == "mulliken")
        m_dev = np.asarray(moments, dtype=float)[np.asarray(orig, dtype=int)]
        if self.region == "disjoint":
            wd = atom_delta_weights(H_sp)
            w = wd if self.weight == "delta" else np.abs(m_dev)
            interfaces = np.union1d(info["left_orbs"], info["right_orbs"])
            kept = self._nearest_regions(g_sp, anchors, w, exclude_orbs=interfaces,
                                         delta_weights=wd)
            region_kw = [dict(region="atom_mask",
                              atom_mask=[int(orig[a]) for a in kept[k]]) for k in range(2)]
        else:
            region_kw = [dict(region=self.region, radius=self.radius,
                              atom_mask=self.atom_mask)] * 2
        Deltas, orbs = [], []
        for spec, a, kw in zip(self.specs, anchors, region_kw):
            D, orb, _ = extract_single_Delta(
                H_host=H_sp, H_polarized_file=str(self.file), host_anchor=a,
                basis=self.basis, tol=self.tol, **kw,
                **spec.delta_kwargs("liechtenstein", companions=self.specs))
            Deltas.append(sparse.csr_matrix(D))
            orbs.append(np.asarray(orb, dtype=int))
        region_atoms = [np.unique(g_sp.o2a(o)) for o in orbs]
        moment_report = region_moment_report({f"device ({src})": m_dev}, region_atoms)
        dev.info["region_moments_muB"] = moment_report
        overlap = np.intersect1d(orbs[0], orbs[1]).size
        if overlap:                  # never allowed (double counting)
            raise ValueError(f"The vertex regions share {overlap} orbitals; both vertices come "
                             "from the same Hamiltonian, so they must be disjoint (region "
                             f"'radius' below about {adist / 2:.2f} Ang, or 'atom_mask')")
        for m in self.methods:
            dev.vertex_sets[m] = (Deltas, orbs)
        dev.info["built_method"] = method
        dev.info["region_text"] = ("disjoint (nearest)" if self.region == "disjoint" else self.region)
        dev.Deltas, dev.orbs = dev.vertex_sets[method]
        electrode = {"device": _electrode_regions(H_sp, HamL, HamR, dev.left_orbs, dev.right_orbs)}
        tails = _vertex_tails({method: dev.vertex_sets[method]}, dev.left_orbs, dev.right_orbs)
        dev.info["electrode_regions_meV"] = {
            name: {side: (round(1000 * r[side]["spin"], 3), round(1000 * r[side]["dH"], 3))
                   for side in ("left", "right")} for name, r in electrode.items()}
        dropped_msg = []
        if self._dropped is not None:
            dev.info["interface_delta_dropped_meV"] = round(1000 * self._dropped, 3)
            if self._dropped > self.ends_tol:
                dropped_msg = [f"||Delta_aa||_F up to {1000 * self._dropped:.2f} meV on the electrode "
                               "interface atoms is left out of the vertices; the device is too "
                               "short for this spin cloud"]
        if self.verbose:
            _banner("DFTDevice", method)
            self._report_device(H_sp, info, anchors, dist, adist, dev)
        _report_electrode_regions(electrode, tails, self.ends_tol, self.overlap_tol,
                                  verbose=self.verbose)
        if self.verbose:
            if self.region == "disjoint":
                region = f"disjoint (nearest, {_weight_text(self.weight, self.w_min)})"
            else:
                region = self.region + (f" (R = {self.radius:.2f} Ang)" if self.region == "radius"
                                        else f" (half-side = {self.radius:.2f} Ang)" if self.region == "square"
                                        else "")
            _report_vertices(region, {method: dev.vertex_sets[method]})
            if self._dropped is not None:
                print(f"{'Interface atoms:':26s}excluded from the vertices, largest ||Delta_aa||_F "
                      f"{1000 * self._dropped:.3f} meV")
            print("Mulliken moment per region:\n" + format_moment_report(moment_report))
        _warn(dropped_msg, self.verbose)
        if self.verbose:
            _close()
        self.built = dev
        return dev

    def _report_device(self, H_sp, info, anchors, dist, adist, dev) -> None:
        """Pristine electrodes, the DFT device, its energy alignment, defect placement."""
        _section("Pristine host")
        print(f"Cell:               {self.H0.na} atoms, {self.H0.no} orbitals (basis {self.basis})")
        nsc = self.H0.tile(self.n_tile, self.axis).nsc[self.axis]
        print(f"Electrode tiling:   {self.n_tile} cell(s), nsc along transport: {nsc}")

        _section("DFT device")
        print(f"{'Device file:':20s}{self.file}")
        print(f"{'':20s}{H_sp.na} atoms, {H_sp.no} orbitals (basis {self.basis}), spin polarized")
        ef = FSM_LOG.get(str(self.file))
        if ef is not None:
            print(f"{'':20s}fixed spin moment: Fermi_up {ef[0]:+.6f}, Fermi_dn {ef[1]:+.6f} eV; "
                  f"uniform splitting {1000 * (ef[1] - ef[0]):+.3f} meV removed (fsm_correction)")
        print(f"Interface orbitals: L={len(dev.left_orbs)}, R={len(dev.right_orbs)}")
        if is_local_basis(self.basis):
            _report_local_basis(self.basis, self.local_radii, n_atoms=getattr(self, "local_count", None))

        _section("Device energy alignment")
        print("Alignment:          H -> H + delta*S, one common shift fitted on the device cells "
              "coupled to the electrodes")
        print(f"{'Device:':20s}delta {info['dev_eshift']:+.6f} eV (left {info['shift_left']:+.6f}, "
              f"right {info['shift_right']:+.6f}; difference "
              f"{1000 * abs(info['shift_left'] - info['shift_right']):.3f} meV)")
        print(f"{'':20s}on-site RMS residual left {1000 * info['rms_onsite_left']:.3f} / right "
              f"{1000 * info['rms_onsite_right']:.3f} meV, geometry mismatch left "
              f"{info['geometry_left']:.4f} / right {info['geometry_right']:.4f} Ang")

        _section("Defect placement")
        for k, (r, a) in enumerate(zip(dev.defects, anchors)):
            print(f"Defect {'ij'[k]}:           {r.label} ({r.kind}), anchor {r.anchor} in the device "
                  f"file -> device atom {a}")
        print(f"Distance:           {adist:.3f} Ang (anchors), {dist:.3f} Ang (centers)")

# ===========================================================================
# Density of states for every builder
# ===========================================================================
def compute_dos(obj, method: str, energies, eta: float = 0.01, orbitals=None,
                return_orbital_dos: bool = False, lead_eta: float = 1e-5, nk=(1, 0, 0),
                rhs_batch: int = 128, include_leads: bool = True, verbose: bool = False,
                comm=None, solver: str = "sparse"):
    """DOS of the reference used by `method`, for any builder output.

    obj    : Device (PristineTiled, Superposition, DFTDevice) or DysonSystem
             (SuperpositionDyson).
    method : selects the reference Hamiltonian
             'rkky'                          pristine device
             'rkky_sup'                      nonmagnetic reference (one channel)
             'liechtenstein', 'liechtenstein_sup' (and 'lkag', 'lkag_sup')
                                             spin up and down
    Device     -> calculate_dos_embedding on the same A = zS - H - Sigma as the
                  exchange (Mulliken DOS, -Im diag(G S)/pi); orbitals=None gives
                  the total device DOS.
    DysonSystem -> DOS projected on the defect region R, plus the orbitals of
                  downfolded adatoms (see dos_dyson).
    orbitals : Device only. None -> all device orbitals (total DOS); 'region' ->
               the defect regions (union of the vertex orbitals of `method`, as
               the region R of the Dyson DOS); or an array of device orbitals.
               The cost is proportional to the number of orbitals.
    comm     : optional MPI communicator; the energies are distributed over the
               ranks, rank 0 returns the dict and the other ranks None.
    solver   : DysonSystem only, 'sparse' (default) or 'dyson'.
    Returns a dict with 'energies', 'spins', 'dos' (nspin, nE), 'orbital_dos', ...
    """
    if type(obj).__name__ == "DysonSystem":

        return dos_dyson(obj, method, energies, eta=eta, lead_eta=lead_eta, solver=solver,
                         comm=comm)

    kw = obj.exchange_kwargs(method)
    if isinstance(orbitals, str):
        if orbitals != "region":
            raise ValueError("orbitals must be None, 'region' or an array of device orbitals")
        regs = kw.get("regions") or obj.vertices(method)[1]     # regions, not LP supports
        orbitals = np.union1d(*[np.asarray(o) for o in regs])
    return calculate_dos_embedding(
        method=kw["method"], H_ref=kw["H_ref"], HamL=kw["HamL"], semi_L=kw["semi_L"],
        HamR=kw["HamR"], semi_R=kw["semi_R"], energies=energies, nk=nk,
        left_orbs=kw["left_orbs"], right_orbs=kw["right_orbs"],
        spin_independent_leads=True, eta=eta, lead_eta=lead_eta, orbitals=orbitals,
        rhs_batch=rhs_batch, return_orbital_dos=return_orbital_dos,
        include_leads=include_leads, verbose=verbose, comm=comm)


# ============================================================================
# Superposition reference: Dyson system (folded adatoms, sparse device) and its DOS
# ============================================================================
# The pristine device enters once per energy, the defects through a perturbation on the
# defect region R:  G = (A_0 - U)^(-1),  A_0 = zS - H_0 - Sigma_leads,
#     U_s(z) = dH_s - z dS + sum_adatoms Sigma_A,s(z)          (exact Dyson equation)
# with dH, dS the superposed single-defect perturbations and Sigma_A the self-energy of a
# downfolded adatom group, Sigma_A(z) = (H_CA - z S_CA)(z S_AA - H_AA)^(-1)(H_AC - z S_AC).
#   rkky_sup           G of V = V_i + V_j (spin-averaged; Sigma_A of the average adatom)
#   liechtenstein_sup  G_s of V_s = sum_d (V_d + s s_d Delta_d / 2)
# Reference: every single-defect file carries its moment along +z; reference='AFM' reverses
# defect j (spin channels swapped, Delta_j -> -Delta_j, folded adatom included), 'auto' takes
# Lieb's ground state (FM on the same sublattice, AFM on opposite ones; Lieb, PRL 62, 1201
# (1989)). The vertices are the signed fields of the reference, so the AFM kernel equals -J;
# calculate_exchange_dyson multiplies it by s_i s_j (J = (E_FM - E_AFM)/2 from both).
# Vertices: 'region' (default) = total Delta_i + Delta_j of the superposed state inside each
# disjoint region (the force theorem rotates each region's field rigidly, partner tail
# included, as for a two-defect DFT device); 'own' = own Delta of each file (independent
# insertions, the textbook RKKY vertex). Default 'region' for every method (rkky, rkky_sup,
# liechtenstein_sup, frozen_sup), so that the three methods share vertices and regions.
# Downfolding is exact (Loewdin partitioning): rkky_sup / liechtenstein_sup equal the explicit
# Superposition builder to machine precision. Vertex term of a folded adatom:
# liechtenstein_sup Sigma_up - Sigma_dn (exact), rkky_sup its first-order part 'linear'
# (exact at second order; 'full' warns), rkky none (G0 does not couple the adatom).
# Solvers: 'sparse' (default) one sparse LU per spin and energy with right-hand sides on the
# vertex orbitals only (G_ji = G_ij^T when A is complex symmetric, checked per energy;
# otherwise the second column set is solved with the same LU); 'dyson': dense Dyson solve
# on R, G_RR = (1 - G0_RR U)^(-1) G0_RR (reference implementation, O(|R|^3)).
DYSON_METHODS = ("rkky", "rkky_sup", "liechtenstein_sup")

_ALIASES = {"lkag_sup": "liechtenstein_sup"}

_CHECK_METHODS = ()                 # (rkky is a regular method of the Dyson system since 8 Dec 2026)

def _adatom_symbol(resolved) -> str:
    """Element symbol of the (first) defect atom of a ResolvedDefect (adatom species)."""
    import sisl
    try:
        return str(sisl.Atom(int(resolved.Z[0])).symbol)
    except Exception:
        return "adatom"

def _method(name: str, internal_checks: bool = False) -> str:
    m = name.lower().strip()
    m = _ALIASES.get(m, m)
    allowed = DYSON_METHODS + (_CHECK_METHODS if internal_checks else ())
    if m not in allowed:
        hint = ""
        raise ValueError(f"Unknown Dyson method '{name}'. Use one of {DYSON_METHODS}{hint}")
    return m

# ===========================================================================
# Downfolded adatom
# ===========================================================================
@dataclass(eq=False)
class FoldedAdatom:
    """Blocks of one adatom (aligned, delta-scaled) and its coupled carbons.

    Explicit split (8 Dec 2026): the adatom is split into chemistry (spin-averaged blocks) and
    magnetism (up - dn blocks) BEFORE it is folded, like every other atom (V_x is a Hamiltonian
    average). With P = H_CA - z S_CA, R = H_AC - z S_AC, g = (z S_AA - H_AA)^-1:
      sigma(z, 'avg')  Sigma_A[H_avg]: the adatom in the spin-averaged reference G_V (rkky_sup)
      sigma(z, s)      Sigma_A^s: the adatom in the spin-s reference G^s (liechtenstein_sup)
      vertex_full      Sigma^up - Sigma^dn: exact LKAG vertex (all orders in Delta)
      vertex_linear    its first-order part: exact at second order (rkky_sup)
    Note Sigma_A[H_avg] != (Sigma^up + Sigma^dn)/2 (folding is nonlinear); the latter would be
    the 'folded split', which makes the truncated methods depend on which orbitals are folded.
    rkky (bare G0) uses none of these: G0 does not couple the adatom to the carbons."""
    owner: int                      # defect index (0 = i, 1 = j)
    c_loc: np.ndarray               # coupled carbon orbitals, local indices in R
    H_CH: List[np.ndarray]          # per spin
    H_HC: List[np.ndarray]
    H_HH: List[np.ndarray]
    S_CH: np.ndarray
    S_HC: np.ndarray
    S_HH: np.ndarray

    def _blocks(self, z, spin):
        if spin == "avg":
            H_CH = 0.5 * (self.H_CH[0] + self.H_CH[1])
            H_HC = 0.5 * (self.H_HC[0] + self.H_HC[1])
            H_HH = 0.5 * (self.H_HH[0] + self.H_HH[1])
        else:
            H_CH, H_HC, H_HH = self.H_CH[spin], self.H_HC[spin], self.H_HH[spin]
        P = H_CH - z * self.S_CH
        Q = z * self.S_HH - H_HH
        R = H_HC - z * self.S_HC
        return P, Q, R

    def sigma(self, z, spin):
        """Sigma_A(z) for spin 0/1, or of the spin-averaged blocks ('avg')."""
        P, Q, R = self._blocks(z, spin)
        return P @ np.linalg.solve(Q, R)

    def vertex_full(self, z):
        """Sigma_up - Sigma_dn (exact LKAG vertex correction)."""
        return self.sigma(z, 0) - self.sigma(z, 1)

    def vertex_linear(self, z):
        """Term of Sigma_up - Sigma_dn linear in Delta, around the averaged blocks."""
        P, Q, R = self._blocks(z, "avg")
        dCH = self.H_CH[0] - self.H_CH[1]
        dHC = self.H_HC[0] - self.H_HC[1]
        dHH = self.H_HH[0] - self.H_HH[1]
        QiR = np.linalg.solve(Q, R)
        PQi = np.linalg.solve(Q.T, P.T).T
        return dCH @ QiR + PQi @ dHC + PQi @ dHH @ QiR

# ===========================================================================
# System
# ===========================================================================
@dataclass(eq=False)
class DysonSystem(_PlotMixin):
    """Pristine device, electrodes and the superposed perturbation on R."""
    H: "object"                          # pristine tiled device (sisl, nonmagnetic)
    HamL: "object"
    HamR: "object"
    semi_L: str
    semi_R: str
    left_orbs: np.ndarray
    right_orbs: np.ndarray
    R: np.ndarray                        # device orbitals of the defect region
    dH_avg: "sparse.csr_matrix"          # (nR, nR) scalar perturbation V_1 + V_2
    dH_diff: "sparse.csr_matrix"         # (nR, nR) s_1 Delta_1 + s_2 Delta_2 (delta-scaled)
    dS: Optional["sparse.csr_matrix"]    # (nR, nR) overlap change or None
    adatoms: List[FoldedAdatom]
    loc: List[np.ndarray]                # vertex orbitals of i and j (local in R)
    vertex_own: List["sparse.csr_matrix"]    # static own Delta on loc[k]
    vertex_total: List["sparse.csr_matrix"]  # static total Delta on loc[k]
    defects: tuple
    anchors: tuple
    distance: float
    anchor_distance: float
    downfold: bool
    info: Dict = field(default_factory=dict)
    # s_k Delta_k of each defect embedded on R (crossing bonds of the LP of vertices='own')
    own_fields: Optional[List["sparse.csr_matrix"]] = None
    # Vertex projection applied by oj_exchange.project_vertices ('lp': loc are the supports,
    # vertex_data['regions'] the regions, vertex_data[model] the LP pieces per defect)
    vertex_data: Dict = field(default_factory=dict)

    methods = DYSON_METHODS

    @property
    def orbs(self):
        """Vertex orbitals of i and j in device indices (supports with vertex='lp')."""
        return [self.R[l] for l in self.loc]

    @property
    def regions(self):
        """Vertex regions of i and j, local in R (= loc unless an LP projection was applied)."""
        return list(self.vertex_data.get("regions", self.loc))

    def summary(self) -> str:
        lines = [f"Dyson superposition system: device {self.H.na} atoms / {self.H.no} orbitals, "
                 f"defect region R = {len(self.R)} orbitals, downfold={self.downfold}",
                 f"  methods: {', '.join(self.methods)}",
                 f"  folded adatoms: {len(self.adatoms)}"]
        for d, a, l, Do, Dt in zip(self.defects, self.anchors, self.loc,
                                   self.vertex_own, self.vertex_total):
            lines.append(f"  {d.label}: anchor atom {a}, {len(l)} vertex orbitals, "
                         f"max|Delta| own {_max_abs(Do):.4f} / total {_max_abs(Dt):.4f} eV")
        lines.append(f"  distance: {self.anchor_distance:.3f} Ang (anchors), "
                     f"{self.distance:.3f} Ang (centers)")
        for k, v in self.info.items():
            if np.isscalar(v) or isinstance(v, (tuple, str)):
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)

# ===========================================================================
# Builder
# ===========================================================================
class SuperpositionDyson(Superposition):
    """Superposition of two single-defect calculations, for Dyson-equation methods.

    Same inputs as Superposition (layout, alignment, embed_radius, vertex region,
    delta_scale), plus

    downfold : None (default) -> True if a defect is an adatom.
               True  -> adatoms folded into their carbons (exact Loewdin partitioning):
                        G_V carries Sigma_A[spin-averaged blocks], G^s carries Sigma_A^s,
                        the vertices the adatom splitting seen from the carbons
                        (rkky_sup: first order, liechtenstein_sup: all orders).
                        'rkky' (bare G0) has no adatom term; there downfold only keeps
                        the coupled carbons in the adatom's own region, as for the
                        other methods, so all methods share the same vertex regions.
               False -> adatoms removed from the reference (their effect on the
                        carbons stays in V_x and Delta_x).
    vertices : default vertex choice of every method of the system: 'region'
               (default, total Delta in each region) or 'own' (own single-defect
               Delta); can be overridden in calculate_exchange_dyson.
    reference: 'FM' (default), 'AFM' (defect j reversed, see the module
               docstring) or 'auto' (adatoms: FM for anchors on the same sublattice,
               AFM for opposite sublattices, Lieb's rule for the ground state); the
               vertices are signed, so with 'AFM' the kernel is -J;
               calculate_exchange_dyson applies the sign s_i s_j itself.

    Default region 'disjoint' (inherited): every atom belongs to one defect
    ('dominant' own cloud by default, or 'nearest'), so the vertices never overlap.
    With downfold the carbons coupled to each adatom must lie in its own region,
    otherwise the build stops (the defects are too close for downfolding).

    build() returns a DysonSystem for calculate_exchange_dyson and dos_dyson;
    no method is chosen at build time.
    """

    kind = "superposition_dyson"
    methods = DYSON_METHODS

    def __init__(self, H0, defects, n_dist: int, basis: str = "pz",
                 downfold: Optional[bool] = None, **kwargs):
        super().__init__(H0, defects, n_dist, basis=basis, **kwargs)
        # None: fold adatoms (explicit split, exact), nothing to fold for heteroatoms
        if downfold is None:
            downfold = any(getattr(sp, "kind", "") == "adatom" for sp in self.specs)
        self.downfold = bool(downfold)
        self.adatom_in_vertex = self.downfold      # removed (not in any vertex) otherwise

    def build(self, method: Optional[str] = None) -> DysonSystem:
        lay = self.layout()
        Hhost, host_anchors = self._host(lay)
        hg = Hhost.geometry
        self._resolve_reference(hg, host_anchors)       # reference='auto'
        n = Hhost.no
        host_mats, S_host = _R0_blocks(Hhost)
        H0m = host_mats[0]
        lam = self.delta_scale

        dH_avg = sparse.csr_matrix((n, n))
        dH_diff = sparse.csr_matrix((n, n))
        dS = sparse.csr_matrix((n, n))
        support = np.zeros(n, dtype=int)
        per_defect, folded, shifts, rmss, own_dev = [], [], [], [], []

        ds = [self._prepare(spec, hg, a) for spec, a in zip(self.specs, host_anchors)]
        protected = [self._coupled_host_atoms(d) for d in ds] if self.downfold else None
        moment_report = self._finalize_vertices(ds, hg, host_anchors, protected)
        for k, (spec, h_anchor) in enumerate(zip(self.specs, host_anchors)):
            d = ds[k]
            Hd, gd = d["H"], d["H"].geometry
            H_mats, S_def = _R0_blocks(Hd)
            if (S_def is None) != (S_host is None):
                raise ValueError(f"{spec.label}: host and defect overlap conventions differ")
            # defect orbital -> device orbital (heavy mapped atoms only)
            o2dev = np.full(Hd.no, -1, dtype=int)
            emb = np.zeros(Hd.no, dtype=bool)
            for a in range(gd.na):
                if a in d["adatoms"] or d["amap"][a] < 0:
                    continue
                o = gd.a2o(a, all=True)
                o2dev[o] = hg.firsto[d["amap"][a]] + np.arange(len(o))
                emb[o] = a in d["embed"]
            shift, rms = self._align_shift(d, H0m, None, o2dev, H_mats, S_def)
            d["max_delta"] = lam * _max_abs(H_mats[0] - H_mats[1])
            d["ends"] = self._ends_of(d, H_mats, S_def, shift, host_mats, S_host, hg)
            S_eff = S_def if S_def is not None else sparse.identity(Hd.no, format="csr")
            avg = 0.5 * (H_mats[0] + H_mats[1]) + shift * S_eff
            # reference: s_k = -1 reverses this defect (spin channels swapped), so the
            # superposed splitting, the own vertex and the adatom spin blocks are signed
            diff = (self.spin_signs[k] * lam) * (H_mats[0] - H_mats[1])
            H_up, H_dn = (avg + 0.5 * diff).tocsr(), (avg - 0.5 * diff).tocsr()

            def embed(M):
                C = M.tocoo()
                keep = ((o2dev[C.row] >= 0) & (o2dev[C.col] >= 0)
                        & (emb[C.row] | emb[C.col]))
                return sparse.coo_matrix((C.data[keep], (o2dev[C.row[keep]],
                                                         o2dev[C.col[keep]])),
                                         shape=(n, n)).tocsr()
            dev_emb = np.zeros(n, dtype=bool); dev_emb[o2dev[emb & (o2dev >= 0)]] = True
            dev_img = np.zeros(n, dtype=bool); dev_img[o2dev[o2dev >= 0]] = True

            def host_part(M):
                C = M.tocoo()
                keep = dev_img[C.row] & dev_img[C.col] & (dev_emb[C.row] | dev_emb[C.col])
                return sparse.coo_matrix((C.data[keep], (C.row[keep], C.col[keep])),
                                         shape=(n, n)).tocsr()

            up, dn = embed(H_up), embed(H_dn)
            dH_avg = dH_avg + 0.5 * (up + dn) - host_part(H0m)
            dH_diff = dH_diff + (up - dn)
            own_dev.append((up - dn).tocsr())          # s_k Delta_k (LP of vertices='own')
            if S_host is not None:
                dS = dS + embed(S_def) - host_part(S_host)
            support += dev_emb

            # vertex orbitals (heavy atoms of the vertex region)
            v_atoms = sorted(a for a in d["vertex"] if a not in d["adatoms"])
            v_def = np.concatenate([gd.a2o(a, all=True) for a in v_atoms])
            if np.any(o2dev[v_def] < 0):
                raise ValueError(f"{spec.label}: vertex orbitals outside the device")
            own = diff[v_def][:, v_def].toarray()
            v_dev = o2dev[v_def]

            # downfolded adatoms
            fold = []
            if self.downfold and len(d["adatoms"]):
                # All adatoms of this defect are folded TOGETHER (Loewdin partitioning of
                # the union A, adatom-adatom blocks kept): one FoldedAdatom per defect.
                group = sorted(d["adatoms"])
                outside = [x for x in group if x not in d["vertex"]]
                if outside:
                    raise ValueError(f"{spec.label}: adatom(s) {outside} must lie inside the "
                                     "vertex region (increase radius)")
                h = np.concatenate([gd.a2o(x, all=True) for x in group])
                heavy = set(np.flatnonzero(o2dev >= 0).tolist())
                coupled = np.zeros(Hd.no, dtype=bool)
                for M in (H_up, H_dn, S_eff):
                    Mc = M.tocsr()
                    coupled[np.unique(Mc[:, h].nonzero()[0])] = True
                    coupled[np.unique(Mc[h, :].nonzero()[1])] = True
                coupled[h] = False
                others = [o for o in np.flatnonzero(coupled) if o not in heavy]
                if others:
                    raise ValueError(f"{spec.label}: adatom(s) {group} couple to orbitals "
                                     f"outside the device: {others[:5]}")
                c = np.flatnonzero(coupled)
                blk = lambda M, r_, c_: M.tocsr()[r_][:, c_].toarray()
                fold.append(dict(owner=k, c_dev=o2dev[c],
                                 H_CH=[blk(H_up, c, h), blk(H_dn, c, h)],
                                 H_HC=[blk(H_up, h, c), blk(H_dn, h, c)],
                                 H_HH=[blk(H_up, h, h), blk(H_dn, h, h)],
                                 S_CH=blk(S_eff, c, h), S_HC=blk(S_eff, h, c),
                                 S_HH=blk(S_eff, h, h)))
            per_defect.append(dict(spec=spec, d=d, v_dev=v_dev, own=own, fold=fold,
                                   anchor=int(host_anchors[k])))
            folded += fold
            shifts.append(shift); rmss.append(rms)

        overlap = int(np.sum(support > 1))
        # Region R: every orbital touched by the perturbation or a vertex
        touched = set()
        for M in (dH_avg, dH_diff, dS):
            r_, c_ = M.nonzero(); touched.update(r_.tolist()); touched.update(c_.tolist())
        for p in per_defect:
            touched.update(p["v_dev"].tolist())
        for f in folded:
            touched.update(f["c_dev"].tolist())
        R = np.array(sorted(touched), dtype=int)
        locmap = {o: i for i, o in enumerate(R.tolist())}
        to_loc = lambda arr: np.array([locmap[int(o)] for o in arr], dtype=int)

        HamL, HamR = self._electrodes()
        nl = HamL.no
        left, right = np.arange(nl), np.arange(n - nl, n)
        if np.intersect1d(R, np.union1d(left, right)).size:
            raise ValueError("Defect region reaches the electrode cells; increase "
                             "N_buffer/N_imp or set embed_radius")

        sub = lambda M: M.tocsr()[R][:, R].tocsr()
        dH_avg_R, dH_diff_R = sub(dH_avg), sub(dH_diff)
        dS_R = sub(dS) if S_host is not None else None

        adatoms = [FoldedAdatom(owner=f["owner"], c_loc=to_loc(f["c_dev"]), H_CH=f["H_CH"],
                                H_HC=f["H_HC"], H_HH=f["H_HH"], S_CH=f["S_CH"],
                                S_HC=f["S_HC"], S_HH=f["S_HH"]) for f in folded]
        loc, own_v, tot_v = [], [], []
        for k, p in enumerate(per_defect):
            # vertex region = heavy vertex orbitals + carbons coupled to own adatoms
            extra = [f["c_dev"] for f in p["fold"]]
            v_all = np.union1d(p["v_dev"], np.concatenate(extra)) if extra else np.sort(p["v_dev"])
            l = to_loc(v_all)
            pos = np.searchsorted(v_all, p["v_dev"])
            C = sparse.coo_matrix(p["own"])
            own = sparse.coo_matrix((C.data, (pos[C.row], pos[C.col])), shape=(len(l), len(l))).tocsr()
            loc.append(l)
            own_v.append(own)
            tot_v.append(dH_diff_R[l][:, l].tocsr())

        n_shared = int(np.intersect1d(loc[0], loc[1]).size)
        if n_shared:
            raise ValueError(f"The vertex regions of the two defects share {n_shared} orbitals "
                             "(static part + downfolded carbons). Overlapping regions double "
                             "count the exchange; use region='disjoint' or smaller regions.")
        resolved = tuple(p["d"]["r"] for p in per_defect)
        anchors = tuple(p["anchor"] for p in per_defect)
        dist, adist = _distances(hg, anchors, resolved)
        system = DysonSystem(
            Hhost, HamL, HamR, *_semi(self.axis), left, right, R, dH_avg_R, dH_diff_R,
            dS_R, adatoms, loc, own_v, tot_v, resolved, anchors, dist, adist,
            self.downfold,
            info=dict(layout=tuple(lay.values()), n_dist=self.n_dist,
                      energy_shifts_eV=tuple(round(s, 6) for s in shifts),
                      align_rms_meV=tuple(round(1000 * r, 3) for r in rmss),
                      embedding_overlap_orbitals=overlap, delta_scale=lam,
                      vertex_overlap_orbitals=0, reference=self.reference_used,
                      reference_rule=self.reference_rule, spin_signs=self.spin_signs,
                      vertices=self.vertices, region_moments_muB=moment_report,
                      region_text=self._region_text(), basis=self.basis),
            own_fields=[sub(M) for M in own_dev])
        data = [p["d"] for p in per_defect]
        tails = _vertex_tails({"own": (own_v, list(system.orbs)), "region": (tot_v, list(system.orbs))},
                              left, right)
        if not self.verbose:          # warnings also without the report
            _report_defect_electrodes([(d["r"].label, d["ends"]) for d in data], tails,
                                      self.ends_tol, self.overlap_tol, verbose=False)
        if self.verbose:
            _banner("SuperpositionDyson", "rkky_sup / liechtenstein_sup")
            self._report_host(lay, Hhost, anchors, dist, adist, left, right)
            self._report_superposition(
                data, shifts, rmss, [d["max_delta"] for d in data], overlap,
                "folded into their carbons (Dyson; rkky: not used)" if self.downfold
                else "removed from the reference",
                tails=tails)
            _section("Defect region R")
            print(f"Orbitals in R:      {len(R)} of {n} device orbitals")
            print(f"R in electrode cells: {np.intersect1d(R, np.union1d(left, right)).size} orbitals")
            print(f"Overlap correction: {'yes' if dS_R is not None else 'no (orthogonal basis)'}")
            _report_vertices(self._region_text() + f"; static part; vertices='{self.vertices}' "
                             "(default of every method of this system)",
                             {"region": (tot_v, list(system.orbs)),
                              "own": (own_v, list(system.orbs))})
            print("Mulliken moment per region:\n" + format_moment_report(moment_report))
            if adatoms:
                _section("Folded adatoms")
                for ad in adatoms:
                    h_up = np.real(np.diag(ad.H_HH[0])).mean()
                    h_dn = np.real(np.diag(ad.H_HH[1])).mean()
                    sym = _adatom_symbol(resolved[ad.owner])
                    print(f"Defect {'ij'[ad.owner]} ({resolved[ad.owner].label}):".ljust(20)
                          + f"{ad.S_HH.shape[0]} {sym} orbital(s), {len(ad.c_loc)} coupled carbon orbital(s), "
                          f"max |H_CA| {_max_abs(np.asarray(ad.H_CH[0])):.3f} eV")
                    print(f"{'':20s}{sym} on-site (mean, host frame, reference spins) up {h_up:+.3f} / "
                          f"down {h_dn:+.3f} eV")
            _close()
        self.built = system
        return system

# ===========================================================================
# Exchange
# ===========================================================================
class _SparseDevice:
    """Device-sized sparse pieces of U(z) (solver='sparse')."""

    def __init__(self, system: DysonSystem):
        n, R = system.H.no, system.R
        self.n, self.R, self.system = n, R, system

        def to_dev(M):
            C = sparse.coo_matrix(M)
            return sparse.coo_matrix((C.data, (R[C.row], R[C.col])), shape=(n, n)).tocsc()
        self.avg = to_dev(system.dH_avg).astype(complex)
        self.diff = to_dev(system.dH_diff).astype(complex)
        self.dS = to_dev(system.dS).astype(complex) if system.dS is not None else None
        self.ad_index = []
        for ad in system.adatoms:
            c = R[ad.c_loc]
            rows, cols = np.meshgrid(c, c, indexing="ij")
            self.ad_index.append((rows.ravel(), cols.ravel()))

    def U(self, z, spin):
        """Device-sized sparse U(z): spin 'nm' (G_V of rkky_sup: V_i + V_j - z dS + Sigma_A[H_avg])
        or 0/1 (G^s of liechtenstein_sup: + s Delta/2 and Sigma_A^s), folded adatoms included.
        rkky uses no U at all (pristine A0)."""
        if spin == "nm":
            M = self.avg.copy()
        else:
            M = self.avg + (0.5 if spin == 0 else -0.5) * self.diff
        if self.dS is not None:
            M = M - z * self.dS
        for ad, (rows, cols) in zip(self.system.adatoms, self.ad_index):
            blk = ad.sigma(z, "avg" if spin == "nm" else spin)
            M = M + sparse.coo_matrix((blk.ravel(), (rows, cols)), shape=(self.n, self.n))
        return M.tocsc()

def _columns(A, cols, n):
    """A^(-1) restricted to the given columns. A: sparse matrix (factorized here) or an
    existing SuperLU factor (reused, e.g. for two column sets of the same A)."""
    lu = A if hasattr(A, "solve") else splu(A.tocsc())
    rhs = np.zeros((n, len(cols)), dtype=complex)
    rhs[cols, np.arange(len(cols))] = 1.0
    return lu.solve(rhs)

# Relative tolerance of the complex-symmetry test of A = zS - H - Sigma (A^T = A when H, S are
# real symmetric: then G_ji = G_ij^T and half of the solves are saved). SIESTA Hamiltonians are
# symmetric only to their storage precision (|H - H^T| ~ 2e-8 eV, |S - S^T| ~ 2e-9 for the H-adatom
# devices, i.e. ~2e-9 relative to max|A|); the transposed block then differs from the solved one
# by ~1e-13 relative (tests, 5 Dec 2026). A complex Hamiltonian (k != 0, spin-orbit) fails the test
# by many orders of magnitude and is solved in full.
SYMMETRY_RTOL = 1e-8

def _is_complex_symmetric(A, tol: float = SYMMETRY_RTOL) -> bool:
    """True if max|A - A^T| <= tol * max(1, max|A|) (A sparse)."""
    d = (A - A.T).tocsr()
    return (float(np.max(np.abs(d.data))) if d.nnz else 0.0) <= tol * max(1.0, float(np.max(np.abs(A.data))))

def _dense(M):
    return M.toarray() if sparse.issparse(M) else np.asarray(M)

def _perturbation(system: DysonSystem, z, spin):
    """U(z) on R, dense (Dyson solver, DOS): spin 'nm' (rkky_sup) or 0/1 (LKAG)."""
    if spin == "nm":
        M = _dense(system.dH_avg).astype(complex)
    else:
        s = 1.0 if spin == 0 else -1.0
        M = _dense(system.dH_avg + 0.5 * s * system.dH_diff).astype(complex)
    if system.dS is not None:
        M = M - z * _dense(system.dS)
    for ad in system.adatoms:
        sig = ad.sigma(z, "avg" if spin == "nm" else spin)
        M[np.ix_(ad.c_loc, ad.c_loc)] += sig
    return M

# ===========================================================================
# Density of states of the defect region
# ===========================================================================
def dos_dyson(system: DysonSystem, method: str, energies, eta: float = 0.01,
              lead_eta: float = 1e-5, solver: str = "sparse", comm=None) -> Optional[dict]:
    """Mulliken DOS of the defect region R (and of folded adatoms) from Dyson.

    method : 'rkky_sup'          nonmagnetic reference H0 + V1 + V2 (one channel)
             'liechtenstein_sup' (or 'lkag_sup') spin up and down
             'rkky'              pristine host on the same region, for comparison
    For z = E + i*eta:  DOS_a(E) = -Im (G S)_aa / pi  for every orbital a of R.
    G includes the coupling of R to its overlap neighbours, the overlap change
    dS, and for folded adatoms the C-H overlap terms, so the values equal the
    Mulliken DOS of calculate_dos_embedding on the explicit Superposition device
    for the same orbitals. This is a DOS PROJECTED on R, not the total device DOS.

    Returns dict(energies, spins, dos (nspin, nE): sum over R and the adatom
    orbitals, orbital_dos (nspin, nE, nR), orbitals (device orbitals of R),
    adatom_dos (nspin, nE, n_adatom_orbitals) or None).
    solver: 'sparse' (default; sparse LU of A0 - U) or 'dyson' (dense Dyson on R).
    comm  : optional MPI communicator; energies distributed, result on rank 0
            (the other ranks return None).
    """

    m = _method(method, internal_checks=True)
    spins = ("nm",) if m in ("rkky", "rkky_sup") else (0, 1)
    E = np.asarray(energies, dtype=float)
    H = system.H
    n, R = H.no, system.R
    nR = len(R)
    Hm = sparse.csc_matrix(H.Hk(format="csr"), dtype=complex)
    Sm = sparse.csr_matrix(H.Sk(format="csr"), dtype=float)
    # R plus its overlap neighbours (needed for the Mulliken sum)
    Rp = np.union1d(R, np.unique(Sm[R].nonzero()[1]))
    posR = np.searchsorted(Rp, R)
    S_eff = Sm[R][:, Rp].toarray()                        # S_ab, a in R, b in Rp
    if system.dS is not None:
        S_eff[:, posR] += _dense(system.dS)               # perturbed overlap on R
    self_energy = recursive_leads_from_hamiltonians(
        H_device=H, HamL=system.HamL, semi_L=system.semi_L, HamR=system.HamR,
        semi_R=system.semi_R, left_orbs=system.left_orbs, right_orbs=system.right_orbs,
        eta=lead_eta, polarized_leads=False)
    rhs = np.zeros((n, len(Rp)), dtype=complex)
    rhs[Rp, np.arange(len(Rp))] = 1.0
    use_ad = m != "rkky" and len(system.adatoms) > 0
    n_h = sum(ad.S_HH.shape[0] for ad in system.adatoms) if use_ad else 0
    orb_dos = np.zeros((len(spins), len(E), nR))
    ad_dos = np.zeros((len(spins), len(E), n_h)) if use_ad else None
    if solver not in ("sparse", "dyson"):
        raise ValueError("solver must be 'sparse' or 'dyson'")
    sdev = _SparseDevice(system) if solver == "sparse" else None

    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    for ie in range(rank, len(E), size):              # energies distributed over the ranks
        z = E[ie] + 1j * eta
        A0 = (z * Sm - Hm - _lead_embedding(n, self_energy(z, np.zeros(3), 0))).tocsc()
        if solver == "dyson" or m == "rkky":
            X = splu(A0).solve(rhs)[Rp, :]                # G0(Rp, Rp)
            G0_RR, G0_RRp = X[np.ix_(posR, posR)], X[posR, :]
        for isp, spin in enumerate(spins):
            if m == "rkky":
                G_RRp = G0_RRp
            elif solver == "sparse":                      # G(R, Rp) of A0 - U directly
                G_RRp = splu((A0 - sdev.U(z, spin)).tocsc()).solve(rhs)[R, :]
            else:
                G_RRp = np.linalg.solve(np.eye(nR) - G0_RR @ _perturbation(system, z, spin),
                                        G0_RRp)
            GS = np.einsum("ab,ab->a", G_RRp, S_eff)      # (G S)_aa = sum_b G_ab S_ba
            if use_ad:
                G_RR = G_RRp[:, posR]
                k = 0
                for ad in system.adatoms:
                    P, Q, Rb = ad._blocks(z, "avg" if spin == "nm" else spin)
                    Qi = np.linalg.inv(Q)
                    c = ad.c_loc
                    G_cc = G_RR[np.ix_(c, c)]
                    G_cH = G_cc @ P @ Qi                  # G(C, H)
                    G_Hc = Qi @ Rb @ G_cc                 # G(H, C)
                    G_HH = Qi + Qi @ Rb @ G_cc @ P @ Qi   # G(H, H)
                    GS[c] += np.einsum("ah,ha->a", G_cH, ad.S_HC)
                    h_ds = np.einsum("hb,bh->h", G_HH, ad.S_HH) + np.einsum("hc,ch->h", G_Hc, ad.S_CH)
                    ad_dos[isp, ie, k:k + len(h_ds)] = -h_ds.imag / np.pi
                    k += len(h_ds)
            orb_dos[isp, ie] = -GS.imag / np.pi
    if comm is not None and size > 1:
        from mpi4py import MPI
        tot = np.zeros_like(orb_dos) if rank == 0 else None
        comm.Reduce(orb_dos, tot, op=MPI.SUM, root=0)
        orb_dos = tot
        if use_ad:
            tot_a = np.zeros_like(ad_dos) if rank == 0 else None
            comm.Reduce(ad_dos, tot_a, op=MPI.SUM, root=0)
            ad_dos = tot_a
        if rank != 0:
            return None
    dos = orb_dos.sum(axis=2) + (ad_dos.sum(axis=2) if use_ad else 0.0)
    return dict(energies=E, spins=("0",) if spins == ("nm",) else ("up", "down"),
                dos=dos, orbital_dos=orb_dos, orbitals=R.copy(), adatom_dos=ad_dos,
                is_total=False)


# ============================================================================
# DOS of a run (all builders)
# ============================================================================
def dos_curves(obj, method: str, builder_name: str, energies, eta: float = 0.01,
               orbitals="region", comm=None, solver: str = "sparse") -> Optional[dict]:
    """DOS of the reference of `method` and its comparison curve (rank 0; others None).

    rkky                         pristine host on the defect region R (Dyson system)
    rkky_sup, liechtenstein_sup  defect region R, compared with the pristine host on R
    liechtenstein                FM device, spin up and down
    orbitals: device builders, None (total DOS), 'region' (defect regions) or indices.
    With comm the energies are distributed over the ranks.
    """

    E = np.asarray(energies, dtype=float)
    kw = dict(eta=eta, comm=comm, solver=solver)
    if builder_name != "SuperpositionDyson":
        kw["orbitals"] = orbitals
    wanted = [(method, method)]
    if builder_name == "SuperpositionDyson" and method != "rkky":
        wanted.append(("pristine host (same region)", "rkky"))
    curves = {label: compute_dos(obj, m, E, **kw) for label, m in wanted}
    if comm is not None and comm.Get_rank() != 0:
        return None
    return curves

def save_dos(path, curves: dict, meta: Optional[dict] = None) -> None:
    """Write DOS curves to an .npz file (no pickle)."""
    names = list(curves)
    data = {"names": np.asarray(names, dtype="U64"),
            "energies": np.asarray(next(iter(curves.values()))["energies"])}
    for k, name in enumerate(names):
        data[f"dos_{k}"] = np.asarray(curves[name]["dos"])
        data[f"spins_{k}"] = np.asarray(curves[name]["spins"], dtype="U8")
        data[f"n_orbitals_{k}"] = np.asarray(len(curves[name].get("orbitals", ())))
    if meta:
        data["meta"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **data)

def load_dos(results_dir) -> Optional[dict]:
    """DOS curves saved by run_exchange(dos_energies=...), or None."""
    f = Path(results_dir) / "dos.npz"
    if not f.is_file():
        return None
    with np.load(f, allow_pickle=False) as z:
        E = z["energies"].copy()
        out = {}
        for k, name in enumerate(z["names"]):
            out[str(name)] = dict(energies=E, dos=z[f"dos_{k}"].copy(),
                                  spins=tuple(str(x) for x in z[f"spins_{k}"]))
        if "meta" in z.files:
            out["_meta"] = json.loads(str(z["meta"].item()))
    return out

