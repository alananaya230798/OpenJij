"""oj_periodic - OpenJij module 4: periodic LKAG and the TB2J bridge.

  PeriodicDFT / calculate_exchange_periodic : LKAG on the periodic two-defect DFT cell with
      its Monkhorst-Pack k grid along the ribbon (no electrodes). k and -k are folded
      exactly (time reversal, collinear): G(-k)_IJ = G(k)_JI^T, D(-k) = D(k)^T.
  run_tb2j / tb2j_from_run / region_J : TB2J (He et al., CPC 264, 107938 (2021)) on the SAME
      reduced sisl Hamiltonian, overlap and k grid, converted to the OpenJij convention:
          J_OpenJij(I, J) = -2 sum_{a in I, b in J, R} sign(m_a m_b) J^TB2J_ab(R)
      (TB2J: E = -sum_{i != j} J_ij e_i.e_j, pairs twice, J > 0 FM). Identical when the
      inter-atomic part of Delta inside each region is dropped (vertex_projection='atomic').
  Vertex projections as in the device methods (oj_device.VERTEX_MODES): 'lp' (default) adds
      half of every bond crossing a region surface, through the cell boundary too (the real-
      space field of all supercells), so the vertex lives on region + one bond shell.
TB2J, HamiltonIO and ase are optional: imported on first use of the bridge only.
"""
from __future__ import annotations
import numpy as np
import sisl
import time
from dataclasses import dataclass, field
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import splu
from typing import Dict, List, Tuple
import oj_device as ojd
import oj_exchange as oje
from oj_device import detect_adatoms, detect_heteroatoms, keep_orbitals_for, pruned_index

__all__ = ['PeriodicDFT', 'PeriodicDevice', 'TB2JResult', 'calculate_exchange_periodic', 'kgrid_from_fdf', 'magnetic_atoms_from_delta', 'monkhorst_pack_1d', 'pair_J', 'region_J', 'region_J_from_pickle', 'run_tb2j', 'tb2j_from_run', 'tb2j_models', 'unfold_shifts', 'unfolded_vertex', 'cell_table']


# ============================================================================
# Periodic LKAG on the two-defect DFT cell (k points)
# ============================================================================
# ---------------------------------------------------------------------------
# k grid
# ---------------------------------------------------------------------------
def kgrid_from_fdf(fdf, axis: int = 0) -> Tuple[int, float]:
    """(n_k, shift) along `axis` from the kgrid_Monkhorst_Pack block of the DFT run."""
    import sisl
    blk = sisl.get_sile(str(fdf)).get("kgrid_Monkhorst_Pack")
    if not blk:
        raise ValueError(f"{fdf}: no kgrid_Monkhorst_Pack block; give kgrid=n explicitly")
    rows = [[float(x) for x in line.split()[:4]] for line in blk]
    n = int(round(rows[axis][axis]))
    for i in range(3):
        for j in range(3):
            if i != j and (i == axis or j == axis) and abs(rows[i][j]) > 0:
                raise ValueError("only a diagonal k grid along the periodic axis is supported")
    return max(n, 1), float(rows[axis][3])

def monkhorst_pack_1d(n: int, shift: float = 0.0):
    """Monkhorst-Pack points (fractional, in (-1/2, 1/2]) and equal weights, as SIESTA."""
    k = (np.arange(n) + shift + 0.5 * (1 - n % 2)) / n
    k = (k + 0.5) % 1.0 - 0.5
    k[np.isclose(k, -0.5)] = 0.5
    return np.sort(k), np.full(n, 1.0 / n)

def _trs_pairs(k, tol=1e-9):
    """Group the grid into (k, -k) pairs. Returns list of (k, weight, has_partner)."""
    used = np.zeros(len(k), bool)
    out = []
    for i, ki in enumerate(k):
        if used[i]:
            continue
        used[i] = True
        mk = ((-ki + 0.5) % 1.0) - 0.5
        j = [j for j in range(len(k)) if not used[j]
             and abs(((k[j] - mk + 0.5) % 1.0) - 0.5) < tol]
        self_partner = abs(((ki - mk + 0.5) % 1.0) - 0.5) < tol      # k = 0 or 1/2
        if j:
            used[j[0]] = True
            out.append((ki, 2, True))
        elif self_partner:
            out.append((ki, 1, False))
        else:
            raise ValueError("the k grid is not symmetric under k -> -k; use time_reversal=False")
    return out

# ---------------------------------------------------------------------------
# Built object
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class PeriodicDevice:
    """Periodic two-defect cell with its regions (plays the role of Device)."""
    H: "sisl.Hamiltonian"                       # reduced basis, nsc of the DFT run
    defects: tuple
    anchors: Tuple[int, int]
    orbs: List[np.ndarray]                      # vertex orbitals (I, J): supports with 'lp'
    Deltas: List[sparse.csr_matrix]             # R = 0 vertex blocks (plots / inspection)
    distance: float
    anchor_distance: float
    kgrid: Tuple[int, float]
    axis: int = 0
    vertex: str = "lp"
    kind: str = "periodic"
    methods: Tuple[str, ...] = ("liechtenstein",)
    info: Dict = field(default_factory=dict)
    vertex_sets: Dict = field(default_factory=dict)
    regions: List[np.ndarray] = field(default_factory=list)   # region orbitals (I, J)
    vertex_data: Dict = field(default_factory=dict)

    def lp_weights(self, k: int) -> np.ndarray:
        """(n_s, n_s) weights of the LP on the support of region k: 1 inside, 1/2 crossing."""
        inside = np.isin(self.orbs[k], self.regions[k])
        return ojd.lp_weights(np.arange(len(inside))[:, None], np.arange(len(inside))[None, :],
                              inside)

    @property
    def left_orbs(self):                        # no electrodes (plots)
        return np.zeros(0, dtype=int)

    right_orbs = left_orbs

    def vertices(self, method: str = "liechtenstein"):
        return self.Deltas, self.orbs

    def summary(self) -> str:
        n, s = self.kgrid
        lines = [f"periodic two-defect cell: {self.H.na} atoms, {self.H.no} orbitals, "
                 f"k grid {n} (shift {s}) along axis {self.axis}, vertex '{self.vertex}'"]
        for d, a, o in zip(self.defects, self.anchors, self.orbs):
            lines.append(f"  {d.label}: anchor atom {a}, {len(o)} vertex orbitals")
        lines.append(f"  distance: {self.anchor_distance:.3f} Ang (anchors), {self.distance:.3f} Ang (centers)")
        for k, v in self.info.items():
            if np.isscalar(v) or isinstance(v, (tuple, str)):
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)

    def write_geometry(self, filename) -> None:
        self.H.geometry.write(str(filename))

# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
class PeriodicDFT:
    """Builder of PeriodicDevice from a spin-polarized two-defect DFT file (FM or AFM)."""

    kind = "periodic"
    methods = ("liechtenstein",)

    def __init__(self, file, basis: str = "pz", defect_type: str = "adatom", species="H", Z=5,
                 z_thresh: float = 0.3, group_cutoff: float = 3.0, axis: int = 0,
                 region: str = "disjoint", weight: str = "delta", w_min: float = 1e-3,
                 mulliken_column: int = 2, kgrid=None, vertex_projection: str = "lp",
                 verbose: bool = True, **unused):
        if region != "disjoint":
            raise ValueError("the periodic mode supports region='disjoint' only")
        if weight not in ("delta", "mulliken"):
            raise ValueError("weight must be 'delta' or 'mulliken'")
        self.file = Path(file)
        self.basis, self.axis = basis, int(axis)
        self.weight, self.w_min, self.mulliken_column = weight, float(w_min), int(mulliken_column)
        if "vertex" in unused:
            raise TypeError("PeriodicDFT: 'vertex' was renamed 'vertex_projection'")
        self.vertex = ojd.check_vertex(vertex_projection)
        self.verbose = verbose
        if defect_type == "adatom":
            specs = detect_adatoms(self.file, species=species, z_thresh=z_thresh, axis=axis, expect=2)
        elif defect_type == "heteroatom":
            specs = detect_heteroatoms(self.file, Z=Z, group_cutoff=group_cutoff, axis=axis, expect=2)
        else:
            raise ValueError("defect_type must be 'adatom' or 'heteroatom'")
        self.specs = tuple(specs)
        if kgrid is None:
            self.kgrid = kgrid_from_fdf(self.file, self.axis)
        elif np.isscalar(kgrid):
            self.kgrid = (int(kgrid), 0.0)
        else:
            self.kgrid = (int(kgrid[0]), float(kgrid[1]))

    def build(self, method: str = "liechtenstein") -> PeriodicDevice:

        if method not in ("liechtenstein", "lkag"):
            raise ValueError("the periodic mode is only implemented for liechtenstein")
        H_full = ojd.read_hamiltonian(str(self.file))
        if not H_full.spin.is_polarized:
            raise ValueError(f"{self.file} is not spin polarized")
        keep = keep_orbitals_for(self.specs)
        local, self.local_radii = None, []
        if ojd.is_local_basis(self.basis):
            # local set within R of both anchors, minimum image along the periodic axis
            # ('opt': R of each anchor from the puckering of this cell)
            Lfull = float(np.linalg.norm(H_full.geometry.cell[self.axis]))
            local, self.local_radii = ojd.local_atoms_radii(
                H_full, ojd.parse_basis(self.basis)[1], [s.resolve().anchor for s in self.specs],
                periodic=(self.axis, Lfull), lset=ojd.local_set(self.basis))
        Hb, orig = ojd.prepare_spin_basis(H_full, basis=self.basis, keep_orbitals=keep,
                                         dz2_atoms=local)
        g = Hb.geometry
        resolved = tuple(s.resolve() for s in self.specs)
        anchors = tuple(pruned_index(orig, r.anchor) for r in resolved)
        L = float(np.linalg.norm(g.cell[self.axis]))
        centres = np.array([g.xyz[a] + r.center_offset for a, r in zip(anchors, resolved)])
        wd = ojd.atom_delta_weights(Hb)
        moments, src = ojd.moments_or_none(self.file, na=H_full.na, column=self.mulliken_column,
                                          required=self.weight == "mulliken")
        m_dev = np.asarray(moments, dtype=float)[np.asarray(orig, dtype=int)]
        w = wd if self.weight == "delta" else np.abs(m_dev)
        _, kept = ojd.partition(g.xyz, centres, w, assign="nearest", w_min=self.w_min,
                               periodic=(self.axis, L))
        regions = [np.sort(np.concatenate([g.a2o(a, all=True) for a in k]).astype(int)) for k in kept]
        Hl = Hb.copy(); Hl.set_nsc([1, 1, 1])
        D0 = (Hl.Hk(spin=0, format="csr") - Hl.Hk(spin=1, format="csr")).tocsr()
        # bonds of the real-space field X(R) of every supercell, folded into the cell
        Xall = sparse.coo_matrix(Hb.tocsr(0) - Hb.tocsr(1))
        Xfold = sparse.coo_matrix((np.abs(Xall.data), (Xall.row, Xall.col % Hb.no)),
                                  shape=(Hb.no, Hb.no)).tocsr()
        Deltas, orbs, shares = [], [], []
        for o in regions:
            if self.vertex == "lp":
                d = ojd.lp_vertex(Xfold + Xfold.T, o, tol=1e-8)   # support: region + bonded
                sup = d["support"]
                inside = np.isin(sup, o)
                W = ojd.lp_weights(np.arange(len(sup))[:, None], np.arange(len(sup))[None, :], inside)
                D = sparse.csr_matrix(D0[sup][:, sup].toarray() * W)
                orbs.append(sup)
            else:
                D = sparse.csr_matrix(D0[o][:, o])
                if self.vertex == "atomic":
                    D = ojd.atomic_vertex(D, g.o2a(o))
                orbs.append(o)
            Deltas.append(D)
            shares.append(ojd.lp_vertex(Xfold, o, tol=1e-8)["share"])
        dvec = g.xyz[anchors[1]] - g.xyz[anchors[0]]
        dvec[self.axis] = (dvec[self.axis] + L / 2) % L - L / 2
        cvec = centres[1] - centres[0]
        cvec[self.axis] = (cvec[self.axis] + L / 2) % L - L / 2
        rep = ojd.region_moment_report({f"periodic cell ({src})": m_dev}, kept)
        dev = PeriodicDevice(Hb, resolved, anchors, orbs, Deltas, float(np.linalg.norm(cvec)),
                             float(np.linalg.norm(dvec)), self.kgrid, self.axis, self.vertex,
                             regions=regions,
                             info=dict(file=str(self.file), original_atoms=orig,
                                       vertex_projection=self.vertex, surface_share=tuple(shares),
                                       region_text="disjoint (nearest, minimum image; " + (
                                           f"||Delta_aa||_F >= {1000 * self.w_min:g} meV)"
                                           if self.weight == "delta" else
                                           f"|m_a| >= {self.w_min:g} muB)"),
                                       region_moments_muB=rep, built_method="liechtenstein",
                                       vertex=self.vertex, basis=self.basis))
        dev.vertex_sets["liechtenstein"] = (Deltas, orbs)
        if self.verbose:
            from oj_device import _banner, _section, _close, _report_vertices, _weight_text
            _banner("PeriodicDFT", "liechtenstein")
            _section("Periodic cell")
            print(f"File:               {self.file}")
            ef = ojd.FSM_LOG.get(str(self.file))
            if ef is not None:
                print(f"{'':20s}fixed spin moment: Fermi_up {ef[0]:+.6f}, Fermi_dn {ef[1]:+.6f} eV; "
                      f"uniform splitting {1000 * (ef[1] - ef[0]):+.3f} meV removed (fsm_correction)")
            print(f"Cell:               {Hb.na} atoms, {Hb.no} orbitals (basis {self.basis}), "
                  f"length {L:.3f} Ang along axis {self.axis}")
            if local is not None:
                ojd._report_local_basis(self.basis, self.local_radii, n_atoms=len(local))
            print(f"k grid:             {self.kgrid[0]} points along axis {self.axis} "
                  f"(shift {self.kgrid[1]}), no electrodes")
            _section("Defect placement")
            for k, (r, a) in enumerate(zip(resolved, anchors)):
                print(f"Defect {'ij'[k]}:           {r.label} ({r.kind}), anchor {r.anchor} in the file "
                      f"-> atom {a}")
            print(f"Distance:           {dev.anchor_distance:.3f} Ang (anchors), "
                  f"{dev.distance:.3f} Ang (centers), minimum image")
            _report_vertices(f"disjoint (nearest, minimum image, {_weight_text(self.weight, self.w_min)}); "
                             f"vertex '{self.vertex}'", {"liechtenstein": (Deltas, orbs)})
            print("Mulliken moment per region:\n" + ojd.format_moment_report(rep))
            _close()
        self.built = dev
        return dev

# ---------------------------------------------------------------------------
# Cell-resolved exchange: unfolding of the regions (cell_resolved=True)
# ---------------------------------------------------------------------------
# The k-space kernel gives J = sum_R J_ij(R): defect i coupled to defect j AND to all its
# periodic copies. To split it by cell, the vertices must be constant matrices; in k space
# they are D_i(k)_ab = sum_R Delta_{a0,bR} e^{2 pi i k.R} (sisl gauge 'lattice'), which carry
# phases whenever a region crosses the cell boundary (with the minimum-image partition of
# PeriodicDFT a region can wrap around the cell). Unfolding = a k-dependent diagonal gauge
# transformation that moves those phases onto the propagators:
#   1. every region atom a gets the integer shift T_a that puts its image closest to the
#      anchor of its defect: the region becomes one contiguous cluster around the defect;
#   2. unfolded vertex (constant, nothing dropped):
#          Dt_i[a, b] = Delta_{a T_a, b T_b} = Delta_{a 0, b (T_b - T_a)}       a, b in i;
#   3. identity: D_i(k) = U_i(k)^+ Dt_i U_i(k), U_i(k) = diag(e^{2 pi i k T_a}), valid when each
#      pair of region orbitals is connected through one cell only (checked numerically:
#      'gauge error' below; always true for cells much longer than the regions' bonds);
#   4. so Tr[D_i G_ij D_j G_ji](k) = Tr[Dt_i Gt_ij(k) Dt_j Gt_ji(k)] with
#          Gt_ij(k)[a, b] = e^{2 pi i k T_a} G_ab(k) e^{-2 pi i k T_b},
#      and the Fourier transform over the N_k-point grid gives the cluster-to-cluster
#      propagator  Gt_ij(R)[a, b] = G_{a T_a, b (T_b + R)} = (1/N_k) sum_k Gt_ij(k) e^{-2 pi i k R};
#   5. J_ij(R) = 1000 Im sum_z p w(z) Tr[Dt_i Gt_ij^up(R) Dt_j Gt_ji^dn(-R)]  (meV),
#      and by Parseval on the grid  sum_R J_ij(R) = J  EXACTLY (same contour, same k grid).
# R labels the copy of defect j's cluster: R = 0 is j as placed in the file cell. Self images
# (i with its own copy at R != 0) use the same formula with j -> i. At R = 0 the i-i (j-j) entry is
# the intra-region binding (1/2) sum_{a != b} J_ab over pairs of different atoms of the region,
# kept FOR COMPARISON ONLY (e.g. with an atomistic TB2J model): a rigidly rotated region does not
# feel it, so it is not part of any defect-defect coupling. With vertex_projection='atomic' it equals the
# atomistic sum exactly; with 'lp' it is the sum over pairs of atomic LP vertices (exact atom-pair
# J_ab of the LP); with 'block' the inter-atomic Delta is split by the propagator indices.
# R runs over the N_k values allowed by the grid (-4..4 for 9 k); longer-range terms alias.
# Same construction as the R-resolved J_ab(R) of TB2J (He et al., CPC 264, 107938 (2021)).

def _axis_coordinate(g, axis: int):
    """Unit vector and length of the periodic lattice vector."""
    v = np.asarray(g.cell[axis], dtype=float)
    L = float(np.linalg.norm(v))
    return v / L, L

def unfold_shifts(H, orbs, anchor: int, axis: int = 0, tol: float = 1e-3) -> np.ndarray:
    """Integer cell shift T_a of every region orbital (same for all orbitals of an atom):
    the image a + T_a L closest to the anchor atom along the periodic axis.
    Raises if an atom has two images at (almost) the same distance (region > L/2)."""
    g = H.geometry
    u, L = _axis_coordinate(g, axis)
    x = g.xyz[g.o2a(np.asarray(orbs, dtype=int))] @ u
    x0 = float(g.xyz[int(anchor)] @ u)
    T = np.round((x0 - x) / L).astype(int)
    d = np.abs(x + T * L - x0)
    if np.any(np.abs(d - L / 2) < tol):
        raise ValueError("a region atom is half a cell from its anchor: the region is not a "
                         "unique cluster (region longer than the cell); use a larger region_wmin")
    return T

def unfolded_vertex(H, orbs, T, axis: int = 0, onsite: bool = False,
                    weights=None) -> sparse.csr_matrix:
    """Dt[a, b] = Delta_{a 0, b (T_b - T_a)} with Delta = H_up - H_dn (real space, the sisl
    supercell blocks); onsite=True keeps only the blocks of a single atom (vertex_projection='atomic');
    weights: (n, n) factors of the LP (1 inside the region, 1/2 on crossing bonds)."""
    g = H.geometry
    orbs = np.asarray(orbs, dtype=int); T = np.asarray(T, dtype=int)
    D = (H.tocsr(0) - H.tocsr(1)).tocsr()               # (no, no * n_supercells)
    dT = T[None, :] - T[:, None]                        # R needed for each pair
    out = np.zeros((len(orbs), len(orbs)))
    half = (g.lattice.nsc[axis] - 1) // 2
    for R in np.unique(dT):
        if abs(int(R)) > half:                          # no coupling stored that far: zero
            continue
        vec = [0, 0, 0]; vec[axis] = int(R)
        isc = int(g.lattice.sc_index(vec))
        blk = D[orbs][:, orbs + isc * H.no].toarray()
        m = dT == R
        out[m] = blk[m]
    if onsite:
        a = g.o2a(orbs)
        out[a[:, None] != a[None, :]] = 0.0
    if weights is not None:
        out = out * np.asarray(weights)
    return sparse.csr_matrix(out)

def cell_table(result, digits: int = 5, show: bool = True):
    """Rows (R, anchor distance, J_ij(R), J_ii(R), J_jj(R)) of a cell-resolved periodic run
    (calculate_exchange_periodic(..., cell_resolved=True)); OpenJij convention, meV.
    J_ii, J_jj: coupling of each defect to its own copy at R; at R = 0 the intra-region binding
    (1/2) sum_{a != b} J_ab, for comparison only (marked with *)."""
    res = getattr(result, "result", result)               # ExchangeRun or ExchangeResult
    if getattr(res, "cell_R", None) is None:
        raise ValueError("no cell-resolved data: run with cell_resolved=True (periodic=True)")
    R, Jc, dist = np.asarray(res.cell_R), np.asarray(res.J_cell_meV), np.asarray(res.cell_distance)
    order = sorted(range(len(R)), key=lambda m: (abs(R[m]), R[m]))
    rows = [(int(R[m]), float(dist[m]), float(Jc[0, m]), float(Jc[1, m]), float(Jc[2, m])) for m in order]
    if show:
        f = f"{{:+{digits + 6}.{digits}f}}"
        print(f"{'R':>4} {'d_ij (Ang)':>11} {'i-j':>{digits + 6}} {'i-i image':>{digits + 6}} "
              f"{'j-j image':>{digits + 6}}   (meV, OpenJij convention)")
        for r in rows:
            print(f"{r[0]:>4d} {r[1]:11.3f} " + " ".join(f.format(v) if np.isfinite(v)
                                                         else f"{'--':>{digits + 6}}" for v in r[2:])
                  + ("   * i-i, j-j at R = 0: intra-region binding (comparison only)" if r[0] == 0 else ""))
        tot = float(np.nansum(Jc[0]))
        print(f"sum over R of i-j: {tot:+.{digits + 3}f} meV   J (k space): {res.J_meV:+.{digits + 3}f} meV")
        if getattr(res, "cell_check", None) is not None:
            c = res.cell_check
            print(f"unfolding: {int(c[2])} / {int(c[3])} region orbitals shifted (i / j); gauge error "
                  f"{c[0]:.1e} / {c[1]:.1e} (relative; < 1e-10 means exact)")
    return rows

# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
def calculate_exchange_periodic(dev: PeriodicDevice, energies, contour_weights,
                                prefactor: float = -1.0 / (2 * np.pi), time_reversal: bool = True,
                                orbital_resolved: bool = True, orbital_kernel: str = "classes",
                                comm=None, verbose: bool = False, header=None,
                                longitudinal: bool = False, cell_resolved: bool = False,
                                reference_sign: int = 1):
    """ExchangeResult of LKAG on the periodic cell (see the module docstring).

    The vertex is D(k) on its support with the projection dev.vertex: 'lp' (region block +
    half of the bonds crossing the region surface, also through the cell boundary), 'block'
    (the region block) or 'atomic' (atomic on-site blocks). With 'lp' the orbital-resolved
    arrays are on the regions (orbital LP vertices). (k, z) pairs are distributed over
    the MPI ranks of `comm`; rank 0 returns the result, the others None.
    verbose: True -> run header and result (rank 0); 2 -> also one line per (k, z).
    header : optional [(label, value)] rows printed after 'Method' in the run header.
    longitudinal : also integrate the same-spin kernel P = (K_upup + K_dndn)/2
             (result.P_meV); the extra blocks are already solved with time_reversal.
    cell_resolved : also split J by cell, J = sum_R J_ij(R), with the unfolded regions (see
             the notes above unfold_shifts), and the coupling of each defect to its own copies
             J_ii(R), J_jj(R) (R != 0; at R = 0 the intra-region binding, for comparison only).
             Stored in result.cell_R, J_cell_meV (rows i-j, i-i, j-j),
             cell_distance, weighted_cell_kernel_RE, cell_check; print with cell_table(result).
             The MPI ranks then share the contour energies (all k of an energy on one rank).
    reference_sign : e_i.e_j of the DFT reference (+1 FM, -1 AFM). `prefactor` already carries
             it for the i-j coupling; the self images (i and its copy are always parallel) are
             multiplied by it to undo that flip.
    """

    if orbital_kernel not in ("classes", "none"):
        raise ValueError("the periodic mode supports orbital_kernel='classes' or 'none'")
    H, ax = dev.H, dev.axis
    g = H.geometry
    oI, oJ = (np.asarray(o, dtype=int) for o in dev.orbs)       # vertex supports
    nI, nJ = len(oI), len(oJ)
    cols = np.concatenate([oI, oJ])
    atoms_I, atoms_J = g.o2a(oI), g.o2a(oJ)
    vtx = ojd.check_vertex(dev.vertex)
    regs = dev.regions if len(dev.regions) else [oI, oJ]
    rI, rJ = (np.asarray(r, dtype=int) for r in regs)
    lp = vtx == "lp"
    if lp:
        WI, WJ = dev.lp_weights(0), dev.lp_weights(1)
        pI, pJ = np.searchsorted(oI, rI), np.searchsorted(oJ, rJ)
    lp_orb = lp and orbital_resolved
    oI_out, oJ_out = (rI, rJ) if lp_orb else (oI, oJ)          # orbitals of the orbital arrays
    n_k, shift = dev.kgrid
    kpts, kw_full = monkhorst_pack_1d(n_k, shift)
    if time_reversal:
        plan = _trs_pairs(kpts)
        klist = np.array([p[0] for p in plan]); kw = np.array([p[1] for p in plan]) / n_k
        partner = [p[2] for p in plan]
    else:
        klist, kw, partner = kpts, kw_full, [False] * n_k
    z = np.asarray(energies, dtype=complex)
    w = np.asarray(contour_weights, dtype=complex)
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    if cell_resolved:
        # every energy needs all its k points on one rank (Fourier sum over k): share the energies
        tasks = [(ik, ie) for ie in range(len(z))[rank::size] for ik in range(len(klist))]
    else:
        tasks = [(ik, ie) for ik in range(len(klist)) for ie in range(len(z))][rank::size]
    K = np.zeros((len(klist), len(z)), dtype=complex)
    KP = np.zeros((len(klist), len(z)), dtype=complex) if longitudinal else None
    orb = np.zeros((len(oI_out), len(oJ_out)), dtype=complex) if orbital_resolved else None
    if orbital_resolved and orbital_kernel == "classes":
        lab_i, names_i = ojd.orbital_class_labels(g, oI_out)
        lab_j, names_j = ojd.orbital_class_labels(g, oJ_out)
        cls = np.zeros((1, len(z), len(names_i), len(names_j)), dtype=complex)   # k-summed
    else:
        cls = None
    rhs = sparse.csc_matrix((np.ones(nI + nJ), (cols, np.arange(nI + nJ))), shape=(H.no, nI + nJ))
    R_all = rhs.toarray(); R_I, R_J = R_all[:, :nI], R_all[:, nI:]
    p = complex(prefactor)
    if cell_resolved:
        # unfolded regions (constant vertices) and the R values of the grid
        Ti = unfold_shifts(H, oI, dev.anchors[0], ax)
        Tj = unfold_shifts(H, oJ, dev.anchors[1], ax)
        onsite = vtx == "atomic"
        Dti = unfolded_vertex(H, oI, Ti, ax, onsite, weights=WI if lp else None)
        Dtj = unfolded_vertex(H, oJ, Tj, ax, onsite, weights=WJ if lp else None)
        if lp:                                             # unfolded field rows / cols (R = 0 split)
            Xti = unfolded_vertex(H, oI, Ti, ax).tocsr()
            Xtj = unfolded_vertex(H, oJ, Tj, ax).tocsr()
            ft = {"I": (Xti[pI].tocsr(), Xti[:, pI].tocsr(), pI),
                  "J": (Xtj[pJ].tocsr(), Xtj[:, pJ].tocsr(), pJ)}
        Rs = np.arange(n_k) - n_k // 2                     # N_k consecutive cells (-4..4 for 9 k)
        nR = len(Rs)
        mR = {int(r): m for m, r in enumerate(Rs)}
        neg = np.array([mR[int(((-r + n_k // 2) % n_k) - n_k // 2)] for r in Rs])   # index of -R (mod N_k)
        Kcell = np.zeros((3, nR, len(z)), dtype=complex)   # rows: i-j, i-i, j-j (weighted kernels)
        p_self = p * int(reference_sign)                   # undo the AFM flip for the self images
        gauge_err = [0.0, 0.0]
        u_ax, L_ax = _axis_coordinate(g, ax)
        xa_i = float(g.xyz[dev.anchors[0]] @ u_ax); xa_j = float(g.xyz[dev.anchors[1]] @ u_ax)
        cell_dist = np.abs(xa_j + Rs * L_ax - xa_i)        # anchor distance along the axis, per R
        at_i, at_j = g.o2a(oI_out if lp else oI), g.o2a(oJ_out if lp else oJ)   # R = 0 split atoms
        F = None
    t0 = time.perf_counter()
    if verbose and rank == 0:
        if header is None:
            header = [("Basis", dev.info["basis"])] if dev.info.get("basis") else []
        kt = f"{n_k} along axis {ax} (shift {shift})"
        if time_reversal:
            kt += f", {len(klist)} after time-reversal folding (k, -k)"
        rows = [("Transport axis", f"{ax} (periodic, no electrodes)"),
                ("k points", kt),
                ("Vertex orbitals", (f"regions i={len(rI)}, j={len(rJ)}; supports i={nI}, j={nJ} "
                                     f"(shared {np.intersect1d(oI, oJ).size}: half i-j bonds)") if lp else
                                    f"i={nI}, j={nJ} (overlap {np.intersect1d(oI, oJ).size})"),
                ("Vertex projection", oje._projection_text(vtx, dev.info.get("surface_share"))),
                ("Contour energies", f"{len(z)}" + (f" on {size} ranks" if size > 1 else "")),
                ("Prefactor", f"{p.real:.6f}")]
        oje.print_exchange_header("liechtenstein (periodic)", rows, header)
    cur_k, mats, cache = None, None, {}
    for ik, ie in tasks:
        if cell_resolved and ik in cache:                 # all k are reused for every energy
            mats, cur_k = cache[ik], ik
        if ik != cur_k:                                   # H(k), S(k), D(k) once per k
            kv = np.zeros(3); kv[ax] = klist[ik]
            Hu = sparse.csc_matrix(H.Hk(k=kv, spin=0), dtype=complex)
            Hd = sparse.csc_matrix(H.Hk(k=kv, spin=1), dtype=complex)
            S = sparse.csc_matrix(H.Sk(k=kv), dtype=complex)
            D = (Hu - Hd).tocsr()
            DI, DJ = D[oI][:, oI], D[oJ][:, oJ]
            if vtx == "atomic":
                DI, DJ = ojd.atomic_vertex(DI, atoms_I), ojd.atomic_vertex(DJ, atoms_J)
            elif lp:
                DI = sparse.csr_matrix(DI.multiply(WI))
                DJ = sparse.csr_matrix(DJ.multiply(WJ))
            # LP field pieces of this k: X[region, support], X[support, region]
            fk = ((D[rI][:, oI].tocsr(), D[oI][:, rI].tocsr(), pI),
                  (D[rJ][:, oJ].tocsr(), D[oJ][:, rJ].tocsr(), pJ)) if lp_orb else None
            mats, cur_k = (Hu, Hd, S, DI.tocsr(), DJ.tocsr(), fk), ik
            if cell_resolved:
                cache[ik] = mats
                # gauge check of the unfolding: D(k) = U^+ Dt U, U = diag(e^{2 pi i k T})
                for n_, (Dk, Dt, T) in enumerate(((DI, Dti, Ti), (DJ, Dtj, Tj))):
                    e = np.exp(2j * np.pi * klist[ik] * T)
                    diff = np.abs(Dk.toarray() - np.conj(e)[:, None] * Dt.toarray() * e[None, :]).max()
                    scale = np.abs(Dt.data).max() if Dt.nnz else 1.0          # empty vertex: absolute error
                    gauge_err[n_] = max(gauge_err[n_], diff / max(scale, 1e-300))
        Hu, Hd, S, DI, DJ, fk = mats
        zz = z[ie]
        if time_reversal or longitudinal or cell_resolved:   # all four blocks I/J of both spins
            Xu = splu((zz * S - Hu).tocsc()).solve(R_all)[cols]
            Xd = splu((zz * S - Hd).tocsc()).solve(R_all)[cols]
            Gu_IJ, Gu_JI = Xu[:nI, nI:], Xu[nI:, :nI]
            Gd_IJ, Gd_JI = Xd[:nI, nI:], Xd[nI:, :nI]
            if cell_resolved:
                if F is None:                              # Fourier sums of this energy
                    F = {key: np.zeros((nR,) + shp, dtype=complex) for key, shp in (
                        ("uIJ", (nI, nJ)), ("dJI", (nJ, nI)), ("uII", (nI, nI)), ("dII", (nI, nI)),
                        ("uJJ", (nJ, nJ)), ("dJJ", (nJ, nJ)))}
                blocks = {"uIJ": Gu_IJ, "dJI": Gd_JI, "uII": Xu[:nI, :nI], "dII": Xd[:nI, :nI],
                          "uJJ": Xu[nI:, nI:], "dJJ": Xd[nI:, nI:]}
                # time reversal (real H(R), collinear): G(-k) = G(k)^T, so the -k blocks are
                # transposes: G_IJ(-k) = G_JI(k)^T, G_II(-k) = G_II(k)^T
                minus = {"uIJ": Gu_JI.T, "dJI": Gd_IJ.T, "uII": Xu[:nI, :nI].T, "dII": Xd[:nI, :nI].T,
                         "uJJ": Xu[nI:, nI:].T, "dJJ": Xd[nI:, nI:].T}
                Tof = {"I": Ti, "J": Tj}
                for sgn in ((+1, -1) if partner[ik] else (+1,)):
                    kk = sgn * klist[ik]
                    src = blocks if sgn > 0 else minus
                    ph_R = np.exp(-2j * np.pi * kk * Rs) / n_k          # e^{-2 pi i k R} / N_k
                    for key, Gk in src.items():
                        Ta, Tb = Tof[key[1]], Tof[key[2]]
                        # Gt(k)[a, b] = e^{2 pi i k T_a} G_ab(k) e^{-2 pi i k T_b}
                        Gt = (np.exp(2j * np.pi * kk * Ta)[:, None] * np.asarray(Gk)
                              * np.exp(-2j * np.pi * kk * Tb)[None, :])
                        F[key] += ph_R[:, None, None] * Gt[None]
                if ik == len(klist) - 1:                   # all k of this energy: kernels per R
                    for m in range(nR):
                        mm = neg[m]
                        # J_ij(R): Tr[Dt_i Gt_ij^up(R) Dt_j Gt_ji^dn(-R)]
                        Kcell[0, m, ie] = p * w[ie] * np.sum((Dti @ F["uIJ"][m]) * (Dtj @ F["dJI"][mm]).T)
                        for row, Dt, kup, kdn, at in ((1, Dti, "uII", "dII", at_i), (2, Dtj, "uJJ", "dJJ", at_j)):
                            C = (Dt @ F[kup][m]) * (Dt @ F[kdn][mm]).T   # orbital-pair terms of the trace
                            if Rs[m] != 0:                 # self image: the region with its copy at R
                                Kcell[row, m, ie] = p_self * w[ie] * np.sum(C)
                            else:                          # R = 0: intra-region binding (comparison only)
                                # (1/2) sum over pairs of DIFFERENT atoms a != b of the region (outer
                                # orbital indices; the a = b terms are self-interaction, not pairs).
                                # With vertex_projection='atomic' this is exactly the sum of the atomistic J_ab
                                # of TB2J inside the region; with 'lp' the pairs of atomic LP vertices
                                # (lp_orbital_contribution, exact atom-pair J_ab); 'block': G-index split.
                                if lp:
                                    key = "I" if row == 1 else "J"
                                    C = oje.lp_orbital_contribution(F[kup][m], F[kdn][mm], ft[key], ft[key])
                                Kcell[row, m, ie] = p_self * w[ie] * 0.5 * np.sum(C[at[:, None] != at[None, :]])
                    F = None
        else:
            Gu_IJ = splu((zz * S - Hu).tocsc()).solve(R_J)[oI]
            Gd_JI = splu((zz * S - Hd).tocsc()).solve(R_I)[oJ]
        x = np.asarray((DJ.T @ Gu_IJ.T).T)                 # G_up_IJ D_J
        y = np.asarray((DI.T @ Gd_JI.T).T)                 # G_dn_JI D_I
        contrib = x * y.T                                  # (nI, nJ); sum = Tr[D_I G_IJ D_J G_JI]
        if lp_orb:                                         # orbital LP vertices on the regions
            c_orb = oje.lp_orbital_contribution(Gu_IJ, Gd_JI, *fk)
        if partner[ik]:                                    # the -k point, exactly
            xm = np.asarray((DJ @ Gu_JI).T)                # G_up_IJ(-k) D_J(-k)
            ym = np.asarray((DI @ Gd_IJ).T)                # G_dn_JI(-k) D_I(-k)
            contrib = 0.5 * (contrib + xm * ym.T)
            if lp_orb:                                     # X(-k) = X(k)^T
                (XrI, XcI, _), (XrJ, XcJ, _) = fk
                c_orb = 0.5 * (c_orb + oje.lp_orbital_contribution(
                    Gu_JI.T, Gd_IJ.T, (XcI.T.tocsr(), XrI.T.tocsr(), pI), (XcJ.T.tocsr(), XrJ.T.tocsr(), pJ)))
        wc = p * w[ie]
        K[ik, ie] = wc * contrib.sum()                     # per k (k weight applied in J)
        if lp_orb:
            contrib = c_orb
        if KP is not None:                                 # same-spin kernel; equal at k and -k
            yu = np.asarray((DI.T @ Gu_JI.T).T)            # G_up_JI D_I
            xd = np.asarray((DJ.T @ Gd_IJ.T).T)            # G_dn_IJ D_J
            KP[ik, ie] = wc * 0.5 * (np.sum(x * yu.T) + np.sum(xd * y.T))
        if orb is not None:
            orb += kw[ik] * wc * contrib
        if cls is not None:
            cls[0, ie] += kw[ik] * wc * oje.class_sums(contrib, lab_i, lab_j, len(names_i), len(names_j))
        if verbose and verbose >= 2:
            print(f"k {ik + 1}/{len(klist)}  E {ie + 1}/{len(z)}  {time.perf_counter() - t0:.0f} s", flush=True)
    if comm is not None and size > 1:
        from mpi4py import MPI
        K = comm.reduce(K, op=MPI.SUM, root=0)
        KP = comm.reduce(KP, op=MPI.SUM, root=0) if KP is not None else None
        orb = comm.reduce(orb, op=MPI.SUM, root=0) if orb is not None else None
        cls = comm.reduce(cls, op=MPI.SUM, root=0) if cls is not None else None
        if cell_resolved:
            Kcell = comm.reduce(Kcell, op=MPI.SUM, root=0)
            gauge_err = comm.reduce(np.asarray(gauge_err), op=MPI.MAX, root=0)
        if rank != 0:
            return None
    J_k = 1000.0 * np.imag(K.sum(axis=1))                 # J of each k point (time_reversal:
    kp3 = np.zeros((len(klist), 3)); kp3[:, ax] = klist   # average of k and -k); J = sum_k w_k J_k
    P = float(np.dot(kw, 1000.0 * np.imag(KP.sum(axis=1)))) if KP is not None else None
    if verbose:
        oje.print_exchange_result(float(np.dot(kw, J_k)), "liechtenstein, periodic",
                                  time.perf_counter() - t0, P=P)
    out = oje.ExchangeResult(
        method="liechtenstein", J_meV=float(np.dot(kw, J_k)), J_k_meV=J_k,
        kpoints=kp3, k_weights=kw, energies=z, contour_weights=w, weighted_kernel_kE=K,
        J_orb_meV=None if orb is None else 1000.0 * np.imag(orb), prefactor=p,
        orb_i=np.array(oI_out), orb_j=np.array(oJ_out), distance=dev.anchor_distance, P_meV=P,
        weighted_P_kernel_kE=KP, vertex_projection=vtx, support_i=oI.copy(), support_j=oJ.copy(),
        weighted_class_kernel_kE=cls,
        class_names_i=None if cls is None else tuple(names_i),
        class_names_j=None if cls is None else tuple(names_j))
    if cell_resolved:
        Jc = 1000.0 * np.imag(Kcell.sum(axis=2))           # [1:, R = 0]: intra-region binding (comparison)
        out.cell_R, out.J_cell_meV, out.cell_distance = Rs.astype(int), Jc, cell_dist
        out.weighted_cell_kernel_RE = Kcell
        out.cell_check = np.array([gauge_err[0], gauge_err[1],
                                   np.count_nonzero(Ti), np.count_nonzero(Tj)], dtype=float)
        if max(gauge_err) > 1e-8:
            import warnings
            warnings.warn(f"cell_resolved: the unfolded vertices do not reproduce D(k) (relative error "
                          f"{max(gauge_err):.1e}): some pair of region orbitals is connected through more "
                          "than one cell, so the split by R is not exact (sum_R J_ij(R) != J). Use a "
                          "longer cell or a larger region_wmin.", stacklevel=2)
        if verbose:
            cell_table(out)
    return out


# ============================================================================
# TB2J bridge (benchmark: same H, S and k grid)
# ============================================================================
# --------------------------------------------------------------------------- TB2J loading
# TB2J, HamiltonIO and ASE are optional: they are imported on first use only, so the
# periodic LKAG method works without them.
_TB2J = {}


def _tb2j():
    """Import TB2J (and HamiltonIO, ASE) once; define the in-memory parser and install the
    compact G(R) of TBGreen (inactive unless a run sets _orb_subset)."""
    if _TB2J:
        return _TB2J
    try:
        from ase import Atoms
        from ase.units import kB
        from HamiltonIO.siesta import SislParser
        from TB2J.exchangeCL2 import ExchangeCL2
        from TB2J.green import TBGreen
    except ImportError as exc:      # pragma: no cover - depends on the environment
        raise ImportError("the TB2J bridge needs TB2J, HamiltonIO and ase "
                          "(pip install TB2J)") from exc

    class SislHamiltonianParser(SislParser):
        """HamiltonIO's SislParser, but from a sisl.Hamiltonian in memory instead of an .fdf."""

        def __init__(self, H, orth=False):
            self.fdf = None
            self.ham = H
            self.spin = H.spin
            self.ispin = None
            self.read_H_soc = False
            self.orth = orth

        def read_geometry(self, fdf=None):
            g = self.ham.geometry
            self.positions = g.xyz
            self.cell = np.array(g.lattice.cell)
            self.atoms = Atoms(numbers=[int(z) for z in g.atoms.Z], positions=g.xyz,
                               cell=self.cell, pbc=True)
            return g, self.atoms

        def read_nel(self, fdf=None):
            self.nel = None
            return None

        def read_so_strength(self, fdf=None):
            return 1.0

    orig_get_GR = TBGreen.get_GR

    def _compact_get_GR(self, Rpts, energy, Gk_all=None):
        """G(R) on the magnetic orbitals only (shape (nR, n_mag_orb, n_mag_orb)): same
        arithmetic as TB2J's eigen_to_G, restricted to the rows/columns of _orb_subset."""
        m = getattr(self, "_orb_subset", None)
        if m is None or Gk_all is not None:
            return orig_get_GR(self, Rpts, energy, Gk_all)
        Rvecs = np.array(Rpts)
        GR = np.zeros((len(Rvecs), len(m), len(m)), dtype=complex)
        for ik, kpt in enumerate(self.kpts):
            ev = self.get_evalue(ik)
            V = np.asarray(self.get_evecs(ik))[m]          # rows of the magnetic orbitals
            Gk = (V * (1.0 / (-ev + (energy + self.efermi)))) @ V.conj().T
            phase = np.exp(self.k2Rfactor * np.dot(Rvecs, kpt)) * self.kweights[ik]
            GR += Gk[None, :, :] * phase[:, None, None]
        return GR

    TBGreen.get_GR = _compact_get_GR                 # inactive unless _orb_subset is set
    _TB2J.update(Parser=SislHamiltonianParser, ExchangeCL2=ExchangeCL2, kB=kB)
    return _TB2J


def tb2j_models(H):
    """(model_up, model_dn) for TB2J from a collinear spin-polarized sisl Hamiltonian.
    The energy zero of H must be the Fermi level (sisl/OpenJij Hamiltonians are)."""
    if not H.spin.is_polarized:
        raise ValueError("TB2J collinear mode needs a spin-polarized Hamiltonian")
    up, dn = _tb2j()["Parser"](H).get_model()
    return up, dn


def magnetic_atoms_from_delta(H, w_min=0.01):
    """Atoms with ||(H_up - H_dn)_aa||_F >= w_min (eV); same weight as OpenJij's region_weight='delta'."""
    w = ojd.atom_delta_weights(H)
    return np.flatnonzero(w >= w_min), w


def _compactify(exch):
    mag = list(exch.ind_mag_atoms)
    m = np.concatenate([np.asarray(exch.orb_dict[a], dtype=int) for a in mag])
    new, s = {}, 0
    for a in mag:
        n = len(exch.orb_dict[a])
        new[a] = list(range(s, s + n))
        s += n
    exch.Delta = exch.Delta[np.ix_(m, m)]
    exch.rho_up = exch.rho_up[np.ix_(m, m)]
    exch.rho_dn = exch.rho_dn[np.ix_(m, m)]
    exch.orb_dict = new
    exch.Gup._orb_subset = m
    exch.Gdn._orb_subset = m

def _index_spin_from_list(exch):
    """TB2J 0.9.22 numbers the spins in the output from magnetic_elements, ignoring
    index_magnetic_atoms; use the list actually used in the calculation instead."""
    def _prep():
        pos = {a: i for i, a in enumerate(exch.ind_mag_atoms)}
        exch.index_spin = [pos.get(i, -1) for i in range(len(exch.atoms))]
    exch._prepare_index_spin = _prep

# --------------------------------------------------------------------------- run
class TB2JResult:
    """raw[(R, a, b)]: Im(JJ) in meV before TB2J divides by sign(m_a m_b);
    J[(R, a, b)]: TB2J's J_ab in meV (TB2J convention); spin[a]: TB2J moment (density matrix)."""

    def __init__(self, exch):
        self.exch = exch
        self.atoms = exch.atoms
        self.magnetic_atoms = list(exch.ind_mag_atoms)
        self.spin = np.asarray(exch.spinat[:, 2]).copy()
        self.raw = {k: 1e3 * float(np.imag(v)) for k, v in exch.JJ.items()
                    if not (k[0] == (0, 0, 0) and k[1] == k[2])}
        s = np.sign(self.spin)
        self.J = {k: v / (s[k[1]] * s[k[2]]) for k, v in self.raw.items()}

    def to_openjij(self, a, b, R=None):
        """-2 raw_ab summed over R (or at one R): OpenJij-convention contribution of the pair."""
        return -2.0 * sum(v for (r, i, j), v in self.raw.items()
                          if i == a and j == b and (R is None or tuple(r) == tuple(R)))

def run_tb2j(H, magnetic_atoms, kmesh=(9, 1, 1), smearing_K=100.0, nz=200, Rcut=None,
             compact=True, output_path=None, use_cache=False, nproc=1, description="",
             progress=False):
    """Run TB2J's collinear LKAG (ExchangeCL2) on the sisl Hamiltonian H.

    magnetic_atoms : 0-based atom indices of H treated as spins (pairs of all of them)
    kmesh          : the DFT k grid (Gamma-centred, odd); Rcut=None keeps every R of that
                     grid, so sum_R J_ab(R) equals the k-space trace exactly
    smearing_K, nz : TB2J's Ozaki continued-fraction contour (Fermi function at T);
                     at 50-100 K use nz >= 200 when the basis reaches high energies (d's)
    output_path    : if given, TB2J's usual files (exchange.out, TB2J.pickle, ...) are written
    progress       : show TB2J's progress bar over the energy points
    """
    import TB2J.exchangeCL2 as _ecl2
    _tqdm = _ecl2.tqdm
    if not progress:
        _ecl2.tqdm = lambda it, *a, **k: it
    up, dn = tb2j_models(H)
    basis = dict(zip(up.orbs, range(up.nbasis)))
    T = _tb2j()
    exch = T["ExchangeCL2"](tbmodels=(up, dn), atoms=up.atoms, basis=basis, efermi=0.0,
                       magnetic_elements=[], index_magnetic_atoms=[int(a) for a in magnetic_atoms],
                       kmesh=list(kmesh), smearing=smearing_K * T["kB"], nz=nz, Rcut=Rcut,
                       use_cache=use_cache, nproc=nproc, description=description,
                       output_path=output_path or "TB2J_results")
    _index_spin_from_list(exch)
    if compact:
        _compactify(exch)
    try:
        exch.calculate_all()
    finally:
        _ecl2.tqdm = _tqdm
    if output_path:
        exch.write_output(output_path)
    return TB2JResult(exch)

# --------------------------------------------------------------------------- analysis
def region_J(res: TB2JResult, region_i, region_j):
    """OpenJij-convention J (meV) between two disjoint atom sets from TB2J pair data."""
    I, J = set(int(a) for a in region_i), set(int(a) for a in region_j)
    if I & J:
        raise ValueError("regions overlap")
    return -2.0 * sum(v for (R, a, b), v in res.raw.items() if a in I and b in J)

def pair_J(res: TB2JResult, a, b):
    """TB2J J_ab summed over R (TB2J convention, meV) and its OpenJij-convention value."""
    tb = sum(v for (R, i, j), v in res.J.items() if i == a and j == b)
    return tb, res.to_openjij(a, b)

def region_J_from_pickle(path, region_i, region_j, magnetic_atoms=None):
    """OpenJij-convention J (meV) from a finished TB2J run (TB2J_results/TB2J.pickle),
    e.g. produced by siesta2J.py.  region_i/j: 0-based atom indices of the TB2J structure.

    magnetic_atoms: the 0-based list given to --index_magnetic_atoms (minus one), if any.
    TB2J 0.9.22 numbers the spins in the output from --elements only, so with a subset the
    spin -> atom map stored in the pickle is wrong; pass the list to rebuild it."""
    from TB2J.io_exchange import SpinIO
    sp = SpinIO.load_pickle(path=path)
    if magnetic_atoms is not None:
        atom_of = {i: int(a) for i, a in enumerate(magnetic_atoms)}
    else:
        atom_of = dict(sp.ind_atoms)
    m = np.asarray(sp.spinat)
    m = m[:, 2] if m.ndim == 2 else m
    s = np.sign(m)
    I, J = set(int(a) for a in region_i), set(int(a) for a in region_j)
    tot = 0.0
    for (R, i, j), val in sp.exchange_Jdict.items():
        a, b = atom_of[i], atom_of[j]
        if a in I and b in J:
            tot += 1e3 * float(np.real(val)) * s[a] * s[b]      # raw = J_ab sign(m_a m_b)
    return -2.0 * tot

def tb2j_from_run(run, smearing_K=None, nz=None, output_path=None, compact=True):
    """TB2J on the Hamiltonian, regions and k grid of a periodic OpenJij LKAG run.

    run : ExchangeRun of run_exchange('liechtenstein', ..., periodic=True)
          (the device runs have open boundaries and electrodes, which TB2J cannot model).
    smearing_K : default = temperature of the run's contour; nz default: 200 below
          80 K, else 100 (Ozaki CFR; TB2J keeps bands up to E_F + 5.1 eV).
    Returns dict(tb2j=TB2JResult, J_tb2j=region J from TB2J (on-site vertex, meV),
    J_openjij=run.J_meV, vertex=run's vertex, n_spins, smearing_K, nz).  With vertex_projection='atomic'
    in the run the two numbers agree up to TB2J's band window (G from the bands below
    E_F + 5.1 eV only: 0.5-0.6 % for the H-adatom ribbons) and the different contours; on the
    same bands they agree to 1e-6 (benchmark of 19 Nov 2026)."""
    obj = run.obj
    if getattr(obj, "kind", None) != "periodic":
        raise ValueError("tb2j_from_run needs a periodic liechtenstein run (periodic=True)")
    n_k, shift = obj.kgrid
    if abs(shift) > 1e-9 or n_k % 2 == 0:
        raise ValueError("TB2J uses a Gamma-centred odd k grid; the run's grid is "
                         f"{n_k} (shift {shift})")
    T = smearing_K if smearing_K is not None else float(run.contour.get("T") or 100.0)
    nz = nz if nz is not None else (200 if T < 80 else 100)
    g = obj.H.geometry
    I, J = (np.unique(g.o2a(o)) for o in (obj.regions if len(obj.regions) else obj.orbs))
    mag = np.sort(np.concatenate([I, J]))
    kmesh = [1, 1, 1]
    kmesh[obj.axis] = n_k
    res = run_tb2j(obj.H, mag, kmesh=tuple(kmesh), smearing_K=T, nz=nz, compact=compact,
                   output_path=output_path)
    sign = -1.0 if run.config.get("reference") == "AFM" else 1.0      # same convention as OpenJij
    return dict(tb2j=res, J_tb2j=sign * region_J(res, I, J), J_openjij=run.J_meV,
                vertex=ojd.check_vertex(run.config.get("vertex_projection") or run.config.get("vertex") or "block"), n_spins=len(mag), smearing_K=T, nz=nz)

