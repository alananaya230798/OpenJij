"""oj_exchange - OpenJij module 2: exchange kernels, frozen-potential energy, workflow.

Kernels on the complex contour z (TranSIESTA TSCCEQ points, sum_z w F(z) = int f(e) F(e) de;
Papior et al., Comput. Phys. Commun. 212, 8 (2017)):

  rkky               K = Tr[D_i G0_ij D_j G0_ji]              pristine G0 (superposition system);
                                                              D = carbon Delta (+ Sigma_up - Sigma_dn
                                                              of the adatoms, downfold=True)
  liechtenstein(_sup) K = Tr[D_i Gup_ij D_j Gdn_ji]           LKAG, Liechtenstein et al.,
                                                              JMMM 67, 65 (1987)
  The single-defect methods share one assembled pair model, 'region' vertices (default) and
  the same regions. rkky_sup (second order around the spin-averaged superposition) was
  removed on 10 Dec 2026 (resonant for defects with an unpaired electron, see
  oj_device.RKKY_SUP_REMOVED); lambda_scan (Delta -> lambda Delta at a fixed spin-averaged
  Hamiltonian) shows where the weak-field expansion holds. Derivations, including the
  downfolded adatom vertices: docs/derivations.pdf (8 Dec 2026).
  J = 1000 Im sum_z p w K(z) [meV],  p = -1/(2 pi):  J = (E_FM - E_AFM)/2, J < 0 FM.
  AFM reference: the kernel with signed vertices is -J; the sign is flipped (s_i s_j).
  longitudinal=True: P = same with (K_upup + K_dndn)/2 (longitudinal response). TB2J's
  Table 2 (He et al., CPC 264, 107938 (2021); Szilva et al., PRL 111, 127204 (2013))
  reads J' = 2J - P, B = c0 (P - J)/2 from J and P; the tests of 5 Dec 2026 show these
  are not the angular biquadratic constants, so they are not computed here.

  frozen(_sup)       frozen-potential energy of a finite rotation of region i or j
                     (Lloyd's formula, torque + sine transform): harmonics of E(phi),
                     J' = b_1, B = 2 b_2, curvature = LKAG J (check).

Workflow: run_exchange (one pair, any method; reference 'FM', 'AFM', 'auto' or 'both' =
two independent runs), ExchangeRun / ReferenceRuns, load_results; input files:
read_input / run_input / main (openjij_run.py). Grids: see the run_exchange docstring.
"""
from __future__ import annotations
import datetime
import json
import numpy as np
import os
import runpy
import scipy.sparse as sps
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import splu
from typing import Dict, List, Optional
import oj_device as ojd
from oj_device import DFTDevice, SuperpositionDyson, auto_spec, canonical_method, load_defects
from oj_parallel import build_key, cache_dir, limit_blas_threads, load_build, save_build

__all__ = ['DEFAULT_PREFACTOR', 'ExchangeRun', 'LambdaScan', 'METHODS', 'ReferenceRuns', 'atom_pair_J', 'calculate_exchange_dyson', 'check_contour_temperature', 'lambda_scan', 'load_inputs', 'load_results', 'lp_orbital_contribution', 'project_vertices', 'run_exchange']


# ============================================================================
# Contour, results and the kernel of the device methods (rkky, liechtenstein)
# ============================================================================
def read_transiesta_contour(cc_file="TSCCEQ"):
    """
    Reads TranSiesta equilibrium contour file (TSCCEQ).

    Returns
    -------
    E_real, E_imag, W_real, W_imag : arrays
    E, W : complex arrays
    mu : float
        Chemical potential [eV].
    T : float
        Electronic temperature [K].
    """

    E_real, E_imag, W_real, W_imag = [], [], [], []
    mu, T = None, None

    read_mu, read_T = False, False

    with open(cc_file, "r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # Chemical potential label
            if line.startswith("#") and "Chemical potential:" in line:
                read_mu = True
                read_T = False
                continue

            # Electronic temperature label
            if line.startswith("#") and "Electronic temperature:" in line:
                read_T = True
                read_mu = False
                continue

            # Read chemical potential from the next commented line
            if read_mu:
                if not line.startswith("#"):
                    raise ValueError("Missing chemical potential in TSCCEQ")

                parts = line.lstrip("#").split()
                mu = float("".join(parts[:-1]))  # handles '+  0.000'
                read_mu = False
                continue

            # Read temperature from the next commented line
            if read_T:
                if not line.startswith("#"):
                    raise ValueError("Missing electronic temperature in TSCCEQ")

                parts = line.lstrip("#").split()
                T = float(parts[0])
                read_T = False
                continue

            # Skip remaining comment lines
            if line.startswith("#"):
                continue

            # Read contour energies and weights
            parts = line.split()

            if len(parts) >= 4:
                E_real.append(float(parts[0]))
                E_imag.append(float(parts[1]))
                W_real.append(float(parts[2]))
                W_imag.append(float(parts[3]))

    # Build arrays
    E_real = np.asarray(E_real)
    E_imag = np.asarray(E_imag)
    W_real = np.asarray(W_real)
    W_imag = np.asarray(W_imag)

    E = E_real + 1j * E_imag
    W = W_real + 1j * W_imag

    return E_real, E_imag, W_real, W_imag, E, W, mu, T

def class_sums(contribution, labels_i, labels_j, n_i, n_j):
    """Sum an orbital-pair matrix into orbital-class blocks."""
    out = np.zeros((n_i, n_j), dtype=complex)
    for a in range(n_i):
        rows = contribution[labels_i == a]
        for b in range(n_j):
            out[a, b] = rows[:, labels_j == b].sum()
    return out

@dataclass
class ExchangeResult:
    method: str
    J_meV: float
    J_k_meV: np.ndarray
    kpoints: np.ndarray
    k_weights: np.ndarray
    energies: np.ndarray
    contour_weights: np.ndarray
    weighted_kernel_kE: np.ndarray  # prefactor * W(E) * trace, not yet Im or x 1000
    J_orb_meV: Optional[np.ndarray]  # shape (len(orb_i), len(orb_j)); sums to J_meV
    prefactor: complex
    orb_i: np.ndarray
    orb_j: np.ndarray
    weighted_orbital_kernel_kE: Optional[np.ndarray] = None
    distance: Optional[float] = None
    # Per-energy kernel summed over pairs of orbital classes (C-pz, H, d, other):
    # shape (nk, nE, n_classes_i, n_classes_j); names in class_names_i / _j.
    weighted_class_kernel_kE: Optional[np.ndarray] = None
    class_names_i: Optional[tuple] = None
    class_names_j: Optional[tuple] = None
    # Optional longitudinal (same-spin) kernel, calculate_exchange(..., longitudinal=True):
    #   P = 1000 Im sum_kE p w (K_upup + K_dndn)/2, same prefactor and sign as J.
    # P = c0 d2 Omega / d eps_i d eps_j for a scaling of the exchange fields (longitudinal
    # response), J = c0 d2 Omega / d theta_i d theta_j (transverse); P = J when G_up = G_dn.
    # TB2J Table 2 (He et al., CPC 264, 107938 (2021); Szilva et al., PRL 111, 127204 (2013))
    # reads J' = 2J - P and B = c0 (P - J)/2 from them; these are NOT measured biquadratic
    # constants (see the frozen-potential method and the 5 Dec 2026 report).
    P_meV: Optional[float] = None
    weighted_P_kernel_kE: Optional[np.ndarray] = None
    # Optional cell-resolved periodic exchange (oj_periodic, cell_resolved=True):
    #   cell_R (nR,) cells; J_cell_meV (3, nR) rows i-j, i-i image, j-j image (at R=0 the
    #   intra-region binding, comparison only); sum_R J_cell_meV[0] = J_meV. cell_distance (nR,) anchor distance per R;
    #   weighted_cell_kernel_RE (3, nR, nE); cell_check = [gauge error i, j, shifted orbitals i, j].
    cell_R: Optional[np.ndarray] = None
    J_cell_meV: Optional[np.ndarray] = None
    cell_distance: Optional[np.ndarray] = None
    weighted_cell_kernel_RE: Optional[np.ndarray] = None
    cell_check: Optional[np.ndarray] = None
    # Vertex projection ('lp', 'block', 'atomic'; None = block, results before 8 Dec 2026).
    # With 'lp' the kernel runs on the supports (support_i/j: region + one bond shell) while
    # orb_i/orb_j and J_orb_meV are on the REGIONS: J_orb_meV[a, b] is the exchange of the
    # orbital LP vertices (P_a X + X P_a)/2, so its atom blocks are the atom-pair J_ab and
    # everything sums to J (lp_orbital_contribution; atom_pair_J).
    vertex_projection: Optional[str] = None
    support_i: Optional[np.ndarray] = None
    support_j: Optional[np.ndarray] = None
    # Global-rotation sum rule (sum_rule_check=True), same prefactor and sign as J (meV):
    #   K_i  curvature of rotating region i alone; K_ij (= J), K_iR coupling of i to the rest;
    #   violation = K_i - K_ij - K_iR (0 for a complete partition, i.e. vertex_projection='lp').
    sum_rule: Optional[dict] = None

    _CELL_FIELDS = ("cell_R", "J_cell_meV", "cell_distance", "weighted_cell_kernel_RE", "cell_check")
    _SUM_KEYS = ("K_i", "K_ij", "K_iR", "violation")

    def save(self, filename):
        """Store numeric results without pickled objects."""
        data = {
            "method": self.method,
            "J_meV": self.J_meV,
            "J_k_meV": self.J_k_meV,
            "kpoints": self.kpoints,
            "k_weights": self.k_weights,
            "energies": self.energies,
            "contour_weights": self.contour_weights,
            "weighted_kernel_kE": self.weighted_kernel_kE,
            "prefactor": self.prefactor,
            "orb_i": self.orb_i,
            "orb_j": self.orb_j,
        }
        if self.J_orb_meV is not None:
            data["J_orb_meV"] = self.J_orb_meV
        if isinstance(self.weighted_orbital_kernel_kE, np.memmap):
            # Keep the large orbital kernel as a separate memory-mapped .npy file.
            data["weighted_orbital_kernel_external"] = os.path.basename(
                self.weighted_orbital_kernel_kE.filename)
        elif self.weighted_orbital_kernel_kE is not None:
            data["weighted_orbital_kernel_kE"] = self.weighted_orbital_kernel_kE
        if self.distance is not None:
            data["distance"] = float(self.distance)
        if self.P_meV is not None:
            data["P_meV"] = float(self.P_meV)
            data["weighted_P_kernel_kE"] = self.weighted_P_kernel_kE
        if self.weighted_class_kernel_kE is not None:
            data["weighted_class_kernel_kE"] = self.weighted_class_kernel_kE
            data["class_names_i"] = np.asarray(self.class_names_i, dtype="U16")
            data["class_names_j"] = np.asarray(self.class_names_j, dtype="U16")
        for name in self._CELL_FIELDS:
            if getattr(self, name) is not None:
                data[name] = np.asarray(getattr(self, name))
        if self.vertex_projection is not None:
            data["vertex_projection"] = str(self.vertex_projection)
        for name in ("support_i", "support_j"):
            if getattr(self, name) is not None:
                data[name] = np.asarray(getattr(self, name), dtype=int)
        if self.sum_rule is not None:
            data["sum_rule"] = np.array([self.sum_rule[k] for k in self._SUM_KEYS], dtype=float)
        np.savez_compressed(filename, **data)

    @classmethod
    def load(cls, filename):
        """Read an exchange result saved in the compressed NumPy format."""
        with np.load(filename, allow_pickle=False) as f:
            orbital = f["J_orb_meV"].copy() if "J_orb_meV" in f.files else None
            orb_kernels = (f["weighted_orbital_kernel_kE"].copy() if "weighted_orbital_kernel_kE" in f.files  else None)
            if "weighted_orbital_kernel_external" in f.files:
                orb_path = os.path.join(os.path.dirname(filename),
                                        str(f["weighted_orbital_kernel_external"].item()))
                orb_kernels = np.load(orb_path, mmap_mode="r", allow_pickle=False)
            return cls(
                method=str(f["method"].item()),
                J_meV=float(f["J_meV"].item()),
                J_k_meV=f["J_k_meV"].copy(),
                kpoints=f["kpoints"].copy(),
                k_weights=f["k_weights"].copy(),
                energies=f["energies"].copy(),
                contour_weights=f["contour_weights"].copy(),
                weighted_kernel_kE=f["weighted_kernel_kE"].copy(),
                weighted_orbital_kernel_kE=orb_kernels,
                J_orb_meV=orbital,
                prefactor=complex(f["prefactor"].item()),
                orb_i=f["orb_i"].copy(),
                orb_j=f["orb_j"].copy(),
                distance=(float(f["distance"].item())
                          if "distance" in f.files and f["distance"].shape == ()
                          and f["distance"].dtype.kind in "fi" else None),
                weighted_class_kernel_kE=(f["weighted_class_kernel_kE"].copy()
                                          if "weighted_class_kernel_kE" in f.files else None),
                class_names_i=(tuple(str(x) for x in f["class_names_i"])
                               if "class_names_i" in f.files else None),
                class_names_j=(tuple(str(x) for x in f["class_names_j"])
                               if "class_names_j" in f.files else None),
                P_meV=float(f["P_meV"].item()) if "P_meV" in f.files else None,
                weighted_P_kernel_kE=(f["weighted_P_kernel_kE"].copy()
                                      if "weighted_P_kernel_kE" in f.files else None),
                **{name: f[name].copy() for name in cls._CELL_FIELDS if name in f.files},
                vertex_projection=(str(f["vertex_projection"].item()) if "vertex_projection" in f.files
                                   else str(f["vertex"].item()) if "vertex" in f.files else None),
                support_i=f["support_i"].copy() if "support_i" in f.files else None,
                support_j=f["support_j"].copy() if "support_j" in f.files else None,
                sum_rule=(dict(zip(cls._SUM_KEYS, map(float, f["sum_rule"])))
                          if "sum_rule" in f.files else None),
            )

def _selected_block(lu, target, source, rhs_batch=32):
    """[A^{-1}]_(target, source) from an LU factor, solving unit right-hand sides on
    the source orbitals in batches (same number of solves as _selected_product)."""
    n = lu.shape[0]
    source = np.asarray(source)
    out = np.empty((len(target), len(source)), dtype=np.complex128)
    for first in range(0, len(source), rhs_batch):
        last = min(len(source), first + rhs_batch)
        rhs = np.zeros((n, last - first), dtype=np.complex128)
        rhs[source[first:last], np.arange(last - first)] = 1.0
        out[:, first:last] = lu.solve(rhs)[target, :]
    return out


def _times_sparse(G, D):
    """Dense G times sparse (or dense) D, returned dense."""
    return np.asarray((sparse.csr_matrix(D).T @ G.T).T) if sparse.issparse(D) else G @ D


def _selected_product(lu, target, source, local_delta, rhs_batch=32):
    """Compute [A^{-1}]_(target,source) @ local_delta without full inverse.
    Uses only n-by-batch dense RHS and one small dense output. Note SuperLU
    factors themselves may fill in and can still consume substantial memory.
    """
    n = lu.shape[0]
    nt, ns = len(target), len(source)
    delta = local_delta.tocsc()
    out = np.empty((nt, ns), dtype=np.complex128)
    for first in range(0, ns, rhs_batch):
        last = min(ns, first + rhs_batch)
        rhs = np.zeros((n, last - first), dtype=np.complex128)
        rhs[source, :] = delta[:, first:last].toarray()
        out[:, first:last] = lu.solve(rhs)[target, :]
    return out

def _dxs(M, S):
    """Dense M times sparse S, dense result."""
    return np.asarray((sparse.csr_matrix(S).T @ np.asarray(M).T).T)


def lp_orbital_contribution(A, B, fi, fj):
    """Orbital-resolved LP kernel C[a, b], a in region i, b in region j, with
    sum(C) = Tr[V_i A V_j B] for the LP vertices V = (P F + F P)/2 (oj_device.lp_vertex).

    A = G^up[S_i, S_j], B = G^dn[S_j, S_i] on the supports; fi = (Xr_i, Xc_i, pos_i):
    Xr = F[region, support], Xc = F[support, region], pos = region positions in the support.
    C[a, b] = Tr[V_a A V_b B] with the orbital LP vertices V_a = (P_a F + F P_a)/2, so the sum
    over the orbitals of two atoms is the atom-pair exchange J_ab of their atomic LPs, and
    sum_{a in i, b in j} J_ab = J_ij exactly (additivity of the LP):
      4 C = (Xr_i A)[:, j] o (Xr_j B)[:, i]^T + (Xr_i A Xc_j) o B[j, i]^T
          + A[i, j] o (Xr_j B Xc_i)^T + (A Xc_j)[i, :] o (B Xc_i)[j, :]^T     (o: elementwise)"""
    Xri, Xci, ei = fi
    Xrj, Xcj, ej = fj
    A, B = np.asarray(A), np.asarray(B)
    XA = np.asarray(Xri @ A)                            # (r_i, S_j)
    XB = np.asarray(Xrj @ B)                            # (r_j, S_i)
    T1 = XA[:, ej] * XB[:, ei].T
    T2 = _dxs(XA, Xcj) * B[np.ix_(ej, ei)].T
    T3 = A[np.ix_(ei, ej)] * _dxs(XB, Xci).T
    T4 = _dxs(A[ei, :], Xcj) * _dxs(B[ej, :], Xci).T
    return 0.25 * (T1 + T2 + T3 + T4)


def _rest_field(X, Vi, Vj, regions, n, projection, atom_of=None):
    """Field of the rest R of a partition (space of size n): 'lp' X - V_i - V_j (complete),
    'block' the rest-rest block of X, 'atomic' its atomic blocks. Vi, Vj, X: (n, n) CSR."""
    if projection == "lp":
        return (X - Vi - Vj).tocsr()
    rest = np.ones(n, dtype=bool)
    for r in regions:
        rest[np.asarray(r, dtype=int)] = False
    M = sparse.coo_matrix(X)
    keep = rest[M.row] & rest[M.col]
    if projection == "atomic" and atom_of is not None:
        keep &= atom_of[M.row] == atom_of[M.col]
    return sparse.csr_matrix((M.data[keep], (M.row[keep], M.col[keep])), shape=(n, n))


def _embed(D, orbs, n):
    """(len(orbs),)^2 matrix placed at orbs of an (n, n) space (CSR)."""
    C = sparse.coo_matrix(D)
    o = np.asarray(orbs, dtype=int)
    return sparse.coo_matrix((C.data, (o[C.row], o[C.col])), shape=(n, n)).tocsr()


def _sum_rule_traces(Cu, Cd, cols, vi, Vj, VR, X=None):
    """Unweighted traces of the global-rotation sum rule at one energy.
    Cu, Cd : G^up[:, S_i], G^dn[:, S_i] (all rows of the space; G[c, b] = G[b, c] used)
    cols   : positions of S_i in the space; vi: V_i on S_i; Vj, VR, X: space-sized CSR
    X None : LKAG, K_i = Tr[(G^up - G^dn) V_i] - Tr[V_i G^up V_i G^dn]
    X      : second order (one propagator), K_i = Tr[V_i G X G] - Tr[V_i G V_i G]
    Returns (K_i, K_ij, K_iR); K_XY = Tr[V_X G^up V_Y G^dn] = sum(Cu o (V_Y Cd V_X))."""
    vi = sparse.csr_matrix(vi)
    trace = lambda V: np.sum(Cu * _dxs(np.asarray(V @ Cd), vi))
    Gu, Gd = Cu[cols, :], Cd[cols, :]
    self_ = np.sum(np.asarray(vi @ Gu) * np.asarray(vi @ Gd).T)
    first = vi.multiply((Gu - Gd).T).sum() if X is None else trace(X)
    return first - self_, trace(Vj), trace(VR)


def _validate_vertex(Delta, orbitals, n, label):
    orb = np.asarray(orbitals, dtype=int)
    if orb.ndim != 1 or not len(orb):
        raise ValueError(f"{label}: selected orbitals must be a nonempty 1D array")
    if np.any(orb < 0) or np.any(orb >= n) or len(np.unique(orb)) != len(orb):
        raise ValueError(f"{label}: duplicate or invalid orbital indices")
    D = sparse.csr_matrix(Delta, dtype=np.complex128)
    if D.shape != (len(orb), len(orb)):
        raise ValueError(f"{label}: Delta {D.shape} incompatible with {len(orb)} orbitals")
    return D, orb

def print_exchange_header(method_text, rows, header=None):
    """Header of an exchange run: Method, then the run rows (`header` first)."""
    ojd._section("Exchange calculation")
    ojd.report_rows([("Method", method_text)] + list(header or []) + list(rows))
    ojd._close()

def _sum_rule_dict(terms):
    """{K_i, K_ij, K_iR, violation} (meV) from the weighted traces, or None."""
    if terms is None:
        return None
    K = [1000.0 * float(np.imag(t)) for t in terms]
    return dict(K_i=K[0], K_ij=K[1], K_iR=K[2], violation=K[0] - K[1] - K[2])


def print_exchange_result(J_meV, method, seconds, P=None, sum_rule=None):
    ojd._section("Result")
    print(f"J = {J_meV:.6f} meV   ({method}, {seconds:.1f} s)")
    if P is not None:
        print(f"P = {P:.6f} meV   (longitudinal, same-spin kernel)")
    if sum_rule is not None:
        k = sum_rule
        rel = abs(k["violation"]) / max(abs(k["K_ij"]), 1e-300)
        print(f"Sum rule (global rotation, units of J): K_i = {k['K_i']:+.6f}, K_ij = {k['K_ij']:+.6f}, "
              f"K_iR = {k['K_iR']:+.6f} meV")
        print(f"{'':20s}violation K_i - K_ij - K_iR = {k['violation']:+.3e} meV "
              f"({100 * rel:.3g} % of |K_ij|; 0 for a complete partition, vertex_projection='lp')")
    ojd._close()

def calculate_exchange(
    method,
    H_ref,
    Delta_i, orb_i,
    Delta_j, orb_j,
    energies, contour_weights,
    orbital_resolved=False,
    orbital_kernel="full",
    longitudinal=False,
    rhs_batch=32,
    spin_independent_leads=True, # Share spin-0 leads for a physically nonmagnetic electrode
    verbose=False,
    nk=(1, 1, 1),
    axes=("x", "y", "z"),
    trs=False,
    HamL=None,
    semi_L=None,
    HamR=None,
    semi_R=None,
    left_orbs=None,
    right_orbs=None,
    lead_eta=1e-5,
    prefactor = -1.0 /(2*np.pi),
    self_energy_mode="compute",
    calculation_folder=None,
    write_results=False,
    results_name="Results",
    mpi=False,
    lead_mu=0.0,
    distance=None,
    header=None,
    regions=None,
    lp_fields=None,
    vertex_projection=None,
    sum_rule_check=False,
):
    """Compute exchange from a selected reference using sparse LU.

    Before calling, align device and electrode potentials and ensure that
    the magnetic vertices use the same orbital ordering as H_ref.

    Algorithm for every k-point and complex contour energy:
      1. Build sparse A_sigma = z*S(k) - H_sigma(k) - Sigma_elec(z,k).
      2. Sparse-LU factorize A_sigma; never form the full inverse G.
      3. Solve A_sigma X = B for columns of each local Delta, in batches.
      4. Form local G_ij*Delta_j and G_ji*Delta_i blocks.
      5. Sum trace contributions, contour weights, and k-point weights.

    H_ref : sisl.Hamiltonian
        Pristine host for 'rkky' or one spin-polarized two-defect host for
        'liechtenstein'. Magnetic vertices must use the orbital indices of this
        Hamiltonian.
    energies, contour_weights : complex arrays
        E + 1j*eta and complex quadrature weights from TSCCEQ.
    HamL, HamR : sisl Hamiltonians, optional
        Left/right electrode Hamiltonians (nonmagnetic physically, but they
        may come from a spin-polarized DFT run). When both supplied,
        RecursiveSI is constructed INSIDE this function, once per calculation.
    semi_L, semi_R : str, required with HamL/HamR
        Semi-infinite directions exactly as in the old code, e.g. '-B', '+B'.
    left_orbs, right_orbs : array-like of int, optional
        Global device orbital indices on which to place the lead self-energies.
        Omit to reproduce first/last contiguous-block assumption, but
        note this is only safe when the device interface orbital ordering
        matches the electrode's surface orbital ordering exactly.
    prefactor : float or complex
        User-defined multiplier of the contour-weighted kernel (default -1/2pi).
        Its sign and normalization depend on the Heisenberg convention,
        Delta=H_up-H_down and the contour weights; benchmark these factors.
    lead_eta : float
        RecursiveSI eta. For complex contour energies z, sisl uses Im(z).
    orbital_resolved : bool
        Integrate the contributions for each pair of local basis orbitals.
    orbital_kernel : {"full", "classes", "none"}
        What is kept per contour energy when orbital_resolved is True.
        "full": the whole orbital-pair kernel (n_i x n_j per energy; with MPI
        written as one file per energy and gathered by rank 0, which is slow
        for large vertices). "classes": the kernel summed over pairs of orbital
        classes (C-pz, H, d, other), reduced in memory, no files. "none": only
        the energy-integrated J_orb.
    nk : tuple of 3 integers, optional
        Monkhorst-Pack counts, e.g. (21, 5, 0) for x/y sampling and
        Gamma-only z. This is the only k-point input.
    axes : tuple of str
        Axis labels corresponding to nk entries (default x,y,z).
    trs : bool
        Enable sisl time-reversal reduction; disabled by default.
    spin_independent_leads : bool
        True reuses electrode spin 0 for both device spins. This is intended
        for physically nonmagnetic electrodes, even if their DFT file has
        two spin channels. False uses the respective electrode spin channels.
    self_energy_mode : str
        'compute' uses RecursiveSI,
        'read' loads Left/Right.TBTGF,
        'compute+write' writes both spin channels then reads the files.
    calculation_folder : str, optional
        Calculation directory containing Deltas, Self_Energies and Results.
    write_results : bool
        Write results in calculation_folder
    mpi : bool
        Divide contour energies between mpi4py ranks; rank 0 returns result.
    lead_mu : float
        Chemical potential written in TBTGF header (eV).
    longitudinal : bool
        'liechtenstein': also integrate the same-spin kernel P (result.P_meV). The
        extra blocks G_up_ji, G_dn_ij come from the transposes when A is complex
        symmetric (real H at Gamma, checked per energy; no new solve), otherwise from
        extra back-substitutions with the same LU factors.

    regions : (region_i, region_j) device orbitals of the two (disjoint) regions when the
        vertices are projected (Device.exchange_kwargs after project_vertices). With
        vertex_projection='lp' the vertices live on their supports (orb_i, orb_j: region + one bond
        shell), which share the half i-j bonds; disjointness is checked on the regions.
    lp_fields : ((Xr_i, Xc_i, pos_i), (Xr_j, Xc_j, pos_j)) of oj_device.lp_vertex: with
        orbital_resolved the orbital arrays are on the REGIONS and give the exchange of the
        orbital LP vertices (lp_orbital_contribution; atom blocks = atom-pair J_ab).
    vertex_projection : 'lp', 'block' or 'atomic' (header, result, sum rule partition).
    sum_rule_check : 'liechtenstein' at Gamma: also K_i (rotation of region i alone) and K_iR
        (coupling of i to the rest of the device, partition of the same projection), so that
        result.sum_rule['violation'] = K_i - K_ij - K_iR measures the part of X that the
        projection assigns to no region (zero for 'lp'). Solves the columns of S_i for both
        spins instead of S_j / S_i (needs real H, checked).

    Exchange kernel (the user-selected prefactor is applied afterwards):
        liechtenstein : Tr[Delta_i Gup_ij Delta_j Gdn_ji]   (LKAG, Liechtenstein et al.,
                        JMMM 67, 65 (1987); K_dnup gives the same J for real H at Gamma)
    The second-order rkky and liechtenstein_sup run on the superposition (Dyson) system:
    calculate_exchange_dyson.
        The result uses 1000 * Im(sum_kE prefactor * weight * kernel) in meV.
    verbose : True -> run header and result (rank 0); 2 -> also one line per
        k point and contour energy.
    header : optional [(label, value)] rows printed after 'Method' in the run
        header (run_exchange: builder and basis).
    """
    import time
    t_start = time.perf_counter()
    method = method.lower().strip()

    from oj_parallel import mpi_comm

    comm, rank, size = mpi_comm(mpi)
    self_energy_mode = self_energy_mode.lower().strip()
    if self_energy_mode not in ("compute", "read", "compute+write"):
        raise ValueError("self_energy_mode must be compute, read or compute+write")
    if (mpi or self_energy_mode != "compute") and calculation_folder is None:
        raise ValueError("calculation_folder required for MPI or TBTGF I/O")
    # Sanity checks
    if method != "liechtenstein":
        raise ValueError("calculate_exchange is the LKAG kernel of a device: method='liechtenstein' "
                         "(rkky and liechtenstein_sup: calculate_exchange_dyson)")
    if rhs_batch < 1:
        raise ValueError("rhs_batch must be >=1")
    # NEW: NM and Liechtenstein use one common two-defect reference.
    if isinstance(H_ref, (list, tuple)):
        raise ValueError(f"{method} requires a single reference Hamiltonian")
    if not H_ref.spin.is_polarized:
        raise ValueError("Liechtenstein requires one spin-polarized two-defect H_ref")
    H_refs = [H_ref]
    H_base = H_refs[0]
    n = H_base.no
    # 1. Self Energy
    direct_leads = any(v is not None for v in (HamL, semi_L, HamR, semi_R))
    self_energy = None
    if direct_leads and any(v is None for v in (HamL, semi_L, HamR, semi_R)):
        raise ValueError("Supply all of HamL, semi_L, HamR, semi_R together")
    if not direct_leads and (left_orbs is not None or right_orbs is not None):
        raise ValueError("left_orbs/right_orbs only apply with HamL/HamR")
    # A semi-infinite direction MUST NOT ALSO BE INTEGRATED with Bloch k.
    # In your original -B/+B GNR setup, k_y is not a periodic direction.
    if direct_leads:
        if semi_L not in ("+A", "-A", "+B", "-B", "+C", "-C") or \
           semi_R not in ("+A", "-A", "+B", "-B", "+C", "-C"):
            raise ValueError("Electrode directions must be +/-A, +/-B or +/-C")
        # Identify transport direction: A=0, B=1, C=2
        open_axis = "ABC".index(semi_L[1])
        counts = {axis.lower(): max(1, int(count))     for axis, count in zip(axes, nk) }
        # Do not sample k along the transport direction
        if counts["xyz"[open_axis]] > 1:
            raise ValueError(    f"Cannot sample k along open electrode direction {semi_L[1]}" )
        for side, electrode in (("left", HamL), ("right", HamR)):
            if electrode.nsc[open_axis] != 3:
                raise ValueError(f"{side} electrode requires nsc[{open_axis}]=3 along the transport direction")
        # An electrode must contain +/- nearest-cell couplings on
        # every Bloch-sampled axis (nsc=3 on that axis).
        for axis, axis_name in enumerate("xyz"):
            if counts[axis_name] > 1:
                for side, electrode in (("left", HamL), ("right", HamR)):
                    if electrode.nsc[axis] != 3:
                        raise ValueError(f"{side} electrode requires nsc[{axis_name}]=3 for k sampling, got {electrode.nsc[axis]}")
        # Remove periodic couplings of the device along transport direction
        for ih, h in enumerate(H_refs):
            if h.nsc[open_axis] != 1:
                h = h.copy()
                h.set_nsc([None if i != open_axis else 1 for i in range(3)])
                H_refs[ih] = h
        H_base = H_refs[0]
        # Electrode provider is selected after the k-point grid is known.
    # 1. Reading Perturbations
    Di, oi = _validate_vertex(Delta_i, orb_i, n, "i")
    Dj, oj = _validate_vertex(Delta_j, orb_j, n, "j")

    # NEW: local spin rotations must have disjoint orbital regions (with vertex_projection='lp' the
    # supports oi, oj share the half i-j bonds; the regions themselves are disjoint).
    reg_i, reg_j = ((np.asarray(regions[0], dtype=int), np.asarray(regions[1], dtype=int))
                    if regions is not None else (oi, oj))
    if method == "liechtenstein" and np.intersect1d(reg_i, reg_j).size:
        raise ValueError("Liechtenstein magnetic regions overlap; use disjoint radius/masks")
    projection = ojd.check_vertex(vertex_projection) if vertex_projection else "block"
    lp_orb = bool(orbital_resolved and lp_fields is not None)
    if sum_rule_check and method != "liechtenstein":
        raise ValueError("sum_rule_check is available for the 'liechtenstein' kernel")
    if direct_leads and method == "liechtenstein":
        li, ri = ojd.check_electrode_interfaces(H_base, HamL, HamR,
                                             left_orbs=left_orbs, right_orbs=right_orbs)
        interfaces = np.union1d(li, ri)
        if np.intersect1d(np.union1d(reg_i, reg_j), interfaces).size:
            raise ValueError("Magnetic region overlaps a device/electrode interface")
        # LP support shell (half bonds) on interface orbitals: harmless when the field there is
        # negligible (the leads are nonmagnetic); warn above 1 meV
        for lab, D, o in (("i", Di, oi), ("j", Dj, oj)):
            on_if = np.isin(o, interfaces)
            if on_if.any():
                mx = float(np.abs(sparse.csr_matrix(D)[np.flatnonzero(on_if)].toarray()).max())
                if mx > 1e-3:
                    warnings.warn(f"the vertex support of region {lab} reaches the device/electrode "
                                  f"interface with |V| up to {1000 * mx:.2f} meV (half bonds of the "
                                  "Local Projection); enlarge the buffer (N_buffer) or the device",
                                  stacklevel=2)

    orb_i_eff, orb_j_eff = oi, oj
    Delta_i_z, Delta_j_z = Di, Dj                      # static vertices

    # 2. Complex Contour
    z_array = np.asarray(energies, dtype=np.complex128)
    w_array = np.asarray(contour_weights, dtype=np.complex128)

    # 3. K-points
    kvals, kw = ojd.monkhorst_pack_grid(H_base, nk=nk, axes=axes, trs=trs)
    if verbose and rank == 0:
        rows = [("Transport axis", (f"{open_axis} (open, electrodes {semi_L} / {semi_R})"
                                    if direct_leads else "none (no electrodes)")),
                ("k points", ojd.kpoint_text(kvals, kw, nk, trs)),
                ("Vertex orbitals", f"i={len(orb_i_eff)}, j={len(orb_j_eff)} "
                                    f"(overlap {np.intersect1d(orb_i_eff, orb_j_eff).size})")]
        rows += [("Contour energies", f"{len(z_array)}" + (f" on {size} ranks" if size > 1 else "")),
                 ("Self-energies", self_energy_mode),
                 ("Prefactor", f"{complex(prefactor).real:.6f}")]
        print_exchange_header(method, rows, header)

    # Save input perturbations and configuration once, on rank 0.
    config_error = None
    if calculation_folder is not None:
        from oj_parallel import prepare_calculation_folder
        try:
            prepare_calculation_folder(
                calculation_folder, H_refs, method, Di, oi, Dj, oj, z_array, w_array,
                nk, axes, trs, spin_independent_leads, orbital_resolved, prefactor,
                left_orbs, right_orbs, lead_eta, semi_L, semi_R,
                rank=rank, results_name=results_name)
        except Exception as exc:
            config_error = f'{type(exc).__name__}: {exc}'
    if comm is not None:
        config_error = comm.bcast(config_error if rank == 0 else None, root=0)
    if config_error:
        raise RuntimeError('Calculation configuration failed: ' + config_error)

    if direct_leads:
        if self_energy_mode in ("read", "compute+write"):
            from oj_parallel import TBTGFProvider, write_electrode_tbtgf
            se_folder = os.path.join(calculation_folder, "Self_Energies")
            if self_energy_mode == "compute+write":
                write_electrode_tbtgf(
                    se_folder, H_base, HamL, semi_L, HamR, semi_R,
                    z_array, nk=nk, axes=axes, trs=trs,
                    left_orbs=left_orbs, right_orbs=right_orbs,
                    lead_eta=lead_eta, mu=lead_mu, mpi=mpi)
            self_energy = TBTGFProvider(
                se_folder, H_base, HamL, HamR, semi_L, semi_R,
                z_array, kvals, kw, left_orbs=left_orbs,
                right_orbs=right_orbs, lead_eta=lead_eta, mu=lead_mu)
        else:
            self_energy = ojd.recursive_leads_from_hamiltonians(
                H_device=H_base,
                HamL=HamL, semi_L=semi_L,
                HamR=HamR, semi_R=semi_R,
                left_orbs=left_orbs, right_orbs=right_orbs,
                eta=lead_eta,
                polarized_leads=(HamL.spin.is_polarized or HamR.spin.is_polarized))
    elif self_energy_mode != "compute":
        raise ValueError("TBTGF modes require electrodes")

    # 4. Kernels
    kernels = np.zeros((len(kvals), len(z_array)), dtype=np.complex128)  # CHANGE: nk is a 3-tuple
    if sum_rule_check and len(kvals) != 1:
        raise ValueError("sum_rule_check needs a single k point (Gamma)")
    # orbital-resolved arrays: vertex orbitals (block, atomic) or the regions (lp)
    orb_out_i, orb_out_j = (reg_i, reg_j) if lp_orb else (orb_i_eff, orb_j_eff)
    sum_terms = np.zeros(3, dtype=complex) if sum_rule_check else None
    if sum_rule_check:
        cols_i = np.asarray(orb_i_eff, dtype=int)
        atom_of = np.asarray(H_base.geometry.o2a(np.arange(n))) if projection == "atomic" else None
    orb_integrated = np.zeros((len(orb_out_i), len(orb_out_j)), dtype=complex) if orbital_resolved else None
    if orbital_kernel not in ("full", "classes", "none"):
        raise ValueError("orbital_kernel must be 'full', 'classes' or 'none'")
    keep_full = orbital_resolved and orbital_kernel == "full"
    class_kernels = None
    if orbital_resolved and orbital_kernel == "classes":
        lab_i, names_i = ojd.orbital_class_labels(H_base.geometry, orb_out_i)
        lab_j, names_j = ojd.orbital_class_labels(H_base.geometry, orb_out_j)
        class_kernels = np.zeros((len(kvals), len(z_array), len(names_i), len(names_j)), dtype=complex)

    # orbital contribution for each k-point and contour energy
    if keep_full and size == 1:
        if calculation_folder is None:
            orb_kernels = np.zeros((len(kvals), len(z_array), len(orb_out_i), len(orb_out_j)), dtype=complex)
        else:
            orb_kernels = np.lib.format.open_memmap(
                os.path.join(calculation_folder, results_name, "weighted_orbital_kernel.npy"),
                mode="w+", dtype=np.complex128,
                shape=(len(kvals), len(z_array), len(orb_out_i), len(orb_out_j)))
    else:
        orb_kernels = None
    p = complex(prefactor)
    P_kernels = np.zeros((len(kvals), len(z_array)), dtype=np.complex128) if longitudinal else None

    #5. Loop over kpts
    for ik, kvec in enumerate(kvals):
        # 6. Get Hk,Sk
        Sk = sparse.csc_matrix(H_base.Sk(k=kvec, format="csr"), dtype=complex)
        # both spins of the SAME two-defect Hamiltonian
        Hkup = sparse.csc_matrix(H_base.Hk(k=kvec, spin=0, format="csr"), dtype=complex)
        Hkdn = sparse.csc_matrix(H_base.Hk(k=kvec, spin=1, format="csr"), dtype=complex)

        for ie in range(rank, len(z_array), size):
            z = z_array[ie]

            # At this (k,E), cache embedding by spin to avoid repeated TBTGF reads.
            sigma_by_spin = {}
            def embedded_sigma(spin):
                key = 0 if spin_independent_leads else spin
                if key not in sigma_by_spin:
                    if self_energy is None:
                        terms = None
                    elif self_energy_mode == "compute":
                        terms = self_energy(z, kvec, key)
                    else:
                        terms = self_energy(z, kvec, key, ie=ie, ik=ik)
                    sigma_by_spin[key] = ojd._lead_embedding(n, terms)
                return sigma_by_spin[key]
            shared_sigma = None
            if spin_independent_leads:
                # NEW: physically NM leads use the same self-energy for up/down.
                shared_sigma = embedded_sigma(0)

            def factor(hmat, spin, overlap=None, check_symmetric=False):
                """
                Factorize the inverse retarded Green's function:
                G(z,k) = [z S(k) - H(k) - Sigma(z,k)]^(-1)

                Parameters
                ----------
                hmat : sparse matrix
                    Spin-dependent or nonmagnetic Hamiltonian H(k).
                spin : int
                    spin index
                Returns
                -------
                scipy.sparse.linalg.SuperLU
                LU factorization of the inverse Green's function.
                """
                if shared_sigma is not None:
                    sigma = shared_sigma
                else:
                    sigma = embedded_sigma(spin)
                A = (z * (Sk if overlap is None else overlap) - hmat - sigma).tocsc()
                if check_symmetric:
                    return splu(A), ojd._is_complex_symmetric(A)
                return splu(A)
            orb_contribution = None
            # NEW: standard common-reference kernel Gup_ij Dj Gdn_ji Di.
            # Factorize one spin at a time to limit LU memory usage.
            if sum_rule_check:
                # columns of S_i of both spins give every block (A complex symmetric):
                # G_ij = G[S_j, S_i]^T, G_ji = G[S_j, S_i], and the sum-rule traces
                Cs = []
                for Hs, sp in ((Hkup, 0), (Hkdn, 1)):
                    lu, sym = factor(Hs, sp, check_symmetric=True)
                    if not sym:
                        raise ValueError("sum_rule_check needs a real Hamiltonian at Gamma "
                                         "(A = zS - H - Sigma complex symmetric)")
                    Cs.append(_selected_block(lu, np.arange(n), cols_i, rhs_batch))
                    del lu
                Cu, Cd = Cs
                Gu_ij, Gd_ji = Cu[orb_j_eff, :].T, Cd[orb_j_eff, :]
                x_up = _times_sparse(Gu_ij, Delta_j_z)
                y_dn = _times_sparse(Gd_ji, Delta_i_z)
                if lp_orb:
                    orb_contribution = lp_orbital_contribution(Gu_ij, Gd_ji, *lp_fields)
                if longitudinal:
                    x_dn = _times_sparse(Gd_ji.T, Delta_j_z)
                    y_up = _times_sparse(Cu[orb_j_eff, :], Delta_i_z)
                    P_kernels[ik, ie] = p * w_array[ie] * 0.5 * (np.sum(x_up * y_up.T)
                                                                + np.sum(x_dn * y_dn.T))
                Xk = (Hkup - Hkdn).tocsr()
                VR = _rest_field(Xk, _embed(Delta_i_z, orb_i_eff, n), _embed(Delta_j_z, orb_j_eff, n),
                                 (reg_i, reg_j), n, projection, atom_of)
                sum_terms += kw[ik] * p * w_array[ie] * np.array(_sum_rule_traces(
                    Cu, Cd, cols_i, Delta_i_z, _embed(Delta_j_z, orb_j_eff, n), VR))
                del Cs, Cu, Cd
            elif not longitudinal and lp_orb:
                lu_up = factor(Hkup, 0)
                Gu_ij = _selected_block(lu_up, orb_i_eff, orb_j_eff, rhs_batch)
                del lu_up
                lu_dn = factor(Hkdn, 1)
                Gd_ji = _selected_block(lu_dn, orb_j_eff, orb_i_eff, rhs_batch)
                del lu_dn
                x_up = _times_sparse(Gu_ij, Delta_j_z)
                y_dn = _times_sparse(Gd_ji, Delta_i_z)
                orb_contribution = lp_orbital_contribution(Gu_ij, Gd_ji, *lp_fields)
            elif not longitudinal:
                lu_up = factor(Hkup, 0)
                x_up = _selected_product(lu_up, orb_i_eff, orb_j_eff, Delta_j_z, rhs_batch)
                del lu_up
                lu_dn = factor(Hkdn, 1)
                y_dn = _selected_product(lu_dn, orb_j_eff, orb_i_eff, Delta_i_z, rhs_batch)
                del lu_dn
            else:
                # Raw blocks G_ij (columns of j) instead of G_ij Delta_j: same number of
                # right-hand sides. G_ji = G_ij^T when A is complex symmetric.
                lu_up, sym_up = factor(Hkup, 0, check_symmetric=True)
                Gu_ij = _selected_block(lu_up, orb_i_eff, orb_j_eff, rhs_batch)
                Gu_ji = Gu_ij.T if sym_up else _selected_block(lu_up, orb_j_eff, orb_i_eff, rhs_batch)
                del lu_up
                lu_dn, sym_dn = factor(Hkdn, 1, check_symmetric=True)
                Gd_ji = _selected_block(lu_dn, orb_j_eff, orb_i_eff, rhs_batch)
                Gd_ij = Gd_ji.T if sym_dn else _selected_block(lu_dn, orb_i_eff, orb_j_eff, rhs_batch)
                del lu_dn
                x_up = _times_sparse(Gu_ij, Delta_j_z)       # G^up_ij Delta_j
                y_dn = _times_sparse(Gd_ji, Delta_i_z)       # G^dn_ji Delta_i
                x_dn = _times_sparse(Gd_ij, Delta_j_z)
                y_up = _times_sparse(Gu_ji, Delta_i_z)
                P_kernels[ik, ie] = p * w_array[ie] * 0.5 * (np.sum(x_up * y_up.T)
                                                            + np.sum(x_dn * y_dn.T))
                if lp_orb:
                    orb_contribution = lp_orbital_contribution(Gu_ij, Gd_ji, *lp_fields)
            contribution = x_up * y_dn.T
            weighted = p * w_array[ie]
            # integrate kernenls
            kernels[ik, ie] = weighted * contribution.sum()
            if orb_contribution is not None:          # LP: orbital LP vertices on the regions
                contribution = orb_contribution
            if orbital_resolved:
                orb_integrated += kw[ik] * weighted * contribution
                if class_kernels is not None:
                    class_kernels[ik, ie] = weighted * class_sums(contribution, lab_i, lab_j,
                                                                  len(names_i), len(names_j))
                if not keep_full:
                    pass
                elif size == 1:
                    orb_kernels[ik, ie] = weighted * contribution
                else:
                    from oj_parallel import _atomic_npy
                    temp_file = os.path.join(
                        calculation_folder, results_name, "tmp", f"Orb_E{ie:08d}_K{ik:04d}.npy")
                    _atomic_npy(temp_file, weighted * contribution)
            if verbose and verbose >= 2:
                print(f"k={ik+1}/{len(kvals)} E={ie+1}/{len(z_array)} K={kernels[ik,ie]:.6g}")
    if comm is not None:
        from mpi4py import MPI
        total_kernels = np.zeros_like(kernels) if rank == 0 else None
        comm.Reduce(kernels, total_kernels, op=MPI.SUM, root=0)
        kernels = total_kernels
        if P_kernels is not None:
            total_P = np.zeros_like(P_kernels) if rank == 0 else None
            comm.Reduce(P_kernels, total_P, op=MPI.SUM, root=0)
            P_kernels = total_P
        if orbital_resolved:
            total_orb = np.zeros_like(orb_integrated) if rank == 0 else None
            comm.Reduce(orb_integrated, total_orb, op=MPI.SUM, root=0)
            orb_integrated = total_orb
        if class_kernels is not None:
            total_cls = np.zeros_like(class_kernels) if rank == 0 else None
            comm.Reduce(class_kernels, total_cls, op=MPI.SUM, root=0)
            class_kernels = total_cls
        if sum_terms is not None:
            total_sr = np.zeros_like(sum_terms) if rank == 0 else None
            comm.Reduce(sum_terms, total_sr, op=MPI.SUM, root=0)
            sum_terms = total_sr
        comm.Barrier()
        if rank != 0:
            if self_energy_mode in ("read", "compute+write") and self_energy is not None:
                self_energy.close()
            return None
        if keep_full and size > 1:
            from pathlib import Path
            orb_kernels = np.lib.format.open_memmap(
                os.path.join(calculation_folder, results_name, "weighted_orbital_kernel.npy"),
                mode="w+", dtype=np.complex128,
                shape=(len(kvals), len(z_array), len(orb_out_i), len(orb_out_j)))
            for ie in range(len(z_array)):
                for ik in range(len(kvals)):
                    f = Path(calculation_folder) / results_name / "tmp" / f"Orb_E{ie:08d}_K{ik:04d}.npy"
                    block = np.load(f, allow_pickle=False, mmap_mode="r")
                    orb_kernels[ik, ie] = block
                    del block
                    f.unlink()
            orb_kernels.flush()
    if self_energy_mode in ("read", "compute+write") and self_energy is not None:
        self_energy.close()
    J_k = 1000.0 * np.imag(kernels.sum(axis=1))         # meV per k point
    J = float(np.dot(kw, J_k))
    J_orb = 1000.0 * orb_integrated.imag if orbital_resolved else None
    P = (float(np.dot(kw, 1000.0 * np.imag(P_kernels.sum(axis=1))))
         if P_kernels is not None else None)
    result = ExchangeResult(
        method=method, J_meV=J, J_k_meV=J_k, kpoints=kvals,
        k_weights=kw, energies=z_array, contour_weights=w_array,
        weighted_kernel_kE=kernels, J_orb_meV=J_orb,
        prefactor=p, orb_i=np.array(orb_out_i), orb_j=np.array(orb_out_j),
        weighted_orbital_kernel_kE=orb_kernels, distance=distance,
        weighted_class_kernel_kE=class_kernels,
        class_names_i=names_i if class_kernels is not None else None,
        class_names_j=names_j if class_kernels is not None else None,
        P_meV=P, weighted_P_kernel_kE=P_kernels,
        vertex_projection=projection if vertex_projection else None,
        support_i=np.array(orb_i_eff) if regions is not None else None,
        support_j=np.array(orb_j_eff) if regions is not None else None,
        sum_rule=_sum_rule_dict(sum_terms))
    if (calculation_folder is not None) and (write_results ==True) :
        result.save(os.path.join(calculation_folder, results_name, "ExchangeResult.npz"))
    if verbose:
        print_exchange_result(J, method, time.perf_counter() - t_start, P=P,
                              sum_rule=result.sum_rule)
    return result


# ============================================================================
# Kernels of the superposition methods (rkky, liechtenstein_sup)
# ============================================================================
# ===========================================================================
# Vertex models of the single-defect methods (printed in every run)
# ===========================================================================
# A rotation model says WHICH part of the exchange field turns when "moment i" turns.
#   'region': the total splitting inside region i, s_i Delta_i + s_j Delta_j restricted to the
#             region (the partner's tail rotates with i). LKAG rotates local moments, i.e. the
#             total local field; this is also what the two-defect DFT device does (its Delta
#             cannot be split by owner). Most physical for liechtenstein_sup / frozen_sup.
#   'own':    the defect's own single-defect splitting s_i Delta_i on region i (independent
#             insertions, the vertex of textbook RKKY, J_sd S_i . s(r_i)). In a second-order
#             theory the field of each insertion belongs to it, so this is the natural vertex
#             of rkky; 'region' there is the weak-field limit of liechtenstein_sup
#             (and of the DFT LKAG definition) and counts the partner's tail as pair exchange.
# Both give the exact theta_i theta_j coefficient of their own model; they differ in the model.
VERTEX_MODELS = {
    "region": ("total splitting of the superposed pair in each disjoint region; the whole "
               "region (partner's tail included) rotates rigidly - LKAG/DFT-device definition"),
    "own": ("own single-defect splitting of each defect on its region (independent "
            "insertions); the partner's tail is not rotated"),
}
_SECOND_ORDER = ("rkky",)
_LKAG_LIKE = ("liechtenstein_sup", "frozen_sup")

_WARNED = set()

def _warn_once(message: str, stacklevel: int = 3) -> None:
    """warnings.warn once per process and message (the vertex-model notes would otherwise
    repeat in every run of a scan; the model is also printed in every run header)."""
    if message not in _WARNED:
        _WARNED.add(message)
        warnings.warn(message, stacklevel=stacklevel)

def vertex_model(method: str, vertex_field: str):
    """(description, warning or None) of the vertex choice of a single-defect method.
    The warning says when the choice is not the most physical one for that method."""
    desc = VERTEX_MODELS[vertex_field]
    warn = None
    if method in _SECOND_ORDER and vertex_field == "region":
        warn = (f"{method} with vertex_field='region': the tail of defect j inside region i rotates "
                "with i, so part of j's own polarization is counted as pair exchange. This keeps "
                f"{method} the weak-field limit of liechtenstein_sup / the DFT LKAG definition; the "
                "textbook RKKY vertex (independent insertions) is vertex_field='own'.")
    elif method in _LKAG_LIKE and vertex_field == "own":
        warn = (f"{method} with vertex_field='own': only the defect's own single-defect field rotates; "
                "the partner's tail inside the region stays collinear in G_up, G_dn. LKAG rotates "
                "the total local field (vertex_field='region', as the two-defect DFT device).")
    return desc, warn

def calculate_exchange_dyson(system: ojd.DysonSystem, method: str, energies, contour_weights,
                             prefactor=-1.0 / (2 * np.pi), lead_eta: float = 1e-5,
                             orbital_resolved: bool = False,
                             verbose: bool = False, calculation_folder=None,
                             results_name: Optional[str] = None, write_results: bool = False,
                             comm=None, vertex_field: Optional[str] = None,
                             internal_checks: bool = False, solver: str = "sparse",
                             orbital_kernel: str = "full", self_energy_mode: str = "compute",
                             header=None, longitudinal: bool = False,
                             sum_rule_check: bool = False):
    """J from the Dyson-equation methods. Returns an ExchangeResult (Gamma point).

    The superposed reference is H_s = H_0 + V_i + V_j (+ the spin parts of each defect,
    defect j reversed for the AFM reference); its Green's function follows from the
    pristine device by the Dyson equation G = [A_0 - U]^(-1), A_0 = zS - H_0 - Sigma_leads,
    solved with one sparse LU per spin and energy (solver='sparse') on the columns of the
    vertex orbitals only.
    longitudinal    : liechtenstein_sup: also integrate the same-spin kernel P
                      (result.P_meV); rkky: P = J (one propagator).

    Same kernel and conventions as calculate_exchange:
        K(z) = Tr[Delta_i G0_ij Delta_j G0_ji]         rkky       (pristine host, no adatom term)
        K(z) = Tr[Delta_i G_up_ij Delta_j G_dn_ji]     liechtenstein_sup
        J    = 1000 * Im sum_z s_i s_j * prefactor * w(z) * K(z)   [meV]
    s_i s_j = -1 for a system built with reference='AFM' (signed vertices of the
    reversed defect j), +1 otherwise: J = (E_FM - E_AFM)/2 from both references.
    vertex_field    : every method; None -> the builder's choice. 'region' (default): total
                      Delta of the superposed state in each (disjoint) region; 'own': own Delta
                      of each single-defect file (see vertex_model; a description is printed in
                      every run header and, when the choice is not the most physical for the
                      method, a warning is given once per session).
    Folded adatoms (system built with downfold=True): the vertex of the adatom's defect holds
    Sigma_A^up - Sigma_A^dn on the carbons it couples to, energy dependent (exact Loewdin folding):
    liechtenstein_sup (reference G with (Sigma_up, Sigma_dn), exact) and rkky (reference G0; the
    vertex is then the s-d coupling of the adatom, Schrieffer-Wolff). A system built with
    downfold=False has no adatom (rkky only): the vertex is the carbon splitting of the
    single-defect file.
    comm            : optional MPI communicator; energies are distributed.
    verbose         : True -> setup and result sections (rank 0); 2 -> also one
                      line per contour energy.
    internal_checks : also accept 'rkky' (pristine G0) on a hand-built Device, used by
                      the tests.
    solver          : 'sparse' (default; sparse LU of A0 - U per energy, right-hand
                      sides on the vertex orbitals) or 'dyson' (dense Dyson solve on
                      the region R). Both give the same G.
    orbital_kernel  : with orbital_resolved: 'full' (orbital-pair kernel per energy,
                      n_i x n_j x nE in memory), 'classes' (per energy, summed over
                      pairs of orbital classes), 'none' (only the integrated J_orb).
    self_energy_mode : 'compute', 'compute+write', or 'read' for electrode TBTGF I/O.
    header          : optional [(label, value)] rows printed after 'Method' in the run
                      header (run_exchange: builder and basis).
    Vertex projection (project_vertices): with 'lp' system.loc are the supports (region +
    one bond shell) and the orbital-resolved arrays are on the regions (orbital LP vertices,
    lp_orbital_contribution; the folded adatom term is added to the field rows per energy).
    sum_rule_check  : vertex_field='region': K_i (region i rotated alone; LKAG: Tr[(G^up - G^dn)
                      V_i] - Tr[V_i G^up V_i G^dn], second order: Tr[V_i G X G] - Tr[V_i G V_i G]
                      with X the vertex field on R) and K_iR (coupling of i to the rest of R) in
                      result.sum_rule; violation = K_i - K_ij - K_iR (0 for vertex_projection='lp').
    """

    method = ojd._method(method, internal_checks=internal_checks)
    if vertex_field is None:
        vertex_field = system.info.get("vertices", "region")
    if vertex_field not in ("own", "region"):
        raise ValueError("vertex_field must be 'own' or 'region'")
    vdesc, vwarn = vertex_model(method, vertex_field)
    if vwarn:
        _warn_once(vwarn)
    use_total = vertex_field == "region"
    vd = system.vertex_data
    projection = vd.get("vertex", "block")
    recs = vd.get(vertex_field) if projection == "lp" else None
    regions_loc = system.regions
    lp_orb = bool(orbital_resolved and recs is not None)
    if sum_rule_check and not use_total:
        raise ValueError("sum_rule_check needs vertex_field='region' (the own vertices do not "
                         "partition the field of the pair)")
    if use_total and system.info.get("vertex_overlap_orbitals", 0):
        raise ValueError(f"{method} with vertex_field='region' requires disjoint vertex "
                         "regions; reduce radius or use vertex_field='own'")
    if solver not in ("sparse", "dyson"):
        raise ValueError("solver must be 'sparse' or 'dyson'")
    if orbital_kernel not in ("full", "classes", "none"):
        raise ValueError("orbital_kernel must be 'full', 'classes' or 'none'")
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    self_energy_mode = self_energy_mode.lower().strip()
    if self_energy_mode not in ("compute", "read", "compute+write"):
        raise ValueError("self_energy_mode must be compute, read or compute+write")
    if self_energy_mode != "compute" and calculation_folder is None:
        raise ValueError("calculation_folder required for TBTGF I/O")

    z_array = np.asarray(energies, dtype=complex)
    w_array = np.asarray(contour_weights, dtype=complex)
    H = system.H
    n = H.no
    nR = len(system.R)
    R = system.R
    Hm = sparse.csc_matrix(H.Hk(format="csr"), dtype=complex)
    Sm = sparse.csc_matrix(H.Sk(format="csr"), dtype=complex)
    k0 = np.zeros(3)
    if self_energy_mode == "compute":
        self_energy = ojd.recursive_leads_from_hamiltonians(
            H_device=H, HamL=system.HamL, semi_L=system.semi_L, HamR=system.HamR,
            semi_R=system.semi_R, left_orbs=system.left_orbs, right_orbs=system.right_orbs,
            eta=lead_eta, polarized_leads=False)
    else:
        from oj_parallel import TBTGFProvider, write_electrode_tbtgf
        se_folder = os.path.join(calculation_folder, "Self_Energies")
        if self_energy_mode == "compute+write":
            write_electrode_tbtgf(
                se_folder, H, system.HamL, system.semi_L, system.HamR, system.semi_R,
                z_array, nk=(1, 0, 0), left_orbs=system.left_orbs,
                right_orbs=system.right_orbs, lead_eta=lead_eta,
                mpi=comm is not None and size > 1)
        self_energy = TBTGFProvider(
            se_folder, H, system.HamL, system.HamR, system.semi_L, system.semi_R,
            z_array, k0[None, :], np.ones(1), left_orbs=system.left_orbs,
            right_orbs=system.right_orbs, lead_eta=lead_eta)
    li, lj = system.loc
    Vi, Vj = R[li], R[lj]                      # vertex orbitals (supports), device indices
    ri, rj = (regions_loc[0], regions_loc[1]) if lp_orb else (li, lj)   # orbital arrays
    signs = tuple(system.info.get("spin_signs", (1, 1)))
    p = complex(prefactor) * (signs[0] * signs[1])     # AFM reference: kernel = -J
    if solver == "dyson":
        eye = np.eye(nR)
        rhs = np.zeros((n, nR), dtype=complex)
        rhs[R, np.arange(nR)] = 1.0
    else:
        sdev = ojd._SparseDevice(system)

    # folded adatom term of the vertex: Sigma_A^up - Sigma_A^dn (rkky, liechtenstein_sup); its
    # linear part for the internal rkky_sup check (lambda -> 0 limit of liechtenstein_sup)
    full_ad = method != "rkky_sup"

    def vertex(k, z):
        return dyson_vertex(system, k, z, total=use_total, full=full_ad)

    nR_ = len(R)
    if sum_rule_check:
        X_static = sparse.csr_matrix(system.dH_diff, dtype=complex)

    def field_R(z):
        """Vertex field on R: static superposed splitting + the folded adatom terms."""
        X = X_static
        for ad in system.adatoms:
            corr = ad.vertex_full(z) if full_ad else ad.vertex_linear(z)
            rr, cc = np.meshgrid(ad.c_loc, ad.c_loc, indexing="ij")
            X = X + sparse.coo_matrix((corr.ravel(), (rr.ravel(), cc.ravel())), shape=(nR_, nR_))
        return X.tocsr()

    def lead_terms(z, ie):
        if self_energy_mode == "compute":
            return self_energy(z, k0, 0)
        return self_energy(z, k0, 0, ie=ie, ik=0)

    CR = {}                                    # sum rule: G[R, V_i] per spin

    def propagators(z, ie):
        """(G_ij, G_ji): spin up / down for LKAG, the same G for the rkky methods."""
        CR.clear()
        if solver == "dyson":
            sigma_leads = ojd._lead_embedding(n, lead_terms(z, ie))
            lu = splu((z * Sm - Hm - sigma_leads).tocsc())
            G0 = lu.solve(rhs)[R, :]
            del lu
            if method == "rkky":
                Gs = (G0, G0)
            elif method == "rkky_sup":
                G = np.linalg.solve(eye - G0 @ ojd._perturbation(system, z, "nm"), G0)
                Gs = (G, G)
            else:
                Gs = tuple(np.linalg.solve(eye - G0 @ ojd._perturbation(system, z, s_), G0) for s_ in (0, 1))
                if sum_rule_check:
                    CR[0], CR[1] = Gs[0][:, li], Gs[1][:, li]
                return (Gs[0][np.ix_(li, lj)], Gs[1][np.ix_(lj, li)],
                        Gs[0][np.ix_(lj, li)], Gs[1][np.ix_(li, lj)])
            if sum_rule_check:
                CR[0] = CR[1] = Gs[0][:, li]
            return Gs[0][np.ix_(li, lj)], Gs[1][np.ix_(lj, li)], None, None
        A0 = (z * Sm - Hm - ojd._lead_embedding(n, lead_terms(z, ie))).tocsc()

        def blocks(spin, need_ij=True, need_ji=True):
            """(G_ij, G_ji) of one spin from ONE sparse LU: columns of j give G_ij, columns
            of i give G_ji; for a complex-symmetric A, G_ji = G_ij^T (one column set)."""
            A = A0 if spin is None else (A0 - sdev.U(z, spin)).tocsc()
            lu = splu(A)
            if sum_rule_check:                 # columns of S_i, rows R
                if not ojd._is_complex_symmetric(A):
                    raise ValueError("sum_rule_check needs a complex-symmetric A (real H)")
                CR[0 if spin in (None, "nm", 0) else 1] = ojd._columns(lu, Vi, n)[R, :]
            if ojd._is_complex_symmetric(A):
                Gij = ojd._columns(lu, Vj, n)[Vi, :] if need_ij else None
                Gji = (Gij.T if Gij is not None else ojd._columns(lu, Vi, n)[Vj, :]) if need_ji else None
                return Gij, Gji
            return (ojd._columns(lu, Vj, n)[Vi, :] if need_ij else None,
                    ojd._columns(lu, Vi, n)[Vj, :] if need_ji else None)
        if method in ("rkky", "rkky_sup"):
            G = blocks(None if method == "rkky" else "nm")
            CR[1] = CR.get(0)
            return G[0], G[1], None, None
        Gij_up, Gji_up = blocks(0, need_ji=longitudinal)
        Gij_dn, Gji_dn = blocks(1, need_ij=longitudinal)
        return Gij_up, Gji_dn, Gji_up, Gij_dn

    kernels = np.zeros((1, len(z_array)), dtype=complex)
    P_kernels = np.zeros((1, len(z_array)), dtype=complex) if longitudinal else None
    orb_int = np.zeros((len(ri), len(rj)), dtype=complex) if orbital_resolved else None
    orb_k = (np.zeros((1, len(z_array), len(ri), len(rj)), dtype=complex)
             if orbital_resolved and orbital_kernel == "full" and size == 1 else None)
    sum_terms = np.zeros(3, dtype=complex) if sum_rule_check else None
    cls_k = None
    if orbital_resolved and orbital_kernel == "classes":
        lab_i, names_i = ojd.orbital_class_labels(H.geometry, R[ri])
        lab_j, names_j = ojd.orbital_class_labels(H.geometry, R[rj])
        cls_k = np.zeros((1, len(z_array), len(names_i), len(names_j)), dtype=complex)
    import time
    t_start = time.perf_counter()
    if verbose and rank == 0:
        rows = [("Transport axis", f"{'ABC'.index(system.semi_L[1])} (open, electrodes "
                                   f"{system.semi_L} / {system.semi_R})"),
                ("k points", "Gamma only (1)"),
                ("Solver", solver),
                ("Defect region R", f"{nR} orbitals of {n}"),
                ("Vertex orbitals", (f"regions i={len(regions_loc[0])}, j={len(regions_loc[1])}; "
                                     f"supports i={len(li)}, j={len(lj)} (shared "
                                     f"{np.intersect1d(li, lj).size}: half i-j bonds)")
                 if projection == "lp" else
                 f"i={len(li)}, j={len(lj)} (overlap {np.intersect1d(li, lj).size})"),
                ("Vertex model", vdesc),
                ("Vertex projection", _projection_text(projection, system.info.get("surface_share"))),
                ("Folded adatoms", f"{len(system.adatoms)}" + (
                    "" if not system.adatoms else
                    " (downfold=False: removed, vertex = carbon splitting)" if not system.adatoms
                    else " (not in G0; vertex Sigma_up - Sigma_dn on the carbons: s-d coupling)" if method == "rkky"
                    else ", reference Sigma_A[H_avg], vertex linear in Delta" if method == "rkky_sup"
                    else ", vertex Sigma_up - Sigma_dn (exact)")),
                ("Contour energies", f"{len(z_array)}" + (f" on {size} ranks" if size > 1 else "")),
                ("Self-energies", self_energy_mode),
                ("Prefactor", f"{complex(prefactor).real:.6f}"
                              + (f" x s_i s_j ({signs[0] * signs[1]:+d})" if signs != (1, 1) else ""))]
        if header is None and system.info.get("basis"):
            header = [("Basis", system.info["basis"])]
        ref = system.info.get("reference", "FM")
        if ref != "FM" and not any(lab == "Reference" for lab, _ in (header or [])):
            rows.insert(0, ("Reference", f"{ref}, (s_i, s_j) = {signs}: signed vertices, kernel "
                                         f"multiplied by s_i s_j = {signs[0] * signs[1]:+d}"))
        print_exchange_header(f"{method} (vertex_field='{vertex_field}')", rows, header)

    for ie in range(rank, len(z_array), size):
        z = z_array[ie]
        G_ij, G_ji, G_ji_up, G_ij_dn = propagators(z, ie)
        Di, Dj = vertex(0, z), vertex(1, z)
        x = np.asarray(G_ij @ Dj)              # G_ij Delta_j   (up for LKAG)
        y = np.asarray(G_ji @ Di)              # G_ji Delta_i   (down for LKAG)
        contribution = x * y.T
        weighted = p * w_array[ie]
        kernels[0, ie] = weighted * contribution.sum()
        if sum_rule_check:
            Xz = field_R(z)
            Vi_R, Vj_R = _embed(Di, li, nR_), _embed(Dj, lj, nR_)
            VR = _rest_field(Xz, Vi_R, Vj_R, regions_loc, nR_, projection,
                             np.asarray(H.geometry.o2a(R)) if projection == "atomic" else None)
            sum_terms += weighted * np.array(_sum_rule_traces(
                CR[0], CR[1], li, Di, Vj_R, VR,
                X=None if method == "liechtenstein_sup" else Xz))
        if lp_orb:                             # orbital LP vertices on the regions
            fi, fj = (_dyson_fields(system, k, z, recs[k], full_ad)
                      for k in (0, 1))
            contribution = lp_orbital_contribution(G_ij, G_ji, fi, fj)
        if P_kernels is not None:
            if G_ji_up is None:                # rkky, rkky_sup: one propagator, P = J
                P_kernels[0, ie] = kernels[0, ie]
            else:                              # (K_upup + K_dndn) / 2
                y_up = np.asarray(G_ji_up @ Di)
                x_dn = np.asarray(G_ij_dn @ Dj)
                P_kernels[0, ie] = weighted * 0.5 * (np.sum(x * y_up.T) + np.sum(x_dn * y.T))
        if orbital_resolved:
            orb_int += weighted * contribution
            if orb_k is not None:
                orb_k[0, ie] = weighted * contribution
            if cls_k is not None:
                cls_k[0, ie] = weighted * class_sums(contribution, lab_i, lab_j,
                                                        len(names_i), len(names_j))
        if verbose and verbose >= 2:
            print(f"E={ie + 1}/{len(z_array)} K={kernels[0, ie]:.6g}", flush=True)

    if comm is not None:
        from mpi4py import MPI
        tot = np.zeros_like(kernels) if rank == 0 else None
        comm.Reduce(kernels, tot, op=MPI.SUM, root=0)
        kernels = tot
        if P_kernels is not None:
            tot_p = np.zeros_like(P_kernels) if rank == 0 else None
            comm.Reduce(P_kernels, tot_p, op=MPI.SUM, root=0)
            P_kernels = tot_p
        if orbital_resolved:
            tot_o = np.zeros_like(orb_int) if rank == 0 else None
            comm.Reduce(orb_int, tot_o, op=MPI.SUM, root=0)
            orb_int = tot_o
        if cls_k is not None:
            tot_c = np.zeros_like(cls_k) if rank == 0 else None
            comm.Reduce(cls_k, tot_c, op=MPI.SUM, root=0)
            cls_k = tot_c
        if sum_terms is not None:
            tot_s = np.zeros_like(sum_terms) if rank == 0 else None
            comm.Reduce(sum_terms, tot_s, op=MPI.SUM, root=0)
            sum_terms = tot_s
        if rank != 0:
            if self_energy_mode != "compute":
                self_energy.close()
            return None

    if self_energy_mode != "compute":
        self_energy.close()

    J_k = 1000.0 * np.imag(kernels.sum(axis=1))
    P = float(1000.0 * np.imag(P_kernels.sum())) if P_kernels is not None else None
    sr = _sum_rule_dict(sum_terms)
    if verbose:
        print_exchange_result(J_k[0], method, time.perf_counter() - t_start, P=P, sum_rule=sr)
    result = ExchangeResult(
        method=method, J_meV=float(J_k[0]), J_k_meV=J_k, kpoints=k0[None, :],
        k_weights=np.ones(1), energies=z_array, contour_weights=w_array,
        weighted_kernel_kE=kernels, J_orb_meV=(1000.0 * orb_int.imag if orbital_resolved else None),
        prefactor=p, orb_i=R[ri].copy(), orb_j=R[rj].copy(),
        vertex_projection=projection, support_i=R[li].copy(), support_j=R[lj].copy(), sum_rule=sr,
        weighted_orbital_kernel_kE=orb_k, distance=system.anchor_distance,
        weighted_class_kernel_kE=cls_k,
        class_names_i=names_i if cls_k is not None else None,
        class_names_j=names_j if cls_k is not None else None,
        P_meV=P, weighted_P_kernel_kE=P_kernels)
    if calculation_folder is not None and write_results:
        folder = os.path.join(str(calculation_folder), results_name or f"Results_{method}")
        os.makedirs(folder, exist_ok=True)
        result.save(os.path.join(folder, "ExchangeResult.npz"))
        if orb_k is not None:
            np.save(os.path.join(folder, "weighted_orbital_kernel.npy"), orb_k)
    return result


def _projection_text(projection: str, share=None) -> str:
    """Run-header text of a vertex projection and its surface diagnostic."""
    t = f"'{projection}': {ojd.VERTEX_TEXT.get(projection, projection)}"
    if share is not None and all(x is not None for x in share):
        t += (f"; bonds crossing the surfaces {100 * share[0]:.2f} % (i) / {100 * share[1]:.2f} % (j)"
              " of the region field")
    return t


def _dyson_fields(system, k: int, z, rec: dict, full: bool):
    """(Xr, Xc, pos) of the LP vertex of defect k at energy z: the static field rows of
    project_vertices plus the folded adatom term (on carbons inside the region)."""
    Xr, Xc = rec["Xr"], rec["Xc"]
    region, support = rec["region"], rec["support"]
    for ad in system.adatoms:
        if ad.owner != k:
            continue
        corr = ad.vertex_full(z) if full else ad.vertex_linear(z)
        rpos, spos = np.searchsorted(region, ad.c_loc), np.searchsorted(support, ad.c_loc)
        rr, cc = np.meshgrid(rpos, spos, indexing="ij")
        Xr = Xr + sparse.coo_matrix((corr.ravel(), (rr.ravel(), cc.ravel())), shape=Xr.shape)
        rr, cc = np.meshgrid(spos, rpos, indexing="ij")
        Xc = Xc + sparse.coo_matrix((corr.ravel(), (rr.ravel(), cc.ravel())), shape=Xc.shape)
    return sparse.csr_matrix(Xr), sparse.csr_matrix(Xc), rec["pos"]


def dyson_vertex(system: ojd.DysonSystem, k: int, z, total: bool = True, full: bool = True):
    """Vertex Delta_k(z) of defect k (0 = i, 1 = j) of a superposition, sparse, on its
    vertex orbitals: the static block (total Delta of the region, or the own Delta of the
    single-defect file) plus, for downfolded adatoms (built with downfold=True), the energy-dependent
    adatom term on the carbons they couple to. With P = H_CA - z S_CA, R = H_AC - z S_AC,
    g = (z S_AA - H_AA)^-1 the explicit-adatom vertex folds exactly into
        'full'   Sigma_A^up - Sigma_A^dn = P_up g_up R_up - P_dn g_dn R_dn  (LKAG, G_up/G_dn),
        'linear' dCA g R + P g dAC + P g dAA g R  (spin-averaged P, g, R; d = up - dn blocks):
                 the first-order part, which is what a second-order expansion around G_V
                 contains (weak-field analysis; internal rkky_sup check)."""
    static = system.vertex_total[k] if total else system.vertex_own[k]
    D = sparse.csr_matrix(static, dtype=complex)
    loc = system.loc[k]
    for ad in system.adatoms:
        if ad.owner != k:
            continue
        corr = ad.vertex_full(z) if full else ad.vertex_linear(z)
        pos = np.searchsorted(loc, ad.c_loc)
        rows, cols = np.meshgrid(pos, pos, indexing="ij")
        D = D + sparse.coo_matrix((corr.ravel(), (rows.ravel(), cols.ravel())), shape=D.shape)
    return D.tocsr()


# ===========================================================================
# Frozen-potential energy of a finite rotation: methods 'frozen' and 'frozen_sup'
# ===========================================================================
# Rotating the exchange field of region r (i or j) by theta about y, with the potential of
# the reference held fixed (magnetic force theorem, as in LKAG):
#     dV_r(theta, z) = (Delta_r(z) / 2) (x) [(cos theta - 1) sigma_z + sin theta sigma_x].
# Lloyd's formula (P. Lloyd, Proc. Phys. Soc. 90, 207 (1967)) gives the change of the
# grand potential from the Green's function of the reference on region r only:
#     Omega(theta) - Omega(0) = (1/pi) Im int^EF dz ln det[1 - G_rr(z) dV_r(theta, z)],
#     G_rr = G^up_rr (+) G^dn_rr.
# To avoid branches of the logarithm, the torque is integrated instead,
#     dOmega/dtheta = -(1/pi) Im int dz Tr[(1 - G dV)^-1 G dV'(theta)],
# sampled at theta_k = k pi / N (k = 1 .. N-1) and inverted exactly by a discrete sine
# transform: Omega(theta) - Omega(0) = sum_n a_n (cos n theta - 1), n = 1 .. N-1.
# In the angle phi between the moments (phi = theta for the FM reference, theta + pi for
# the AFM one): Omega(phi) = sum_n b_n cos n phi, b_n = c0^n a_n, so for
# E_pair = J' cos phi + B cos^2 phi: J' = b_1 (bilinear), B = 2 b_2 (biquadratic).
# Checks: -c0 Omega''(0) = c0 sum n^2 a_n is the curvature at the reference; it equals
# J_onsite (second order in theta, same G_rr) and, when all spin splitting lies in the two
# regions (global spin-rotation invariance; Katsnelson & Lichtenstein, PRB 61, 8906 (2000)),
# the LKAG J of the same reference.
def _frozen_integrands(Gu, Gd, D, thetas):
    """Per contour energy: Tr[M^-1 G dV'(theta)] for every theta and the second-order
    integrand at theta = 0, for rotating a region with vertex D (all n_r x n_r, dense).
    M = 1 - G dV = 1 - 1/2 [[a X, b X], [b Y, -a Y]], a = cos - 1, b = sin, X = G^up D,
    Y = G^dn D; G dV' = 1/2 [[-sin X, cos X], [cos Y, sin Y]]."""
    X, Y = Gu @ D, Gd @ D
    n = len(D)
    I2 = np.eye(2 * n, dtype=complex)
    out = np.empty(len(thetas), dtype=complex)
    for k, th in enumerate(thetas):
        a, b, c, s_ = np.cos(th) - 1.0, np.sin(th), np.cos(th), np.sin(th)
        M = I2 - 0.5 * np.block([[a * X, b * X], [b * Y, -a * Y]])
        B = 0.5 * np.block([[-s_ * X, c * X], [c * Y, s_ * Y]])
        out[k] = np.trace(np.linalg.solve(M, B))
    # d^2/dtheta^2 ln det M at 0 = 1/2 (Tr X - Tr Y) - 1/2 Tr(X Y)
    second = 0.5 * (np.trace(X) - np.trace(Y)) - 0.5 * np.trace(X @ Y)
    return out, second


@dataclass(eq=False)
class FrozenResult:
    """Frozen-potential energy curve of one reference (method 'frozen' or 'frozen_sup').

    theta        : sample angles of the torque (rad, 0 < theta < pi)
    torque_meV   : dOmega/dtheta at theta (meV/rad)
    a_n          : Omega(theta) - Omega(0) = sum_n a_n (cos n theta - 1)  (meV, n = 1..N-1)
    c0           : e_i.e_j of the reference (+1 FM, -1 AFM)
    J_onsite_meV : -c0 Omega''(0) from the second-order formula on the rotated region
    Properties (OpenJij convention, E_pair = J' c + B c^2, c = e_i.e_j):
      b_n (harmonics in phi), J_meV (curvature at the reference, ~ LKAG J),
      J_prime = b_1, B = 2 b_2, J_flip = (Omega(phi=0) - Omega(phi=pi))/2 = sum_odd b_n.
    """
    method: str
    region: str
    c0: int
    theta: np.ndarray
    torque_meV: np.ndarray
    a_n: np.ndarray
    J_onsite_meV: float
    energies: np.ndarray
    contour_weights: np.ndarray
    orb_i: np.ndarray
    orb_j: np.ndarray
    distance: Optional[float] = None
    weighted_torque_kernel: Optional[np.ndarray] = None   # (nE, n_theta) before Im, x1000/pi

    @property
    def n(self):
        return np.arange(1, len(self.a_n) + 1)

    @property
    def b_n(self):
        return (self.c0 ** self.n) * self.a_n

    @property
    def J_meV(self) -> float:
        return float(self.c0 * np.sum(self.n ** 2 * self.a_n))

    @property
    def J_prime(self) -> float:
        return float(self.b_n[0])

    @property
    def B(self) -> float:
        return float(2 * self.b_n[1]) if len(self.b_n) > 1 else 0.0

    @property
    def J_flip(self) -> float:
        return float(np.sum(self.b_n[0::2]))

    def omega(self, phi):
        """Omega(phi) - Omega(phi=0) in meV, phi = angle between the two moments."""
        phi = np.asarray(phi, dtype=float)
        return np.sum(self.b_n[:, None] * (np.cos(np.outer(self.n, phi)) - 1.0), axis=0)

    def summary(self) -> str:
        return (f"frozen-potential rotation of region {self.region} ({len(self.theta)} angles): "
                f"J (curvature) = {self.J_meV:.6f} meV, J_onsite = {self.J_onsite_meV:.6f} meV, "
                f"J' = {self.J_prime:.6f} meV, B = {self.B:.6f} meV, J_flip = {self.J_flip:.6f} meV")

    def save(self, filename):
        np.savez_compressed(
            filename, method=self.method, region=self.region, c0=self.c0, theta=self.theta,
            torque_meV=self.torque_meV, a_n=self.a_n, J_onsite_meV=self.J_onsite_meV,
            energies=self.energies, contour_weights=self.contour_weights, orb_i=self.orb_i,
            orb_j=self.orb_j, distance=np.nan if self.distance is None else self.distance,
            weighted_torque_kernel=(np.zeros(0) if self.weighted_torque_kernel is None
                                    else self.weighted_torque_kernel),
            J_meV=self.J_meV, J_prime=self.J_prime, B=self.B, J_flip=self.J_flip)

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as f:
            d = float(f["distance"])
            wk = f["weighted_torque_kernel"]
            return cls(method=str(f["method"]), region=str(f["region"]), c0=int(f["c0"]),
                       theta=f["theta"].copy(), torque_meV=f["torque_meV"].copy(),
                       a_n=f["a_n"].copy(), J_onsite_meV=float(f["J_onsite_meV"]),
                       energies=f["energies"].copy(), contour_weights=f["contour_weights"].copy(),
                       orb_i=f["orb_i"].copy(), orb_j=f["orb_j"].copy(),
                       distance=None if np.isnan(d) else d,
                       weighted_torque_kernel=wk.copy() if wk.size else None)


def _frozen_run(blocks, vertex_r, z_array, w_array, n_angles, comm, verbose, label):
    """Energy loop of the frozen method. blocks(z, ie) -> (G^up_rr, G^dn_rr) dense;
    vertex_r(z) -> Delta_r(z) dense. Returns (thetas, torque_meV, a_n, Omega''(0) meV,
    weighted kernel) on rank 0, None elsewhere. Energies are distributed over the ranks."""
    import time
    N = int(n_angles) + 1
    thetas = np.pi * np.arange(1, N) / N
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    T = np.zeros((len(z_array), len(thetas)), dtype=complex)
    S2 = np.zeros(len(z_array), dtype=complex)
    t0 = time.perf_counter()
    for ie in range(rank, len(z_array), size):
        z = z_array[ie]
        Gu, Gd = blocks(z, ie)
        T[ie], S2[ie] = _frozen_integrands(Gu, Gd, vertex_r(z), thetas)
        if verbose and verbose >= 2:
            print(f"E={ie + 1}/{len(z_array)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    if comm is not None and size > 1:
        from mpi4py import MPI
        T = comm.reduce(T, op=MPI.SUM, root=0)
        S2 = comm.reduce(S2, op=MPI.SUM, root=0)
        if rank != 0:
            return None
    # contour weights integrate f(eps) F(eps + i0): sum_z w F(z) = int f F d eps
    wk = (1000.0 / np.pi) * w_array[:, None] * T
    torque = -np.imag(wk.sum(axis=0))                       # dOmega/dtheta, meV/rad
    omega2 = (1000.0 / np.pi) * float(np.imag(np.sum(w_array * S2)))
    nn = np.arange(1, N)
    c_n = (2.0 / N) * np.sin(np.outer(nn, thetas)) @ torque  # torque = sum c_n sin(n theta)
    a_n = -c_n / nn                                          # Omega = sum a_n cos(n theta)
    return thetas, torque, a_n, omega2, wk


def calculate_frozen_energy(H_ref, Delta_i, orb_i, Delta_j, orb_j, energies, contour_weights,
                            HamL=None, semi_L=None, HamR=None, semi_R=None, left_orbs=None,
                            right_orbs=None, region: str = "j", n_angles: int = 8, c0: int = 1,
                            lead_eta: float = 1e-5, nk=(1, 1, 1), comm=None, verbose=False,
                            distance=None, header=None, method="frozen", **unused) -> FrozenResult:
    """Frozen-potential rotation of region i or j of a two-defect DFT device (method
    'frozen'; same Hamiltonian, leads and vertices as 'liechtenstein', see
    Device.exchange_kwargs). Gamma point only. Per energy: one sparse LU per spin
    (spin-independent leads) and the columns of the rotated region; then one dense solve of
    size 2 n_r per angle. c0 = +1 for the FM file, -1 for the AFM file."""
    import time
    if region not in ("i", "j"):
        raise ValueError("region must be 'i' or 'j'")
    if any(int(x) > 1 for x in np.atleast_1d(nk)):
        raise ValueError("the frozen method is Gamma-only (nk = (1, 0, 0))")
    z_array = np.asarray(energies, dtype=complex)
    w_array = np.asarray(contour_weights, dtype=complex)
    D_r = sparse.csr_matrix(Delta_j if region == "j" else Delta_i)
    orb_r = np.asarray(orb_j if region == "j" else orb_i, dtype=int)
    if D_r.shape[0] != len(orb_r):
        D_r = D_r[orb_r][:, orb_r]
    D_dense = D_r.toarray().astype(complex)
    H = H_ref.copy()
    n = H.no
    k0 = np.zeros(3)
    Hu = sparse.csc_matrix(H.Hk(k=k0, spin=0, format="csr"), dtype=complex)
    Hd = sparse.csc_matrix(H.Hk(k=k0, spin=1, format="csr"), dtype=complex)
    S = sparse.csc_matrix(H.Sk(k=k0, format="csr"), dtype=complex)
    leads = None
    if HamL is not None:
        leads = ojd.recursive_leads_from_hamiltonians(
            H_device=H, HamL=HamL, semi_L=semi_L, HamR=HamR, semi_R=semi_R,
            left_orbs=left_orbs, right_orbs=right_orbs, eta=lead_eta,
            polarized_leads=(HamL.spin.is_polarized or HamR.spin.is_polarized))
    rank = comm.Get_rank() if comm is not None else 0
    if verbose and rank == 0:
        rows = [("Rotated region", f"{region} ({len(orb_r)} vertex orbitals)"),
                ("Angles", f"{n_angles} in (0, pi), torque + sine transform"),
                ("Reference", f"c0 = {c0:+d}"), ("Contour energies", f"{len(z_array)}")]
        print_exchange_header(f"{method} (frozen-potential energy, Lloyd's formula)", rows, header)
    t0 = time.perf_counter()

    def blocks(z, ie):
        sig = ojd._lead_embedding(n, None if leads is None else leads(z, k0, 0))
        A0 = (z * S - sig).tocsc()
        out = []
        for Hs in (Hu, Hd):
            G = ojd._columns((A0 - Hs).tocsc(), orb_r, n)[orb_r, :]
            out.append(G)
        return out

    res = _frozen_run(blocks, lambda z: D_dense, z_array, w_array, n_angles, comm, verbose, method)
    if res is None:
        return None
    thetas, torque, a_n, omega2, wk = res
    out = FrozenResult(method=method, region=region, c0=int(c0), theta=thetas, torque_meV=torque,
                       a_n=a_n, J_onsite_meV=-int(c0) * omega2, energies=z_array,
                       contour_weights=w_array, orb_i=np.asarray(orb_i, dtype=int),
                       orb_j=np.asarray(orb_j, dtype=int), distance=distance,
                       weighted_torque_kernel=wk)
    if verbose:
        ojd._section("Result")
        print(out.summary() + f"   ({time.perf_counter() - t0:.1f} s)")
        ojd._close()
    return out


def calculate_frozen_energy_dyson(system: ojd.DysonSystem, energies, contour_weights,
                                  region: str = "j", n_angles: int = 8, lead_eta: float = 1e-5,
                                  vertex_field: Optional[str] = None, comm=None, verbose=False,
                                  header=None) -> FrozenResult:
    """Frozen-potential rotation of region i or j of a superposition (method 'frozen_sup';
    same reference, Dyson solver and vertices as 'liechtenstein_sup', downfolded adatoms
    with their energy-dependent vertex). c0 = s_i s_j of the superposition."""
    import time
    if region not in ("i", "j"):
        raise ValueError("region must be 'i' or 'j'")
    if vertex_field is None:
        vertex_field = system.info.get("vertices", "region")
    vdesc, vwarn = vertex_model("frozen_sup", vertex_field)
    if vwarn:
        _warn_once(vwarn)
    z_array = np.asarray(energies, dtype=complex)
    w_array = np.asarray(contour_weights, dtype=complex)
    H, R = system.H, system.R
    n = H.no
    Hm = sparse.csc_matrix(H.Hk(format="csr"), dtype=complex)
    Sm = sparse.csc_matrix(H.Sk(format="csr"), dtype=complex)
    k0 = np.zeros(3)
    leads = ojd.recursive_leads_from_hamiltonians(
        H_device=H, HamL=system.HamL, semi_L=system.semi_L, HamR=system.HamR,
        semi_R=system.semi_R, left_orbs=system.left_orbs, right_orbs=system.right_orbs,
        eta=lead_eta, polarized_leads=False)
    kr = 0 if region == "i" else 1
    Vr = R[system.loc[kr]]
    signs = tuple(system.info.get("spin_signs", (1, 1)))
    c0 = int(signs[0] * signs[1])
    sdev = ojd._SparseDevice(system)
    rank = comm.Get_rank() if comm is not None else 0
    if verbose and rank == 0:
        rows = [("Rotated region", f"{region} ({len(Vr)} vertex orbitals, vertex_field='{vertex_field}')"),
                ("Vertex model", vdesc),
                ("Angles", f"{n_angles} in (0, pi), torque + sine transform"),
                ("Reference", f"{system.info.get('reference', 'FM')}, c0 = {c0:+d}"),
                ("Contour energies", f"{len(z_array)}")]
        print_exchange_header("frozen_sup (frozen-potential energy, Lloyd's formula)", rows, header)
    t0 = time.perf_counter()

    def blocks(z, ie):
        A0 = (z * Sm - Hm - ojd._lead_embedding(n, leads(z, k0, 0))).tocsc()
        return [ojd._columns((A0 - sdev.U(z, s_)).tocsc(), Vr, n)[Vr, :] for s_ in (0, 1)]

    vfun = lambda z: dyson_vertex(system, kr, z, total=vertex_field == "region", full=True).toarray()
    res = _frozen_run(blocks, vfun, z_array, w_array, n_angles, comm, verbose, "frozen_sup")
    if res is None:
        return None
    thetas, torque, a_n, omega2, wk = res
    li, lj = system.loc
    out = FrozenResult(method="frozen_sup", region=region, c0=c0, theta=thetas, torque_meV=torque,
                       a_n=a_n, J_onsite_meV=-c0 * omega2, energies=z_array,
                       contour_weights=w_array, orb_i=R[li].copy(), orb_j=R[lj].copy(),
                       distance=system.anchor_distance, weighted_torque_kernel=wk)
    if verbose:
        ojd._section("Result")
        print(out.summary() + f"   ({time.perf_counter() - t0:.1f} s)")
        ojd._close()
    return out


# ============================================================================
# Workflow: run_exchange, runs, results
# ============================================================================
# run_exchange follows the steps of the tutorials: contour -> pristine cell and electrodes ->
# defect specs -> builder of the method -> kernel -> results in folder/results_name
# (ExchangeResult.npz or FrozenResult.npz, ExchangeViz.npz, device.fdf, run_config.json).
# Inputs (dict, .py or .json):
#     system_name   = "GNR"
#     PRISTINE_FILE = ".../Elec/siesta/siesta.fdf"
#     DEFECT_FILES  = {"H0": ".../GNR_H0/siesta/siesta.fdf", ...}      # single-defect runs
#     DEVICE_FILES  = {"FM":  ".../J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf",
#                      "AFM": ".../J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf"}
# A DEFECT_FILES entry may also give explicit atoms (oj_device.load_defects), e.g.
#     "2B-2": {"type": "heteroatom", "file": ".../siesta.fdf", "indices": [40, 51], "Z": "B"}
#     "H2x":  {"type": "adatom", "file": ".../siesta.fdf", "index": [730, 745]}   # H pair
# MPI: run_exchange(..., comm=MPI.COMM_WORLD). Rank 0 reads the inputs and builds (or loads)
# the device, the other ranks receive it by broadcast and read no file; errors on rank 0
# are raised on every rank. Contour energies are shared by the ranks, BLAS threads are
# limited per rank (blas_threads); rank 0 writes the results and returns the run.
# Notes on the reference: rkky is second order in Delta; with 'own' vertices
# it does not depend on the reference, with 'region' vertices only through the sign of the
# partner's tail in each region; for adatoms on opposite sublattices at short distance the FM
# superposition can put an antibonding spin-up level above E_F (H0-H1 at 19.9 Ang:
# lkag_sup FM -7.76, AFM +13.00, DFT +14.12 meV): check each reference before combining.
# method -> builder. The first four compute J; 'frozen' / 'frozen_sup' compute the
# frozen-potential energy curve of a finite rotation with the reference of 'liechtenstein' /
# 'liechtenstein_sup'.
METHODS = {"rkky": "SuperpositionDyson",
           "liechtenstein_sup": "SuperpositionDyson", "liechtenstein": "DFTDevice",
           "frozen": "DFTDevice", "frozen_sup": "SuperpositionDyson"}
FROZEN_METHODS = {"frozen": "liechtenstein", "frozen_sup": "liechtenstein_sup"}

# use one convention for everything. Here ....
# J = 1000 Im sum_z p w K(z) with p = -1/(2 pi): J = (E_FM - E_AFM)/2, J < 0 FM
# (benchmarked against TB2J and the DFT total energies; frozen methods do not use it).
DEFAULT_PREFACTOR = {m: -1.0 / (2 * np.pi) for m in METHODS}

# Methods with a magnetic reference ('FM', 'AFM' or 'both'): the two-defect DFT file
# (liechtenstein) or the superposition with defect j reversed (the sup methods).
REFERENCE_METHODS = ("liechtenstein", "liechtenstein_sup", "rkky", "frozen", "frozen_sup")
SINGLE_DEFECT_METHODS = ("rkky", "liechtenstein_sup", "frozen_sup")

# Builder settings that input files (and run_exchange's builder_kwargs) may set; each goes only
# to the builders that have it (the others ignore it). The electrode tiling (n_tile) is left
# to the code on purpose: the smallest tiling with nsc <= 3.
BUILDER_INPUT_KEYS = {
    # defect detection in the DFT files
    "group_cutoff": (("DFTDevice", "PeriodicDFT"),
                     "heteroatoms closer than this (Ang) form one defect (default 3.0; e.g. 1.0 "
                     "to keep the two B of a 2.84 Ang pair apart)"),
    "adatom_group_cutoff": (("DFTDevice",), "adatoms whose hosts are closer than this (Ang) form "
                                            "one defect (default: one defect per adatom)"),
    "z_thresh": (("DFTDevice", "PeriodicDFT"), "out-of-plane height (Ang) that marks an adatom "
                                               "(default 0.3)"),
    # two-defect device: match to the pristine electrodes
    "tol": (("DFTDevice",), "atom matching between device and pristine cells, Ang (default 0.1)"),
    "align_tol": (("DFTDevice",), "rms of the on-site fit at each end, eV (default 0.2)"),
    "max_offset_difference": (("DFTDevice",), "largest left/right difference of the end-cell "
                                              "energy shifts, eV (default 0.01)"),
    "ends_tol": (("DFTDevice",), "spin splitting / |dH| allowed in the end cells, eV (default 1e-3)"),
    "overlap_tol": (("DFTDevice",), "|dS| allowed in the end cells (default 1e-4)"),
    "ts_voltage_tol": (("DFTDevice",), "TranSIESTA bias treated as zero, V (default 1e-6)"),
    # superposition of single-defect files
    "embed_radius": (("SuperpositionDyson",), "radius (Ang) of the single-defect blocks placed "
                                              "in the host"),
    "align_radius": (("SuperpositionDyson",), "radius (Ang) of the on-site alignment of the "
                                              "single-defect files"),
    "align_warn": (("SuperpositionDyson",), "warn above this alignment rms, eV (default 0.01)"),
}
# placeholders of `folder` (filled per run)
FOLDER_FIELDS = ("system_name", "method", "basis", "defect_i", "defect_j", "n_dist", "reference",
                 "vertex_projection")

_DEFAULT_REGION = {m: "disjoint" for m in METHODS}

# Assignment rule of region='disjoint': single-defect builders 'dominant' (default) or
# 'nearest'; the two-defect DFT devices only 'nearest'.


# ===========================================================================
# Inputs
# ===========================================================================
def _lieb_dft_reference(inputs, defect_i, defect_j, n_dist, defect_type, adatom_species,
                        builder_kwargs, comm=None):
    """reference='auto' of the DFT methods: Lieb's rule (oj_device.lieb_reference) on the
    defects detected in the two-defect file (DEVICE_FILES['FM'], else ['AFM']: both have the
    same geometry). Returns ('FM' | 'AFM', rule text). Rank 0 decides, the others follow."""
    rank = comm.Get_rank() if comm is not None else 0
    out, err = None, None
    if rank == 0:
        try:
            if defect_type != "adatom":
                raise ValueError("reference='auto' uses Lieb's sublattice rule for sp3 defects "
                                 "(adatoms); for heteroatoms give reference='FM' or 'AFM'")
            data = load_inputs(inputs)
            templates = data.get("DEVICE_FILES", {})
            fill = dict(defect_i=defect_i, defect_j=defect_j, n_dist=n_dist,
                        system_name=data.get("system_name", "GNR"))
            files = [templates[k].format(**fill) for k in ("FM", "AFM") if templates.get(k)]
            if not files:
                raise ValueError("reference='auto' needs DEVICE_FILES['FM'] or ['AFM'] in the "
                                 "input file")
            specs = ojd.detect_adatoms(files[0], species=adatom_species,
                                       z_thresh=builder_kwargs.get("z_thresh", 0.3),
                                       axis=builder_kwargs.get("axis", 0), expect=2,
                                       group_cutoff=builder_kwargs.get("adatom_group_cutoff"))
            lieb = ojd.lieb_reference(specs)
            out = (lieb["reference"], lieb["rule"])
        except Exception as e:          # raised on every rank below
            err = e
    if comm is not None and comm.Get_size() > 1:
        out, err = comm.bcast((out, err if err is None else repr(err)), root=0)
        if err is not None:
            raise ValueError(f"reference='auto' failed on rank 0: {err}")
    elif err is not None:
        raise err
    return out

def load_inputs(inputs) -> dict:
    """Read the file list from a .py / .json file or a dict.

    Keys: PRISTINE_FILE, DEVICE_FILES, DEFECT_FILES (only for rkky / liechtenstein_sup / lambda_scan), system_name.
    """
    if isinstance(inputs, dict):
        data = dict(inputs)
    else:
        path = Path(inputs)
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        if path.suffix == ".json":
            data = json.loads(path.read_text())
        else:
            data = {k: v for k, v in runpy.run_path(str(path)).items() if not k.startswith("__")}
    # DEFECT_FILES is needed only by the methods built from single-defect files (rkky, liechtenstein_sup,
    # lambda_scan); the DFT-device methods read PRISTINE_FILE and DEVICE_FILES only
    data.setdefault("DEFECT_FILES", {})
    return data

def read_contour(cc_file) -> dict:
    """Contour from a TSCCEQ file, or (energies, weights) arrays (tests)."""
    if isinstance(cc_file, (str, Path)):
        E_real, E_imag, W_real, W_imag, E, W, mu, T = read_transiesta_contour(str(cc_file))
        return dict(En=np.asarray(E, dtype=complex), weights=np.asarray(W, dtype=complex),
                    mu=mu, T=T, E_real=E_real, E_imag=E_imag, W_real=W_real, W_imag=W_imag,
                    source=str(cc_file))
    En, W = (np.asarray(x, dtype=complex) for x in cc_file)
    return dict(En=En, weights=W, mu=None, T=None, E_real=En.real, E_imag=En.imag,
                W_real=W.real, W_imag=W.imag, source="arrays")

def _default_results_name(method, defect_i, defect_j, n_dist, downfold, region, radius,
                          vertex_field, frozen_region="j"):
    name = f"Results_{defect_i}_{defect_j}_n{n_dist}"
    if region == "radius":
        name += f"_R{radius:.2f}"
    elif region == "square":
        name += f"_Sq{radius:.2f}"
    elif region == "disjoint":
        name += f"_disjoint"
    if method in SINGLE_DEFECT_METHODS:
        name += f"_{vertex_field}"
    if method in FROZEN_METHODS:
        name += f"_rot{frozen_region}"
    if downfold:
        name += "_downfold"
    return name

def electronic_temperature(fdf) -> Optional[float]:
    """ElectronicTemperature of a SIESTA run in K, or None if the fdf does not set it."""
    import sisl
    try:
        T = sisl.get_sile(str(fdf)).get("ElectronicTemperature", unit="K")
    except Exception:
        return None
    return None if T is None else float(T)

def check_contour_temperature(contour_T, files, mode: str = "error", tol: float = 1.0,
                              say=print) -> dict:
    """Compare the contour temperature with ElectronicTemperature of the DFT files.

    The Fermi poles of the contour fix the occupations. A different temperature than the
    SCF changes J when exchange-split levels lie within a few k_B T of E_F (H adatoms in
    GNRs: in-gap levels 0.09-0.14 eV from E_F; 600 K instead of 50 K changes J by
    -14 % / -41 %). mode: 'error' (raise), 'warn' or 'off'; tol in K.
    Files without ElectronicTemperature use the SIESTA default (300 K) and only warn.
    """
    if mode not in ("error", "warn", "off"):
        raise ValueError("temperature_check must be 'error', 'warn' or 'off'")
    report = {}
    if mode == "off" or contour_T is None:
        return report
    bad, unset = [], []
    for f in files:
        if f is None:
            continue
        T = electronic_temperature(f)
        report[str(f)] = T
        if T is None:
            unset.append(str(f))
        elif abs(T - float(contour_T)) > tol:
            bad.append(f"{f}: {T:g} K")
    if unset:
        msg = (f"ElectronicTemperature not set in {len(unset)} DFT file(s) (SIESTA default 300 K); "
               f"contour temperature {float(contour_T):g} K: " + ", ".join(unset))
        warnings.warn(msg)
    if bad:
        msg = (f"Contour temperature {float(contour_T):g} K differs from the DFT electronic "
               "temperature (" + "; ".join(bad) + "). Use the contour of the same SCF "
               "temperature, or temperature_check='warn'/'off' to proceed.")
        if mode == "error":
            raise ValueError(msg)
        warnings.warn(msg)
    elif report:
        say(f"{'Temperature:':20s}contour {float(contour_T):g} K matches the DFT files "
            f"({', '.join(sorted({f'{t:g} K' for t in report.values() if t is not None})) or 'unset'})")
    return report

def _reembed(d: dict, support) -> dict:
    """An lp_vertex dict moved onto a larger support (sorted superset)."""
    support = np.asarray(support, dtype=int)
    m = np.searchsorted(support, d["support"])
    nb = len(support)
    D = sparse.coo_matrix(d["D"])
    Xr, Xc = sparse.coo_matrix(d["Xr"]), sparse.coo_matrix(d["Xc"])
    return dict(d, support=support, pos=np.searchsorted(support, d["region"]),
                D=sparse.coo_matrix((D.data, (m[D.row], m[D.col])), shape=(nb, nb)).tocsr(),
                Xr=sparse.coo_matrix((Xr.data, (Xr.row, m[Xr.col])), shape=(Xr.shape[0], nb)).tocsr(),
                Xc=sparse.coo_matrix((Xc.data, (m[Xc.row], Xc.col)), shape=(nb, Xc.shape[1])).tocsr())


def _block_entry(D, region, X=None, tol: float = 1e-8) -> dict:
    """Projection record of a block / atomic vertex (support = region) with its surface share."""
    region = np.asarray(region, dtype=int)
    share = ojd.lp_vertex(X, region, tol=tol)["share"] if X is not None else None
    return dict(D=sparse.csr_matrix(D), support=region, region=region,
                pos=np.arange(len(region)), Xr=None, Xc=None, share=share)


def project_vertices(obj, builder_name: str, vertex_projection: str = "lp", tol: float = 1e-8):
    """Apply the vertex projection (oj_device.VERTEX_MODES) to a built object, in place.

    The builders produce 'block' vertices on disjoint regions; this step turns them into
    'lp' (Local Projection: the region block plus half of every bond of X = H_up - H_dn that
    crosses the region surface; the vertex then lives on its support, the region plus one bond
    shell) or 'atomic' (atomic on-site blocks). Calling it again starts from the stored block
    vertices. Records per defect (region, support, LP pieces, surface share) go to
    obj.vertex_data; obj.info['vertex'], obj.info['surface_share'] summarise them.
      DFTDevice           X = H_up - H_dn of the device (R = 0 block)
      SuperpositionDyson  X = static superposed splitting on R ('region' vertices) or the own
                          splitting of each defect ('own'); folded adatom terms lie inside their
                          region and are added per energy (folding and LP commute)
      PeriodicDFT         done by the builder (vertex_projection=...), nothing here
    tol: |X_ab| <= tol (eV) is not counted as a bond (support size)."""
    vertex = ojd.check_vertex(vertex_projection)
    if builder_name == "PeriodicDFT" or obj.vertex_data.get("vertex") == vertex:
        return obj                              # periodic: done by the builder; or already projected
    vd = obj.vertex_data
    g = obj.H.geometry
    if builder_name == "SuperpositionDyson":
        if "block" not in vd:
            vd["block"] = (list(obj.loc), list(obj.vertex_own), list(obj.vertex_total))
        obj.loc, obj.vertex_own, obj.vertex_total = (list(x) for x in vd["block"])
        regions = [np.asarray(l, dtype=int) for l in obj.loc]
        X = sparse.csr_matrix(obj.dH_diff)
        own_X = obj.own_fields
        for key in [k for k in vd if k != "block"]:
            del vd[key]
        vd["vertex"], vd["regions"] = vertex, regions
        if vertex == "atomic":
            if obj.adatoms:
                raise ValueError("vertex='atomic' is not available with downfolded adatoms "
                                 "(set downfold=False explicitly)")
            atoms = [g.o2a(obj.R[l]) for l in regions]
            obj.vertex_own = [ojd.atomic_vertex(V, a) for V, a in zip(obj.vertex_own, atoms)]
            obj.vertex_total = [ojd.atomic_vertex(V, a) for V, a in zip(obj.vertex_total, atoms)]
        if vertex in ("block", "atomic"):
            vd["region"] = [_block_entry(D, r, X, tol) for D, r in zip(obj.vertex_total, regions)]
            vd["own"] = [_block_entry(D, r, M if M is not None else None, tol) for D, r, M in
                         zip(obj.vertex_own, regions, own_X or (None, None))]
        else:
            tot = [ojd.lp_vertex(X, r, tol=tol) for r in regions]
            own = ([ojd.lp_vertex(M, r, block=B, tol=tol)
                    for M, r, B in zip(own_X, regions, obj.vertex_own)] if own_X is not None
                   else [dict(_block_entry(B, r), share=None) for B, r in zip(obj.vertex_own, regions)])
            sup = [np.union1d(t["support"], o["support"]).astype(int) for t, o in zip(tot, own)]
            tot = [_reembed(t, S) for t, S in zip(tot, sup)]
            own = [_reembed(o, S) for o, S in zip(own, sup)]
            vd["region"], vd["own"] = tot, own
            obj.loc = sup
            obj.vertex_total = [t["D"] for t in tot]
            obj.vertex_own = [o["D"] for o in own]
        model = obj.info.get("vertices", "region")
        obj.info["vertex"] = vertex
        obj.info["surface_share"] = tuple(d["share"] for d in vd[model])
        return obj
    if builder_name not in ("DFTDevice",):
        if vertex == "lp":
            raise ValueError(f"vertex='lp' is not available for {builder_name} (no device "
                             "exchange field); use vertex_projection='block'")
    if "block_sets" not in vd:
        vd["block_sets"] = {m: (list(Ds), list(os_)) for m, (Ds, os_) in obj.vertex_sets.items()}
        vd["block_default"] = (list(obj.Deltas), list(obj.orbs))
    obj.vertex_sets = {m: (list(Ds), list(os_)) for m, (Ds, os_) in vd["block_sets"].items()}
    obj.Deltas, obj.orbs = (list(x) for x in vd["block_default"])
    for key in [k for k in vd if k not in ("block_sets", "block_default")]:
        del vd[key]
    X = None
    if obj.H.spin.is_polarized:
        mats, _ = ojd._R0_blocks(obj.H)
        X = sparse.csr_matrix(mats[0] - mats[1])
    elif vertex == "lp":
        raise ValueError("vertex='lp' needs the spin-polarized device Hamiltonian")
    sets = dict(obj.vertex_sets)
    for m in obj.methods:
        sets.setdefault(m, (obj.Deltas, obj.orbs))
    built = obj.info.get("built_method")
    for m, (Ds, os_) in sets.items():
        if vertex == "lp":
            recs = [ojd.lp_vertex(X, o, tol=tol) for o in os_]
        elif vertex == "atomic":
            recs = [_block_entry(ojd.atomic_vertex(D, g.o2a(np.asarray(o))), o, X, tol)
                    for D, o in zip(Ds, os_)]
        else:
            recs = [_block_entry(D, o, X, tol) for D, o in zip(Ds, os_)]
        vd[m] = recs
        obj.vertex_sets[m] = ([r["D"] for r in recs], [r["support"] for r in recs])
    key = built if built in sets else obj.methods[0]
    obj.Deltas, obj.orbs = obj.vertex_sets[key]
    vd["vertex"] = vertex
    obj.info["vertex"] = vertex
    obj.info["surface_share"] = tuple(r["share"] for r in vd[key])
    return obj


@dataclass(eq=False)
class ReferenceRuns:
    """run_exchange(..., reference='both'): two independent runs of one pair, from the FM
    and from the AFM reference (liechtenstein / frozen: FM and AFM DFT files; rkky,
    liechtenstein_sup, frozen_sup: superposition with defect j reversed). Each J follows
    J = (E_FM - E_AFM)/2 (the AFM kernel sign is already flipped).

    The two values are kept separate on purpose: how to combine them is the user's choice.
    NOTE (analysis left to the user): for a pair energy E = J' c + B c^2 (c = e_i.e_j),
        J_FM  = J' + 2B,   J_AFM = J' - 2B,   (E_FM - E_AFM)/2 = J'
    so  J' = (J_FM + J_AFM)/2  (bilinear; compare with the DFT total energies) and
        B_eff = (J_FM - J_AFM)/4  (size of the non-Heisenberg part: biquadratic coupling plus
    the change of the reference state; the 'frozen' methods separate the two).
    Check first that both references are valid states of the pair (same sign of J; the DOS
    at E_F of each reference)."""
    FM: "ExchangeRun"
    AFM: "ExchangeRun"

    @property
    def J_FM(self) -> float:
        return self.FM.J_meV

    @property
    def J_AFM(self) -> float:
        return self.AFM.J_meV

    def as_dict(self) -> dict:
        return dict(J_FM_meV=self.J_FM, J_AFM_meV=self.J_AFM,
                    FM_results=str(self.FM.results_dir), AFM_results=str(self.AFM.results_dir))

    def summary(self) -> str:
        return (f"{self.FM.method}, two independent references: J_FM = {self.J_FM:.6f} meV, "
                f"J_AFM = {self.J_AFM:.6f} meV\n  FM:  {self.FM.results_dir}\n"
                f"  AFM: {self.AFM.results_dir}")


# ===========================================================================
# Run object
# ===========================================================================
@dataclass(eq=False)
class ExchangeRun:
    """Everything produced by run_exchange."""
    method: str
    config: dict
    result: "ExchangeResult"
    results_dir: Path
    obj: object                 # Device (DFTDevice) or DysonSystem (SuperpositionDyson)
    builder: object
    H_0: object
    contour: dict
    specs: tuple = ()
    info: Dict = field(default_factory=dict)
    dos: Optional[dict] = None   # DOS curves computed by run_exchange(dos_energies=...)

    @property
    def J_meV(self) -> float:
        return float(self.result.J_meV)

    @property
    def fermi(self):
        """FermiReport of the run: contour end mu and the in-gap check (None for old runs)."""
        return self.info.get("fermi")

    @property
    def mu(self) -> float:
        """Contour end (eV, device frame; electrode Fermi level = 0)."""
        return float(self.config.get("mu_eV", 0.0))

    @property
    def H(self):
        """Device Hamiltonian whose geometry the orbitals refer to."""
        return self.obj.H

    def regions(self):
        """Device orbitals of the two vertex regions. With vertex_projection='lp' the vertices live on
        their supports (run.vertices()[1]: region + one bond shell)."""
        obj = self.obj
        if self.config["builder"] == "SuperpositionDyson":
            return [obj.R[l] for l in obj.regions]
        if getattr(obj, "kind", None) == "periodic":
            return list(obj.regions) if len(obj.regions) else list(obj.orbs)
        recs = getattr(obj, "vertex_data", {}).get(FROZEN_METHODS.get(self.method, self.method))
        return [r["region"] for r in recs] if recs else list(self.vertices()[1])

    def vertices(self):
        """(Deltas, orbs) used by this run (static part for the Dyson methods)."""
        if self.config["builder"] == "SuperpositionDyson":
            total = self.config.get("vertex_field", self.config.get("vertices", "region")) == "region"
            static = self.obj.vertex_total if total else self.obj.vertex_own
            return [sps.csr_matrix(D) for D in static], list(self.obj.orbs)
        return self.obj.vertices(FROZEN_METHODS.get(self.method, self.method))

    def summary(self) -> str:
        c = self.config
        lines = [f"method {self.method} ({c['builder']}): J = {self.J_meV:.6f} meV",
                 f"  defects {c['defect_i']} - {c['defect_j']}, n_dist {c['n_dist']}, "
                 f"distance {self.obj.anchor_distance:.3f} Ang (anchors)",
                 f"  basis {c['basis']}, region {c['region']}, vertex {c.get('vertex_projection', c.get('vertex', 'block'))}, "
                 f"downfold {c['downfold']}, prefactor {c['prefactor']:.6f}",
                 f"  results: {self.results_dir}"]
        if "mu_eV" in c:
            ch = c.get("chemical_potential") or {}
            lines.insert(3, f"  contour end mu = {c['mu_eV']:+.4f} eV ({ch.get('source', '?')})"
                            + ("" if ch.get("ok", True) else ", in-gap check FAILED"))
        if c.get("reference", "FM") != "FM":
            lines.insert(3, f"  magnetic reference {c.get('reference_used', c['reference'])}"
                            f" (requested {c['reference']}, s_i, s_j = {tuple(c.get('spin_signs', (1, 1)))})")
        return "\n".join(lines)

# ===========================================================================
# Workflow
# ===========================================================================
def run_exchange(method: str, basis: str = "pz", n_dist: int = 2,
                 defect_i: str = "H0", defect_j: str = "H0",
                 inputs="defect_files.py", cc_file="./CC_40eV.TSCCEQ-Elec",
                 folder=None, results_name: Optional[str] = None,
                 N_imp: Optional[int] = None, N_buffer: int = 1,
                 adatom_species: str = "H", defect_type: str = "adatom", Z=5,
                 downfold: Optional[bool] = None, region: Optional[str] = None, radius: float = 7.5,
                 vertex_field: str = "region",
                 prefactor: Optional[float] = None,
                 align: str = "vb", nk=(1, 0, 0), lead_eta: float = 1e-5,
                 self_energy_mode: str = "compute", orbital_resolved: bool = True,
                 write_results: bool = True, verbose: bool = True,
                 builder_kwargs: Optional[dict] = None, comm=None,
                 cache_static: bool = True, save_deltas: bool = True,
                 force_rebuild: bool = False, solver: str = "sparse",
                 orbital_kernel: str = "classes",
                 blas_threads="auto", dos_energies=None, dos_eta: float = 0.01,
                 dos_orbitals="region", sparsity_atol: Optional[float] = 1e-6,
                 region_assign: Optional[str] = None, region_weight: str = "delta",
                 region_wmin: float = 1e-3, mulliken_column: int = 2,
                 reference: str = "FM", periodic: bool = False, time_reversal: bool = True,
                 kgrid=None, vertex_projection: str = "lp", temperature_check: str = "error",
                 temperature_tol: float = 1.0, fsm_correction: bool = True,
                 longitudinal: bool = False, frozen_region: str = "j", n_angles: int = 8,
                 cell_resolved: bool = False, sum_rule_check: bool = False,
                 mu="auto", mu_tol: float = 0.05, in_gap_check: str = "error",
                 mu_margin: Optional[float] = None, edge_margin: float = 0.03,
                 metal_gap: float = 0.05, transiesta: Optional[bool] = None, lams=None):
    """Compute J (or the frozen-potential energy curve) for one defect pair.

    Steps (each also available on its own, see the tutorials): 1. inputs and contour,
    2. pristine cell -> electrodes (prune_ham), 3. defect specs, 4. builder -> device or
    Dyson system (cached in folder/results_name/Static), 5. kernel on the contour,
    6. results written to folder/results_name.

    method          : 'lambda_scan'       liechtenstein_sup with every spin splitting scaled by
                                          lambda (lams), contour end of lambda = 1: where the
                                          weak-field (second-order) expansion holds; returns a
                                          LambdaScan (see lambda_scan)
                      'rkky'              pristine G0 on the superposition system (same regions
                                          and vertices as liechtenstein_sup; adatoms enter
                                          through Sigma_up - Sigma_dn, see downfold)
                      'liechtenstein_sup' ('lkag_sup') superposed reference, LKAG
                      'liechtenstein'     ('lkag') two-defect DFT device, LKAG
                      'frozen'            two-defect DFT device, frozen-potential
                                          rotation of region i or j (energy curve)
                      'frozen_sup'        same on the superposed reference
    basis           : 'pz1', 'pz', 'pz+dz', 'pz+dpi' (pz, dxz, dyz), 'pz+dpi+dz2[R]' (dz2
                      only on heavy atoms within R Ang of the anchors, default 5),
                      'pz+dpi+sigma[R]' (s, px, py, dz2 within R: the sigma orbitals of the
                      puckered sp3 region; recommended for adatoms), R = 'opt' or 'opt:tol'
                      (R per defect: farthest atom whose local pyramidalization exceeds tol
                      degrees, default 0.5) or 'full'.
                      'pz+dpi+dz2[5]' reproduces pz+dz to < 0.1 % with 19 % fewer orbitals;
                      against the full SZP basis (H adatoms, n_dist 3) 'pz+dpi+sigma[3]' is
                      0.3-3 % off, 'pz+dpi+dz2[5]' 2.4-3.6 %, 'pz+dpi' 24-67 %.
    n_dist          : cells between the anchors (single-defect methods) / separation
                      label of the two-defect DFT files (DFT methods)
    defect_i/j      : labels of DEFECT_FILES
    inputs          : dict, .py or .json with system_name, PRISTINE_FILE, DEFECT_FILES and
                      (DFT methods) DEVICE_FILES {'FM': template, 'AFM': template}
    cc_file         : TranSIESTA TSCCEQ contour file (its T is checked against the files)
    folder, results_name : output folder; default H_<system>_<basis>_<method>/Results_...
                      folder may hold placeholders: {system_name}, {method}, {basis},
                      {defect_i}, {defect_j}, {n_dist}, {reference}, {vertex_projection}
    N_imp, N_buffer : device layout of the single-defect builders (None: automatic)
    adatom_species, defect_type, Z : how the defects are found ('adatom' of any element,
                      or 'heteroatom' with Z); a defect may be a group of atoms
    downfold        : adatoms of the single-defect methods, folded into the carbons they bind to
                      by exact Loewdin partitioning, Sigma_A^s(z) = (H_CA - z S_CA)(z S_AA -
                      H_AA^s)^-1 (H_AC - z S_AC) per spin.
                      liechtenstein_sup, frozen_sup: always True (the reference carries Sigma_A^s,
                        the vertex Sigma_A^up - Sigma_A^dn; removing the adatom would leave the
                        anchor pz in the pi system); False is refused.
                      rkky: True (default) - vertex Delta_CC + Sigma_A^up - Sigma_A^dn, the s-d
                        coupling of the adatom to the host (Schrieffer-Wolff), so rkky is the
                        textbook RKKY, second order in that coupling around the pristine G0;
                        False - the adatom is removed and the vertex is Delta_CC only, the
                        splitting the adatom induced on the carbons of its single-defect file.
                        Equal when the moment lives on the carbons (H on a GNR), different when
                        the adatom carries it (see the tutorials).
                      DFT methods: False (the adatoms are explicit in the device); heteroatoms
                      have nothing to fold.
    region, radius  : vertex region, default 'disjoint' (each atom to one defect by
                      region_assign, kept if its weight >= region_wmin; no distance cutoff).
                      'radius' / 'square' / 'atom_mask' are accepted but must not overlap.
    region_assign   : 'dominant' (single-defect builders, default) or 'nearest' (Voronoi;
                      the only rule of the two-defect DFT devices)
    region_weight, region_wmin : 'delta' (||H_up - H_dn||_aa, eV; default 1e-3 = 1 meV,
                      recommended) or 'mulliken' (|m_a|, muB; fast option 1e-3)
    vertex_field    : single-defect methods (rkky, liechtenstein_sup, frozen_sup):
                      'region' (default: total Delta of the superposed pair in each region, the
                      whole region rotates - LKAG/DFT definition) or 'own' (own single-defect
                      Delta, independent insertions - textbook RKKY). Each run prints the model
                      and warns when it is not the most physical one for the method
                      (vertex_model). The DFT methods have only 'region'.
    vertex_projection : projection of the exchange field X = H_up - H_dn onto the vertex of each
                      region (oj_device.VERTEX_MODES; arXiv:2309.02558):
                      'lp' (default) Local Projection: region block + half of every bond that
                        crosses the region surface; complete (a global rotation costs nothing)
                        and additive (J_ij = sum of the atom-pair J_ab, orbital-resolved output
                        on the regions); the vertex lives on region + one bond shell;
                      'block' the region block only (bonds crossing the surface never rotate);
                      'atomic' the atomic on-site blocks, TB2J-like (not with downfolding; for
                        adatoms it drops the C-H bond field). Every run prints the share of the
                        field on the bonds crossing the surfaces and warns above 10 %.
    sum_rule_check  : also compute the global-rotation sum rule K_i = K_ij + K_iR (run.result.
                      sum_rule: curvature of rotating region i alone, coupling to the rest R,
                      violation = part of X assigned to no region; 0 for 'lp'). liechtenstein
                      (Gamma, not periodic), liechtenstein_sup and rkky with vertex_field='region';
                      one extra set of solves per energy.
    prefactor       : default -1/(2 pi): J = (E_FM - E_AFM)/2, J < 0 FM
    reference       : magnetic reference of liechtenstein, liechtenstein_sup, rkky and
                      the frozen methods: 'FM' (default), 'AFM' (DFT: DEVICE_FILES['AFM'];
                      superposition: defect j reversed; the kernel sign is flipped so that J
                      keeps the convention), 'auto' (Lieb's rule for adatoms: FM on the same
                      sublattice, AFM on opposite ones; groups by the sign of n_A - n_B.
                      Superposition: defect j reversed or not; DFT methods incl. periodic:
                      the FM or AFM file, identical to the explicit run) or 'both': two INDEPENDENT runs,
                      returned as ReferenceRuns (J_FM, J_AFM), results in two folders.
                      NOTE: combining them is left to the user. For E = J' c + B c^2:
                      J' = (J_FM + J_AFM)/2 (bilinear, compare with the DFT energies) and
                      B_eff = (J_FM - J_AFM)/4 (non-Heisenberg part).
    longitudinal    : LKAG methods: also integrate the same-spin kernel P (result.P_meV),
                      the longitudinal response of the exchange fields; P = J for rkky.
                      Cost +10-25 % (no new factorization).
    frozen_region   : frozen methods: region whose exchange field is rotated, 'i' or 'j'
    n_angles        : frozen methods: interior angles in (0, pi) (harmonics 1..n_angles)
    periodic, time_reversal, kgrid : liechtenstein on the periodic DFT cell with its k grid
                      (no electrodes; oj_periodic), exact k / -k folding, k points
    cell_resolved   : periodic only: also J split by cell, J = sum_R J_ij(R), and the coupling
                      of each defect to its own copies (oj_periodic.cell_table(run) prints it)
    align, nk, lead_eta : band alignment of the pristine cell; k sampling (Gamma along the
                      open ribbon); eta of the electrode self-energies
    self_energy_mode: 'compute' (default), 'compute+write' / 'read' (lead self-energies
                      cached in folder/Self_Energies)
    solver          : superposition methods: 'sparse' (default) or 'dyson' (dense, check)
    orbital_resolved, orbital_kernel : orbital-pair J and the per-energy output
                      ('classes' default, 'full', 'none')
    dos_energies, dos_eta, dos_orbitals : also compute the DOS of the reference
    cache_static, save_deltas, force_rebuild : build cache of the device
    comm, blas_threads : MPI communicator (contour energies distributed) and BLAS threads
    sparsity_atol   : drop |H|, |S| <= atol when any DFT file is read (default 1e-6)
    mu              : end of the contour (chemical potential of the reference, device frame
                      = electrode Fermi level at 0; the contour energies become E + mu):
                      'auto' (default) -> the own Fermi level of the DFT file(s),
                          mu_f = shift - pristine_shift (DFTDevice: the two-defect file;
                          superposition: mean of the two single-defect files, which must agree
                          within mu_tol), when the electrodes are gapped (an in-gap level of a
                          periodic DFT file keeps its occupation only there); the electrode
                          Fermi level (0) when they are metallic (warning if |mu_f| > mu_tol);
                          0 for a TranSiesta file at 0 V (its chemical potential).
                      'electrode' -> 0 (the behaviour before 9 Dec 2026), 'file' -> mu_f
                      always, or a float (eV).
                      'count' (liechtenstein_sup, frozen_sup, lambda_scan only) -> the middle
                          of the energies where the superposed reference holds, in each spin,
                          the DFT number of filled in-gap levels (the single-defect files'),
                          at least mu_margin from every level: the DFT occupation when the
                          superposition shifts the levels across mu_f (close pairs: bonding /
                          antibonding). Stops if no single mu gives it in both spins.
                      rkky (pristine G0, no in-gap state) does not
                      depend on mu inside the gap; periodic=True ends at the cell's own E_F.
    mu_tol          : tolerance (eV) of the Fermi-level checks above (default 0.05)
    in_gap_check    : count of the in-gap levels of the reference below mu (exact, Sylvester
                      inertia of E S - H - Sigma_L - Sigma_R [- U] plus the lead and adatom
                      poles) against the DFT state (levels of the file(s) below their own
                      Fermi level), gapped electrodes only: 'error' (default: the run stops
                      with the report), 'warn' (warning, the run goes on) or 'off'. A pruned basis that misplaces the in-gap levels (pz,
                      pz+dpi for H adatoms) fails it. Report in run.fermi, run_config.json.
    mu_margin, edge_margin, metal_gap : no reference level allowed within mu_margin of mu
                      (default max(5 k_B T, 5 meV)); the count starts edge_margin above the
                      valence band; electrodes with a gap below metal_gap are metallic
    lams            : method='lambda_scan': the lambda values (default 0.05 0.1 0.2 0.3 0.5 0.7;
                      lambda = 1 is always added)
    transiesta      : DFT methods: None (default) detects a TranSiesta file from its fdf
                      (SolutionMethod transiesta, TS.Voltage); True / False forces it. Only
                      0 V is accepted; the contour then ends at the electrode Fermi level.
    fsm_correction  : remove the uniform spin splitting of SIESTA fixed-spin-moment files
                      (H_s -> H_s + (Ef_s - (Ef_up + Ef_dn)/2) S; default True)
    temperature_check, temperature_tol : contour T vs ElectronicTemperature of the files
    builder_kwargs  : extra keyword arguments of the builder; the settings of
                      BUILDER_INPUT_KEYS (group_cutoff, max_offset_difference, ...) go only to
                      the builders that have them, and input files may set them as keys

    Returns ExchangeRun (ReferenceRuns for reference='both'; None on ranks > 0).
    """
    _args = dict(locals())
    if str(method).lower().strip() == "lambda_scan":
        skip = ("method", "lams", "mu", "in_gap_check", "results_name", "folder", "verbose")
        return lambda_scan(lams if lams is not None else (0.05, 0.1, 0.2, 0.3, 0.5, 0.7),
                           method="liechtenstein_sup", mu=mu, in_gap_check=in_gap_check,
                           folder=folder, verbose=verbose,
                           **{k: v for k, v in _args.items() if k not in skip})
    if lams is not None:
        raise ValueError("lams is used by method='lambda_scan' only")
    ojd.parse_basis(basis)                     # validates basis names early
    if in_gap_check not in ojd.CHECK_MODES:
        raise ValueError(f"in_gap_check must be one of {ojd.CHECK_MODES}")
    if not isinstance(mu, (int, float, np.floating)) and str(mu).lower() not in ojd.CHEMICAL_POTENTIAL_MODES:
        raise ValueError(f"mu must be a float (eV) or one of {ojd.CHEMICAL_POTENTIAL_MODES}")
    method = canonical_method(method)
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of {tuple(METHODS)}")
    if str(mu).lower() == "count" and method not in ("liechtenstein_sup", "frozen_sup", "lambda_scan"):
        raise ValueError("mu='count' is for the superposition methods only (liechtenstein_sup, "
                         "frozen_sup, lambda_scan): the two-defect DFT file has its own Fermi "
                         "level ('auto')")
    reference = str(reference).upper() if str(reference).lower() != "both" else "both"
    if reference not in ("FM", "AFM", "AUTO", "both"):
        raise ValueError("reference must be 'FM', 'AFM', 'both' or 'auto'")
    if vertex_field not in ("region", "own"):
        raise ValueError("vertex_field must be 'region' or 'own'")
    if vertex_field == "own" and method not in SINGLE_DEFECT_METHODS:
        raise ValueError(f"vertex_field='own' needs single-defect calculations ({SINGLE_DEFECT_METHODS}); "
                         f"{method} uses the two-defect DFT device, whose splitting cannot be "
                         "split by owner (only 'region')")
    if method not in REFERENCE_METHODS and reference != "FM":
        raise ValueError(f"reference='AFM'/'both'/'auto' is available for {REFERENCE_METHODS}; "
                         f"{method} does not depend on the magnetic reference")
    lieb_rule = None
    if reference == "AUTO" and METHODS[method] == "DFTDevice":
        # DFT methods (liechtenstein, frozen, periodic): Lieb's rule on the two-defect file
        # picks the ground-state file, DEVICE_FILES['FM'] or ['AFM']; the run is then
        # exactly the explicit 'FM' / 'AFM' run (same names, same results)
        reference, lieb_rule = _lieb_dft_reference(
            inputs, defect_i, defect_j, n_dist, defect_type, adatom_species,
            builder_kwargs or {}, comm)
    if periodic and method != "liechtenstein":
        raise ValueError("periodic=True is available for liechtenstein only")
    if cell_resolved and not periodic:
        raise ValueError("cell_resolved=True needs periodic=True (the device has no cells)")
    if method in FROZEN_METHODS and frozen_region not in ("i", "j"):
        raise ValueError("frozen_region must be 'i' or 'j'")
    vertex = ojd.check_vertex(vertex_projection)
    if sum_rule_check and (method in FROZEN_METHODS or periodic):
        raise ValueError("sum_rule_check is available for liechtenstein (not periodic), "
                         "liechtenstein_sup and rkky")
    if vertex == "atomic" and defect_type == "adatom":
        _warn_once("vertex='atomic' keeps only the atomic on-site blocks of the exchange field: "
                   "the C-H bond field of the adatoms is dropped (J -13 to -28 %, global-rotation "
                   "sum rule broken by 70-2500 % for H adatoms; tests/LP_vertex_tests.ipynb). Use "
                   "it to compare with TB2J; vertex_projection='lp' is the consistent projection.")
    superposition_adatoms = (defect_type == "adatom" and method in SINGLE_DEFECT_METHODS
                             and not periodic)
    if downfold is None:
        # adatoms of the superposition methods are folded (exact Loewdin partitioning)
        downfold = superposition_adatoms
    elif not downfold and superposition_adatoms and method != "rkky":
        raise ValueError(f"{method} always folds the adatoms (downfold=True): its reference carries "
                         "Sigma_A^s and its vertex Sigma_A^up - Sigma_A^dn exactly; removing the "
                         "adatoms would leave the anchor pz in the pi system. downfold=False is "
                         "available for rkky only.")
    if vertex == "atomic" and downfold:
        raise ValueError("vertex='atomic' is not available with folded adatoms (the adatom field "
                         "is an inter-atomic term on the carbons); rkky: set downfold=False")
    if reference == "both":
        runs = {}
        for ref in ("FM", "AFM"):
            kw = dict(_args, reference=ref)
            if results_name is not None:
                kw["results_name"] = f"{results_name}_{ref}"
            runs[ref] = run_exchange(**kw)
        if comm is not None and comm.Get_rank() != 0:
            return None
        both = ReferenceRuns(runs["FM"], runs["AFM"])
        if write_results:
            f = both.FM.results_dir.parent / (both.FM.results_dir.name.removesuffix("_FM") + "_references.json")
            f.write_text(json.dumps(both.as_dict(), indent=2))
        if verbose:
            print(both.summary())
        return both
    builder_name = "PeriodicDFT" if periodic else METHODS[method]
    if periodic:
        from oj_periodic import PeriodicDFT, calculate_exchange_periodic  # lazy: oj_periodic imports oj_exchange
    if downfold and builder_name == "DFTDevice":
        raise ValueError(f"{method} keeps the adatoms explicit in the DFT device: "
                         "downfold must be False")
    rank = comm.Get_rank() if comm is not None else 0
    parallel = comm is not None and comm.Get_size() > 1
    say = print if (verbose and rank == 0) else (lambda *a, **k: None)
    region = _DEFAULT_REGION[method] if region is None else region
    prefactor = DEFAULT_PREFACTOR[method] if prefactor is None else float(prefactor)
    # AFM reference: the signed kernel of a Heisenberg pair is -J -> flip the sign so that
    # J = (E_FM - E_AFM)/2 also from the AFM reference.
    prefactor_eff = -prefactor if reference == "AFM" else prefactor
    build_method = FROZEN_METHODS.get(method, method)   # frozen: reference of the LKAG method

    def close_setup():
        if verbose and rank == 0:
            ojd._close()

    def prepare():
        """Steps 1-4 (rank 0): inputs and contour; the built device from the cache
        (no DFT file read) or from pruning, defect specs and the builder."""
        ojd.set_sparsity_atol(sparsity_atol)
        ojd.set_fsm_correction(fsm_correction)
        data = load_inputs(inputs)
        system_name = data.get("system_name", "GNR")
        # 1. contour
        contour = read_contour(cc_file)
        if verbose and rank == 0:
            ojd._section("Run setup")
        say(f"{'Method:':20s}{method} (builder {builder_name}"
            + (f", reference {reference}" if reference != "FM" else "") + ")")
        say(f"{'Contour:':20s}{len(contour['En'])} energies, mu = {contour['mu']} eV, T = {contour['T']} K")
        if "PRISTINE_FILE" not in data:
            raise ValueError("The input file must define PRISTINE_FILE (pristine electrode)")
        if folder is not None:
            fields = dict(system_name=system_name, method=method, basis=basis, defect_i=defect_i,
                          defect_j=defect_j, n_dist=n_dist, reference=reference,
                          vertex_projection=vertex)
            try:
                folder_ = Path(str(folder).format(**fields))
            except (KeyError, IndexError, ValueError) as e:
                raise ValueError(f"folder {folder!r}: unknown placeholder {e}; "
                                 f"available: {', '.join('{' + f + '}' for f in FOLDER_FIELDS)}")
        else:
            folder_ = Path(f"H_{system_name}_{basis}_{method}")
        name_ = results_name or (_default_results_name(
            method, defect_i, defect_j, n_dist, downfold, region, radius, vertex_field, frozen_region)
            + ("_periodic" if periodic else "")
            + {"AFM": "_AFMref", "AUTO": "_autoref"}.get(reference, "")
            + {"lp": "_lp", "atomic": "_atomic"}.get(vertex, ""))   # 'block': names before 8 Dec 2026

        files = data["DEFECT_FILES"]
        needs_single = builder_name not in ("DFTDevice", "PeriodicDFT")
        for label in ((defect_i, defect_j) if needs_single else ()):
            if label not in files:
                raise KeyError(f"{method} needs the single-defect file '{label}' in DEFECT_FILES "
                               f"({list(files) or 'none given'})")
        fm = None
        if builder_name in ("DFTDevice", "PeriodicDFT"):
            templates = data.get("DEVICE_FILES", {})
            fill = dict(defect_i=defect_i, defect_j=defect_j, n_dist=n_dist, system_name=system_name)
            sp_key = "AFM" if reference == "AFM" else "FM"
            fm = templates.get(sp_key, "").format(**fill) or None
            if fm is None:
                raise ValueError(f"{method} with reference='{reference}' needs "
                                 f"DEVICE_FILES['{sp_key}'] in the input file")

        # Build key: every setting of the build, the input files, the builder source
        entry = lambda k: files[k] if isinstance(files[k], dict) else str(files[k])
        input_files = [data["PRISTINE_FILE"]]
        if needs_single:
            input_files += [e["file"] if isinstance(e, dict) else e
                            for e in (entry(defect_i), entry(defect_j))]
        input_files += [f for f in (fm,) if f]
        # contour temperature against the SCF temperature of the files used
        check_contour_temperature(contour["T"], input_files, mode=temperature_check,
                                  tol=temperature_tol, say=say)
        settings = dict(builder=builder_name, method=build_method, basis=basis, align=align,
                        n_dist=n_dist, defect_i=defect_i, defect_j=defect_j,
                        defect_type=defect_type, adatom_species=adatom_species, Z=Z,
                        downfold=downfold, region=region, radius=radius, vertex_field=vertex_field,
                        N_imp=N_imp, N_buffer=N_buffer,
                        sparsity_atol=sparsity_atol, region_assign=region_assign,
                        region_weight=region_weight, region_wmin=region_wmin,
                        mulliken_column=mulliken_column, reference=reference,
                        fsm_correction=bool(fsm_correction),
                        periodic=bool(periodic), kgrid=repr(kgrid), transiesta=repr(transiesta),
                        builder_kwargs=sorted((k, repr(v)) for k, v in (builder_kwargs or {}).items()),
                        defect_entries=[entry(k) for k in ((defect_i, defect_j) if needs_single else ())])
        key = build_key(settings, input_files) if cache_static else None
        common = dict(data=data, system_name=system_name, contour=contour,
                      folder=str(folder_), results_name=name_)
        if builder_name == "PeriodicDFT":       # cheap to build: no cache
            builder = PeriodicDFT(fm, basis=basis, defect_type=defect_type, species=adatom_species,
                                  Z=Z, region=region, weight=region_weight, w_min=region_wmin,
                                  mulliken_column=mulliken_column, kgrid=kgrid, vertex_projection=vertex,
                                  verbose=verbose,
                                  **{k: v for k, v in (builder_kwargs or {}).items()
                                     if "PeriodicDFT" in BUILDER_INPUT_KEYS.get(k, ((),))[0]})
            close_setup()
            obj = builder.build(build_method)
            H_0 = None
            return dict(common, obj=obj, H_0=H_0, eshift=None, specs=(), builder=builder,
                        from_cache=False)
        if cache_static and not force_rebuild:
            cached = load_build(cache_dir(folder_, name_), key, verbose=verbose)
            if cached is not None:
                close_setup()
                return dict(common, obj=cached["obj"], H_0=cached["H_0"], eshift=cached["eshift"],
                            specs=cached["specs"], builder=None, from_cache=True)

        # 2. pristine Hamiltonian -> H_0 and electrodes
        H_0, H_0_DFT, eshift = ojd.prune_ham(data["PRISTINE_FILE"], basis=basis, align=align,
                                            verbose=False)
        say(f"{'Pristine cell:':20s}{H_0.na} atoms, {H_0.no} orbitals (basis {basis}), "
            f"band alignment '{align}': shift {eshift:+.6f} eV")

        # 3. defect specs: a file (detected automatically) or explicit indices (dict)
        def spec(label):
            if isinstance(files[label], dict):
                return load_defects({label: files[label]})[label]
            if defect_type == "adatom":
                return auto_spec(label, files[label], "adatom", species=adatom_species)
            return auto_spec(label, files[label], "heteroatom", Z=Z)

        specs = (spec(defect_i), spec(defect_j)) if needs_single else ()

        # 4. builder and build
        extra = dict(builder_kwargs or {})
        extra.setdefault("verbose", verbose)
        extra.update(weight=region_weight, w_min=region_wmin, mulliken_column=mulliken_column)
        if builder_name == "DFTDevice":
            if region_assign not in (None, "nearest"):
                raise ValueError("The two-defect DFT devices only support region_assign='nearest'")
        else:
            extra["assign"] = region_assign or "dominant"
        for k, (builders, _) in BUILDER_INPUT_KEYS.items():     # settings of other builders
            if builder_name not in builders:
                extra.pop(k, None)
        if builder_name == "SuperpositionDyson":
            builder = SuperpositionDyson(H_0, specs, n_dist, basis=basis, N_imp=N_imp,
                                         N_buffer=N_buffer, region=region, radius=radius,
                                         downfold=downfold, vertex_field=vertex_field,
                                         reference=reference, pristine_shift=eshift,
                                         vertex_projection=vertex, **extra)   # projected by build()
        else:
            builder = DFTDevice(fm, H_0, basis=basis, defect_type=defect_type,
                                species=adatom_species, Z=Z, region=region, radius=radius,
                                pristine_shift=eshift, transiesta=transiesta,
                                vertex_projection=vertex, **extra)   # projected by build()
        close_setup()
        obj = builder.build(build_method)
        if cache_static:
            path = save_build(cache_dir(folder_, name_), key,
                              dict(obj=obj, H_0=H_0, eshift=eshift, specs=specs), build_method,
                              save_deltas)
            say(f"{'Build cache:':20s}built device saved to {path}", flush=True)
        return dict(common, obj=obj, H_0=H_0, eshift=eshift, specs=specs, builder=builder,
                    from_cache=False)

    # Steps 1-4 on rank 0 only; an error there is raised on every rank (no deadlock).
    # The other ranks receive the built device by broadcast and read no file.
    if parallel:
        prep, error = None, None
        if rank == 0:
            try:
                prep = prepare()
            except Exception:
                error = traceback.format_exc()
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError("run_exchange failed on rank 0:\n" + error)
        shared = comm.bcast(None if prep is None else
                            {k: v for k, v in prep.items() if k != "builder"}, root=0)
        prep = dict(shared, builder=prep["builder"] if rank == 0 else None)
    else:
        prep = prepare()
    obj = prep["obj"]
    # the builders project at the end of build(); this only acts on a cached build of another
    # projection (it restores the stored block vertices first) and is a no-op otherwise
    project_vertices(obj, builder_name, vertex)
    share = obj.info.get("surface_share")
    if share and any(x is not None and x > ojd.SURFACE_WARN for x in share):
        warnings.warn(f"{max(x for x in share if x is not None):.0%} of the exchange field of a region sits "
                      "on bonds crossing its surface: J depends on where the regions end "
                      "(use larger regions, e.g. a smaller region_wmin)"
                      + ("; with vertex_projection='block' these bonds rotate with no region (sum rule "
                         "violated), use vertex_projection='lp'" if vertex == "block" else ""), stacklevel=2)

    # 4b. chemical potential of the reference: where the contour ends (rank 0, broadcast)
    def chemical_potential():
        if builder_name == "PeriodicDFT":
            return ojd.FermiReport(0.0, "periodic", str(mu), {}, [], 0.0, 0.0, check=in_gap_check,
                                   notes=["periodic cell: the contour ends at the cell's own "
                                          "Fermi level"])
        H0_full = ojd.read_hamiltonian(prep["data"]["PRISTINE_FILE"])
        return ojd.reference_chemical_potential(
            obj, build_method, mu=mu, H0_full=H0_full, pristine_shift=prep["eshift"],
            contour_T=prep["contour"].get("T"), mu_tol=mu_tol, in_gap_check=in_gap_check,
            edge_margin=edge_margin, mu_margin=mu_margin, metal_gap=metal_gap,
            lead_eta=lead_eta, verbose=verbose, stacklevel=3)
    if parallel:
        fermi_rep, error = None, None
        if rank == 0:
            try:
                fermi_rep = chemical_potential()
            except Exception:
                error = traceback.format_exc()
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError("run_exchange failed on rank 0:\n" + error)
        fermi_rep = comm.bcast(fermi_rep, root=0)
    else:
        fermi_rep = chemical_potential()
    mu_ref = float(fermi_rep.mu)
    data, contour, H_0 = prep["data"], prep["contour"], prep["H_0"]
    folder, results_name = Path(prep["folder"]), prep["results_name"]
    results_dir = folder / results_name
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    header = [("Builder", builder_name), ("Basis", basis)]
    if builder_name != "SuperpositionDyson":       # the Dyson header prints its own row
        header.append(("Vertex projection", _projection_text(vertex, share)))
    ts_file = bool(getattr(obj, "info", {}).get("transiesta", False)) if builder_name == "DFTDevice" else False
    header.append(("Chemical potential", f"mu = {mu_ref:+.4f} eV ({fermi_rep.source}"
                   + (", TRANSIESTA file at 0 V" if ts_file else "") + "); contour E -> E + mu"
                   + ("" if fermi_rep.ok else "; CHECK FAILED (see the warning)")))
    energies = np.asarray(contour["En"]) + (0.0 if builder_name == "PeriodicDFT" else mu_ref)
    if parallel:
        comm.Barrier()
        threads = limit_blas_threads(comm, blas_threads)
        header.append(("BLAS threads", f"{threads} per rank, {comm.Get_size()} ranks"))

    # 5. exchange (contour energies shared by all ranks)
    # calculate_exchange writes the results itself when it caches self-energies or runs with MPI
    cached = (builder_name not in ("SuperpositionDyson", "PeriodicDFT")
              and (self_energy_mode != "compute" or parallel))
    signs = (tuple(getattr(obj, "info", {}).get("spin_signs", (1, 1))) if builder_name == "SuperpositionDyson"
             else ((1, -1) if reference == "AFM" else (1, 1)))
    if builder_name == "SuperpositionDyson" and reference != "FM":
        rule = obj.info.get("reference_rule")
        used = obj.info.get("reference", reference)
        header.append(("Reference", f"{used} (s_i, s_j) = {signs}" + (f", {rule}" if rule else "")
                       + ("; defect j reversed in the superposition, kernel x s_i s_j = -1: "
                          "J = (E_FM - E_AFM)/2" if used == "AFM" else "")))
        prefactor_eff = prefactor * signs[0] * signs[1]
    elif reference == "AFM":
        header.append(("Reference", "AFM (AFM DFT file, prefactor sign flipped: J = (E_FM - E_AFM)/2)"
                       + (f"; {lieb_rule}" if lieb_rule else "")))
    elif lieb_rule:
        header.append(("Reference", f"FM (FM DFT file); {lieb_rule}"))
    if method == "frozen":
        result = calculate_frozen_energy(
            **obj.exchange_kwargs(build_method), energies=energies,
            contour_weights=contour["weights"], region=frozen_region, n_angles=n_angles,
            c0=-1 if reference == "AFM" else 1, lead_eta=lead_eta, nk=nk,
            comm=comm if parallel else None, verbose=verbose, header=header)
    elif method == "frozen_sup":
        result = calculate_frozen_energy_dyson(
            obj, energies, contour["weights"], region=frozen_region, n_angles=n_angles,
            lead_eta=lead_eta, vertex_field=vertex_field, comm=comm if parallel else None,
            verbose=verbose, header=header)
    elif builder_name == "PeriodicDFT":
        if dos_energies is not None:
            raise ValueError("dos_energies is not available with periodic=True")
        result = calculate_exchange_periodic(
            obj, contour["En"], contour["weights"], prefactor=prefactor_eff,
            time_reversal=time_reversal, orbital_resolved=orbital_resolved,
            orbital_kernel="none" if orbital_kernel == "none" else "classes",
            comm=comm if parallel else None, verbose=verbose, header=header,
            longitudinal=longitudinal, cell_resolved=cell_resolved,
            reference_sign=-1 if reference == "AFM" else 1)
    elif builder_name == "SuperpositionDyson":
        result = calculate_exchange_dyson(
            obj, method, energies, contour["weights"], prefactor=prefactor,   # s_i s_j applied inside
            lead_eta=lead_eta, vertex_field=vertex_field,
            orbital_resolved=orbital_resolved, verbose=verbose,
            comm=comm if parallel else None, solver=solver, orbital_kernel=orbital_kernel,
            self_energy_mode=self_energy_mode,
            calculation_folder=folder if self_energy_mode != "compute" else None,
            header=header, longitudinal=longitudinal, sum_rule_check=sum_rule_check)
    else:
        result = calculate_exchange(
            **obj.exchange_kwargs(method), prefactor=prefactor_eff, energies=energies,
            contour_weights=contour["weights"], nk=nk, lead_eta=lead_eta,
            orbital_resolved=orbital_resolved, orbital_kernel=orbital_kernel, verbose=verbose,
            header=header,
            self_energy_mode=self_energy_mode,
            calculation_folder=folder if cached else None,
            results_name=results_name if cached else None,
            write_results=cached, mpi=parallel, longitudinal=longitudinal,
            sum_rule_check=sum_rule_check)
    curves = None
    if dos_energies is not None:            # DOS with all ranks (energies distributed)
        say(f"DOS: {len(np.atleast_1d(dos_energies))} energies on "
            f"{comm.Get_size() if parallel else 1} rank(s) ...")
        curves = ojd.dos_curves(obj, build_method, builder_name, dos_energies, eta=dos_eta,
                            orbitals=dos_orbitals, comm=comm if parallel else None, solver=solver)
    if rank != 0:
        return None

    files = data["DEFECT_FILES"]
    config = dict(method=method, builder=builder_name, basis=basis, n_dist=n_dist,
                  defect_i=defect_i, defect_j=defect_j, defect_type=defect_type,
                  adatom_species=adatom_species, Z=Z, downfold=downfold, region=region,
                  radius=radius, vertex_field=vertex_field,
                  prefactor=prefactor_eff, align=align,
                  reference=reference, periodic=bool(periodic),
                  reference_rule=(obj.info.get("reference_rule")
                                  if builder_name == "SuperpositionDyson" else lieb_rule),
                  reference_used=(obj.info.get("reference", reference)
                                  if builder_name == "SuperpositionDyson" else reference),
                  spin_signs=list(signs),
                  time_reversal=bool(time_reversal) if periodic else None,
                  kgrid=list(obj.kgrid) if periodic else None, vertex_projection=vertex,
                  surface_share=([None if x is None else float(x) for x in share] if share else None),
                  sum_rule=getattr(result, "sum_rule", None),
                  cell_resolved=bool(cell_resolved),
                  temperature_check=temperature_check, contour_T=contour.get("T"),
                  N_imp=N_imp, N_buffer=N_buffer, nk=list(nk), lead_eta=lead_eta,
                  self_energy_mode=self_energy_mode, cache_static=bool(cache_static),
                  build_from_cache=bool(prep.get("from_cache", False)), solver=solver,
                  orbital_kernel=orbital_kernel, contour=contour["source"],
                  sparsity_atol=sparsity_atol, region_assign=region_assign,
                  region_weight=region_weight, region_wmin=region_wmin,
                  fsm_correction=bool(fsm_correction),
                  fsm_fermi_levels=dict(ojd.FSM_LOG) if fsm_correction else {},
                  mpi_ranks=comm.Get_size() if parallel else 1,
                  pristine_file=str(data["PRISTINE_FILE"]),
                  mu_eV=mu_ref, mu_requested=(float(mu) if isinstance(mu, (int, float, np.floating))
                                              else str(mu)),
                  in_gap_check=in_gap_check, transiesta=ts_file,
                  chemical_potential=fermi_rep.as_dict(),
                  electrodes=ojd.electrode_summary(obj),
                  defect_files={k: (files[k] if isinstance(files[k], dict) else str(files[k]))
                                for k in (defect_i, defect_j) if k in files},
                  device_files={k: str(v) for k, v in data.get("DEVICE_FILES", {}).items()},
                  J_meV=float(result.J_meV), anchor_distance=float(obj.anchor_distance),
                  longitudinal=bool(longitudinal),
                  P_meV=(float(result.P_meV) if getattr(result, "P_meV", None) is not None else None),
                  distance=float(obj.distance),
                  date=datetime.datetime.now().isoformat(timespec="seconds"))
    if method in FROZEN_METHODS:
        config.update(frozen_region=frozen_region, n_angles=int(n_angles), c0=result.c0,
                      J_curvature_meV=result.J_meV, J_onsite_meV=result.J_onsite_meV,
                      J_prime_meV=result.J_prime, B_meV=result.B, J_flip_meV=result.J_flip,
                      harmonics_b_n_meV=[float(x) for x in result.b_n])
    if curves is not None:
        config.update(dos_eta=dos_eta, dos_orbitals=(dos_orbitals if isinstance(dos_orbitals, (str, type(None)))
                                                     else "indices"),
                      dos_n_energies=len(np.atleast_1d(dos_energies)))
    run = ExchangeRun(method, config, result, results_dir, obj, prep["builder"], H_0, contour,
                      prep["specs"], info=dict(pristine_eshift=prep["eshift"], fermi=fermi_rep))
    run.dos = curves
    if write_results:
        _save(run, cached)
        if curves is not None:
            ojd.save_dos(results_dir / "dos.npz", curves,
                     meta=dict(method=method, eta=dos_eta, orbitals=config["dos_orbitals"]))
        say(f"Results written to {results_dir}")
    return run

# ===========================================================================
# Weak-field scan: where second-order (RKKY-like) theory holds
# ===========================================================================
# delta_scale = lambda multiplies every spin splitting of the superposition (carbons and folded
# adatoms) at a fixed spin-averaged Hamiltonian: H_s(lambda) = H_avg + s lambda Delta / 2.
# LKAG is even in lambda, J(lambda) = lambda^2 [J2 + J4 lambda^2 + ...], so J(lambda)/lambda^2
# tends to the second-order coefficient J2 (what a spin-averaged RKKY expansion would give) only
# if the reference keeps the same occupation down to lambda -> 0. A defect level of the
# spin-averaged Hamiltonian close to the contour end mu (an unpaired electron: H adatom, B
# substitution, whose averaged level lies at the file's own Fermi level) is crossed or reached
# as lambda changes: J/lambda^2 then has no finite limit and second order does not exist. The
# occupation of the reference is counted at every lambda (in-gap count against the DFT state,
# at the mu of lambda = 1), so the scan shows where the perturbative regime ends.

@dataclass(eq=False)
class LambdaScan:
    """lambda_scan result: J(lambda) of liechtenstein_sup at a fixed contour end mu."""
    method: str
    lams: np.ndarray
    J_meV: np.ndarray
    ok: np.ndarray                 # the reference keeps the DFT occupation, no level at mu
    counts: List[dict]
    mu: float
    runs: List["ExchangeRun"]
    rtol: float = 0.05
    second_order_meV: Optional[float] = None    # lim J/lambda^2 (perturbative branch), or None
    lam_break: Optional[float] = None           # first lambda outside the perturbative branch
    lam_onset: Optional[float] = None           # smallest lambda from which every point is ok
    notes: List[str] = field(default_factory=list)

    @property
    def J_over_lam2(self) -> np.ndarray:
        return self.J_meV / self.lams ** 2

    def as_dict(self) -> dict:
        return dict(method=self.method, lams=[float(x) for x in self.lams],
                    J_meV=[float(x) for x in self.J_meV],
                    J_over_lam2_meV=[float(x) for x in self.J_over_lam2],
                    ok=[bool(x) for x in self.ok], counts=self.counts, mu_eV=float(self.mu),
                    rtol=self.rtol, second_order_meV=self.second_order_meV,
                    lam_break=self.lam_break, lam_onset=self.lam_onset, notes=self.notes)

    def summary(self) -> str:
        lines = [f"lambda scan ({self.method}), contour end mu = {self.mu:+.4f} eV (that of lambda = 1)",
                 f"{'lambda':>8s} {'J (meV)':>11s} {'J/lambda^2':>12s}  occupation (actual/expected up, dn)  ok"]
        for lam, J, c, ok in zip(self.lams, self.J_meV, self.counts, self.ok):
            occ = ", ".join(f"{k} {v['actual']}/{v.get('expected', '-')}"
                            + (f" ({v['near_mu']} at mu)" if v.get("near_mu") else "") for k, v in c.items())
            lines.append(f"{lam:8.3f} {J:+11.4f} {J / lam ** 2:+12.4f}  {occ:36s} {'yes' if ok else 'NO'}")
        lines += [f"  {n}" for n in self.notes]
        return "\n".join(lines)

def _occupation_ok(rep) -> bool:
    if not rep.counts:
        return True
    for c in rep.counts.values():
        ex = c.get("expected")
        if c.get("near_mu") or (ex is not None and int(round(ex)) != c["actual"]):
            return False
    return True

def lambda_scan(lams=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0), method: str = "liechtenstein_sup",
                mu="auto", in_gap_check: str = "error", rtol: float = 0.05,
                folder=None, verbose: bool = True, **kw) -> LambdaScan:
    """J(lambda) of liechtenstein_sup with every spin splitting scaled by lambda (delta_scale).

    lams        : scaling factors (lambda = 1 is always added: it fixes mu and is the real system).
    mu          : contour end of the lambda = 1 run (run_exchange's mu); every other lambda uses
                  the same value, so the scan follows one chemical potential.
    in_gap_check: check of the lambda = 1 run ('error' by default: the real system must pass).
                  At lambda < 1 the count is recorded, not enforced: it tells whether the
                  reference still has the DFT occupation (`ok`).
    rtol        : J/lambda^2 within rtol of its smallest-lambda value -> perturbative branch.
    kw          : run_exchange arguments (defect_i, defect_j, n_dist, basis, inputs, cc_file,
                  reference 'FM' / 'AFM' / 'auto', builder_kwargs, ...).
    Results: one folder per lambda under `folder` (default 'lambda_scan'); lambda_scan.json.
    Returns a LambdaScan (summary(), second_order_meV, lam_break, lam_onset; plot with
    oj_plot.plot_lambda_scan)."""
    method = canonical_method(method)
    if method != "liechtenstein_sup":
        raise ValueError("lambda_scan scales the splittings of the superposition: "
                         "method='liechtenstein_sup' (rkky is exactly quadratic in lambda)")
    if str(kw.get("reference", "FM")).lower() == "both":
        raise ValueError("lambda_scan needs one reference ('FM', 'AFM' or 'auto')")
    for bad in ("results_name", "mu", "in_gap_check"):
        kw.pop(bad, None)
    lam_list = sorted({float(x) for x in lams} | {1.0})
    if lam_list[0] <= 0:
        raise ValueError("lambda must be > 0")
    builder_kwargs = dict(kw.pop("builder_kwargs", None) or {})
    folder = Path(folder) if folder is not None else Path("lambda_scan")
    ref = str(kw.get("reference", "FM"))
    tag = f"{method}_{kw.get('defect_i', 'H0')}_{kw.get('defect_j', 'H0')}_n{kw.get('n_dist', 2)}_{ref}"
    say = print if verbose else (lambda *a, **k: None)

    def one(lam, mu_, check):
        with warnings.catch_warnings():
            if check != "error":
                warnings.simplefilter("ignore")
            return run_exchange(method, mu=mu_, in_gap_check=check, folder=str(folder),
                                results_name=f"{tag}_lam{lam:g}",
                                builder_kwargs=dict(builder_kwargs, delta_scale=lam),
                                **dict(kw, verbose=False))
    comm = kw.get("comm")
    runs = {1.0: one(1.0, mu, in_gap_check)}
    if runs[1.0] is not None and runs[1.0].results_dir is not None:
        folder = Path(runs[1.0].results_dir).parent        # placeholders of `folder` filled
    mu1 = runs[1.0].mu if runs[1.0] is not None else None
    if comm is not None:
        mu1 = comm.bcast(mu1, root=0)
    if runs[1.0] is not None:
        say(f"lambda = 1: mu = {mu1:+.4f} eV, J = {runs[1.0].J_meV:+.4f} meV")
    for lam in lam_list[:-1]:
        runs[lam] = one(lam, mu1, "warn")
        if runs[lam] is not None:
            say(f"lambda = {lam:g}: J = {runs[lam].J_meV:+.4f} meV, "
                f"J/lambda^2 = {runs[lam].J_meV / lam ** 2:+.4f}")
    if runs[1.0] is None:                       # MPI ranks > 0
        return None
    lam_arr = np.array(lam_list)
    J = np.array([runs[l].J_meV for l in lam_list])
    counts = [{k: {kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv)
                   for kk, vv in v.items()} for k, v in (runs[l].fermi.counts or {}).items()}
              for l in lam_list]
    ok = np.array([_occupation_ok(runs[l].fermi) for l in lam_list])
    y = J / lam_arr ** 2
    notes, second, lam_break, onset = [], None, None, None
    bad = np.flatnonzero(~ok)
    onset = float(lam_arr[bad[-1] + 1]) if bad.size and bad[-1] + 1 < len(lam_arr) else (
        float(lam_arr[0]) if not bad.size else None)
    if ok[0]:
        branch = [0]
        for k in range(1, len(lam_arr)):
            if ok[k] and abs(y[k] - y[0]) <= rtol * max(abs(y[0]), 1e-12):
                branch.append(k)
            else:
                lam_break = float(lam_arr[k])
                break
        if len(branch) >= 2:
            x2 = lam_arr[branch[:3]] ** 2
            second = float(np.polyfit(x2, y[branch[:3]], 1)[1])
            notes.append(f"perturbative branch: J/lambda^2 -> {second:+.4f} meV for lambda -> 0; "
                         + (f"it ends at lambda = {lam_break:g}" if lam_break else "it reaches lambda = 1")
                         + (" (occupation change or a level at mu)" if lam_break and not ok[lam_arr == lam_break][0]
                            else f" (J/lambda^2 changes by more than {100 * rtol:.0f} %)" if lam_break else ""))
        else:
            lam_break = float(lam_arr[0])
            change = 100 * abs(y[1] - y[0]) / max(abs(y[0]), 1e-12) if len(y) > 1 else 0.0
            notes.append(f"no plateau down to lambda = {lam_arr[0]:g}: J/lambda^2 changes by {change:.0f} % between "
                         f"lambda = {lam_arr[0]:g} and {lam_arr[1]:g}. The reference keeps the DFT occupation, but "
                         "a level approaches mu as lambda -> 0 (resonance): no finite second-order limit")
    else:
        lam_break = float(lam_arr[0])
        notes.append(f"no weak-field limit: at lambda = {lam_arr[0]:g} the reference does not keep the "
                     "DFT occupation (a level within mu_margin of mu or on the other side of it): "
                     "J/lambda^2 has no finite second-order limit")
    if onset is not None and onset > lam_arr[0]:
        notes.append(f"the reference has the DFT occupation for lambda >= {onset:g}")
    if not ok[-1]:
        notes.append("lambda = 1 fails the in-gap check (see the report of that run)")
    scan = LambdaScan(method, lam_arr, J, ok, counts, mu1, [runs[l] for l in lam_list], rtol,
                      second, lam_break, onset, notes)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{tag}_lambda_scan.json").write_text(json.dumps(scan.as_dict(), indent=2, default=str))
    say(scan.summary())
    return scan

def _save(run: ExchangeRun, cached: bool) -> None:
    """ExchangeResult, orbital kernel, ExchangeViz, device geometry and the run config."""
    d = run.results_dir
    d.mkdir(parents=True, exist_ok=True)
    res = run.result
    if isinstance(res, FrozenResult):
        res.save(str(d / "FrozenResult.npz"))
    elif not cached:
        if res.weighted_orbital_kernel_kE is not None:
            np.save(d / "weighted_orbital_kernel.npy", np.asarray(res.weighted_orbital_kernel_kE))
            res.weighted_orbital_kernel_kE = np.load(d / "weighted_orbital_kernel.npy", mmap_mode="r")
        res.save(str(d / "ExchangeResult.npz"))
    H = run.H
    geom = H.geometry
    orb_i = np.asarray(res.orb_i, dtype=int)
    orb_j = np.asarray(res.orb_j, dtype=int)
    if run.config["defect_type"] == "adatom":

        Za = ojd._as_Z(run.config.get("adatom_species", "H"))
        adatoms = np.flatnonzero(geom.atoms.Z == Za)
        # only out-of-plane adatoms bonded to an anchor (not edge passivation)
        cut = ojd.default_bond_cutoff(Za) + 0.3
        anchors_xyz = geom.xyz[list(run.obj.anchors)]
        adatoms = np.array([a for a in adatoms
                            if min(np.linalg.norm(geom.xyz[a] - anchors_xyz, axis=1)) < cut
                            and a not in set(int(x) for x in run.obj.anchors)], dtype=int)
    else:
        adatoms = np.array([], dtype=int)
    # electrodes (every method with self-energies): their atoms and orbitals in device
    # indices here, their Hamiltonians in electrodes.npz (oj_device.load_electrodes)
    el = ojd.electrode_info(run.obj)
    el_arrays = {} if el is None else dict(
        electrode_left_orbs=el["left_orbs"], electrode_right_orbs=el["right_orbs"],
        electrode_left_atoms=el["left_atoms"], electrode_right_atoms=el["right_atoms"],
        electrode_orbital_names_left=el["orbital_names_left"],
        electrode_orbital_names_right=el["orbital_names_right"],
        electrode_semi=np.asarray([el["semi_L"], el["semi_R"]]), transport_axis=el["axis"])
    np.savez_compressed(
        d / "ExchangeViz.npz",
        xyz=geom.xyz, cell=geom.cell, Z=geom.atoms.Z,
        orb_i=orb_i, orb_j=orb_j,
        atoms_i=np.asarray(geom.o2a(orb_i), dtype=int),
        atoms_j=np.asarray(geom.o2a(orb_j), dtype=int),
        orbital_names_i=ojd.get_orbital_names(H, orb_i),
        orbital_names_j=ojd.get_orbital_names(H, orb_j),
        defect_atoms=np.array(run.obj.anchors), adatom_atoms=adatoms,
        method=run.method, basis=run.config["basis"], **el_arrays)
    if el is not None:
        ojd.save_electrodes(d / "electrodes.npz", run.obj)
    geom.write(str(d / "device.fdf"))
    (d / "run_config.json").write_text(json.dumps(run.config, indent=2))

def atom_pair_J(src):
    """Atom-pair exchange J_ab (meV) from the orbital-resolved arrays of a run.

    src : ExchangeRun (orbital_resolved=True) or its results folder.
    Returns (atoms_i, atoms_j, J_ab) with device atom indices; J_ab.sum() = J.
    With vertex_projection='lp' (default) J_ab is the exchange of the atomic LP vertices of atoms a and
    b, (P_a X + X P_a)/2: the LP of a region is the sum of the atomic LPs of its atoms, so the
    region model is exactly the coarse-grained atomic Heisenberg model. With 'block' or
    'atomic' the split follows the indices of the propagators (sums to J, but the blocks are
    not the J of atomic vertices)."""
    if isinstance(src, ExchangeRun):
        res, g = src.result, src.H.geometry
        if res.J_orb_meV is None:
            raise ValueError("the run has no orbital-resolved arrays (orbital_resolved=True)")
        J_orb = np.asarray(res.J_orb_meV)
        ai, aj = g.o2a(np.asarray(res.orb_i)), g.o2a(np.asarray(res.orb_j))
    else:
        res, geo, _ = load_results(src)
        if "J_orb_meV" not in res.files:
            raise ValueError(f"{src}: no orbital-resolved arrays (orbital_resolved=True)")
        J_orb = res["J_orb_meV"]
        ai, aj = geo["atoms_i"], geo["atoms_j"]
    ua, ia = np.unique(ai, return_inverse=True)
    ub, jb = np.unique(aj, return_inverse=True)
    J = np.zeros((len(ua), len(ub)))
    np.add.at(J, (ia[:, None], jb[None, :]), J_orb)
    return ua, ub, J


def load_results(results_dir):
    """(ExchangeResult arrays, ExchangeViz arrays, run_config or None) of a results folder."""
    d = Path(results_dir)
    res = np.load(d / "ExchangeResult.npz", allow_pickle=False)
    geo = np.load(d / "ExchangeViz.npz", allow_pickle=False)
    cfg = json.loads((d / "run_config.json").read_text()) if (d / "run_config.json").is_file() else None
    return res, geo, cfg


# ===========================================================================
# Input file (fdf-like) and command-line driver
# ===========================================================================
# One calculation per (method, pair, n_dist); lists in `method`, `pairs` and `n_dist` are
# scanned. Example (see Python_scripts/*.in):
#
#     system_name     GNR
#     pristine_file   DFT_Files/H_adatom/Elec/Elec/siesta/siesta.fdf
#     %block defect_files
#       H0   DFT_Files/H_adatom/GNR_H0/siesta/siesta.fdf
#       H1   DFT_Files/H_adatom/GNR_H1/siesta/siesta.fdf
#     %endblock defect_files
#     %block device_files
#       FM   DFT_Files/H_adatom/J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf
#       AFM  DFT_Files/H_adatom/J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf
#     %endblock device_files
#     method          liechtenstein_sup
#     pairs           H0-H0 H0-H1
#     n_dist          2 3
#     reference       both
#     basis           pz+dpi+dz2[5]
#     downfold        true
#     cc_file         ComplexContour/CC_40eV.TSCCEQ-Elec
#
#     folder          Results/{system_name}/{method}_{basis}
#     group_cutoff    1.0
#
# Every other key is a keyword of run_exchange (case-insensitive; '-' and '.' -> '_'), or a
# builder setting of BUILDER_INPUT_KEYS (group_cutoff, adatom_group_cutoff, z_thresh, tol,
# align_tol, max_offset_difference, ends_tol, overlap_tol, ts_voltage_tol, embed_radius,
# align_radius, align_warn), passed to the builders that have it. n_tile is not a key.
# `folder` may hold the placeholders of FOLDER_FIELDS, filled per run.
# Relative paths are taken from the folder of the input file. Comments: '#' or '!'.
_PATH_KEYS = ("cc_file", "folder")


def _input_value(tokens):
    """'true' / 'false' / numbers / Python literals / strings; several tokens -> list."""
    import ast

    def one(t):
        low = t.lower()
        if low in ("true", "yes", "t", ".true."):
            return True
        if low in ("false", "no", "f", ".false."):
            return False
        if low in ("none", "null"):
            return None
        try:
            return ast.literal_eval(t)
        except (ValueError, SyntaxError):
            return t
    joined = " ".join(tokens)
    if joined[:1] in "{[(":                       # a Python literal with spaces, e.g. {"axis": 0}
        try:
            return ast.literal_eval(joined)
        except (ValueError, SyntaxError):
            pass
    vals = [one(t) for t in tokens]
    return vals[0] if len(vals) == 1 else vals


def read_input(path) -> dict:
    """Parse an input file into {'inputs': {...}, 'runs': [run_exchange kwargs, ...], 'mpi': bool}."""
    import inspect
    import itertools
    path = Path(path)
    base = path.resolve().parent
    raw, blocks, block = {}, {}, None
    for n_line, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].split("!", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("%block"):
            block = line.split()[1].lower()
            blocks[block] = {}
            continue
        if low.startswith("%endblock"):
            block = None
            continue
        first = line.split()[0]
        if "=" in first or (len(line.split()) > 1 and line.split()[1] == "="):
            line = line.replace("=", " ", 1)            # 'key = value' and 'key=value'
        tokens = line.split()
        if block is not None:
            blocks[block][tokens[0]] = " ".join(tokens[1:])
            continue
        key = tokens[0].lower().replace("-", "_").replace(".", "_")
        if len(tokens) < 2:
            raise ValueError(f"{path}:{n_line}: key '{tokens[0]}' without a value")
        raw[key] = _input_value(tokens[1:])
    rel = lambda f: str(f) if Path(str(f)).is_absolute() else str(base / str(f))
    inputs = dict(system_name=str(raw.pop("system_name", "GNR")))
    if "pristine_file" in raw:
        inputs["PRISTINE_FILE"] = rel(raw.pop("pristine_file"))
    inputs["DEFECT_FILES"] = {k: rel(v) for k, v in blocks.pop("defect_files", {}).items()}
    if "device_files" in blocks:
        inputs["DEVICE_FILES"] = {k.upper(): rel(v) for k, v in blocks.pop("device_files").items()}
    if blocks:
        raise ValueError(f"{path}: unknown blocks {sorted(blocks)}")
    if "PRISTINE_FILE" not in inputs:
        raise ValueError(f"{path}: pristine_file is required")
    for k in _PATH_KEYS:
        if k in raw and raw[k] is not None:
            raw[k] = rel(raw[k])
    mpi = bool(raw.pop("mpi", False))
    if isinstance(raw.get("lams"), (int, float)):
        raw["lams"] = [raw["lams"]]
    if "dos_energies" in raw and raw["dos_energies"] is not None:
        e0, e1, ne = raw["dos_energies"]
        raw["dos_energies"] = np.linspace(float(e0), float(e1), int(ne))
    for k in ("nk", "kgrid"):
        if isinstance(raw.get(k), list):
            raw[k] = tuple(raw[k])
    methods = raw.pop("method", None)
    if methods is None:
        raise ValueError(f"{path}: 'method' is required")
    methods = methods if isinstance(methods, list) else [methods]
    pairs = raw.pop("pairs", None)
    if pairs is None:
        pairs = [f"{raw.pop('defect_i', 'H0')}-{raw.pop('defect_j', 'H0')}"]
    pairs = pairs if isinstance(pairs, list) else [pairs]
    n_list = raw.pop("n_dist", 2)
    n_list = n_list if isinstance(n_list, list) else [n_list]
    allowed = set(inspect.signature(run_exchange).parameters) - {"method", "inputs",
                                                                 "defect_i", "defect_j", "n_dist", "comm"}
    canon = {a.lower(): a for a in allowed}                 # keys are case-insensitive (N_imp, Z)
    raw = {canon.get(k, k): v for k, v in raw.items()}
    # builder settings (BUILDER_INPUT_KEYS) are passed through builder_kwargs
    if "n_tile" in raw:
        raise ValueError(f"{path}: n_tile is not an input key: the electrode tiling is chosen by "
                         "the code (smallest with nsc <= 3)")
    for k in BUILDER_INPUT_KEYS:
        if k in raw:
            raw["builder_kwargs"] = dict(raw.get("builder_kwargs") or {}, **{k: float(raw.pop(k))})
    unknown = sorted(set(raw) - allowed)
    renamed = {"vertex": "vertex_projection", "vertices": "vertex_field"}
    if set(unknown) & set(renamed):
        raise ValueError(f"{path}: " + ", ".join(f"'{k}' was renamed '{renamed[k]}'"
                                                 for k in unknown if k in renamed))
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    runs = []
    for m, pair, n in itertools.product(methods, pairs, n_list):
        di, dj = str(pair).split("-")
        kw = dict(raw, method=str(m), defect_i=di, defect_j=dj, n_dist=int(n), inputs=inputs)
        m_ = str(m).lower().strip()
        m_ = m_ if m_ == "lambda_scan" else ojd.canonical_method(m_)
        if m_ not in REFERENCE_METHODS + ("lambda_scan",):   # e.g. rkky in a scan with reference both
            kw.pop("reference", None)
        if METHODS.get(m_) == "DFTDevice" or kw.get("periodic"):
            kw["downfold"] = False               # adatoms are explicit in the DFT devices
        elif m_ in ("liechtenstein_sup", "frozen_sup"):
            kw.pop("downfold", None)             # always folded (downfold is an rkky option)
        runs.append(kw)
    return dict(inputs=inputs, runs=runs, mpi=mpi)


def run_input(path, comm=None, overrides: Optional[dict] = None, dry_run: bool = False):
    """Run every calculation of an input file (see read_input); returns the runs (rank 0)."""
    spec = read_input(path)
    out = []
    rank = comm.Get_rank() if comm is not None else 0
    for kw in spec["runs"]:
        kw = dict(kw, **(overrides or {}))
        if rank == 0:
            print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {kw['method']} "
                  f"{kw['defect_i']}-{kw['defect_j']} n{kw['n_dist']}", flush=True)
        if dry_run:
            out.append(kw)
            continue
        run = run_exchange(comm=comm, **kw)
        if run is not None:
            print(run.summary(), flush=True)
        out.append(run)
    return out


def main(argv=None):
    """Command line: python openjij_run.py INPUT [key=value ...] [--dry-run] [--serial].
    With MPI (mpirun -np N ...) the contour energies are shared by the ranks."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(main.__doc__)
        return None
    dry = "--dry-run" in argv
    serial = "--serial" in argv
    args = [a for a in argv if not a.startswith("--")]
    path, extra = args[0], args[1:]
    overrides = {}
    for item in extra:
        k, v = item.split("=", 1)
        overrides[k.strip().lower().replace("-", "_")] = _input_value(v.split())
    spec = read_input(path)
    comm = None
    if (spec["mpi"] or not serial) and not dry:
        try:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None
        except ImportError:
            comm = None
    return run_input(path, comm=comm, overrides=overrides, dry_run=dry)
