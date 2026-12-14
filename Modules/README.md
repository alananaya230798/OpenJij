# OpenJij

Exchange interactions between magnetic defects (adatoms and heteroatoms) in graphene
nanostructures, such as graphene nanoribbons, from SIESTA/TranSIESTA Hamiltonians read with
[sisl](https://github.com/zerothi/sisl). Open boundary conditions (semi-infinite electrodes)
or a periodic cell; Green's functions on the TranSIESTA complex contour.

| method | reference (propagator) | vertices (default `region`, or `own`) | builder |
|---|---|---|---|
| `rkky` | pristine ribbon, G0 | carbon Delta of the superposed pair + Sigma_up - Sigma_dn of the folded adatoms (`downfold=True`, default; `downfold=False`: carbon Delta only) | `SuperpositionDyson` |
| `lambda_scan` | `liechtenstein_sup` with every splitting scaled by lambda (`lams`) | as `liechtenstein_sup` | `SuperpositionDyson` |
| `liechtenstein_sup` (`lkag_sup`) | superposition of two single-defect runs, G_up and G_dn (LKAG) | + Sigma_up - Sigma_dn of the adatom (always folded) | `SuperpositionDyson` |
| `liechtenstein` (`lkag`) | two-defect DFT device (FM or AFM file), LKAG | Delta of the device | `DFTDevice` |
| `liechtenstein`, `periodic=True` | periodic two-defect DFT cell, k points | Delta of the cell | `PeriodicDFT` |
| `frozen` / `frozen_sup` | as `liechtenstein` / `liechtenstein_sup` | rotation of region i or j | `DFTDevice` / `SuperpositionDyson` |

The LKAG methods compute J from the magnetic force theorem (Liechtenstein et al., JMMM 67, 65
(1987)). The single-defect methods work on one assembled pair model: `liechtenstein_sup` is exact
in the spin splitting (small angles, frozen fields); `rkky` is second order around the pristine
ribbon (no chemical scattering) in the effective exchange field: the carbon splitting plus, for a
folded adatom, Sigma_up - Sigma_dn, its s-d coupling (Schrieffer-Wolff; the textbook RKKY vertex;
`downfold=True`, default; `downfold=False` keeps the carbon splitting only; see "Downfolding" below).
`rkky_sup` (second order around the spin-averaged
superposition) was removed on 10 Dec 2026: for a defect with an unpaired electron (H adatom, B
substitution) the spin-averaged defect level lies at the file's own Fermi level, half filled, and
the expansion around it is resonant (H0-H1, n 3: +567 meV at mu_f, +0.67 meV at the electrode E_F,
against +2.4 meV from DFT). A folded-split reference, (Sigma_up + Sigma_dn)/2 of the adatom, was
tested as a replacement: it removes the resonance only when the unpaired electron sits on the folded
adatom orbital, not for H on a GNR (the moment is on the carbon zero mode) nor for heteroatoms
(nothing is folded), so `rkky_sup` stays removed (tests in `tests/Fermi_level_tests.ipynb`). Where a
weak-field expansion holds is shown by `run_exchange(method='lambda_scan', lams=...)` (every
splitting scaled by lambda at a fixed spin-averaged Hamiltonian, J(lambda)/lambda^2 against lambda;
`oj_plot.plot_lambda_scan`). Derivations, with the downfolded adatom vertices: `docs/derivations.pdf`
(8 Dec 2026). The frozen methods compute the energy curve of a finite rotation E(phi) with the same
reference (Lloyd's formula), which gives the bilinear J' and the biquadratic B of the pair.


## Code structure

| module | contents |
|---|---|
| `oj_device.py` | 1. Hamiltonians and bases, defect specifications (adatoms, single or groups; heteroatoms, single or clusters), vertex regions, electrodes, adatom downfolding, builders, chemical potential of the reference and in-gap check, DOS of the device |
| `oj_exchange.py` | 2. contour, kernels (`calculate_exchange`, `calculate_exchange_dyson`), frozen-potential energy (`calculate_frozen_energy`, `calculate_frozen_energy_dyson`), workflow `run_exchange`, input files (`read_input`, `run_input`) |
| `oj_parallel.py` | 3. MPI helpers, electrode self-energy files (TBTGF), lead cache, build cache |
| `oj_periodic.py` | 4. periodic LKAG and the TB2J bridge |
| `oj_plot.py` | 5. figures (style contexts `notebook` / `paper` / `talk`): setups, vertices and LP supports, kernels, orbital / atom / atom-pair contributions, DOS with the Fermi lines, J against distance, frozen energy curves, lambda scans |
| `openjij_run.py` | command-line driver: `python Modules/openjij_run.py input.in` |
| `Python_scripts/` | input files (`lkag_Hadatoms.in`, `defects_sup.in`, `frozen.in`, `periodic.in`) and the cluster scripts (`calc_Hadatom.py`, `calc_Hadatom_tb2j.py`, `calc_basis_Hadatoms.py`) |
| `tutorials/` | 1 LKAG, 2 single-defect methods, 3 benchmark with TB2J, 4 frozen-potential energy, 6 chemical potential |
| `tests/` | `Fermi_level_tests.ipynb` (contour end, in-gap check, lambda scan, electrodes, downfolding), `Merge_LP_tests.ipynb` (the merged code against the LP code of 8 Dec and the code of 10 Dec, plots) |

## Installation

Python >= 3.9 with numpy, scipy, sisl (tested 0.20), matplotlib (`requirements.txt`). Optional: mpi4py (parallel
contour), TB2J + HamiltonIO + ase (benchmark, `pip install TB2J`). No installation step: put
the folder on the Python path.

```python
import sys; sys.path.insert(0, "/path/to/openjij/Modules")
from oj_exchange import run_exchange
```

## Quick start

**In a notebook, one call per pair** (each step can also be run separately, see the tutorials):

```python
INPUTS = dict(system_name="GNR",
              PRISTINE_FILE="DFT_Files/H_adatom/Elec/siesta/siesta.fdf",
              DEFECT_FILES={"H0": "DFT_Files/H_adatom/GNR_H0/siesta/siesta.fdf",
                            "H1": "DFT_Files/H_adatom/GNR_H1/siesta/siesta.fdf"},
              DEVICE_FILES={"FM": "DFT_Files/H_adatom/J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf",
                            "AFM": "DFT_Files/H_adatom/J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf"})
run = run_exchange("liechtenstein_sup", basis="pz+dpi+dz2[5]", n_dist=3, defect_i="H0", defect_j="H1",
                   inputs=INPUTS, cc_file="ComplexContour/CC_40eV.TSCCEQ-Elec", reference="both")
# defaults: vertex='lp', mu='auto', in_gap_check='error'; adatoms folded (liechtenstein_sup always folds)
print(run.J_FM, run.J_AFM)
```

**From an input file** (fdf-like; lists in `method`, `pairs`, `n_dist` are scanned):

```
python Modules/openjij_run.py Python_scripts/defects_sup.in
python Modules/openjij_run.py Python_scripts/lkag_Hadatoms.in reference=AFM longitudinal=true   # overrides
mpirun -np 16 python Modules/openjij_run.py Python_scripts/frozen.in                            # MPI
```

Every key of an input file is a keyword of `run_exchange` (case-insensitive), plus
`system_name`, `pristine_file`, the blocks `defect_files` / `device_files`, and `pairs`.
Relative paths are taken from the folder of the input file.

## Tutorials

| notebook | what it shows | time (2 cores) |
|---|---|---|
| `tutorials/1_LKAG.ipynb` | two-defect DFT device step by step (contour, electrodes, device, kernel), the vertex projections (`lp`, `block`, `atomic`) and the sum rule, orbital / atom / atom-pair contributions, `run_exchange` with both references, results folder, electrodes, input file | 5 min |
| `tutorials/2_defect_methods.ipynb` | `rkky` (with and without downfolding), `liechtenstein_sup` from single-defect runs; references and their DOS; the lambda scan (where second order holds); a distance scan | 20 min |
| `tutorials/3_benchmark_tb2j.ipynb` | periodic LKAG and TB2J on the same Hamiltonian | 7 min |
| `tutorials/4_frozen_energy.ipynb` | frozen-potential curves of both references, harmonics, the sum rule K_i = J + K_iR, `lp` vs `block`, `frozen_sup`, a paper figure | 40 min |
| `tutorials/6_chemical_potential.ipynb` | where the contour ends: device frame, own Fermi level, in-gap count, Fermi-level plots, boron model, TranSiesta files | 20 min |

The tutorials read the repository's `DFT_Files/H_adatom` and `ComplexContour` folders and write to
`tutorials/results/`. The tutorials are delivered without outputs (10 Dec 2026, after the merge of
the Local Projection with the contour-end changes): run them once to fill them. Checks of the code:
`tests/Fermi_level_tests.ipynb` and `tests/Merge_LP_tests.ipynb`. The studies of 5-8 Dec
(`OpenJij_tests`, `Sigma_basis_tests`, `Vertex_chain_tests`, `LP_vertex_tests`,
`Vertex_projection_tests`, in the LP package of 8 Dec) were run with the code of their date; they
use names removed since (`PristineTiled`, `rkky_sup`, `vertex='full'/'onsite'`, `split`) and are
records, not tests of this code.

## Conventions

* J = (E_FM - E_AFM)/2, J < 0 ferromagnetic; J = 1000 Im sum_z p w K(z) meV with p = -1/(2 pi).
* Vertex projection (`vertex`, every method): which matrix elements of the exchange field
  X = H_up - H_dn belong to region i.
  - `'lp'` (default) Local Projection (Martinez-Carracedo et al., arXiv:2309.02558, eqs. 13 and 97):
    V_i = P_i X P_i + 1/2 (P_i X Q_i + Q_i X P_i) = (P_i X + X P_i)/2, the region block plus half of
    every bond that crosses the region surface (Mulliken rule). The partition is complete
    (V_i + V_j + V_rest = X: a global rotation costs nothing) and additive (the LP of a region is the
    sum of the atomic LPs of its atoms, so J_ij = sum_{a in i, b in j} J_ab exactly). The vertex
    lives on its support (region + one bond shell); the supports of i and j share the half i-j
    bonds, the regions themselves stay disjoint.
  - `'block'`: P_i X P_i only (the vertex of the code before 8 Dec); bonds crossing a surface rotate
    with no region. Within 0.5 % of `'lp'` with the default regions.
  - `'atomic'`: atomic on-site blocks, as TB2J; drops the C-H bond field of an adatom (J -13 to
    -28 %, sum rule broken by 70-2500 % for H adatoms), warns for adatoms; not available with folded
    adatoms (their vertex Sigma_up - Sigma_dn is an inter-atomic term on the carbons).
  The names used before 8 Dec (`'full'` = `'block'`, `'onsite'` = `'atomic'`) are refused. Every run
  prints the share of the region field on the bonds crossing the surfaces
  (`config['surface_share']`) and warns above 10 % (then J depends on where the regions end).
  `oj_exchange.project_vertices(obj, builder_name, vertex)` applies a projection to a built
  Device / DysonSystem (for `calculate_exchange` called by hand).
* Global-rotation sum rule (`sum_rule_check=True`; liechtenstein, liechtenstein_sup, rkky): K_i
  (curvature of rotating region i alone, the `J_onsite` of the frozen methods), K_ij (= J) and K_iR
  (coupling of i to the rest) in `run.result.sum_rule`; violation = K_i - K_ij - K_iR = the part of X
  that the projection assigns to no region (0 for `'lp'`, machine precision).
* Orbital-resolved arrays (`J_orb_meV`, class kernels): with `'lp'` on the **regions**, the exchange
  of the orbital LP vertices, so their atom blocks are the atom-pair J_ab of the atomic LPs
  (`oj_exchange.atom_pair_J(run)`, `oj_plot.plot_atom_pairs`, `plot_atomic_contributions`); with
  `'block'`/`'atomic'` on the vertex orbitals, split by the propagator indices (also sums to J).
* Vertex model (single-defect methods, `vertices`): `'region'` (default) rotates everything inside
  each disjoint region, the partner's tail included (the LKAG local-moment rotation and the
  definition of the two-defect DFT device); `'own'` rotates each defect's own single-defect field
  (independent insertions, the textbook RKKY vertex). Each run prints the model and warns when it is
  not the most physical one for the method (`rkky` with `'region'`,
  `liechtenstein_sup`/`frozen_sup` with `'own'`). With `'region'` the second-order methods depend
  on the reference through the sign of the partner's tail; with `'own'` they do not.
* Adatoms in the single-defect methods: see "Downfolding" below. `liechtenstein_sup`,
  `frozen_sup` and `lambda_scan` always fold (`downfold=False` raises an error); for `rkky`,
  `downfold` chooses the vertex. The DFT methods keep the adatoms explicit.
* AFM reference: the kernel with signed vertices is -J; OpenJij flips the sign, so both
  references give J in the same convention.
* `reference='auto'` (Lieb's rule; E. H. Lieb, PRL 62, 1201 (1989)): adatoms on the same
  sublattice -> FM, on opposite sublattices -> AFM; an adatom group counts n_A - n_B (same sign ->
  FM, opposite -> AFM; n_A = n_B raises). For `liechtenstein`, `frozen` and the periodic mode it
  picks `DEVICE_FILES['FM']` or `['AFM']`, so the run is identical to the explicit one (same
  results name); the rule is printed and stored in `run_config.json` (`reference_rule`).
  Heteroatoms: give 'FM' or 'AFM'.
* `reference='both'` returns two **independent** runs (`ReferenceRuns`: `J_FM`, `J_AFM`).
  Combining them is left to the user. For a pair energy E = J' c + B c^2 (c = e_i.e_j):
  J_FM = J' + 2B, J_AFM = J' - 2B and (E_FM - E_AFM)/2 = J', so
  J' = (J_FM + J_AFM)/2 (bilinear, compare with total energies) and
  B_eff = (J_FM - J_AFM)/4 (non-Heisenberg part: biquadratic coupling plus the change of the
  reference state; the frozen methods separate the two).
* `longitudinal=True`: also P, the same integral with same-spin propagators (K_upup + K_dndn)/2,
  the longitudinal response of the exchange fields. P = J when G_up = G_dn (`rkky`).
  TB2J's Table 2 combines J and P into J' = 2J - P and B = c0 (P - J)/2; these are not the
  angular biquadratic constants (5 Dec 2026 report), so OpenJij reports P only.

## Downfolding: adatoms in the single-defect methods

An adatom A (H: one s orbital) binds to a carbon C of the ribbon. Partitioning (Lowdin, 1951) the
Hamiltonian of spin s into the carbon space C and the adatom space A gives, exactly, the carbon
Green's function of the full system with an energy-dependent self-energy on the carbons A binds to:

    G_CC^s(z) = [z S_CC - H_CC^s - Sigma_A^s(z)]^-1,
    Sigma_A^s(z) = (H_CA - z S_CA) (z S_AA - H_AA^s)^-1 (H_AC - z S_AC).

Nothing is lost: G_CC^s is the CC block of the full G^s. The spin dependence of the adatom (its own
splitting, H_AA^up != H_AA^dn) is now carried by Sigma_A^up - Sigma_A^dn on the carbons, which is
the exchange field the adatom adds to the carbons.

* `liechtenstein_sup` (and `frozen_sup`, `lambda_scan`) works with the dressed propagators
  G^s = [G0^-1 - Delta^s - Sigma_A^s]^-1 and rotates the whole local field of a region, so its vertex
  is the carbon splitting plus Sigma_A^up - Sigma_A^dn. Folding is exact here, which is why these
  methods always fold.
* `rkky` keeps only the pristine propagator G0, which has no adatom at all. It is second order in
  the effective exchange field V_i(z) seen by the carbons, J = Im sum_z p w Tr[V_i G0_ij V_j G0_ji]:
  - `downfold=True` (default): V_i = Delta_CC,i + Sigma_A^up(z) - Sigma_A^dn(z). For a single level
    eps_up/dn = eps +/- Delta_A/2 (Delta_A = H_AA^up - H_AA^dn) coupled by t,
    Sigma_A^up - Sigma_A^dn = |t|^2 Delta_A / ((z - eps)^2 - Delta_A^2/4)
    ~ |t|^2 Delta_A / (z - eps)^2 for |z - eps| >> Delta_A: the mean-field form of the
    Schrieffer-Wolff s-d coupling of the Anderson model, J_sd ~ |t|^2 Delta_A / (eps - E_F)^2, the
    vertex of the textbook RKKY model; here it is energy dependent and exact in t and Delta_A.
    This is the right vertex when the moment sits on the adatom (Anderson-like impurity).
  - `downfold=False`: V_i = Delta_CC,i, the splitting the DFT run put on the carbons; the adatom's
    own splitting is dropped (the adatom simply is not in G0). This is the right vertex when the
    moment sits on the carbons (H on graphene: the moment is the carbon zero mode, the H level is
    deep), and was the `rkky` of the code before 10 Dec.
  For H on GNRs the two agree within 0.5 % (H0-H1, n 3, `pz+dpi+dz2[5]`: 1.2531 vs 1.2476 meV,
  `vertex='block'`): the H orbital carries little of the moment (small Delta_A) and its
  hybridised levels lie far from E_F, so Sigma_A^up - Sigma_A^dn is small. For an Anderson-like adatom with the moment on its own orbital (SSH chain,
  `tests/Fermi_level_tests.ipynb`, section 12) only `downfold=True` follows `liechtenstein_sup`
  (-0.637 against -0.559 meV; `downfold=False`: -0.085 meV). The difference between the two is a
  direct measure of how much of the moment sits on the adatom.
* Heteroatoms (B, N substitutions) are part of the carbon lattice: nothing is folded and `downfold`
  changes nothing.

## Chemical potential of the reference: where the contour ends

All energies are in the **device frame**: the electrode Fermi level is 0. `prune_ham` shifts the
pruned pristine cell by `pristine_shift` (band alignment, e.g. `'vb'`), and every defect file is
shifted by `shift` to match the electrodes, so the **own Fermi level of a DFT file** sits at

    mu_f = shift - pristine_shift            (device frame)

(H0-H1, n 3, FM file: +0.0945 eV with `pz`, +0.0948 eV with `pz+dpi+sigma[3]`: a property of the
file, not of the basis). A periodic DFT file holds its own charge state: with gapped electrodes an
in-gap level of the file is filled only below mu_f, so a contour that ends at the electrode Fermi
level fills or empties it when mu_f != 0 (2B in the 7-AGNR: two empty minority levels of boron
filled, J of the wrong sign). `run_exchange(mu=...)` therefore ends the contour (energies E -> E + mu) at

| case | contour end | check |
|---|---|---|
| gapped electrodes (default `mu='auto'`) | mu_f of the file; superposition: mean of the two single-defect files | the two must agree within `mu_tol` (50 meV); mu_f inside the electrode gap |
| metallic electrodes (gap < `metal_gap`) | 0 (the electrodes fix E_F) | warning if abs(mu_f) > `mu_tol` (the periodic cell holds another charge state) |
| TranSiesta file at 0 V (`transiesta=None` detects it; banner in the report) | 0, its chemical potential | alignment residual abs(mu_f) < `mu_tol`; a bias is refused |
| `mu='electrode'` / `'file'` / a float | 0 / mu_f / the value | as above |

`rkky` (pristine G0) has no in-gap state, so it does not depend on mu inside the gap; the periodic
mode ends at the cell's own Fermi level.

**In-gap check** (gapped electrodes, `in_gap_check='error'` default: the run stops with the report;
`'warn'` goes on with a warning, `'off'` skips the count):
the number of bound levels of the reference between VBM + `edge_margin` and mu is counted per spin
exactly, without eigenvalues, by Sylvester's law of inertia:
N(E1, E2) = n_-(M(E1)) - n_-(M(E2)) + P, M(E) = E S - H_s - Sigma_L - Sigma_R [- U_s] (Hermitian part at
real E), P = poles of the lead self-energies (counted on a two-cell pristine chain) and of the folded
adatoms. It is compared with the DFT state: the levels of the file(s) below their own Fermi level
(fixed-spin-moment files: one per spin), from the same inertia on (H_s - E S) at Gamma. No reference
level may lie within `mu_margin` (default max(5 k_B T, 5 meV)) of mu. The report tells why a count
fails: wrong contour end (passes at mu_f or at 0) or a basis that misplaces the in-gap levels (H
adatoms: `pz` fails, `pz+dpi+sigma[3]` passes). Cost: one sparse LU per spin and energy (0.2 s for
`pz`, about 6 s for `pz+dpi+sigma[3]` on H0-H1, n 3, where pivoting needs the dense LDL^H) plus the
DFT count (about 3 s); the electrode bands about 5 s. The report is printed, stored in
`run.fermi` and in `run_config.json` (`chemical_potential`, `mu_eV`).

Tools: `oj_device.reference_chemical_potential(obj, method, ...)` (the same check on any built
device), `check_device_fermi_level(obj_or_run)` (levels of the file(s) between mu_f and mu) and
`oj_plot.plot_device_fermi_level(run_or_obj)` (DOS of the reference with the electrode bands, the
two Fermi levels, the caught window and the Gamma levels of the file(s)). `plot_dos` draws the same
lines. Tutorial 6.

## Local bases: `pz+dpi+dz2[R]`, `pz+dpi+sigma[R]`, `[opt]`

A flat ribbon is symmetric under z -> -z: the pi orbitals (pz, dxz, dyz) do not mix with the
plane-even ones (s, px, py, dz2, dxy, dx2-y2), so `pz+dpi` is exact for the pristine host. An
adatom makes its carbon sp3 (pyramidalization 14 deg for H, 2.7 deg on its neighbours): the
symmetry is broken locally. The local bases keep pz + dxz + dyz everywhere and add a local set on
the heavy atoms within R (in-plane) of each anchor. H adatoms on the 11-AGNR, n_dist 3, LKAG on
the two-defect DFT device, deviation from the full SZP basis (6000 orbitals):

| basis | local set | orbitals | \|J\| above SZP, H0-H0 FM / AFM | H0-H1 FM / AFM |
|---|---|---|---|---|
| `pz+dpi+dz2[5]` | dz2 | 1914 | 2.4 / 3.3 % | 3.1 / 2.8 % |
| `pz+dpi+sigma[3]` | 2s, 2px, 2py, dz2 | 1960 | 2.1 / 3.2 % | 0.3 / 0.6 % |
| `pz+dpi+sigma[opt]` | same, R = 3.84 Ang here | 2008 | 2.2 / 3.3 % | 0.3 / 0.6 % |

* J is converged in R from the third neighbour shell (2.84 Ang): R = 3, 3.84, 5 agree to 0.15 %,
  R = 2.6 is 0.3-0.6 % away. The H0-H0 residual (2-3 %; the AFM reference gains nothing over
  dz2) is the edge H atoms (their 2p orbitals couple to the edge pi system; kept within 15 Ang
  they bring every case to 0.14 % in the basis study), which no pruned basis keeps; dxy and
  dx2-y2 change nothing.
* `rkky` does not depend on the local set (equal to 5e-8): the sigma-pi blocks of the flat host
  are exactly 0, so G0 never connects a local orbital of one defect to the other. The local set matters where the propagator carries the defects
  (`liechtenstein`, `frozen`, the superposition methods).
* `[R]`: radius in Ang (default 5). `[opt]` / `[opt:tol]`: R per defect = the largest in-plane
  distance from the anchor of a heavy atom whose local pyramidalization (mean tilt of its bonds out
  of the plane of its three neighbours; 0 for sp2, 19.47 deg for sp3; `oj_device.pyramidalization`)
  exceeds tol degrees (default 0.5). The local measure ignores the long-wavelength bending of the
  ribbon: the displacement from a global plane exceeds 0.05 Ang up to 6.6 Ang from an H anchor and
  gave R = 6.6 Ang (2272 orbitals, 1.8x the time) for the same J. Single-defect methods take R from
  each single-defect file, the DFT methods from the two-defect file (periodic: minimum image along
  the ribbon). The radii are printed in the builder report ("Local set").
* Edge carbons (bonded to a passivating H, which the bases drop) never take s, px, py: without
  their H they would be sp2 dangling bonds at E_F. dz2 alone keeps the previous behavior.
* The electrodes carry pz + dxz + dyz; the band-edge alignment of the pristine cell is taken on
  that basis (same shift as before for every basis).


## Recommended defaults

`basis='pz+dpi+sigma[opt]'` (or `[3]`) for adatoms (`'pz+dpi+dz2[5]'` reproduces the previous results), `vertex='lp'`,
`region='disjoint'`, `region_weight='delta'`, `region_wmin=1e-3` (eV),
`downfold=True` for `rkky` with adatoms (default), `vertices='region'` (default), `N_imp=5`, `N_buffer=1`,
`sparsity_atol=1e-6`, `fsm_correction=True`, contour at the DFT temperature (checked),
`mu='auto'` with `in_gap_check='error'` (defaults; `'warn'` only to look at a basis that fails),
`reference='both'` for `liechtenstein` and `liechtenstein_sup`, `n_angles=8` for the frozen methods.

Cost: `longitudinal=True` adds about 10-25 % to an LKAG run (H0-H1, n = 3, 2 cores: `liechtenstein`
36 -> 44 s, `liechtenstein_sup` 52 -> 57 s) when zS - H - Sigma is complex symmetric (checked at run
time, `oj_device.SYMMETRY_RTOL`); otherwise G_ji is solved separately.
The frozen methods solve a dense system of size 2 n_r (n_r = orbitals of the rotated vertex) per
angle and energy: about 5-6 min per reference for H0-H1 with `pz+dpi+dz2[5]` on 2 cores with
`vertex='block'`, about 15 min with `'lp'` (the support adds the bond shell, n_r ~ 1.4x), so use
MPI (`mpirun`) for scans. The other methods solve the columns of the supports: +30-70 % with
`'lp'` (H0-H1, n 3, `pz+dpi+dz2[5]`, FM: 113 s against 61 s with `'block'`); `sum_rule_check=True`
adds the columns of S_i for both spins.

## Outputs

`folder/results_name/` (the default name ends in `_lp` for the default projection, `_atomic` for
`'atomic'`, nothing for `'block'`, and in `_downfold` when adatoms are folded): `ExchangeResult.npz`
(J, per-energy kernel, orbital and class contributions, P, vertex, supports, sum rule), `FrozenResult.npz` (frozen methods), `ExchangeViz.npz` (geometry, vertex
regions and, for every method with electrodes, the electrode atoms and orbitals in device indices:
`electrode_left_atoms`, `electrode_right_atoms`, `electrode_left_orbs`, `electrode_right_orbs`,
their orbital names, `electrode_semi`, `transport_axis`), `electrodes.npz` (the two semi-infinite
electrodes: geometry, orbitals and Hamiltonian/overlap matrices; `oj_device.load_electrodes(folder)`
returns them as sisl Hamiltonians with the indices, so the self-energies can be rebuilt),
`device.fdf`, `run_config.json` (every setting, J, P, timings, `vertex`, `surface_share`,
`chemical_potential`, `electrodes`), `dos.npz` (with `dos_energies`), `Static/` (build cache).
`oj_exchange.load_results(folder)` reads them back, also for runs made on a cluster.
`lambda_scan` writes one folder per lambda and `<tag>_lambda_scan.json`.

## References

* A. I. Liechtenstein, M. I. Katsnelson, V. P. Antropov, V. A. Gubanov, JMMM 67, 65 (1987) (LKAG).
* X. He, N. Helbig, M. J. Verstraete, E. Bousquet, Comput. Phys. Commun. 264, 107938 (2021) (TB2J).
* A. Szilva et al., Phys. Rev. Lett. 111, 127204 (2013) (bilinear and biquadratic terms).
* P. Lloyd, Proc. Phys. Soc. 90, 207 (1967) (Lloyd's formula, frozen-potential energy).
* M. I. Katsnelson, A. I. Lichtenstein, Phys. Rev. B 61, 8906 (2000) (sum rule of the rotation curvature).
* P.-O. Lowdin, J. Chem. Phys. 19, 1396 (1951) (partitioning: downfolding of the adatoms).
* N. Papior et al., Comput. Phys. Commun. 212, 8 (2017) (TranSIESTA contour); sisl (N. Papior).
* M. P. Lopez Sancho, J. M. Lopez Sancho, J. Rubio, J. Phys. F 15, 851 (1985) (electrode self-energies).
* E. H. Lieb, Phys. Rev. Lett. 62, 1201 (1989) (sublattice rule of the 'auto' reference).

## Periodic cell: coupling per cell

In the periodic mode J is the coupling of defect i to defect j **and all its periodic copies**,
J = sum_R J_ij(R). `cell_resolved=True` splits it:

```python
run = run_exchange("liechtenstein", periodic=True, basis="pz", n_dist=3, defect_i="H0", defect_j="H0",
                   inputs=INPUTS, cc_file=CC_FILE, vertex="atomic", region_wmin=0.03, cell_resolved=True)
oj_periodic.cell_table(run)       # R, anchor distance, J_ij(R), J_ii(R), J_jj(R); sum over R = J
```

* J_ij(R): defect i with the copy of defect j in cell R (R = 0: j as placed in the file cell).
* J_ii(R), J_jj(R), R != 0: each defect with its own copy (block-to-block). At R = 0 these entries
  hold the intra-region binding (1/2) sum_{a != b} J_ab over atom pairs of one region, **for
  comparison only** (e.g. with TB2J's atomistic couplings; exact for `vertex='atomic'`; with
  `'lp'` the pairs of atomic LP vertices): a region rotated rigidly does not feel it.
* The regions are first unfolded into one cluster around each defect (each atom takes the image
  closest to its anchor), so a region that crosses the cell boundary is handled exactly; the run
  checks the unfolding (gauge error) and that sum_R J_ij(R) equals J. Every projection ('lp' with
  the half bonds also through the cell boundary, 'block', 'atomic'), both references, MPI (the
  ranks share the energies). R runs over the n_k cells of the
  k grid (-4..4 for 9 k). Same quantities as TB2J's J_ab(R) summed over the regions
  (cell-resolved tests of 6 Dec; tutorial 3).

## Changes (December 2026)

* Five modules (plus the driver `openjij_run.py`) instead of thirteen library files; same J as the
  previous version to better than 1e-9 meV (`tests/`).
* AFM reference of the single-defect methods (`reference='AFM'|'auto'|'both'`) and the
  fixed-spin-moment correction of SIESTA Spin.Fix files.
* `reference='both'`: two independent runs, no automatic mean.
* New: `longitudinal=True` (same-spin kernel P); frozen-potential methods `frozen`, `frozen_sup`;
  adatom groups (`Adatom(index=(a, b))`, `detect_adatoms(group_cutoff=...)`), folded together;
  input files and `openjij_run.py`; `plot_frozen_energy`, `plot_J_vs_distance`.
* Periodic mode: `cell_resolved=True` (coupling per cell, self images, unfolded regions;
  `oj_periodic.cell_table`).
* `liechtenstein_sup`: one LU per spin and energy, only the needed column sets (about 1.9x faster).
* 7 Dec: basis `pz+dpi+sigma[R]` (2s, 2px, 2py, dz2 near the anchors), radius `[opt]` from the
  puckering (also for `pz+dpi+dz2`), `reference='auto'` for `liechtenstein`, `frozen` and the
  periodic mode; periodic local sets use minimum-image distances
  (`tests/Sigma_basis_tests.ipynb`).
* 8 Dec: `rkky` runs on the superposition system (same regions and vertices as `rkky_sup`, pristine
  G0, no adatom vertex term; the old `PristineTiled` "dressed vertex" was removed on 9 Dec);
  `vertices='region'` default for every single-defect method, `'own'` for all of them, with a printed
  vertex model and warnings; `reference` for `rkky`; `downfold=None` -> True for adatoms;
  `rkky_sup` `vertex_downfold='full'` warns; weak-coupling tests (`tests/Vertex_chain_tests.ipynb`);
  `docs/OpenJij_derivations.pdf`; tutorial 5 (toy model). The `rkky` values stored in
  `tests/OpenJij_tests.ipynb` (5 Dec) and `tests/Sigma_basis_tests.ipynb` (7 Dec) are those of the
  legacy dressed-vertex `rkky` with own vertices; `rkky_sup` and `liechtenstein_sup` are unchanged.
* `calculate_exchange_dyson` default prefactor -1/(2 pi) (as everywhere else; `run_exchange` always
  passed it, so no result changes). `read_contour` is public. `requirements.txt`, `.gitignore`.
* Removed: `rkky_nm` (nonmagnetic two-defect reference) and the old hydrogen-only names
  (`prepare_hydrogen_downfold`, `hydrogen_i/j`). TB2J is imported only when the bridge is used.
* 8 Dec (2): **Local Projection vertex**, `vertex='lp'` default for every method (also frozen,
  periodic and cell-resolved); `'full'` renamed `'block'`, `'onsite'` renamed `'atomic'`;
  surface-share diagnostic and warning; `sum_rule_check=True`; orbital-resolved arrays on the
  regions with exact atom-pair exchange (`atom_pair_J`); `project_vertices`. J changes by at most
  0.46 % with the default regions. `oj_plot`: style contexts (`set_style('paper'|'notebook'|'talk')`,
  journal widths with `figure`, `save_figure` with embedded fonts), atoms drawn in data units,
  colour-blind safe colours, the LP support shell, `plot_atom_pairs`, every plot accepts `ax=` and
  `title=`.
* 9 Dec: the contour ends at the chemical potential of the reference (`mu='auto'`: own Fermi level
  of the DFT file(s) with gapped electrodes, electrode E_F with metallic electrodes or a TranSiesta
  file at 0 V) for `liechtenstein`, `frozen`, `rkky`, `rkky_sup`, `liechtenstein_sup`,
  `frozen_sup`; exact in-gap count of the reference against the DFT state (`in_gap_check`);
  `DFTDevice(transiesta=None, pristine_shift=...)`; `check_device_fermi_level`,
  `plot_device_fermi_level`, Fermi lines in `plot_dos`; `PristineTiled` removed (the tiled host is
  the private base `_TiledHost` of `Superposition` and `SuperpositionDyson`). Builds cached
  before 9 Dec carry no Fermi data and fall back to mu = 0 with a note: they are rebuilt
  automatically (builder source changed). `mu='electrode'` reproduces the previous results
  (`tests/Fermi_level_tests.ipynb`).
* 10 Dec: `rkky_sup` removed (resonant spin-averaged reference for defects with an unpaired
  electron; the folded-split variant does not cure it for H on GNRs or heteroatoms;
  `vertex_downfold` went with it); `rkky` uses the folded split by default (adatom vertex
  Sigma_up - Sigma_dn; `split='explicit'` gives the previous `rkky`); `lambda_scan` as a function
  and as `run_exchange(method='lambda_scan')`, with `plot_lambda_scan` (weak-field scan of
  `liechtenstein_sup`, where second-order theory holds and where it breaks);
  `in_gap_check='error'` is the default; the electrodes (atoms, orbitals, Hamiltonians) are
  written with the results of every method with self-energies (`ExchangeViz.npz`,
  `electrodes.npz`, `run_config.json`; `oj_device.load_electrodes`). Tutorial 1 shows how to read them back
  and rebuild the self-energies (section 6b); `Python_scripts/calc_basis_Hadatoms.py` runs its small
  bases with `in_gap_check='warn'` and lists the count in its table.
* 10 Dec (2): **merge** of the Local Projection (8 Dec) with the changes of 9-10 Dec. J is unchanged:
  `vertex='block'` gives the numbers of 10 Dec, `vertex='lp'` those of the LP code of 8 Dec
  (`tests/Merge_LP_tests.ipynb`).
  - `rkky(split=...)` replaced by `rkky(downfold=True|False)`: True (default) = the former
    `split='folded'`, False = the former `split='explicit'` (carbon splitting only).
    `liechtenstein_sup`, `frozen_sup` and `lambda_scan` always fold: `downfold=False` raises.
    `calculate_exchange_dyson` has no `split` argument (the vertex follows the built system).
  - `vertex`: `'lp'` (default), `'block'`, `'atomic'`; the old names `'full'` and `'onsite'` are
    refused; `oj_device.onsite_vertex` renamed `atomic_vertex`.
  - `calculate_exchange` (the explicit kernel) computes LKAG only (`method='liechtenstein'`); the
    dense `rkky` path, `prepare_exchange_vertex` and `evaluate_exchange_vertex` were removed
    (`rkky` runs on the superposition system).
  - Removed (unused or dead): in `oj_device` `find_C_with_outofplane_adatom`, `trim_dz2`, `has_dz2`,
    `prepare_adatom_downfold`, `adatom_self_energy`, `effective_delta`, `test_downfold`,
    `check_adatom_supercell_blocks`, `from_legacy_heteroatom`, `defect_distance`, `describe`,
    `map_single_defect_vertex`, `Superposition.build`, `get_R0_block`, `select_retained_orbitals`,
    `_reindex`, `build_on_root`, `VERTEX_ALIASES`, `Device.H_nm` / `nm_tol` / `downfold_kwargs`, the
    folded `rkky_sup` reference (`nm_fold`); in `oj_exchange` `_onsite_vertices`,
    `INPUT_ONLY_KEYS` and the shims that named removed arguments (`vertex_downfold`, `region_rcut`,
    `rkky_nm`: now plain TypeErrors); in `oj_parallel` `save_downfold_data`, `load_downfold_data`,
    `_fingerprint_downfold`, `_check_metadata`, `_write_json`.
  - `oj_plot`: `plot_orbital_contributions(run, by='class'|'orbital', style='bar'|'heatmap', top,
    group_shells)` (replaces `plot_orbital_contributions_detailed`), `plot_atomic_contributions(run,
    component='average'|'i'|'j')`, `plot_vertices(quantity='diagonal'|'norm')` (`'onsite'` renamed),
    `plot_atoms(periodic_bonds=True)` draws the bonds across the cell boundary, `plot_contour(cmap=)`,
    one return convention (the figure first: one-panel plots `(fig, ax)` or `(fig, data)`, so
    `plot_setup`, `plot_pz_bands` and `plot_lambda_scan` now return `(fig, ax)`; plots with
    panels of their own return `fig`); one colour set (`PALETTE`, `SPIN_COLORS`, `FERMI_STYLE`) for
    every plot.
  - Tutorials 1-4 and 6 updated to the defaults (delivered without outputs). Tests:
    `tests/Fermi_level_tests.ipynb` (sections 12-14 rewritten for `downfold`) and
    `tests/Merge_LP_tests.ipynb`.
