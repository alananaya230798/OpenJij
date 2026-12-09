# OpenJij

Exchange interactions between magnetic defects (adatoms and heteroatoms) in graphene
nanostructures, such as graphene nanoribbons, from SIESTA/TranSIESTA Hamiltonians read with
[sisl](https://github.com/zerothi/sisl). Open boundary conditions (semi-infinite electrodes)
or a periodic cell; Green's functions on the TranSIESTA complex contour.

| method | reference (propagator) | vertices (default `region`, or `own`) | builder |
|---|---|---|---|
| `rkky` | pristine ribbon, G0 | carbon Delta of the superposed pair; no adatom term | `SuperpositionDyson` |
| `rkky_sup` | superposition of two single-defect runs, spin-averaged G_V | + linear adatom term | `SuperpositionDyson` |
| `liechtenstein_sup` (`lkag_sup`) | same superposition, G_up and G_dn (LKAG) | + Sigma_up - Sigma_dn of the adatom | `SuperpositionDyson` |
| `liechtenstein` (`lkag`) | two-defect DFT device (FM or AFM file), LKAG | Delta of the device | `DFTDevice` |
| `liechtenstein`, `periodic=True` | periodic two-defect DFT cell, k points | Delta of the cell | `PeriodicDFT` |
| `frozen` / `frozen_sup` | as `liechtenstein` / `liechtenstein_sup` | rotation of region i or j | `DFTDevice` / `SuperpositionDyson` |

The LKAG methods compute J from the magnetic force theorem (Liechtenstein et al., JMMM 67, 65
(1987)). The three single-defect methods are successive approximations of one assembled pair
model: `liechtenstein_sup` is exact in the spin splitting (small angles, frozen fields);
`rkky_sup` is its weak-field limit (second order around the spin-averaged superposition);
`rkky` drops the chemical scattering as well. Derivations, with the downfolded adatom vertices:
`docs/OpenJij_derivations.pdf`. For H adatoms the moment is a zero mode close to E_F, so the
second-order methods are not controlled at short distance: trust the LKAG methods
(`tutorials/2_defect_methods.ipynb`, `tutorials/5_toy_model_anderson_rkky_lkag.ipynb`). The frozen methods compute the energy curve of a finite rotation E(phi) with the same
reference (Lloyd's formula), which gives the bilinear J' and the biquadratic B of the pair.

## Code structure

| module | contents |
|---|---|
| `oj_device.py` | 1. Hamiltonians and bases, defect specifications (adatoms, single or groups; heteroatoms, single or clusters), vertex regions, electrodes, adatom downfolding, builders, DOS of the device |
| `oj_exchange.py` | 2. contour, kernels (`calculate_exchange`, `calculate_exchange_dyson`), frozen-potential energy (`calculate_frozen_energy`, `calculate_frozen_energy_dyson`), workflow `run_exchange`, input files (`read_input`, `run_input`) |
| `oj_parallel.py` | 3. MPI helpers, electrode self-energy files (TBTGF), lead cache, build cache |
| `oj_periodic.py` | 4. periodic LKAG and the TB2J bridge |
| `oj_plot.py` | 5. figures (publication style contexts): setups, vertices and LP supports, kernels, orbital / atom / atom-pair contributions, DOS, J against distance, frozen energy curves |
| `openjij_run.py` | command-line driver: `python openjij_run.py input.in` |
| `examples/` | input files (`lkag_H0H1.in`, `defects_sup.in`, `frozen.in`, `periodic.in`) and the cluster scripts |
| `tutorials/` | 1 LKAG, 2 single-defect methods, 3 benchmark with TB2J, 4 frozen-potential energy |
| `tests/` | `OpenJij_tests.ipynb`: equivalence with the previous version and checks of the new features |

## Installation

Python >= 3.9 with numpy, scipy, sisl (tested 0.20), matplotlib (`requirements.txt`). Optional: mpi4py (parallel
contour), TB2J + HamiltonIO + ase (benchmark, `pip install TB2J`). No installation step: put
the folder on the Python path.

```python
import sys; sys.path.insert(0, "/path/to/OpenJij")
from oj_exchange import run_exchange
```

## Quick start

**In a notebook, one call per pair** (each step can also be run separately, see the tutorials):

```python
INPUTS = dict(system_name="GNR",
              PRISTINE_FILE="DFT_Files/H_adatom/Elec/Elec/siesta/siesta.fdf",
              DEFECT_FILES={"H0": "DFT_Files/H_adatom/GNR_H0/siesta/siesta.fdf",
                            "H1": "DFT_Files/H_adatom/GNR_H1/siesta/siesta.fdf"},
              DEVICE_FILES={"FM": "DFT_Files/H_adatom/J_{defect_i}/n{n_dist}/{defect_j}/FM/siesta_FM.fdf",
                            "AFM": "DFT_Files/H_adatom/J_{defect_i}/n{n_dist}/{defect_j}/AFM/siesta_AFM.fdf"})
run = run_exchange("liechtenstein_sup", basis="pz+dpi+dz2[5]", n_dist=3, defect_i="H0", defect_j="H1",
                   inputs=INPUTS, cc_file="ComplexContour/CC_40eV.TSCCEQ-Elec", downfold=True,
                   reference="both")
print(run.J_FM, run.J_AFM)
```

**From an input file** (fdf-like; lists in `method`, `pairs`, `n_dist` are scanned):

```
python openjij_run.py examples/defects_sup.in
python openjij_run.py examples/lkag_H0H1.in reference=AFM longitudinal=true   # overrides
mpirun -np 16 python openjij_run.py examples/frozen.in                         # MPI
```

Every key of an input file is a keyword of `run_exchange` (case-insensitive), plus
`system_name`, `pristine_file`, the blocks `defect_files` / `device_files`, and `pairs`.
Relative paths are taken from the folder of the input file.

## Tutorials

| notebook | what it shows | time (2 cores) |
|---|---|---|
| `tutorials/1_LKAG.ipynb` | two-defect DFT device step by step (contour, electrodes, device, kernel), `run_exchange` with both references, results folder, input file | 3 min |
| `tutorials/2_defect_methods.ipynb` | `rkky`, `rkky_sup`, `liechtenstein_sup` from single-defect runs; references and their DOS; a distance scan | 15 min |
| `tutorials/3_benchmark_tb2j.ipynb` | periodic LKAG and TB2J on the same Hamiltonian | 7 min |
| `tutorials/4_frozen_energy.ipynb` | frozen-potential curves of both references, harmonics, the sum rule K_i = J + K_iR, `lp` vs `block`, `frozen_sup`, a paper figure | 40 min |
| `tutorials/5_toy_model_anderson_rkky_lkag.ipynb` | pedagogical: two Anderson impurities on a chain; Lloyd energies, LKAG, explicit and folded splits, where RKKY breaks down, λ → 0; reading list | 1 min |

The tutorials read the repository's `DFT_Files/H_adatom` and `ComplexContour` folders and write to
`tutorials/results/`. The checks of the restructured code are in `tests/OpenJij_tests.ipynb`
(set `RUN = False` there to read the stored results instead of recomputing); the single-defect
methods as one chain of approximations (weak-coupling limit, vertex models, downfolding identities)
in `tests/Vertex_chain_tests.ipynb`; the vertex projections (Local Projection study and the code)
in `tests/LP_vertex_tests.ipynb` and `tests/Vertex_projection_tests.ipynb`.

## Conventions

* J = (E_FM - E_AFM)/2, J < 0 ferromagnetic; J = 1000 Im sum_z p w K(z) meV with p = -1/(2 pi).
* Vertex projection (`vertex`, every method; 8 Dec 2026): which matrix elements of the exchange
  field X = H_up - H_dn belong to region i.
  - `'lp'` (default) Local Projection (Martinez-Carracedo et al., arXiv:2309.02558, eqs. 13 and 97):
    V_i = P_i X P_i + 1/2 (P_i X Q_i + Q_i X P_i) = (P_i X + X P_i)/2, the region block plus half of
    every bond that crosses the region surface (Mulliken rule). The partition is complete
    (V_i + V_j + V_rest = X: a global rotation costs nothing) and additive (the LP of a region is the
    sum of the atomic LPs of its atoms, so J_ij = sum_{a in i, b in j} J_ab exactly). The vertex
    lives on its support (region + one bond shell); the supports of i and j share the half i-j
    bonds, the regions themselves stay disjoint.
  - `'block'` (called `'full'` before 8 Dec 2026): P_i X P_i only; bonds crossing a surface rotate
    with no region. Within 0.5 % of `'lp'` with the default regions (`tests/LP_vertex_tests.ipynb`).
  - `'atomic'` (`'onsite'` before): atomic on-site blocks, as TB2J; drops the C-H bond field of an
    adatom (J -13 to -28 %, sum rule broken by 70-2500 % for H adatoms), warns for adatoms.
  The old names are accepted. Every run prints the share of the region field on the bonds crossing
  the surfaces (`config['surface_share']`) and warns above 10 % (then J depends on where the
  regions end).
* Global-rotation sum rule (`sum_rule_check=True`; liechtenstein, liechtenstein_sup, rkky_sup,
  rkky): K_i (curvature of rotating region i alone, the `J_onsite` of the frozen methods),
  K_ij (= J) and K_iR (coupling of i to the rest) in `run.result.sum_rule`;
  violation = K_i - K_ij - K_iR = the part of X that the projection assigns to no region
  (0 for `'lp'`, machine precision).
* Orbital-resolved arrays (`J_orb_meV`, class kernels): with `'lp'` on the **regions**, the exchange
  of the orbital LP vertices, so their atom blocks are the atom-pair J_ab of the atomic LPs
  (`oj_exchange.atom_pair_J(run)`, `oj_plot.plot_atom_pairs`); with `'block'`/`'atomic'` on the
  vertex orbitals, split by the propagator indices (also sums to J).
* Vertex model (single-defect methods, `vertices`): `'region'` (default) rotates everything inside
  each disjoint region, the partner's tail included (the LKAG local-moment rotation and the
  definition of the two-defect DFT device); `'own'` rotates each defect's own single-defect field
  (independent insertions, the textbook RKKY vertex). Each run prints the model and warns when it is
  not the most physical one for the method (`rkky`/`rkky_sup` with `'region'`,
  `liechtenstein_sup`/`frozen_sup` with `'own'`). With `'region'` the second-order methods depend
  on the reference through the sign of the partner's tail; with `'own'` they do not.
* Adatoms (explicit split): the spin-averaged adatom Hamiltonian is chemistry, its splitting is
  magnetism; both are folded exactly onto the carbons (`downfold=True`, default for adatoms in the
  single-defect methods): G_V carries Sigma_A[H_avg], G_s carries Sigma_A^s; the vertex carries
  Sigma_up - Sigma_dn (`liechtenstein_sup`, exact), its first-order part (`rkky_sup`,
  `vertex_downfold='linear'`, exact at second order; `'full'` warns) or nothing (`rkky`: G0 does
  not couple the adatom).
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
  the longitudinal response of the exchange fields. P = J when G_up = G_dn (`rkky`, `rkky_sup`).
  TB2J's Table 2 combines J and P into J' = 2J - P and B = c0 (P - J)/2; these are not the
  angular biquadratic constants (5 Dec 2026 report), so OpenJij reports P only.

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

`basis='pz+dpi+sigma[opt]'` (or `[3]`) for adatoms (`'pz+dpi+dz2[5]'` reproduces the previous results), `vertex='lp'`, `region='disjoint'`, `region_weight='delta'`, `region_wmin=1e-3` (eV),
`downfold=True` for adatoms in the single-defect methods (default), `vertices='region'` (default), `N_imp=5`, `N_buffer=1`,
`sparsity_atol=1e-6`, `fsm_correction=True`, contour at the DFT temperature (checked),
`reference='both'` for `liechtenstein` and `liechtenstein_sup`, `n_angles=8` for the frozen methods.

Cost: `longitudinal=True` adds about 10-25 % to an LKAG run (H0-H1, n = 3, 2 cores: `liechtenstein`
36 -> 44 s, `liechtenstein_sup` 52 -> 57 s) when zS - H - Sigma is complex symmetric (checked at run
time, `oj_device.SYMMETRY_RTOL`); otherwise G_ji is solved separately.
The frozen methods solve a dense system of size 2 n_r (n_r = orbitals of the rotated vertex) per
angle and energy: about 5-6 min per reference for H0-H1 with `pz+dpi+dz2[5]` on 2 cores with
`vertex='block'`, about 15 min with `'lp'` (the support adds the bond shell, n_r ~ 1.4x), so use
MPI (`mpirun`) for scans. The other methods solve the columns of the supports: +30-70 % with
`'lp'`; `sum_rule_check=True` adds the columns of S_i for both spins.

## Outputs

`folder/results_name/` (the name ends in `_lp` for the default projection, `_atomic` for
`'atomic'`, nothing for `'block'`, as before 8 Dec 2026): `ExchangeResult.npz` (J, per-energy
kernel, orbital and class contributions, P, vertex, supports, sum rule), `FrozenResult.npz`
(frozen methods), `ExchangeViz.npz` (geometry and
regions for the plots), `device.fdf`, `run_config.json` (every setting, J, P, timings),
`dos.npz` (with `dos_energies`), `Static/` (build cache). `oj_exchange.load_results(folder)`
reads them back, also for runs made on a cluster.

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
  (`tests/Cell_resolved_tests.ipynb`).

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
  G0, no adatom vertex term; the old `PristineTiled` "dressed vertex" is legacy and warns);
  `vertices='region'` default for every single-defect method, `'own'` for all of them, with a printed
  vertex model and warnings; `reference` for `rkky`; `downfold=None` -> True for adatoms;
  `rkky_sup` `vertex_downfold='full'` warns; weak-coupling tests (`tests/Vertex_chain_tests.ipynb`);
  `docs/OpenJij_derivations.pdf`; tutorial 5 (toy model). The `rkky` values stored in
  `tests/OpenJij_tests.ipynb` (5 Dec) and `tests/Sigma_basis_tests.ipynb` (7 Dec) are those of the
  legacy dressed-vertex `rkky` with own vertices; `rkky_sup` and `liechtenstein_sup` are unchanged.
* `calculate_exchange_dyson` default prefactor -1/(2 pi) (as everywhere else; `run_exchange` always
  passed it, so no result changes). `read_contour` is public. `requirements.txt`, `.gitignore`.
* 8 Dec (2): **Local Projection vertex**, `vertex='lp'` default for every method (also frozen,
  periodic and cell-resolved); `'full'` renamed `'block'`, `'onsite'` renamed `'atomic'` (old names
  accepted); surface-share diagnostic and warning; `sum_rule_check=True`; orbital-resolved arrays on
  the regions with exact atom-pair exchange (`atom_pair_J`); `project_vertices` (apply a projection
  to a built Device / DysonSystem). J changes by at most 0.46 % with the default regions
  (`tests/LP_vertex_tests.ipynb`, the study; `tests/Vertex_projection_tests.ipynb`, the code).
  `oj_plot`: style contexts (`set_style('paper'|'notebook'|'talk')`, journal widths with `figure`,
  `save_figure` with embedded fonts), atoms drawn in data units, colour-blind safe colours, the LP
  support shell, `plot_atom_pairs`, every plot accepts `ax=` and `title=`. Tutorial 4 updated.
  The executed outputs of tutorials 1-3 and 5 and of `tests/OpenJij_tests.ipynb` predate the LP
  default (block vertices); `Vertex_chain_tests`, `Sigma_basis_tests` and `LP_vertex_tests` pin
  `vertex='block'` so their cached results stay valid.
* Removed: `rkky_nm` (nonmagnetic two-defect reference) and the old hydrogen-only names
  (`prepare_hydrogen_downfold`, `hydrogen_i/j`). TB2J is imported only when the bridge is used.
