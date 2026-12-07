# OpenJij

Exchange interactions between magnetic defects (adatoms and heteroatoms) in graphene
nanostructures, such as graphene nanoribbons, from SIESTA/TranSIESTA Hamiltonians read with
[sisl](https://github.com/zerothi/sisl). Open boundary conditions (semi-infinite electrodes)
or a periodic cell; Green's functions on the TranSIESTA complex contour.

| method | reference (propagator) | vertices | builder |
|---|---|---|---|
| `rkky` | pristine ribbon, G0 | own Delta of each single-defect run | `PristineTiled` |
| `rkky_sup` | superposition of two single-defect runs, spin-averaged G | region Delta | `SuperpositionDyson` |
| `liechtenstein_sup` (`lkag_sup`) | same superposition, G_up and G_dn (LKAG) | region Delta | `SuperpositionDyson` |
| `liechtenstein` (`lkag`) | two-defect DFT device (FM or AFM file), LKAG | Delta of the device | `DFTDevice` |
| `liechtenstein`, `periodic=True` | periodic two-defect DFT cell, k points | Delta of the cell | `PeriodicDFT` |
| `frozen` / `frozen_sup` | as `liechtenstein` / `liechtenstein_sup` | rotation of region i or j | `DFTDevice` / `SuperpositionDyson` |

The LKAG methods compute J from the magnetic force theorem (Liechtenstein et al., JMMM 67, 65
(1987)). The frozen methods compute the energy curve of a finite rotation E(phi) with the same
reference (Lloyd's formula), which gives the bilinear J' and the biquadratic B of the pair.

## Code structure

| module | contents |
|---|---|
| `oj_device.py` | 1. Hamiltonians and bases, defect specifications (adatoms, single or groups; heteroatoms, single or clusters), vertex regions, electrodes, adatom downfolding, builders, DOS of the device |
| `oj_exchange.py` | 2. contour, kernels (`calculate_exchange`, `calculate_exchange_dyson`), frozen-potential energy (`calculate_frozen_energy`, `calculate_frozen_energy_dyson`), workflow `run_exchange`, input files (`read_input`, `run_input`) |
| `oj_parallel.py` | 3. MPI helpers, electrode self-energy files (TBTGF), lead cache, build cache |
| `oj_periodic.py` | 4. periodic LKAG and the TB2J bridge |
| `oj_plot.py` | 5. plots of setups, vertices, kernels, DOS, J against distance, frozen energy curves |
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
| `tutorials/4_frozen_energy.ipynb` | frozen-potential curves of both references, harmonics, `frozen_sup` | 19 min |

The tutorials read the repository's `DFT_Files/H_adatom` and `ComplexContour` folders and write to
`tutorials/results/`. The checks of the restructured code are in `tests/OpenJij_tests.ipynb`
(set `RUN = False` there to read the stored results instead of recomputing).

## Conventions

* J = (E_FM - E_AFM)/2, J < 0 ferromagnetic; J = 1000 Im sum_z p w K(z) meV with p = -1/(2 pi).
* Delta = H_up - H_dn of each region (the whole region block; `vertex='onsite'` keeps the
  atomic blocks only, as TB2J).
* AFM reference: the kernel with signed vertices is -J; OpenJij flips the sign, so both
  references give J in the same convention.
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

## Recommended defaults

`basis='pz+dpi+dz2[5]'`, `region='disjoint'`, `region_weight='delta'`, `region_wmin=1e-3` (eV),
`downfold=True` for the single-defect methods, `vertices='region'`, `N_imp=5`, `N_buffer=1`,
`sparsity_atol=1e-6`, `fsm_correction=True`, contour at the DFT temperature (checked),
`reference='both'` for `liechtenstein` and `liechtenstein_sup`, `n_angles=8` for the frozen methods.

Cost: `longitudinal=True` adds about 10-25 % to an LKAG run (H0-H1, n = 3, 2 cores: `liechtenstein`
36 -> 44 s, `liechtenstein_sup` 52 -> 57 s) when zS - H - Sigma is complex symmetric (checked at run
time, `oj_device.SYMMETRY_RTOL`); otherwise G_ji is solved separately.
The frozen methods solve a dense system of size 2 n_r (n_r = orbitals of the rotated region) per
angle and energy: about 5-6 min per reference for H0-H1 with
`pz+dpi+dz2[5]` on 2 cores, so use MPI (`mpirun`) for scans.

## Outputs

`folder/results_name/`: `ExchangeResult.npz` (J, per-energy kernel, orbital and class
contributions, P), `FrozenResult.npz` (frozen methods), `ExchangeViz.npz` (geometry and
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
                   inputs=INPUTS, cc_file=CC_FILE, vertex="onsite", region_wmin=0.03, cell_resolved=True)
oj_periodic.cell_table(run)       # R, anchor distance, J_ij(R), J_ii(R), J_jj(R); sum over R = J
```

* J_ij(R): defect i with the copy of defect j in cell R (R = 0: j as placed in the file cell).
* J_ii(R), J_jj(R), R != 0: each defect with its own copy (block-to-block). At R = 0 these entries
  hold the intra-region binding (1/2) sum_{a != b} J_ab over atom pairs of one region, **for
  comparison only** (e.g. with TB2J's atomistic couplings; exact for `vertex='onsite'`): a region
  rotated rigidly does not feel it.
* The regions are first unfolded into one cluster around each defect (each atom takes the image
  closest to its anchor), so a region that crosses the cell boundary is handled exactly; the run
  checks the unfolding (gauge error) and that sum_R J_ij(R) equals J. Both vertices ('full',
  'onsite'), both references, MPI (the ranks share the energies). R runs over the n_k cells of the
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
* `calculate_exchange_dyson` default prefactor -1/(2 pi) (as everywhere else; `run_exchange` always
  passed it, so no result changes). `read_contour` is public. `requirements.txt`, `.gitignore`.
* Removed: `rkky_nm` (nonmagnetic two-defect reference) and the old hydrogen-only names
  (`prepare_hydrogen_downfold`, `hydrogen_i/j`). TB2J is imported only when the bridge is used.
