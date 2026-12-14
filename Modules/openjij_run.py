#!/usr/bin/env python3
"""Run OpenJij calculations from an input file (fdf-like).

    python openjij_run.py ../Python_scripts/lkag_Hadatoms.in
    python openjij_run.py ../Python_scripts/lkag_Hadatoms.in n_dist=3 reference=AFM   # overrides
    python openjij_run.py ../Python_scripts/lkag_Hadatoms.in --dry-run                # list the runs
    mpirun -np 8 python openjij_run.py ../Python_scripts/lkag_Hadatoms.in              # contour on 8 ranks

Input keys: see oj_exchange.read_input and the run_exchange docstring.
"""
import sys

from oj_exchange import main

if __name__ == "__main__":
    main(sys.argv[1:])
