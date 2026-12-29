#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../../gprMax/.venv/bin/activate

python -u gprmax_pml_across_gic_simulation.py
python gic_postprocess.py gprmax_pml_across
python -u line_convergence_test.py
