#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u pml_across_pec_gic_simulation.py
python gic_postprocess.py pml_across_pec
python -u line_convergence_test.py
