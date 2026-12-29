#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u tigr_pml_free_end_gic_simulation.py
python gic_postprocess.py tigr_pml_free_end
python -u line_convergence_test.py
