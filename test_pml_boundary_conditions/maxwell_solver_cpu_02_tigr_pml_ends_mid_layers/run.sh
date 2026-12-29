#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u tigr_pml_ends_mid_layers_gic_simulation.py
python gic_postprocess.py tigr_pml_ends_mid_layers
python -u line_convergence_test.py
