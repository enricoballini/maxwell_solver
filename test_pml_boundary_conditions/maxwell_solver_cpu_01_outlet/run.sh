#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u outlet_gic_simulation.py
python gic_postprocess.py outlet
python -u line_convergence_test.py
