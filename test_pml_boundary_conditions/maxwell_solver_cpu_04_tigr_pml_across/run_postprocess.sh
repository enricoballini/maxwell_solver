#!/bin/bash
clear

set -e
source "$HOME/Desktop/work/code/venv/bin/activate"

python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_04_tigr_pml_across/gic_postprocess.py" tigr_pml_across
