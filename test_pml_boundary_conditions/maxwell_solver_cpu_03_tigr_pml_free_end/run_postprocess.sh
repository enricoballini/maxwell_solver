#!/bin/bash
clear

set -e
source "$HOME/Desktop/work/code/venv/bin/activate"

python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_03_tigr_pml_free_end/gic_postprocess.py" tigr_pml_free_end
