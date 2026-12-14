#!/bin/bash
clear

set -e
source "$HOME/Desktop/work/code/venv/bin/activate"

python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_02_tigr_pml_ends_mid_layers/tigr_pml_ends_mid_layers_gic_simulation.py"
python "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_02_tigr_pml_ends_mid_layers/gic_postprocess.py" tigr_pml_ends_mid_layers
python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_02_tigr_pml_ends_mid_layers/line_convergence_test.py"
