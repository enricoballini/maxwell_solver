#!/bin/bash
clear

set -e
source "$HOME/Desktop/work/code/venv/bin/activate"

python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_05_tigr_pml_ends_in_layers/tigr_pml_ends_in_layers_gic_simulation.py"
python "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_05_tigr_pml_ends_in_layers/gic_postprocess.py" tigr_pml_ends_in_layers
python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_05_tigr_pml_ends_in_layers/line_convergence_test.py"
