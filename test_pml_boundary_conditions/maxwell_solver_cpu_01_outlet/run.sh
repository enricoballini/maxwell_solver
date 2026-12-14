#!/bin/bash
clear

set -e
source "$HOME/Desktop/work/code/venv/bin/activate"

python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_01_outlet/outlet_gic_simulation.py"
python "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_01_outlet/gic_postprocess.py" outlet
python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_01_outlet/line_convergence_test.py"
