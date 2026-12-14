#!/bin/bash
clear

set -e
source "$HOME/Desktop/work/code/gprMax/.venv/bin/activate"

python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_08_gprmax_pml_across/gprmax_pml_across_gic_simulation.py"
python "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_08_gprmax_pml_across/gic_postprocess.py" gprmax_pml_across
python -u "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_cpu_08_gprmax_pml_across/line_convergence_test.py"
