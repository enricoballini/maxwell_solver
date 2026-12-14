#!/bin/bash
set -e

for solver in cpu_01_outlet cpu_02_tigr_pml_ends_mid_layers cpu_03_tigr_pml_free_end cpu_04_tigr_pml_across cpu_05_tigr_pml_ends_in_layers cpu_06_pml_across cpu_07_pml_across_pec cpu_08_gprmax_pml_across cpu_20_pml_alpha_sweep cpu_21_pml_segment_pec; do
    bash "$HOME/Desktop/work/code/maxwell_solver/test_pml_boundary_conditions/maxwell_solver_$solver/run.sh"
done
