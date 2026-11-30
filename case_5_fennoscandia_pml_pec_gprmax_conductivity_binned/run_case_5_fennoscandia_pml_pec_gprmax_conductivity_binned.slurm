#!/bin/bash
#SBATCH --job-name=run_case_5_fennoscandia_pml_pec_gprmax_conductivity_binned
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=output_run_case_5_fennoscandia_pml_pec_gprmax_conductivity_binned.txt

apptainer exec --nv "$HOME/container_gprmax.sif" bash "$HOME/work_1/maxwell_solver/case_5_fennoscandia_pml_pec_gprmax_conductivity_binned/run.sh"
