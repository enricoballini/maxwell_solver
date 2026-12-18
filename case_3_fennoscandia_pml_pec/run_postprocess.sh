#!/bin/bash
set -e
cd "$(dirname "$0")"

if [ -f "$HOME/Desktop/work/code/venv/bin/activate" ]; then source "$HOME/Desktop/work/code/venv/bin/activate"; fi
python -u postprocess.py
python -u ground_model_figure.py
"$HOME/Desktop/software/ParaView-6.2.1-MPI-Linux-Python3.12-x86_64/bin/pvbatch" --force-offscreen-rendering paraview_state.py
