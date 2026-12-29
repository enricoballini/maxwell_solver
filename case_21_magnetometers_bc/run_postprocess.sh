#!/bin/bash
set -e
cd "$(dirname "$0")"

if [ -f ../venv/bin/activate ]; then source ../venv/bin/activate; fi
python -u compare.py
python -u figures.py
python -u postprocess.py
pvbatch=/usr/bin/pvbatch
if [ ! -x "$pvbatch" ]; then pvbatch="$HOME/Desktop/software/ParaView-6.2.1-MPI-Linux-Python3.12-x86_64/bin/pvbatch"; fi
"$pvbatch" --force-offscreen-rendering paraview_state.py
