#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../../gprMax/.venv/bin/activate

python -u gic_postprocess.py gprmax_pml_across
