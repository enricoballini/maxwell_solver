#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u gic_postprocess.py pml_across
python -u line_ramp_exact.py
