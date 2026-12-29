#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f ../../gprMax/.venv/bin/activate ]; then source ../../gprMax/.venv/bin/activate; fi
# nvcc on PATH (container), otherwise the one pip installed in the workspace venv; PyCUDA compiles the kernels at run time
command -v nvcc > /dev/null || export PATH="$PATH:$(echo "$PWD"/../venv/lib/python*/site-packages/nvidia/cu13/bin)"
mkdir -p results
python -u main.py 2>&1 | tee results/log.txt
