#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

compute_capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
nvcc=$(command -v nvcc || echo "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cu13/bin/nvcc")
echo "nvcc: $nvcc"
"$nvcc" \
    -gencode=arch=compute_${compute_capability},code=sm_${compute_capability} \
    -shared -std=c++11 -O2 -DNDEBUG \
    --compiler-options=-D_GNU_SOURCE,-fexceptions,-fPIC,-fno-omit-frame-pointer,-pthread,-fwrapv \
    -o libfdtd.so python_interface.cu
