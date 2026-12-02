import os
import shutil
import subprocess
import sysconfig

compute_capability = (
    subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "--id=0"],
        text=True,
    )
    .strip()
    .replace(".", "")
)
# nvcc on PATH (system CUDA, HPC module, container), else the one from requirements.txt
nvcc = shutil.which("nvcc") or os.path.join(
    sysconfig.get_paths()["purelib"], "nvidia", "cu13", "bin", "nvcc"
)
print("nvcc:", nvcc, flush=True)
subprocess.run(
    [
        nvcc,
        f"-gencode=arch=compute_{compute_capability},code=sm_{compute_capability}",
        "-shared",
        "-std=c++11",
        "-O2",
        "-DNDEBUG",
        "--compiler-options=-D_GNU_SOURCE,-fexceptions,-fPIC,-fno-omit-frame-pointer,-pthread,-fwrapv",
        "-o",
        "libfdtd.so",
        "python_interface.cu",
    ],
    check=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
)
