import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd  # noqa: E402

# Python translation of GICsimulation.m. Indices are 0-based: MATLAB index k -> k-1, range a:b -> a-1:b.


fdtd.reset_gpu()
os.chdir(os.path.dirname(os.path.abspath(__file__)))
# No plots here (the cluster has no graphics): the data go to results/ (made by run.sh), GICpostprocess.py plots them

###optimization parameters initialization
clight = 299792458
mu0 = 4 * np.pi * 1e-7
eps0 = 1 / clight**2 / mu0
unit = 10**3
delX = 10 * unit
delT = 0.99 * delX / (math.sqrt(3) * clight)
timeSteps = 300000
distancePML = 10


Amax = 100e3  # 100 kA
t0 = 5  #
FWHM = 10  #
sigma = FWHM / 4 / 2.355
dt = delT
t = np.arange(0, 100, dt) + dt / 2  # t_{n+1/2}, the times of J

g = Amax * np.exp(-((t - t0) ** 2) / (2 * sigma**2))


np.savez("results/source.npz", dt=dt, g=g[0:timeSteps])  # the part of g the solver uses


####save optimization parameters
constSim = SimpleNamespace()
constSim.delX = delX
constSim.delT = delT
constSim.timeSteps = timeSteps

constSim.Dim = [230, 260, 30]
####save path
flag_plot = 1

# --------------------project_FDTD_3D-----------------------
pml_size = 10
extend_dimX = constSim.Dim[0] + 2 * pml_size
extend_dimY = constSim.Dim[1] + 2 * pml_size
extend_dimZ = constSim.Dim[2] + 2 * pml_size

# # # #  Extend Dielectric profile for the CPML boundary condition

SimOri = np.round([extend_dimX / 2, extend_dimY / 2, extend_dimZ / 2])
eps_infx = np.ones((extend_dimX, extend_dimY, extend_dimZ))
sigma_sx = 0.0000 * np.ones((extend_dimX, extend_dimY, extend_dimZ))
eps_infy = eps_infx.copy()  # .copy(): MATLAB assignment copies the array
eps_infz = eps_infx.copy()
sigma_sy = sigma_sx.copy()
sigma_sz = sigma_sx.copy()
x1 = 107 + 1
x2 = 134 + 1
ind0 = 1
indxy = np.arange(ind0, 16 + 1)  # ind0:16
sigma_sx[ind0 - 1 : x1, :, indxy - 1] = 0.01586
sigma_sx[x2:, :, indxy - 1] = 0.001  # x2+1:end
sigma_sx[ind0 - 1 : x1, :, 17 - 1] = 0.01586 / 2
sigma_sx[x2:, :, 17 - 1] = 0.001 / 2

sigma_sy[ind0 - 1 : x1, :, indxy - 1] = 0.01586
sigma_sy[x2:, :, indxy - 1] = 0.001
sigma_sy[ind0 - 1 : x1, :, 17 - 1] = 0.01586 / 2
sigma_sy[x2:, :, 17 - 1] = 0.001 / 2

sigma_sz[ind0 - 1 : x1, :, indxy - 1] = 0.01586
sigma_sz[x2:, :, indxy - 1] = 0.001

fact = 1.1
for i in range(x1 + 1, x2 + 1):
    sigma_sx[i - 1, :, indxy - 1] = 0.01586 / fact
    sigma_sy[i - 1, :, indxy - 1] = 0.01586 / fact
    sigma_sx[i - 1, :, 17 - 1] = 0.01586 / fact / 2
    sigma_sy[i - 1, :, 17 - 1] = 0.01586 / fact / 2
    sigma_sz[i - 1, :, ind0 - 1 : 16] = 0.01586 / fact
    fact = fact * 1.1
# FDTD
simulation = fdtd.create_simulation()
fdtd.set_pml(simulation, pml_size, 0.08, first_ex_edge_with_pml_memory=1)
fdtd.set_grid(simulation, delX, delT, (extend_dimX, extend_dimY, extend_dimZ))
fdtd.set_conductivity(simulation, "x", sigma_sx)
fdtd.set_conductivity(simulation, "y", sigma_sy)
fdtd.set_conductivity(simulation, "z", sigma_sz)
fdtd.set_relative_permittivity(simulation, "x", eps_infx)
fdtd.set_relative_permittivity(simulation, "y", eps_infy)
fdtd.set_relative_permittivity(simulation, "z", eps_infz)
fdtd.prepare_time_stepping(simulation)
current_indices = [1, 249, 139, 139, 26, 26]
tic = time.time()
for i in range(0, timeSteps):
    fdtd.update_magnetic_field(simulation)
    fdtd.add_pml_correction_to_magnetic_field(simulation)
    fdtd.update_electric_field(simulation)
    fdtd.add_pml_correction_to_electric_field(simulation)
    fdtd.add_current_density(
        simulation,
        "x",
        current_indices[::2],
        np.full(
            np.subtract(current_indices[1::2], current_indices[::2]) + 1,
            g[i] / delX**2,  # A/m^2
        ),
    )

    if np.mod(i, 1000) == 0:
        print(f"step {i}/{timeSteps}, elapsed {time.time() - tic:.1f} s", flush=True)
        Ex = fdtd.read_field(simulation, "Ex")
        Ey = fdtd.read_field(simulation, "Ey")
        np.savez(
            f"results/fields_{i:06d}.npz", step=i, Ex=Ex[:, :, 16], Ey=Ey[:, :, 16]
        )


print("Elapsed time is %f seconds." % (time.time() - tic))

fdtd.delete_simulation(simulation)

fdtd.reset_gpu()


print("Done!")
