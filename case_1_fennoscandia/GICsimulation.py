import math
import os
import sys
import time
from types import SimpleNamespace

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd  # noqa: E402

# Python translation of GICsimulation.m. Indices are 0-based: MATLAB index k -> k-1, range a:b -> a-1:b.


fdtd.reset_gpu()
os.chdir(os.path.dirname(os.path.abspath(__file__)))
# No plots here (the cluster has no graphics): the data go to results/ (made by run.sh), GICpostprocess.py turns them into ParaView files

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
with h5py.File("data/250x280gem.h5") as soil_file:
    assert (soil_file.attrs["dx_dy_dz"] == delX).all()
    soil_labels = soil_file["data"][:]
# columns of the gprMax materials file: #material: eps_r sigma mu_r sigma_m ID
conductivity_by_label = np.loadtxt(
    "data/cond_250x280_materials.txt", usecols=2, comments=None
)
ground_conductivity = conductivity_by_label[soil_labels]
ground_layers = soil_labels.shape[2]
sigma_sx[:, :, :ground_layers] = ground_conductivity
sigma_sy[:, :, :ground_layers] = ground_conductivity
sigma_sz[:, :, :ground_layers] = ground_conductivity
sigma_sx[:, :, ground_layers] = ground_conductivity[:, :, -1] / 2
sigma_sy[:, :, ground_layers] = ground_conductivity[:, :, -1] / 2
current_indices = [1, 249, 139, 139, 26, 26]
np.savez(
    "results/setup.npz",
    delX=delX,
    delT=delT,
    pml_size=pml_size,
    surface_index=ground_layers,
    current_indices=current_indices,
)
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
    if np.mod(i, 10000) == 0:
        np.savez(
            f"results/fields_{i:06d}.npz",
            step=i,
            **{
                name: fdtd.read_field(simulation, name)
                for name in ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
            },
        )


print("Elapsed time is %f seconds." % (time.time() - tic))

fdtd.delete_simulation(simulation)

fdtd.reset_gpu()


print("Done!")
