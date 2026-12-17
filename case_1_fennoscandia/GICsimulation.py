import math
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdtd, time_stepping  # noqa: E402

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
progress_interval = 1000  # steps
snapshot_interval = 10_000  # steps
distancePML = 10


Amax = 100e3  # 100 kA
t0 = 5  #
FWHM = 10  #
sigma = FWHM / 4 / 2.355
dt = delT
t = np.arange(0, 100, dt) + dt / 2  # t_{n+1/2}, the times of J

g = Amax * np.exp(-((t - t0) ** 2) / (2 * sigma**2))


np.savez("results/source.npz", dt=dt, g=g[0:timeSteps])  # the part of g the solver uses


domain_x_length = 2_300_000  # m, between the PML layers
domain_y_length = 2_600_000  # m
domain_z_length = 300_000  # m
####save path
flag_plot = 1

# --------------------project_FDTD_3D-----------------------
pml_size = 10
extend_dimX = round(domain_x_length / delX) + 2 * pml_size
extend_dimY = round(domain_y_length / delX) + 2 * pml_size
extend_dimZ = round(domain_z_length / delX) + 2 * pml_size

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


def save_fields(simulation, iteration):
    np.savez(
        f"results/fields_{iteration:06d}.npz",
        step=iteration,
        **{
            name: fdtd.read_field(simulation, name)
            for name in ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
        },
    )


# FDTD
tic = time.time()
time_stepping.run_simulation(
    cell_size=delX,
    time_step=delT,
    vacuum_permeability=mu0,
    vacuum_permittivity=eps0,
    step_count=timeSteps,
    grid_shape=(extend_dimX, extend_dimY, extend_dimZ),
    domain_lengths=(domain_x_length, domain_y_length, domain_z_length),
    pml_layer_count=pml_size,
    alpha_max=0.08,
    first_ex_edge_with_pml_memory=1,
    pml_grading_order=3,
    pml_alpha_grading_order=1,
    pml_kappa_max=1,
    pml_sigma_max_factor=0.8,
    conductivity=(sigma_sx, sigma_sy, sigma_sz),
    relative_permittivity=(eps_infx, eps_infy, eps_infz),
    face_types={face: "pml" for face in fdtd.face_names},
    face_data={},
    before_magnetic_update_hook=time_stepping.make_progress_and_snapshot_hook(
        step_count=timeSteps,
        progress_interval=progress_interval,
        snapshot_interval=snapshot_interval,
        save_snapshot=save_fields,
    ),
    after_magnetic_update_hook=time_stepping.do_nothing_hook,
    add_sources_hook=time_stepping.make_box_current_hook(
        current_axis="x", box_indices=current_indices, current_series=g, cell_size=delX
    ),
)


print("Elapsed time is %f seconds." % (time.time() - tic))

fdtd.reset_gpu()


print("Done!")
