import json
import os
from pdb import set_trace as st

import h5py
import numpy as np

import gprMax
from gprMax.updates.cuda_updates import CUDAUpdates

# gprMax version of case_4_fennoscandia_pml_pec_conductivity_binned: same grid and array indices, time step,
# conductivity on every E edge, line current, PML grading, PEC on all faces and snapshot files. Not the same: the PML
# recursion is gprMax's (HORIPML, not CPML), and it also acts on Ey at j = 0 and Ez at k = 0, which the kernels of
# case_4 skip.
# gprMax runs the time loop itself: save_output is called at every step and saves the same files as the other cases.

# problem setup and data: ---------------------------------------------------

speed_of_light = 299792458  # m/s
vacuum_permeability = 4 * np.pi * 1e-7  # H/m
vacuum_permittivity = 1 / speed_of_light**2 / vacuum_permeability  # F/m

# grid
cell_size = 10e3  # m
domain_x_length = 2_300_000  # m, between the PML layers
domain_y_length = 2_600_000  # m
domain_z_length = 300_000  # m
time_step = 0.99 * cell_size / (np.sqrt(3) * speed_of_light)  # s
step_count = 300_000

# PML, graded like case_4: sigma cubic, alpha linear
pml_size = 10  # cells on every side
pml_alpha_max = 1e-8
pml_grading_order = 3
pml_kappa_max = 1
pml_sigma_max_factor = 0.8
# E and H array sizes
grid_shape = tuple(
    round(length / cell_size) + 2 * pml_size
    for length in (domain_x_length, domain_y_length, domain_z_length)
)
domain_cells = tuple(node_count - 1 for node_count in grid_shape)

# line current
# i0, i1, j0, j1, k0, k1 of the Ex edges with the current
current_indices = [0, grid_shape[0] - 2, 139, 139, 26, 26]

# ground
soil_labels_file = "data/250x280gem.h5"
soil_materials_file = "data/cond_250x280_materials.txt"

# output
steps_between_output_saves = 10_000  # steps


def create_ground_conductivity() -> np.ndarray:
    """Conductivity (S/m) of the ground nodes: (nodes along x, along y, ground layers)."""
    with h5py.File(soil_labels_file) as soil_file:
        assert (soil_file.attrs["dx_dy_dz"] == cell_size).all()
        soil_labels = soil_file["data"][:]
    # columns of the gprMax materials file: #material: eps_r sigma mu_r sigma_m ID
    conductivity_by_label = np.loadtxt(soil_materials_file, usecols=2, comments=None)
    return conductivity_by_label[soil_labels]


def create_full_grid_conductivity(
    ground_conductivity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """sigma_horizontal (x and y edges), sigma_vertical (z edges) in S/m on the whole grid.

    Zero above the ground; the horizontal edges on the surface plane get half of the top layer.
    """
    ground_layer_count = ground_conductivity.shape[2]
    sigma_vertical = np.zeros(grid_shape)
    sigma_vertical[:, :, :ground_layer_count] = ground_conductivity
    sigma_horizontal = sigma_vertical.copy()
    sigma_horizontal[:, :, ground_layer_count] = ground_conductivity[:, :, -1] / 2
    return sigma_horizontal, sigma_vertical


# source current
def line_current(time: float | np.ndarray) -> float | np.ndarray:
    """Gaussian line current (A) at time."""
    current_peak = 100e3  # A
    current_peak_time = 5  # s
    current_fwhm = 10  # s
    fwhm_per_standard_deviation = 2.355  # of a Gaussian: 2 sqrt(2 ln 2)
    standard_deviation = current_fwhm / 4 / fwhm_per_standard_deviation  # s
    return current_peak * np.exp(
        -((time - current_peak_time) ** 2) / (2 * standard_deviation**2)
    )


def source_current(position: np.ndarray, time: float) -> np.ndarray:
    """J (A/m^2) at position (x, y, z) and time: the line current along x on the nodes current_indices."""
    x, y, z = position
    first_i, last_i, line_j, _, line_k, _ = current_indices

    is_on_line = (
        (x > first_i * cell_size)
        & (x < (last_i + 1) * cell_size)
        & (np.abs(y - line_j * cell_size) < cell_size / 2)
        & (np.abs(z - line_k * cell_size) < cell_size / 2)
    )
    current_density = np.zeros((3, *position.shape[1:]))
    current_density[0] = line_current(time) / cell_size**2 * is_on_line
    return current_density


def write_geometry_files(
    sigma_horizontal: np.ndarray, sigma_vertical: np.ndarray
) -> None:
    """gprMax material database and geometry file: one material per conductivity value,
    assigned edge by edge (ID arrays), so gprMax does not average it."""
    conductivity_values, material_of_edge = np.unique(
        np.stack([sigma_horizontal, sigma_horizontal, sigma_vertical]),
        return_inverse=True,
    )
    assert conductivity_values[0] == 0  # air
    materials = {"free_space": {"model": "builtin", "builtin": "free_space"}}
    for number, conductivity in enumerate(conductivity_values[1:], start=1):
        materials[f"conductivity_{number}"] = {
            "model": "constant",
            "base": {
                "relative_permittivity": 1.0,
                "electric_conductivity_s_per_m": float(conductivity),
            },
        }
    with open("results/geometry_materials.json", "w") as database:
        json.dump(
            {
                "schema": "gprMax-material-database",
                "schema_version": 1,
                "database": {
                    "id": "geometry_materials",
                    "name": "Fennoscandia ground",
                    "version": "1",
                },
                "materials": materials,
            },
            database,
            indent=1,
        )
    # Ex, Ey, Ez, Hx, Hy, Hz; H in free space (material 0)
    edge_material_ids = np.zeros((6, *grid_shape), dtype=np.int16)
    edge_material_ids[:3] = material_of_edge.reshape(3, *grid_shape)
    with h5py.File("results/geometry.h5", "w") as geometry:
        geometry.attrs["dx_dy_dz"] = (cell_size, cell_size, cell_size)
        geometry.create_dataset(
            "material_keys", data=list(materials), dtype=h5py.string_dtype()
        )
        geometry.create_dataset("ID", data=edge_material_ids, compression="gzip")
        # the cell materials do not enter the update; rigid: keep ID as given
        geometry.create_dataset(
            "data", data=np.zeros(domain_cells, dtype=np.int16), compression="gzip"
        )
        geometry.create_dataset(
            "rigidE",
            data=np.ones((12, *domain_cells), dtype=np.int8),
            compression="gzip",
        )
        geometry.create_dataset(
            "rigidH",
            data=np.ones((6, *domain_cells), dtype=np.int8),
            compression="gzip",
        )


def create_scene() -> gprMax.Scene:
    # two more steps than step_count: save_output needs H half a step after the last output
    iteration_count = step_count + 2
    source_times = (np.arange(iteration_count) + 0.5) * time_step  # s, t_{n+1/2}
    # current (A) through the cell face of one Ex edge of the line, the same on all of them
    line_position = cell_size * (np.array(current_indices[::2]) + [0.5, 0, 0])
    source_series = np.array(
        [source_current(line_position, time)[0] * cell_size**2 for time in source_times]
    )

    scene = gprMax.Scene()
    scene.add(gprMax.Domain(p1=tuple(n * cell_size for n in domain_cells)))
    scene.add(gprMax.Discretisation(p1=(cell_size, cell_size, cell_size)))
    scene.add(gprMax.TimeStepStabilityFactor(f=0.99))  # gives time_step
    scene.add(gprMax.TimeWindow(iterations=iteration_count))
    # 9 cells give the sigma and alpha of case_4 at the same nodes: there the grading goes from node 9 (zero) to node 0
    scene.add(gprMax.PMLThickness(thickness=pml_size - 1))
    scene.add(
        gprMax.PMLCFS(
            alphascalingprofile="linear",
            alphascalingdirection="reverse",
            alphamin=0,
            alphamax=pml_alpha_max,
            kappascalingprofile="constant",
            kappascalingdirection="forward",
            kappamin=1,
            kappamax=pml_kappa_max,
            sigmascalingprofile="cubic",
            sigmascalingdirection="forward",
            sigmamin=0,
            sigmamax=pml_sigma_max_factor
            * (pml_grading_order + 1)
            / (np.sqrt(vacuum_permeability / vacuum_permittivity) * cell_size),
        )
    )
    scene.add(
        gprMax.GeometryObjectsRead(
            p1=(0, 0, 0),
            geofile="results/geometry.h5",
            material_database="geometry_materials",
        )
    )
    # gprMax samples a dipole at (n + 1/2) time_step, the times of source_series:
    # step n carries source_series[n], as in case_4
    scene.add(
        gprMax.Waveform(
            wave_type="user",
            id="line_current",
            user_values=source_series,
            user_time=source_times,
            fill_value="extrapolate",
        )
    )
    for i in range(current_indices[0], current_indices[1] + 1):
        scene.add(
            gprMax.HertzianDipole(
                polarisation="x",
                p1=(
                    i * cell_size,
                    current_indices[2] * cell_size,
                    current_indices[4] * cell_size,
                ),
                waveform_id="line_current",
            )
        )
    return scene


def read_field(updates: CUDAUpdates, field_names: list[str]) -> np.ndarray:
    """The three components field_names from the GPU, shape (3, *grid_shape)."""
    return np.array([getattr(updates.grid, f"{name}_dev").get() for name in field_names])


def save_output(updates: CUDAUpdates, iteration: int) -> None:
    """Saves E and B at t_m, m = the multiples of steps_between_output_saves, as the other cases.

    At the start of the gprMax iteration m the fields are E^m and H^{m-1/2}; H^{m+1/2} comes at the
    iteration m + 1, and B = mu_0 (H^{m-1/2} + H^{m+1/2}) / 2.
    """
    global previous_H
    if iteration > 0 and iteration % steps_between_output_saves == 0:
        np.save(f"results/E_{iteration:06d}.npy", read_field(updates, ["Ex", "Ey", "Ez"]))
        previous_H = read_field(updates, ["Hx", "Hy", "Hz"])
    if iteration > 1 and iteration % steps_between_output_saves == 1:
        last_step_idx = iteration - 1
        next_H = read_field(updates, ["Hx", "Hy", "Hz"])
        B = vacuum_permeability * (previous_H + next_H) / 2
        np.save(f"results/B_{last_step_idx:06d}.npy", B)
        print(f"step {last_step_idx}/{step_count}", flush=True)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)

    sigma_horizontal, sigma_vertical = create_full_grid_conductivity(create_ground_conductivity())
    write_geometry_files(sigma_horizontal, sigma_vertical)

    # gprMax has no per-step callback
    CUDAUpdates.store_snapshots = save_output
    gprMax.run(
        scenes=[create_scene()],
        outputfile="results/gprmax",
        gpu=[0],
        hide_progress_bars=True,
    )

    print("Done!")
