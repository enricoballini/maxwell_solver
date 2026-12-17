# Case 22: IMAGE magnetometers as boundary data of the ground

Theory: `notes-umea/03_physics.tex`, "B data", "Implemented approach: synthetic data before $t_0$".
Every parameter is at the top of `main.py`.

## Setup

- Ground only, the whole Fennoscandia of case_1 and case_3: 2300 km x 2600 km, 10 km cells, ground model
  `data/conduct.json` (six 10 km layers, the surface plane $z = 0$ on top, 70 km in all).
- Faces (`boundary_condition_per_face`): top face `pmc`, the five others `pml` (10 cells). On the top face
  $\mathbf e_z\times\mathbf B = \mathbf e_z\times\overline{\mathbf B}$ holds, with $\overline{\mathbf B}$ interpolated
  from the stations; the grid has one more node layer above $z = 0$ (see `src/simulation.cuh`).
- Data: IMAGE, 10 s samples (`./download_IMAGE_magnetometer_data.sh`), the stations inside the domain
  with no missing value in the window (42 of 52 for the default). Raw total field, no static removal;
  X (north), Y (east), Z (down) become $B_y$, $B_x$, $-B_z$ of the grid.
- Real speed of light, $\Delta t = 19.1\ \mu$s.

## Parameters of the time axis

`window_start_time`, `window_duration` (the simulated data window $[t_0, T]$), `ramp_duration` ($t_0 - t_-$,
linear ramp from zero), `downsample_interval` (block means of the 10 s data, at least 10 s).
Cost on the laptop GPU, about 1 ms per step (1.3 million nodes): 1 min = 3.1e6 steps = 50 min. The default
(1 h ramp, 10 min window) is 2.2e8 steps, about 2.5 days.

## Run

```
./run.sh                # builds src/libfdtd.so, runs main.py; output in results/log.txt
./run_postprocess.sh    # figures in results/figures
```

## Method (files)

1. `main.py`: data of the window, downsampled in time (`downsample_in_time`), on the chosen stations.
2. `utils/interpolation.py`: interpolation in space on the plane of the top face at every data time
   (Shepard weights with gradient correction, $p = 4$, $\nu = 1$), in time between the data times and the ramp.
3. `src`: `run_simulation(boundary_condition_per_face, boundary_condition_data_per_face)`; `boundary_condition_data_per_face["z_high"](n)` gives $H_x$, $H_y$ at
   $t_{n+1/2}$, set after every update of $\mathbf H$. Test: `tests/test_pmc_faces.py`.

## Results

`results/stations.npz`: station codes and positions, data at the stations (`data_times`, `data_field`), simulated
$\mathbf B$ at the stations at every `downsample_interval` (`sample_times`, `simulated_field`; $B_x$, $B_y$ half a
cell above the surface, $B_z$ on it, bilinear in space), $E_x$, $E_y$ on the surface at the same times.
`postprocess.py`: `results/figures/stations_magnetic_field.pdf` (data and simulation) and
`stations_magnetic_field_error.pdf` (simulation $-$ data), one row per station, one column per component.
$B_x$, $B_y$ are the boundary data, so their error is the interpolation error; $B_z$ is the check of the notes (Step 5).
