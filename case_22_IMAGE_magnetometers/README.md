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
  with no missing value in the window. The baseline is removed first (`preprocess.py`);
  X (north), Y (east), Z (down) become $B_y$, $B_x$, $-B_z$ of the grid.
- Real speed of light, $\Delta t = 19.1\ \mu$s.

## Parameters of the time axis

`data_date` and `storm_start_time` (17:00:00 UT) are in `preprocess.py`. The window $[t_0, T]$ of
`window_duration` = 20 s is centred on `storm_start_time`: the three samples of the file in it, at $t = 0, 10, 20$ s
(the window must start and end on a sample), linear in time between them, as in case_21. The simulation starts at
$t_- = -0.5$ s (`t_minus`) and the data grow linearly from zero between $t_-$ and $t_0$.
$\mathbf E$ and $\mathbf B$ are saved every `output_interval` = 1 s from $t_0$. 1.1e6 steps, about 20 min on
the laptop GPU (about 1 ms per step).

## Run

```
./run_preprocess.sh     # removes the baseline: results/IMAGE_<date>_perturbation.txt, and its figure
./run.sh                # builds src/libfdtd.so, preprocesses, runs main.py; output in results/log.txt
./run_postprocess.sh    # figures in results/figures
```

## Method (files)

0. `preprocess.py`: on the whole day, the quiet interval is the 3 h with the smallest range of X, averaged over the
   stations (rule of IMAGE); the mean of each station over it is subtracted. Test: `tests/test_image_preprocess.py`.
   Figure: `results/figures/IMAGE_<date>_baseline_and_perturbation.pdf`, one page per station from north to south (total field, baseline,
   perturbation), the same vertical scale for all the stations, the storm shaded from `storm_start_time`.
1. `main.py`: every sample of the window (`read_window_image_data`), on the chosen stations.
2. `utils/interpolation.py`: interpolation in space on the plane of the top face at every data time, with
   `space_interpolation_method` of `main.py`: `shepard` (default; Shepard weights with gradient correction,
   $p = 4$, $\nu_{\mathrm{grad}} = 0.1$), `rbf` (Gaussian, $L = 300$ km) or `linear` (outside the convex hull of the stations: the
   value at the closest point of the hull); in time between the data times and the ramp.
3. `src`: `create_simulation(..., boundary_condition_data_per_face)`; `boundary_condition_data_per_face["z_high"](n)` gives $H_x$, $H_y$, `None` (for $H_z$) at
   $t_{n+1/2}$, set after every update of $\mathbf H$. Test: `tests/test_pmc_faces.py`.

## Results

`results/`: $\mathbf E$ and $\mathbf B$ on the whole grid at every `output_interval`, `E_<step>.npy` and `B_<step>.npy`
(about 2 GB for the default, the step counted from $t_0$). `postprocess.py` samples $\mathbf B$ at the stations ($B_x$, $B_y$ half a cell above the
surface, $B_z$ on it, bilinear in space) and compares it with the data.
`postprocess.py`: `results/figures/stations_magnetic_field.pdf` (data and simulation) and
`stations_magnetic_field_error.pdf` (simulation $-$ data), one row per station, one column per component.
`magnetic_field_on_ground.pdf`: maps as in `case_21_magnetometers_bc/check_interpolation.py`, two pages per saved time:
data (linear in time, interpolated in space) and simulation, then simulation $-$ data.
$B_x$, $B_y$ are the boundary data, so their error is the interpolation error; $B_z$ is the check of the notes (Step 5).
