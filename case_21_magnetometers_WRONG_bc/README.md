# Case 21 (WRONG): the ground field from synthetic magnetometers, with B as boundary condition

Copy of case_21 with its own `src/` and `utils/`, to see what happens with a wrong boundary condition: on the top face the
component normal to it, $H_z$ (on the surface plane $k_g$, at the cell centres), is set from the station $B_z$ as well as the
tangential $H_x$, $H_y$. The problem is ill posed with the three components. Changes with respect to case_21: the kernel
`set_tangential_magnetic_field_kernel` and its callers in `src/`, `utils/interpolation.py` (`create_boundary_fields`,
`make_boundary_data` give three components). The text and the results below are those of case_21.

Question: with $\mathbf B$ measured at ground stations, does a simulation of the ground alone, with the
boundary condition $\mathbf e_z\times\mathbf B = \mathbf e_z\times\overline{\mathbf B}$ on its top face, give
$\mathbf E$ and $\mathbf B$ on the ground? Here the magnetometers are synthetic, taken from a reference run, so the
answer is known; case_22 is the same method with the IMAGE data.

Two independent simulations, each in its own folder with its own `data/conduct.json`:
`reference/` (the reference run that makes the synthetic data) and `reconstruction/` (the ground alone with the data on
its top face). The reconstruction reads only the `B_<step>.npy` files of `results/reference/`; the values it shares with the reference
(time step, steps, measurement times, stations, ground, PML) are copied in `reconstruction/main_reconstruction.py`, and
`compare.py` checks that they are equal. `compare.py`, `figures.py`, `postprocess.py` and `paraview_state.py` in this folder
use both.

Theory: `notes-umea/03_physics.tex`, "B data", "Implemented approach: synthetic data before $t_0$".
The grid and the problem of the reference run are in `reference/domain_reference.py` and `reference/main_reference.py`, the grid and
the reconstruction in `reconstruction/domain_reconstruction.py` and `reconstruction/main_reconstruction.py`.

## Same problem as case_20

Ground, time window, reference current, stations and measurement times are those of case_20, so the two
results can be compared:

- 600 km x 600 km on Umeå, 10 km cells, 10 PML cells on every PML face, 150 000 steps (2.86 s);
- reference: the current vortex of case_20 on $z_0 = 100$ km (3 x 3 cubic B-splines on the whole grid,
  $I_0 = 100$ kA, $g(t) = 16 s^2(1-s)^2$), 300 km high with PML on every face; the fields in `results/reference/` are
  identical to case_20's;
- 3 stations in random cells of the physical domain (seed 0), the same cells as case_20, the magnetometer at
  the centre of the cell;
- 10 measurement times $t_m = m\,T/10$.

## Run

```
./run.sh                # reference/main_reference.py, then reconstruction/main_reconstruction.py (reads B of results/reference/); output in results/reference/log_reference.txt and results/reconstruction/log_reconstruction.txt
./run_postprocess.sh    # compare.py (comparison, stations.npz), figures, ParaView files; then open results/paraview/fields.pvsm
```

## Method

1. **Reference** (`reference/main_reference.py`): as in case_20, all faces `pml`.
2. **Synthetic data** (`reconstruction/main_reconstruction.py` from here on): $\mathbf B$ of the reference at the 3 stations at the 10 measurement times
   (`utils/interpolation.py`, `sample_stations`: bilinear on the plane of each component; $B_x$, $B_y$ half a cell
   above the surface, $B_z$ on it).
3. **Boundary data** on the top face (`utils/interpolation.py`): Shepard weights with gradient correction
   ($p = 4$, $\nu_{\mathrm{grad}} = 0.1$) in space at every measurement time; piecewise linear in time between the measurement times
   and a linear ramp from $\mathbf B = 0$ at $t_- = -T$ (`t_minus`) to the first one; the reconstruction starts at $t_-$.
4. **Reconstruction**: the ground alone, no ionospheric current, zero fields at $t = 0$. Box of 600 km x 600 km x
   70 km (six ground layers and the surface plane), `boundary_condition_per_face`: top face `pmc`, the five others `pml`. The grid
   is 80 x 80 x 18 nodes: the first 17 layers along $z$ are those of the reference grid, the 18th is the outer layer
   of the PMC face (`src/simulation.cuh`).

## How the boundary condition is set

`create_simulation(..., boundary_condition_data_per_face)`: `boundary_condition_data_per_face["z_high"](n)` gives $H_x$, $H_y$ on the plane $k_g + 1/2$ and $H_z$ on the plane $k_g$ at
$t_{n+1/2}$, written after every update of $\mathbf H$, so the update of $E_x$, $E_y$ on the surface plane $k_g$ sees the data.
The rest of the ground uses nothing above that plane. Test: `tests/test_pmc_faces.py` (a box truncated with PMC faces,
driven by the exact data of a larger run, reproduces it with error 0).

## Results

`results/reference/` and `results/reconstruction/`: `E_<step>.npy` and `B_<step>.npy` (shape (3, grid)) at the 10 measurement
times (the reconstruction on its 80 x 80 x 18 grid) and the log. `results/`: `stations.npz` (stations, data and simulated $\mathbf B$ at the
stations, reference amplitudes), `figures/`, `paraview/`.

`figures/`: `surface_maps.pdf` (every component of $\mathbf E$, $\mathbf B$ and $|\mathbf E|$, $|\mathbf B|$ in the top ground layer at $T/2$: reference, reconstruction, difference), `differences_in_time.pdf`, `stations_magnetic_field.pdf` (data and reconstruction, one row
per station, one column per component), `stations_magnetic_field_error.pdf` (reconstruction $-$ data).

Differences reconstruction $-$ reference in the ground, divided by the largest reference norm over time
(printed by `compare.py`). The ground holds the components in $z \le 0$ of the physical domain: $E_x$, $E_y$ up to the
surface, $E_z$ up to $-5$ km, $B_x$, $B_y$ up to $-5$ km, $B_z$ up to the surface.

| $t$ (s) | $E$, ground | $B$, ground |
|---|---|---|
| 0.286 | 0.38 | 0.068 |
| 1.430 | 0.90 | 0.84 |
| 2.860 | 0.51 | 0.36 |

- At the stations $B_x$, $B_y$ of the reconstruction equal the data (error below $10^{-3}$ nT, single precision): they
  are the boundary data. $B_z$ is the check of the notes (Step 5): it differs from the data by 35 % in the 2-norm over
  stations and times, up to 18 nT against 55 nT.
- With 3 stations the boundary data are smooth (tab "Boundary data" of ParaView), the reference is a vortex; the
  ground fields are of the order of the reference, not equal to it.
- The thin-plate spline and the cubic spline in time of the first version of this case are replaced by the
  interpolation of case_22; the first version reached 2 to 5 (E) and 0.3 to 3.7 (B) with the same 3 stations.
