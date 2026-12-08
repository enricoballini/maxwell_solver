# Case 21: the ground field from magnetometers, with B as boundary condition

Question: with $\mathbf B$ measured at ground stations, does a simulation of the ground alone, with the
boundary condition $B_x = \overline B_x$, $B_y = \overline B_y$ on the surface, give $\mathbf E$ on the ground?

Theory: `notes-umea/03_physics.tex`, "Second approach: direct data reconstruction" (after
Araújo 2026, Sec. 1.2). Every parameter is at the top of `main.py`.

## Run

```
./run.sh                # three simulations, about 3 minutes on the laptop GPU; output in results/log.txt
./run_postprocess.sh    # results/figures/surface_maps.pdf, results/figures/differences_in_time.pdf
```

`run.sh` rebuilds `src/libfdtd.so`. On the laptop `nvidia-smi` fails now ("Driver/library version
mismatch"), so the build step stops; `python -u main.py` with the existing library runs.

## Setup

Grid, ground and time window of case_20: 600 km x 600 km on Umeå, 300 km high, 10 km cells,
10 PML cells on every side, 150 000 steps (2.86 s), conductivity model of case_3.

1. **Reference.** A current vortex at $z_0 = 100$ km, $\psi = I_0\, g(t)\, S(x)\, S(y)$ with
   $S$ the sum of 3 cubic B-splines on the **physical domain** (zero in the PML, unlike case_20),
   $I_0 = 100$ kA, $g(t) = 16 s^2(1-s)^2$, $s = t/T$. Air and ground.
2. **Data.** 36 stations in random cells of the physical domain (seed 0). Each gives $B_x$, $B_y$ on
   the plane $k_g + 1/2$ (5 km above the ground) and $B_z$ on the ground, every 1000 steps
   (151 times).
3. **Boundary data on the plane $k_g + 1/2$.** Thin-plate spline in space (written out as in the notes,
   `thin_plate_spline_weights`), cubic spline in time.
4. **Two runs of the ground with the boundary condition**, no ionospheric current, start from zero
   fields at $t_0 = 0$ (quiet start, so $\lambda = 0$):
   - *exact data*: $B_x$, $B_y$ of the reference on every face of the plane (spline in time only);
   - *station data*: the method.

## How the boundary condition is set

`src` has no function that writes $\mathbf H$. The hook `make_tangential_field_hook` adds, after the
update of $\mathbf E$, the current $J_x = (\overline H_y - H_y)/\Delta$, $J_y = -(\overline H_x - H_x)/\Delta$ on the
surface edges. `add_current_density` subtracts $J$ times the same coefficient as the curl of
$\mathbf H$, so the update of $E_x$, $E_y$ on $k_g$ sees the data instead of the simulated $H_x$, $H_y$ of
the plane $k_g + 1/2$. The rest of the ground uses nothing above that plane: the ground solves the
problem with the boundary condition, and the air above is a passive copy that it ignores. The
data are 0 on the outer rows where the solver keeps $\mathbf H = 0$.

Check: with data at every step (600 steps, trial run), the exact-data run equals the reference up
to $7.5\cdot10^{-7}$ (single precision).

## Results

Differences on the surface of the physical domain, divided by the largest reference norm over time
(`results/log.txt`):

| run | $E_x, E_y$ | $B_z$ | $B_z$ at the stations |
|---|---|---|---|
| exact data | $4\cdot10^{-5}$ | $3\cdot10^{-5}$ | $3\cdot10^{-5}$ |
| station data | $0.20$ | $0.21$ | $0.21$ |

- With exact data the ground is reproduced; the $4\cdot10^{-5}$ comes from the cubic spline in time
  (every 1000 steps). The simulated $B_z$ equals the measured one: the dropped $\overline B_z$ is recovered.
- With 36 stations the error is the interpolation error: it sits where the stations are sparse
  (`surface_maps.pdf`). $B_z$ at the stations differs from the measured one by up to 21 %: the
  mismatch of the notes, $B_z - \overline B_z$, measures how far the interpolated data are from a field
  of this ground.
