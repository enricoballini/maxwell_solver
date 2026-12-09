# Case 21: the ground field from magnetometers, with B as boundary condition

Question: with $\mathbf B$ measured at ground stations, does a simulation of the ground alone, with the
boundary condition $B_x = \overline B_x$, $B_y = \overline B_y$ on the surface, give $\mathbf E$ on the ground?

Theory: `notes-umea/03_physics.tex`, "Second approach: direct data reconstruction" (after
Araújo 2026, Sec. 1.2). Every parameter is at the top of `main.py`.

## Same problem as case_20

Grid, ground, time window, reference current, stations and measurement times are those of
case_20, so the two results can be compared:

- 600 km x 600 km on Umeå, 300 km high, 10 km cells, 10 PML cells on every side, 150 000 steps (2.86 s);
- reference: the current vortex of case_20 on $z_0 = 100$ km (3 x 3 cubic B-splines on the whole grid,
  $I_0 = 100$ kA, $g(t) = 16 s^2(1-s)^2$); `results/reference.npz` is identical to case_20's;
- 3 stations in random cells of the physical domain (seed 0), the same cells and the same data
  as case_20 (`results/inversion.npz`);
- 10 measurement times $t_m = m\,T/10$.

## Run

```
./run.sh                # two simulations, about 90 s on the laptop GPU; output in results/log.txt
./run_postprocess.sh    # figures, ParaView files; then open results/paraview/fields.pvsm
```

`run.sh` rebuilds `src/libfdtd.so`. On the laptop `nvidia-smi` fails now ("Driver/library version
mismatch"), so the build step stops; `python -u main.py` with the existing library runs.

## Method

1. **Reference** and **data**: as in case_20, $B_x$, $B_y$ on the plane $k_g + 1/2$ (5 km above the
   ground) and $B_z$ on the ground at the 3 stations, at the 10 measurement times.
2. **Boundary data on the plane $k_g + 1/2$.** Cubic spline in time through the 10 data and the quiet
   start $\mathbf B = 0$ at $t = 0$; thin-plate spline in space (written out as in the notes,
   `thin_plate_spline_weights`). With 3 stations the thin-plate spline is the plane through the 3
   values.
3. **Ground with the boundary condition**, no ionospheric current, start from zero fields at $t_0 = 0$
   (quiet start, so $\lambda = 0$).

## How the boundary condition is set

`src` has no function that writes $\mathbf H$. The hook `make_tangential_field_hook` adds, after the
update of $\mathbf E$, the current $J_x = (\overline H_y - H_y)/\Delta$, $J_y = -(\overline H_x - H_x)/\Delta$ on the
surface edges. `add_current_density` subtracts $J$ times the same coefficient as the curl of
$\mathbf H$, so the update of $E_x$, $E_y$ on $k_g$ sees the data instead of the simulated $H_x$, $H_y$ of
the plane $k_g + 1/2$. The rest of the ground uses nothing above that plane: the ground solves the
problem with the boundary condition, and the air above is a passive copy that it ignores. The
data are 0 on the outer rows where the solver keeps $\mathbf H = 0$.

Check (trial with 36 stations, data at every step of a 600-step run): with the exact $\mathbf B$ on every face of the plane the run equals the
reference up to $7.5\cdot10^{-7}$ (single precision).

## Results

`results/`, as in case_20: `reference.npz`, `reconstructed.npz` (arrays `E`, `B` of shape
(times, 3, grid) at the 10 measurement times), `inversion.npz` (stations, steps, data, reference
amplitudes), `log.txt`, `paraview/` (same file names as case_20).

Differences reconstruction $-$ reference, divided by the largest reference norm over time
(`results/log.txt`). The ground holds the components in $z \le 0$ of the physical domain:
$E_x$, $E_y$ up to the surface, $E_z$ up to $-5$ km, $B_x$, $B_y$ up to $-5$ km, $B_z$ up to the surface.

| $t$ (s) | $E$, physical domain | $B$, physical domain | $E$, ground | $B$, ground |
|---|---|---|---|---|
| 0.286 | 0.0085 | 0.14 | 2.0 | 0.29 |
| 1.430 | 0.50 | 1.2 | 4.5 | 3.6 |
| 2.860 | 1.0 | 0.28 | 2.1 | 1.5 |

- The reference has $E \sim 10^6$ V/km in the air (charge of the sheet current in the PML, as in case_20),
  so the "physical domain" columns are dominated by the air; the ground columns answer the question.
- With 3 stations the boundary data are a plane: up to 1800 nT in the corners against 280 nT in the
  reference (tab "Boundary data" of ParaView), and the ground fields are several times too large.
  $B_z$ at the stations differs from the measured one by 27 % (the mismatch $B_z - \overline B_z$ of the notes).
- An earlier trial with 36 stations (data every 1000 steps, another reference current) gave a ground error of 20 % at the surface.
