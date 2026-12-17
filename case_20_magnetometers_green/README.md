# Case 20: a sheet current rebuilt from magnetometers with discrete Green's functions

Question: from $\mathbf B$ measured at a few ground stations, can we get back the current that
produced it?

Theory: `notes-umea/03_physics.tex`, paragraph "Time dependency". Every parameter is at the top of
`main.py`.

## Run

```
./run.sh                # simulations and inversion, a few minutes on one GPU; output in results/log.txt
./run_postprocess.sh    # superposition, checks (printed), ParaView files; then open results/paraview/fields.pvsm
```

`main.py` saves $\mathbf E$ and $\mathbf B$ at the measurement times in one folder per run, `results/reference/`,
`results/green_00/` ... `results/green_08/`, `results/check/`, as `E_<step>.npy` and `B_<step>.npy`.

## Domain

| quantity | value |
|---|---|
| window of the ground model and domain | 600 km x 600 km centred on Umeå, 300 km high |
| cell | 10 km |
| PML | 10 cells on every side; grid of 80 x 80 x 50 nodes |
| time step $\Delta t$ | $1.91\cdot10^{-5}$ s |
| time window $T$ | 150 000 steps, 2.86 s (half of case_3) |
| ground | conductivity model of case_3, cut to the window |

## Reference current

A current on the horizontal plane $z = z_0$, with $z_0 = 100$ km above the ground:

$$
\mathbf J_{\rm ref} = \nabla\times\left(\psi_{\rm ref}\,\mathbf e_z\right)\delta(z - z_0) ,
\qquad
\nabla\cdot\mathbf J_{\rm ref} = 0 .
$$

The surface current density (A/m) is $\mathbf K = (\partial_y\psi, -\partial_x\psi, 0)$. The stream function (A) is

$$
\psi_{\rm ref}(x,y,t) = I_0\, g(t)\, S(x)\, S(y) ,
\qquad
S(x) \coloneqq \sum_{i=0}^{2} B_i(x) ,
$$

with $I_0 = 100$ kA and a polynomial pulse in time, which grows from zero, is 1 at $t = T/2$ and
decreases back to zero at $t = T$:

$$
g(t) = 16\, s^2 (1-s)^2 , \qquad s = t/T .
$$

$B_i$ is the cubic B-spline on uniform knots, $B_i(x) = b(x/h - i)$ with $h = L/6$ and
$L = 790$ km (from the first to the last node of the grid, PML included, $x = 0$ on the first node):

$$
b(r) = \frac16\begin{cases}
r^3 , & 0\le r<1 , \\
-3r^3 + 12r^2 - 12r + 4 , & 1\le r<2 , \\
3r^3 - 24r^2 + 60r - 44 , & 2\le r<3 , \\
(4-r)^3 , & 3\le r<4 , \\
0 , & \text{otherwise.}
\end{cases}
$$

The same in $y$. So the reference is one smooth current vortex:

- counterclockwise seen from above, centred on the grid;
- zero on the outer faces of the grid;
- $\psi_{\rm ref} = I_0\, g(t)$ at the centre: at $t = T/2$, 100 kA circulate.

On the grid, $\psi$ is taken at the centres of the $z$ faces of the plane $z_0$. Its differences give
$\mathbf J$ on the $E_x$ and $E_y$ edges, so the discrete divergence is exactly zero.

## Measurements

- 3 stations in random cells of the physical domain (seed 0), on the ground.
- Each station gives $B_x$, $B_y$, $B_z$ from three faces of its cell: $B_z$ on the ground, $B_x$ and
  $B_y$ 5 km above it.
- 10 times, $t_m = m\,T/10$.
- 90 data $\overline u$, taken from the reference run.

## Unknowns

$$
\psi(x,y,t) = \sum_{a=1}^{9}\sum_{m=1}^{10} (f_\mu)_{a,m}\, \varphi_m(t)\, B_i(x)\, B_j(y) ,
$$

with the 9 splines $a = (i,j)$, $i,j = 0,1,2$, and the hat functions in time $\varphi_m$: one at $t_m$,
zero at the other measurement times, linear in between. 90 unknowns, so $G$ is $90\times90$.

## Steps

1. Reference run, sample $\overline u$.
2. 9 runs, one per spline, with the source $r_a\,\varphi_1(t)$: the Green's functions $w_{a,1}$.
3. $G$ from their station values, shifted in time; solve $G f_\mu = \overline u$.
4. Fields: $u = \sum_{a,m} (f_\mu)_{a,m}\, w_{a,m}$, again by shifting.
5. Check: one run with the whole rebuilt current, without any shifting.

## Differences from the notes

- **Hats in time**, not a source lasting one time step. With one-step sources at the measurement steps
  $G$ is singular: $\mathbf B$ at step $k$ does not depend yet on the source of step $k$.
- **Splines zero on the outer faces.** Splines that are non-zero there add up to a constant $\psi$,
  which carries no current, so $G$ is singular.
- **Three values per station**, so 9 splines for 3 stations (the notes: one value, one spline per station).

The first two points are gaps in the notes: as written there, $G$ can be singular. The notes are not yet
changed.

## Results

State of 2026-12-07, with the setup above. **The rebuilt current and the electric field of this setup
are wrong**; see "Open problems".

The steps of the notes hold on the grid:

| check | relative difference |
|---|---|
| $G f_\mu$ against $\overline u$ | $3\cdot10^{-14}$ |
| superposition of shifted Green's functions against the run with the whole rebuilt current | $9\cdot10^{-5}$ ($\mathbf E$), $9\cdot10^{-4}$ ($\mathbf B$) |

The reference is not recovered: the rebuilt current is 7 to 200 times the largest reference current
(table printed by `postprocess.py`).

## Open problems

**1. The electric field is not physical, because the sheet flows inside the PML.** The splines reach the
outer faces of the grid. At $t = T/2$, $|\mathbf E|$ on the ground is up to $3\cdot10^{6}$ V/km. With the
splines going to zero at the edges of the physical domain it is 4 V/km. Explanation: in the PML the
coordinates are strongly stretched at these low frequencies, so the current is no longer
divergence-free there and charge piles up.

**2. The current is not recovered, because the inversion is sensitive.** The hats miss the smooth pulse
a little (0.3 % of the data), and $G$ amplifies this. How much depends on where the 3 stations are.

The table is a test with the splines inside the physical domain. This is not the setup of `main.py`, and
the test script is not kept in this folder.

| stations, reference in time, solver | condition of $G$ | current error |
|---|---|---|
| seed 0, pulse, plain solve | $1\cdot10^{6}$ | 2300 % |
| seed 12, pulse, plain solve | $1\cdot10^{3}$ | 27 % |
| seed 0, pulse, truncated SVD | | 10 to 24 %, depending on the cut-off |
| seed 12, pulse, truncated SVD | | 15 to 26 %, depending on the cut-off |
| seed 0, pulse made piecewise linear, plain solve | $1\cdot10^{6}$ | 5 % |
| seed 12, pulse made piecewise linear, plain solve | $1\cdot10^{3}$ | 0.3 % |

The hats represent the piecewise linear pulse exactly: the last two rows show that the method works then.

**3. `run.sh` fails on the laptop (2026-12-07).** `src/build_library.sh` asks `nvidia-smi` for the GPU
type, and `nvidia-smi` stops with "Driver/library version mismatch". A reboot will probably fix it. The
results above come from `python main.py` with the existing `src/libfdtd.so`.

## To decide

1. **Sheet extent.** Proposed: splines inside the physical domain, which removes problem 1.
2. **Stations and solver.** Proposed: seed 12 with the plain solve of the notes (seed 12 is the one with
   the smallest condition number of $G$ among seeds 0 to 19, chosen without looking at the error).
   Alternative: a truncated SVD solve, which adds a cut-off parameter.

## Choices to confirm

- Reference: all 9 splines with the same coefficient, $I_0 = 100$ kA.
- Station seed 0.
- Errors are divided by the largest reference norm over the 10 times, since the reference is zero at the
  end.
