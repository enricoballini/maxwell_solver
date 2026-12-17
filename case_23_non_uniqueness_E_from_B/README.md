# Case 23: non-uniqueness of E for a given B

Question: two solutions with the same $\mathbf B$ everywhere: how far apart can $\mathbf E_1$ and $\mathbf E_2$ be?

Theory: `notes-umea/03_physics.tex`, "Example of non uniqueness": with uniform $\sigma$,
$\mathbf E_2 - \mathbf E_1 = \nabla\phi\,e^{-t/\tau}$, $\tau = \varepsilon_0/\sigma$, $\phi = 0$ on the faces with $R < 1$.
Every parameter is at the top of `main.py`.

## Setup

Grid, PML, medium and source of case_10: 100 km cube, 2 km cells, 10 PML layers, $\sigma = 2\cdot10^{-7}$ S/m,
current sheet $J_x$ at $z = 30$ km (ramp $(t/T)^3$, 1 A/m at $T = 0.2$ ms), 53 steps of 3.77 $\mu$s.
This $\sigma$ gives $\tau = 44\ \mu$s $= 11.7$ steps, so the decay is visible
(ground values, $\sigma \geq 10^{-5}$ S/m, give $\tau \leq 0.9\ \mu$s, under one step).

- Run 1: $\mathbf E_1$, $\mathbf B$ from zero fields.
- Run 2: run 1 plus $\nabla_h\phi$ added to $\mathbf E^1$ at the first step, with $\phi$ the $\cos^2$ bump of
  radius 30 km in the middle of the domain, $\max|\nabla\phi| = 10^4$ V/m. It is added with
  `source_current_run_2` (the current $J = -\nabla_h\phi\,(2\varepsilon_0 + \sigma\Delta t)/(2\Delta t)$ in the first step only).

## Run

```
./run.sh                # two simulations, a few seconds; output in results/log.txt
./run_postprocess.sh    # results/figures/distance.pdf, fields.pdf; ParaView files; then open results/paraview/fields.pvsm
```

## ParaView

`main.py` saves the full fields of every step of both runs in `results/run_1/` and `results/run_2/` (`E_<step>.npy`, `B_<step>.npy`, about 840 MB).
`postprocess.py` writes every second step (`snapshot_interval`) as `results/paraview/{E1,B1,E2,B2}.pvd` with the grids and boxes,
and `paraview_state.py` (pvbatch) writes `fields.pvsm`. Pipeline order: boxes and grids, then the sheet current $\mathbf K$ (`K.pvd`, A/m, along $x$ on the plane $z = 0$), then $\mathbf E_1$, $\mathbf B_1$, then $\mathbf E_2$, $\mathbf B_2$,
then the differences $\mathbf E_2 - \mathbf E_1$, $\mathbf B_2 - \mathbf B_1$ (filters of the pipeline).
Four tabs. "Source": one view of the sheet $|\mathbf K|$ (linear scale up to its value at the last snapshot) with arrows along $x$. "Case 1", "Case 2", "Difference": each split in two views ($|\mathbf E|$ left, $|\mathbf B|$ right): slice across $x$ through the bump and the sheet,
time $t - t_1$ in $\mu$s. The three $|\mathbf E|$ share a logarithmic scale of 8 decades in 10 bins, $|\mathbf B_1|$, $|\mathbf B_2|$ a linear scale,
and $|\mathbf B_2 - \mathbf B_1|$ (single-precision level) its own logarithmic scale of 8 decades below its highest value.

## Results

- $\|\mathbf E_2 - \mathbf E_1\|$ follows $\|\nabla_h\phi\|\,g^{n-1}$, $g = (2\varepsilon_0 - \sigma\Delta t)/(2\varepsilon_0 + \sigma\Delta t)$, to float precision,
  and $\|\nabla_h\phi\|\,e^{-(t-t_1)/\tau}$ within 0.3 % at the end.
- At $t_1$: $\|\mathbf E_2 - \mathbf E_1\| / \|\mathbf E_1\| \approx 10^8$; $\max_t \|\mathbf B_2 - \mathbf B_1\| / \max_t\|\mathbf B_1\| = 1.0\cdot10^{-6}$ (single precision).
