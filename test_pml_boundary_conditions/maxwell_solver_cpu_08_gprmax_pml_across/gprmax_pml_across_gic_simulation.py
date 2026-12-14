import time
from pathlib import Path

import h5py
import numpy as np

import gprMax
from config import (
    cell_size,
    ground_conductivity,
    ground_surface_z_index,
    layer_cells,
    line,
    line_current,
    line_y_index,
    line_z_index,
    nodes_x,
    nodes_y,
    nodes_z,
    time_step,
    time_steps,
)

simulation = Path(__file__).stem.removesuffix("_gic_simulation")
results_folder = Path(__file__).with_name("results")
results_folder.mkdir(exist_ok=True)
domain_cells = np.array([nodes_x, nodes_y, nodes_z]) - 1
scene = gprMax.Scene()


def position(node):
    return tuple(float(index * cell_size) for index in node)


scene.add(gprMax.Domain(p1=position(domain_cells)))
scene.add(gprMax.Discretisation(p1=(cell_size, cell_size, cell_size)))
scene.add(gprMax.TimeStepStabilityFactor(f=0.99))
scene.add(gprMax.TimeWindow(iterations=time_steps + 1))
scene.add(gprMax.PMLThickness(thickness=layer_cells))

scene.add(gprMax.Material(er=1, se=ground_conductivity, mr=1, sm=0, id="ground"))
scene.add(gprMax.Box(p1=(0, 0, 0), p2=position((domain_cells[0], domain_cells[1], ground_surface_z_index)), material_id="ground"))

scene.add(
    gprMax.Waveform(
        wave_type="user",
        user_values=line_current,
        user_time=(np.arange(time_steps) + 0.5) * time_step,
        fill_value="extrapolate",
        id="line_current",
    )
)
for x_index in range(nodes_x)[line[1]]:
    scene.add(gprMax.HertzianDipole(polarisation="x", p1=position((x_index, line_y_index, line_z_index)), waveform_id="line_current"))

nodes = list(np.ndindex(nodes_x, nodes_y, nodes_z))
for node in nodes:
    scene.add(gprMax.Rx(p1=position(node), outputs=["Ex", "Ey", "Ez"]))

start_time = time.time()
gprMax.run(scenes=[scene], outputfile=str(results_folder / simulation), cpu_precision="double")

saved_steps = np.arange(0, time_steps, 10)
E = np.zeros((len(saved_steps), 3, nodes_x, nodes_y, nodes_z))
with h5py.File(results_folder / f"{simulation}.h5") as output:
    for number, node in enumerate(nodes, start=1):
        for component, name in enumerate(("Ex", "Ey", "Ez")):
            E[(slice(None), component, *node)] = output[f"rxs/rx{number}/{name}"][saved_steps + 1]
(results_folder / f"{simulation}.h5").unlink()

np.savez(
    results_folder / f"{simulation}_E.npz",
    cell_size=cell_size,
    time_step=time_step,
    line_current=line_current,
    line_y_index=line_y_index,
    saved_steps=saved_steps,
    E=E,
)
print(f"Done in {time.time() - start_time:.1f} s")
