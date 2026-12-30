"""Grid size = physical domain + the boundary layers each face type adds."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    cell_size: float  # m
    domain_xyz_lengths: tuple  # m, along x, y, z between the boundary layers
    boundary_condition_x_low: str  # "pml" or "pmc", same for the five other faces
    boundary_condition_x_high: str
    boundary_condition_y_low: str
    boundary_condition_y_high: str
    boundary_condition_z_low: str
    boundary_condition_z_high: str
    pml_layer_count: int  # node layers outside every PML face, along its normal

    def __post_init__(self):
        object.__setattr__(self, "domain_xyz_lengths", tuple(self.domain_xyz_lengths))

    @property
    def boundary_condition_per_face(self):
        """Dict from "x_low", "x_high", ..., "z_high" to "pml" or "pmc"."""
        return {
            "x_low": self.boundary_condition_x_low,
            "x_high": self.boundary_condition_x_high,
            "y_low": self.boundary_condition_y_low,
            "y_high": self.boundary_condition_y_high,
            "z_low": self.boundary_condition_z_low,
            "z_high": self.boundary_condition_z_high,
        }

    @property
    def domain_shape(self):
        """Cells along x, y, z between the boundary layers."""
        return tuple(round(length / self.cell_size) for length in self.domain_xyz_lengths)

    @property
    def layer_counts(self):
        """Node layers outside the domain on the low and high side of each axis: {"x": (low, high), ...}.

        pml_layer_count on a "pml" face, 1 on a "pmc" face (the outer layer that holds no solution).
        """
        return {
            axis: tuple(
                self.pml_layer_count
                if self.boundary_condition_per_face[f"{axis}_{side}"] == "pml"
                else 1
                for side in ("low", "high")
            )
            for axis in "xyz"
        }

    @property
    def shape(self):
        """Nodes along x, y, z: domain_shape plus the boundary layers."""
        return tuple(
            cell_count + sum(self.layer_counts[axis])
            for axis, cell_count in zip("xyz", self.domain_shape)
        )

    @property
    def domain_start(self):
        """Index of the first node of the physical domain along x, y, z."""
        return tuple(self.layer_counts[axis][0] for axis in "xyz")

    @property
    def domain_nodes(self):
        """Slices of the physical domain along x, y, z: domain_shape nodes from domain_start."""
        return tuple(
            slice(start, start + count)
            for start, count in zip(self.domain_start, self.domain_shape)
        )
