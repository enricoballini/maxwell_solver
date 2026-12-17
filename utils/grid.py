"""Grid size = physical domain + the boundary layers each face type adds."""

import types
from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    cell_size: float  # m
    domain_shape: tuple  # cells along x, y, z between the boundary layers
    face_types: dict  # from "x_low", "x_high", ..., "z_high" to "pml" or "pmc"
    pml_layer_count: int  # node layers outside every PML face, along its normal

    def __post_init__(self):
        object.__setattr__(self, "domain_shape", tuple(self.domain_shape))
        object.__setattr__(
            self, "face_types", types.MappingProxyType(dict(self.face_types))
        )

    @property
    def layer_counts(self):
        """Node layers outside the domain on the low and high side of each axis: {"x": (low, high), ...}.

        pml_layer_count on a "pml" face, 1 on a "pmc" face (the outer layer that holds no solution).
        """
        return {
            axis: tuple(
                self.pml_layer_count
                if self.face_types[f"{axis}_{side}"] == "pml"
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
