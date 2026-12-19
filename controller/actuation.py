import numpy as np
from morphology.cube import VoxelType
from morphology.xml_generator import generate_mesh

# I hate this file with a passion

class VoxelActuator:
    # Volumetric actuator for continuous tetrahedral Flex mesh
    # Mesh generated once during initialisation
    # Tetrahedral volumes, gradients and forces are   
    # calculated using vectorised NumPy operations

    def __init__(
        self,
        model,
        robot,
        force_strength=2.0,
        max_strain=0.05,
    ):
        self.model = model
        self.robot = robot

        # force_strength is interpreted as kPa
        self.bulk_modulus = force_strength * 1000.0
        self.max_strain = max_strain

        flex_id = 0

        self.vertex_start = model.flex_vertadr[flex_id]
        self.vertex_count = model.flex_vertnum[flex_id]

        if model.nflex < 1:
            raise RuntimeError("MuJoCo model contains no Flex objects.")
        # Shouldn't need it but catches a mismatch between 
        # the generated mesh and MuJoCo's base Flex
        if self.vertex_count <= 0:
            raise RuntimeError("Base Flex contains no vertices.")

        # Generate the mesh ONCE, previous me decided to do that every.time.
        # Wondered why my CPU sounded like a jet engine
        points, elements, _, voxel_element_map = generate_mesh(robot)

        if len(points) != self.vertex_count:
            raise RuntimeError(
                f"Mesh mismatch: generated {len(points)} vertices, "
                f"but base Flex contains {self.vertex_count}."
            )

        self.elements = np.asarray(elements, dtype=int)

        # Cache each voxel's tetrahedral vertex indices
        self.voxel_elements = {
            cube.cube_id: self.elements[
                np.asarray(
                    voxel_element_map[cube.cube_id],
                    dtype=int,
                )
            ] + self.vertex_start
            for cube in robot.cubes
        }

        # Calculate initial voxel volumes
        self.rest_volumes = {}
        points = np.asarray(points, dtype=float)

        for cube in robot.cubes:
            cube_id = cube.cube_id

            element_ids = np.asarray(
                voxel_element_map[cube_id],
                dtype=int,
            )

            tetrahedra = self.elements[element_ids]
            positions = points[tetrahedra]

            p0 = positions[:, 0]
            p1 = positions[:, 1]
            p2 = positions[:, 2]
            p3 = positions[:, 3]

            a = p1 - p0
            b = p2 - p0
            c = p3 - p0

            volumes = np.einsum(
                # What drunken bs is this???
                "ij,ij->i",
                a,
                np.cross(b, c),
            ) / 6.0

            rest_volume = float(np.sum(volumes))

            if rest_volume <= 0:
                raise ValueError(
                    f"Invalid rest volume for voxel {cube_id}: "
                    f"{rest_volume}"
                )

            self.rest_volumes[cube_id] = rest_volume

        self.diagnostics = {}

        print("\n VOLUMETRIC ACTUATOR")
        print(f"Bulk modulus: {self.bulk_modulus:.1f} Pa")
        print(f"Maximum volumetric strain: {self.max_strain:.3f}")

        for cube_id, volume in self.rest_volumes.items():
            print(
                f"Voxel {cube_id}: "
                f"rest volume={volume:.6f} m^3"
            )

    @staticmethod
    def calculate_volume_and_gradients(positions):
        # Vectorised tetrahedral volume and gradient calculation.
        # positions shape: (number_of_tetrahedra, 4, 3)

        p0 = positions[:, 0]
        p1 = positions[:, 1]
        p2 = positions[:, 2]
        p3 = positions[:, 3]

        a = p1 - p0
        b = p2 - p0
        c = p3 - p0

        # Also did I really have to duplicate this?
        volumes = np.einsum(
            "ij,ij->i",
            a,
            np.cross(b, c),
        ) / 6.0

        grad1 = np.cross(b, c) / 6.0
        grad2 = np.cross(c, a) / 6.0
        grad3 = np.cross(a, b) / 6.0
        grad0 = -(grad1 + grad2 + grad3)

        gradients = np.stack(
            [grad0, grad1, grad2, grad3],
            axis=1,
        )

        return volumes, gradients

    def apply(self, data, actions):
        self.diagnostics = {}

        for cube in self.robot.cubes:

            cube_id = cube.cube_id
            # Only active voxels generate actuation forces
            if cube.voxel_type != VoxelType.ACTIVE:
                continue

            activation = float(
                np.clip(
                    actions.get(cube_id, 0.0),
                    -1.0,
                    1.0,
                )
            )

            vertex_ids = self.voxel_elements[cube_id]
            rest_volume = self.rest_volumes[cube_id]

            # Obtain all tetrahedral positions simultaneously
            positions = data.flexvert_xpos[vertex_ids]

            volumes, gradients = (
                self.calculate_volume_and_gradients(positions)
            )
        # Splitting up the next sections otherwise it just hurts to read

# Volume and inversion diagnostics

            current_volume = float(np.sum(volumes))

            volume_strain = (
                current_volume - rest_volume
            ) / rest_volume

            inverted_count = int(
                np.count_nonzero(volumes <= 0.0)
            )

            minimum_tetra_volume = float(
                np.min(volumes)
            )

            maximum_tetra_volume = float(
                np.max(volumes)
            )

# Target volume and pressure

            target_volume = rest_volume * (
                1.0 + self.max_strain * activation
            )

            target_strain = (
                target_volume - rest_volume
            ) / rest_volume

            pressure = (
                self.bulk_modulus
                * (current_volume - target_volume)
                / rest_volume
            )

# Calculate tetrahedral forces

            forces = -pressure * gradients

            body_ids = self.model.flex_vertbodyid[vertex_ids]

            # Ignore invalid body IDs rather than accidentally
            # applying their forces to the final body
            valid = body_ids >= 0

            valid_body_ids = body_ids[valid]
            valid_forces = forces[valid]

            # Accumulate forces on the corresponding vertex bodies
            np.add.at(
                data.xfrc_applied[:, :3],
                valid_body_ids,
                valid_forces,
            )

# Force diagnostics

            force_magnitude = float(
                np.linalg.norm(forces)
            )

            # If I have to see another mismatch datatype...
            net_force = float(
                np.linalg.norm(
                    np.sum(forces, axis=(0, 1))
                )
            )

# Store diagnostics

            self.diagnostics[cube_id] = {
                "activation": activation,

                "rest_volume": rest_volume,
                "current_volume": current_volume,
                "target_volume": target_volume,

                "volume_strain": float(volume_strain),
                "target_strain": float(target_strain),

                "pressure": float(pressure),

                "force_magnitude": force_magnitude,
                "net_force": net_force,

                "inverted_tetrahedra": inverted_count,
                "tetrahedron_count": len(volumes),

                "minimum_tetra_volume": minimum_tetra_volume,
                "maximum_tetra_volume": maximum_tetra_volume,
            }

    def print_diagnostics(self):
        print("\n VOLUMETRIC ACTUATION DIAGNOSTICS")

        for cube_id, values in self.diagnostics.items():

            print(
                f"Voxel {cube_id}: "
                f"activation={values['activation']:.3f}, "
                f"strain={values['volume_strain']:.5f}, "
                f"target={values['target_strain']:.5f}, "
                f"inverted={values['inverted_tetrahedra']}/"
                f"{values['tetrahedron_count']}, "
                f"pressure={values['pressure']:.2f} Pa, "
                f"force={values['force_magnitude']:.6f} N, "
                f"net={values['net_force']:.8f} N"
            )
                    # Ain't no way I'm typing out print for every single line
            print(
                f"  Tetrahedron volume range: "
                f"{values['minimum_tetra_volume']:.9f} "
                f"to "
                f"{values['maximum_tetra_volume']:.9f} m^3"
            )
