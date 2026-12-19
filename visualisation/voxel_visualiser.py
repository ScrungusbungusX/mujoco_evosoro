import itertools
import math
import numpy as np
import mujoco
from morphology.xml_generator import generate_mesh

class VoxelVisualiser:

    MATERIAL_COLOURS = {
        "structural": (0.35, 0.35, 0.35, 1.0),
        "soft": (0.2, 0.8, 1.0, 1.0),
        "active": (1.0, 0.25, 0.15, 1.0),
    }   # Wooooo name change variables that I forgot about
    
    #COLOURS = [
    #    (1.0, 0.2, 0.2, 1.0),
    #    (0.2, 0.8, 1.0, 1.0),
    #    (0.3, 1.0, 0.3, 1.0),
    #    (1.0, 0.8, 0.2, 1.0),
    #    (0.8, 0.3, 1.0, 1.0),
    #    (1.0, 0.5, 0.2, 1.0),
    #]

    def __init__(self, model, robot, rotation=0.0, line_width=0.004):
        self.model = model
        self.robot = robot
        self.rotation = rotation
        self.line_width = line_width

        (
            points,
            elements,
            voxel_vertex_map,
            voxel_element_map,  # Wth is this OCD structure
        ) = generate_mesh(robot, rotation=rotation)

        self.vertex_start = int(model.flex_vertadr[0])
        self.vertex_count = int(model.flex_vertnum[0])
        self.rest_vertices = np.asarray(points, dtype=float)

        if len(self.rest_vertices) != self.vertex_count:
            raise ValueError(
                "Generated mesh vertex count does not match "
                "the MuJoCo Flex vertex count."
            )

        self.voxel_edges = []
        self._build_edges(voxel_vertex_map)

        self.edge_count = sum(
            len(voxel["edges"])
            for voxel in self.voxel_edges
        )

        print("\n VOXEL VISUALISER")
        print(f"Flex vertex start: {self.vertex_start}")
        print(f"Flex vertex count: {self.vertex_count}")
        print(f"Total visual edges: {self.edge_count}")
    
    def _build_edges(self, voxel_vertex_map):
        # Undo the yaw rotation applied by generate_mesh()
        # episode_yaw is expressed in degrees
        angle = math.radians(self.rotation)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        inverse_rotation = np.array([
            [cos_a, sin_a, 0.0],
            [-sin_a, cos_a, 0.0],
            [0.0, 0.0, 1.0],
        ])

        centre = np.asarray(
            self.robot.start_position,
            dtype=float,
        )

        for cube_index, cube in enumerate(self.robot.cubes):
            vertex_ids = sorted(
                voxel_vertex_map[cube.cube_id]
            )

            world_positions = self.rest_vertices[vertex_ids]

            # Convert vertices back into unrotated coordinate system
            local_positions = (
                world_positions - centre
            ) @ inverse_rotation.T + centre

            minimum = np.min(local_positions, axis=0)
            maximum = np.max(local_positions, axis=0)

            corners = {}

            for corner in itertools.product((0, 1), repeat=3):
                target = np.array([
                    maximum[axis] if corner[axis] else minimum[axis]
                    for axis in range(3)
                ])

                distances = np.linalg.norm(
                    local_positions - target,
                    axis=1,
                )

                nearest = int(np.argmin(distances))

                if distances[nearest] > 1e-6:
                    raise ValueError(
                        f"Could not find corner for voxel "
                        f"{cube.cube_id}. "
                        f"Distance: {distances[nearest]:.9f}"
                    )

                corners[corner] = vertex_ids[nearest]

            edges = []

            for corner_a, corner_b in itertools.combinations(
                corners.keys(), 2
            ):

                differences = sum(
                    a != b
                    for a, b in zip(corner_a, corner_b)
                )

                if differences == 1:
                    edges.append((
                       corners[corner_a],
                       corners[corner_b],
                   ))

            self.voxel_edges.append({
                "cube_id": cube.cube_id,
                "edges": edges,
                "colour": self.MATERIAL_COLOURS[cube.voxel_type],
                #"colour": self.COLOURS[cube_index % len(self.COLOURS)],
            })

    def update(self, viewer, data, start_index=0):
        scene = viewer.user_scn

        if start_index < 0:
            raise ValueError("start_index cannot be negative.")

        required_edges = self.edge_count
        final_geom_count = start_index + required_edges
        # I'm genuinely sick of this viewer crashing for stupid reasons
        # NOTE actually this is the wrong file, move this crashout

        if final_geom_count > scene.maxgeom:
            raise RuntimeError(
                f"Voxel visualisation needs {final_geom_count} "
                f"scene geometries, but capacity is {scene.maxgeom}."
            )

        geom_index = start_index

        for voxel in self.voxel_edges:
            colour = voxel["colour"]

            for local_a, local_b in voxel["edges"]:

                vertex_a = self.vertex_start + local_a
                vertex_b = self.vertex_start + local_b

                position_a = data.flexvert_xpos[vertex_a]
                position_b = data.flexvert_xpos[vertex_b]

                geom = scene.geoms[geom_index]

                mujoco.mjv_connector(
                    geom,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    self.line_width,
                    position_a,
                    position_b,
                )

                geom.rgba[:] = colour

                geom_index += 1

        # Preserve all geometry before start_index
        scene.ngeom = geom_index

