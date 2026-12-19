import numpy as np
import itertools
import math
import random
import xml.etree.ElementTree as ET
from morphology.validation import validate_robot
from config.simulation_config import DEFAULT_SIMULATION

def vector_string(values):
    return " ".join(str(value) for value in values)

# Just do it please
def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )

def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))

def material_name(cube):
    # Return a string representation of a voxel type because dumb
    value = cube.voxel_type
    return value.value if hasattr(value, "value") else str(value)

# MESH GENERATION

# Oh joy... it's this again
# But now with a mesh
# I'm gonna jump off a bridge
def generate_mesh(robot, rotation=0.0):
    # EXPLAINATION TIME no seriously read this its important
    # Generate one continuous tetrahedral mesh from the voxel grid
    # Oh yeah I learned about """ thats a thing apparently at least for notepad

    """
    Returns:
        points:
            Unique world-space mesh vertices

        elements:
            Tetrahedral elements referencing points

        voxel_vertex_map:
            Mesh vertex IDs belonging to each voxel

        voxel_element_map:
            Tetrahedron IDs belonging to each voxel
    """

    # Good luck generating the mesh xml without this file btw
    # Originally it was to automate model building but I've ironically
    # became 100% dependent on it

    subdivisions = tuple(n - 1 for n in robot.cubes[0].count)

    if len(set(subdivisions)) != 1:
        raise ValueError(
            "Initial implementation requires equal subdivisions "
            "along all three voxel axes."
        )

    points = []
    elements = []
    point_lookup = {}

    voxel_vertex_map = {}
    voxel_element_map = {}

    rotation_radians = math.radians(rotation)
    cos_rotation = math.cos(rotation_radians)
    sin_rotation = math.sin(rotation_radians)
    # Math? In my computing? Outrageous!

    centre = np.asarray(robot.start_position, dtype=float)

    def get_point_id(global_coordinate):
        if global_coordinate in point_lookup:
            return point_lookup[global_coordinate]

        position = np.asarray([
            robot.start_position[axis]
            + (
                global_coordinate[axis] / subdivisions[axis] - 0.5
            ) * robot.voxel_size
            for axis in range(3)
        ], dtype=float)

        offset = position - centre

        rotated = np.array([
            cos_rotation * offset[0] - sin_rotation * offset[1],
            sin_rotation * offset[0] + cos_rotation * offset[1],
            offset[2],
        ])

    # Oh yeah quick shoutout to some random yt video explaining how I could code this
    # I would paste the link but I'm not sure I'm allowed to and also because I lost it

        position = centre + rotated

        point_id = len(points)

        points.append(position.tolist())
        point_lookup[global_coordinate] = point_id

        return point_id

    permutations = list(itertools.permutations(range(3)))

    for voxel in robot.cubes:

        voxel_id = voxel.cube_id
        gx, gy, gz = voxel.grid_position

        voxel_vertex_map[voxel_id] = set()
        voxel_element_map[voxel_id] = []

        nx, ny, nz = subdivisions

        # Generate all vertices belonging to this voxel
        for z in range(nz + 1):
            for y in range(ny + 1):
                for x in range(nx + 1):

                    global_coordinate = (
                        gx * nx + x,
                        gy * ny + y,
                        gz * nz + z,
                    )

                    point_id = get_point_id(global_coordinate)

                    voxel_vertex_map[voxel_id].add(point_id)

        # Split each small grid cell into six tetrahedra
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):

                    origin = (x, y, z)

                    for permutation in permutations:

                        p0 = origin

                        p1 = list(p0)
                        p1[permutation[0]] += 1
                        p1 = tuple(p1)

                        p2 = list(p1)
                        p2[permutation[1]] += 1
                        p2 = tuple(p2)

                        p3 = (
                            x + 1,
                            y + 1,
                            z + 1,
                        )

            # What you are about to see cost me AN ENTIRE FUCKING WEEK
            # I never ever EVER want to use a mesh EVER again
            # It's reached a point I don't even understand it anymore
            # It melted my brain with this

                        local_coordinates = (
                            p0, p1, p2, p3
                        )

                        global_coordinates = [
                            (
                                gx * nx + coordinate[0],
                                gy * ny + coordinate[1],
                                gz * nz + coordinate[2],
                            )
                            for coordinate in local_coordinates
                        ]

                        tetra = [
                            get_point_id(coordinate)
                            for coordinate in global_coordinates
                        ]

                        a = points[tetra[1]]
                        b = points[tetra[2]]
                        c = points[tetra[3]]
                        origin_point = points[tetra[0]]

                        va = tuple(
                            a[i] - origin_point[i]
                            for i in range(3)
                        )

                        vb = tuple(
                            b[i] - origin_point[i]
                            for i in range(3)
                        )

                        vc = tuple(
                            c[i] - origin_point[i]
                            for i in range(3)
                        )

                        signed_volume = dot(
                            va,
                            cross(vb, vc),
                        )

                        if signed_volume < 0:
                            tetra[1], tetra[2] = (
                                tetra[2],
                                tetra[1],
                            )

                        if signed_volume == 0:
                            raise ValueError(
                                "Degenerate tetrahedron generated."
                            )   # Sounds funny

                        element_id = len(elements)

                        elements.append(tetra)
                        # I'm just gonna pretend to understand how tf Mujoco processes
                        # that stupid xml file because its just a long string of gibberish
                        # numbers now that somehow magically fluked and works
                        voxel_element_map[voxel_id].append(
                            element_id
                        )

    voxel_vertex_map = {
        voxel_id: sorted(vertex_ids)
        for voxel_id, vertex_ids in voxel_vertex_map.items()
    }

    return (
        points,
        elements,
        voxel_vertex_map,
        voxel_element_map,
    )

# SHARED XML HELPERS
def add_elasticity(parent, cube):
    # Add elasticity to a Flex or FlexComp

    ET.SubElement(
        parent,
        "elasticity",                   # I got the poison, I got the remedy
        young=str(cube.young),          # I got the pulsating rhythmical remedy
        poisson=str(cube.poisson),
        damping=str(cube.damping),
    )

def add_contact(parent, cube, contype=1, conaffinity=1):
    # Add contact configuration
    ET.SubElement(
        parent,
        "contact",
        condim=str(cube.contact_dimension),
        selfcollide=str(cube.self_collision),
        contype=str(contype),
        conaffinity=str(conaffinity),
    )


def create_xml_root(slope=True, slope_angle=10.0):
    # Create the MuJoCo model structure
    slope_radians = (
        math.radians(slope_angle)
        if slope
        else 0.0
    )

    root = ET.Element(
        "mujoco",
        model="generated_voxel_robot",
    )

    ET.SubElement(
        root,
        "compiler",
        angle="radian",
    )   # Screw you for giving me the wrong angle btw

    ET.SubElement(
        root,
        "option",
        timestep="0.001",
        integrator="discrete",
    )   # Apparently integrator is needed... Idfk...

    worldbody = ET.SubElement(root, "worldbody")

    ET.SubElement(
        worldbody,
        "light",
        pos="0 0 3",
        dir="0 0 -1",
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size="5 5 0.1",
        pos="0 0 0",
        rgba="0.7 0.7 0.7 1",
        euler=f"0 {slope_radians} 0",
    )

    return root, worldbody

# LEGACY SINGLE-FLEX GENERATION
# I'm just keeping everything with this file
# Mostly because of the AIs tbh but this file has probably been the most reworked of any
def generate_uniform_xml(
    robot,
    points,
    elements,
    slope=True,
    slope_angle=10.0,
):
    # Generate the original single-Flex configuration
    # The first voxel's physical properties apply to the entire mesh
    # So this gets obsoleted now that I'm doing multiple cube types

    root, worldbody = create_xml_root(
        slope=slope,
        slope_angle=slope_angle,
    )

    total_mass = sum(
        cube.mass for cube in robot.cubes
    )

    cube = robot.cubes[0]

    flexcomp = ET.SubElement(
        worldbody,
        "flexcomp",
        name="robot",
        type="direct",
        dim="3",
        point=vector_string(
            coordinate
            for point in points
            for coordinate in point
        ),
        element=vector_string(
            index
            for tetra in elements
            for index in tetra
        ),
        mass=str(total_mass),
        radius=str(cube.radius),
        rgba=str(cube.rgba),
    )

    add_contact(flexcomp, cube)
    add_elasticity(flexcomp, cube)

    ET.indent(root, space="    ")

    return ET.tostring(root, encoding="unicode")

# FLEX GENERATION

def group_elements_by_material(robot, voxel_element_map):
    # Group tetrahedral elements according to their voxel stuff
    groups = {}

    for cube in robot.cubes:

        name = material_name(cube)

        if name not in groups:
            groups[name] = {
                "cube": cube,
                "elements": [],
                "voxels": [],
            }

        groups[name]["voxels"].append(cube.cube_id)

        groups[name]["elements"].extend(
            voxel_element_map[cube.cube_id]
        )

    for name, group in groups.items():
        group["elements"] = sorted(
            set(group["elements"])
        )

        if not group["elements"]:
            raise ValueError(
                f"Material group '{name}' contains no tetrahedra."
            )

    return groups

def generate_heterogeneous_xml(
    robot,
    points,
    elements,
    voxel_element_map,
    slope=True,
    slope_angle=10.0,
):

    # Generate a heterogeneous robot using native MuJoCo Flex objects
    # Okay here's the interesting part:
    """
        1. FlexComp creates all vertex bodies
        2. The base FlexComp owns the robot's mass and collision geometry
        3. Its elasticity is zero, don't question it
        4. Additional Flex objects share its vertex bodies
        5. Each type Flex contains *only* its assigned tetrahedra
        6. Each Flex has its own elasticity
    """
    # You got all that? Pretty sure this file stole years off my lifespan

    root, worldbody = create_xml_root(
        slope=slope,
        slope_angle=slope_angle,
    )

    groups = group_elements_by_material(
        robot,
        voxel_element_map,
    )

    if not groups:
        raise ValueError("No material groups were generated.")

    # VALIDATION

    reference_cube = robot.cubes[0]

    for cube in robot.cubes:

        if not math.isclose(
            cube.radius,
            reference_cube.radius,
        ):
            raise ValueError(
                "Heterogeneous generation requires identical "
                "voxel radii."
            )

        if cube.contact_dimension != reference_cube.contact_dimension:
            raise ValueError(
                "Heterogeneous generation requires identical "
                "contact dimensions."
            )

        if cube.self_collision != reference_cube.self_collision:
            raise ValueError(
                "Heterogeneous generation requires identical "
                "self-collision settings."
            )

    # Ensure every tetrahedron belongs to exactly one material
    assigned_elements = [
        element_id
        for group in groups.values()
        for element_id in group["elements"]
    ]

    if sorted(assigned_elements) != list(range(len(elements))):
        raise ValueError(
            "Material groups do not partition the complete mesh."
        )

    # SHARED VERTEX CREATION AND COLLISION FLEX

    total_mass = sum(
        cube.mass for cube in robot.cubes
    )

    first_cube = robot.cubes[0]

    # This FlexComp creates the complete set of vertex bodies
    # Every mesh vertex is referenced by its complete element list
    # Material elasticity is supplied by the additional Flex objects below
    # Its contact remains enabled, providing one collision 
    # representation for the complete robot
    # And idk how Flex works since its built into the program, I just use it

    flexcomp = ET.SubElement(
        worldbody,
        "flexcomp",
        name="robot",
        type="direct",
        dim="3",
        point=vector_string(
            coordinate
            for point in points
            for coordinate in point
        ),
        element=vector_string(
            index
            for tetra in elements
            for index in tetra
        ),
        mass=str(total_mass),
        radius=str(first_cube.radius),
        rgba="0 0 0 0",
    )

    add_contact(
        flexcomp,
        first_cube,
        contype=1,
        conaffinity=1,
    )

    # Zero elasticity on the base collision Flex
    ET.SubElement(
        flexcomp,
        "elasticity",
        young="0",
        poisson="0",
        damping="0",
    )

    # MATERIAL FLEX OBJECTS
    deformable = ET.SubElement(
        root,
        "deformable",
    )

    # flexcomp direct points generate bodies named:
    # robot_0, robot_1, robot_2, ...
    # The complete mesh above references every point, so all
    # these bodies should exist. Should.

    body_names = [
        f"robot_{index}"
        for index in range(len(points))
    ]

    # flexcomp places each vertex at the origin of its own body
    vertex_coordinates = [0.0] * (len(points) * 3)

    for material_index, (name, group) in enumerate(groups.items()):

        cube = group["cube"]

        flex_name = f"robot_material_{material_index}"

        # Each material Flex references the shared vertex bodies
        # but contains only the tetrahedra assigned to that material

        flex = ET.SubElement(
            deformable,
            "flex",
            name=flex_name,
            dim="3",
            radius=str(cube.radius),
            rgba=str(cube.rgba),
            body=vector_string(body_names),
            vertex=vector_string(vertex_coordinates),
            element=vector_string(
                index
                for element_id in group["elements"]
                for index in elements[element_id]
            ),
        )

        # Disable collisions on material Flex objects
        # The complete base FlexComp handles collision instead
        add_contact(
            flex,
            cube,
            contype=0,
            conaffinity=0,
        )

        # Actual elasticity part
        add_elasticity(flex, cube)

        print(
            f"Material Flex '{flex_name}': "
            f"type={name}, "
            f"young={cube.young}, "
            f"voxels={len(group['voxels'])}, "
            f"tetrahedra={len(group['elements'])}"
        )

    # DIAGNOSTICS
    # IE more copy paste

    print("\n FLEX GENERATION")
    print("Mesh vertices:", len(points))
    print("Mesh tetrahedra:", len(elements))
    print("Material groups:", len(groups))
    print("Total mass:", total_mass)
    print("Shared vertex bodies:", len(body_names))
    print("Base Flex elasticity: 0 Pa")
    print("Base Flex collision: enabled")
    print("Material Flex collision: disabled")

    ET.indent(root, space="    ")

    return ET.tostring(root, encoding="unicode")

#rotation = random.uniform(0.0, 360.0)

# XML GENERATOR
def generate_xml(
    robot,
    #slope=True,
    #slope_angle=10.0,
    slope = DEFAULT_SIMULATION.use_slope,
    slope_angle = DEFAULT_SIMULATION.slope_angle,    
    rotation=0.0,
    #rotation=rotation,
    heterogeneous=False,    # I genuinely had to go lookup the spelling for this
):

    # Generate MuJoCo XML for a voxel robot
    # Reminder to self to move this into a readme so if anyone else wants to use it
    # they actually know what the terminal commands are

    """
    Arguments:
        slope - whether to enable the sloped floor
        slope_angle - floor angle in degrees
        rotation - robot yaw in degrees

        heterogeneous:
            False:
                Original single-Flex configuration
                First voxel's elasticity applies to the whole robot

            True:
                'Experimental' heterogeneous configuration
                Each material group receives its own Flex object
                sharing the same vertex bodies
    """

    errors = validate_robot(robot)

    if errors:
        raise ValueError(
            "Cannot generate XML for invalid morphology:\n"
            + "\n".join(errors)
        )   # Cost me 3 hours of my life thanks to syntax

    points, elements, _, voxel_element_map = generate_mesh(
        robot,
        rotation=rotation,
        #rotation = random.uniform(0.0, 360.0),
    )

    if not points or not elements:
        raise ValueError("Generated mesh is empty.")
    # heterogeneous heterogeneous heterogeneous heterogeneous heterogeneous heterogeneous
    if heterogeneous:
        return generate_heterogeneous_xml(
            robot=robot,
            points=points,
            elements=elements,
            voxel_element_map=voxel_element_map,
            slope=slope,
            slope_angle=slope_angle,
        )

    return generate_uniform_xml(
        robot=robot,
        points=points,
        elements=elements,
        slope=slope,
        slope_angle=slope_angle,
    )

# But in short this file sucks but I also need it
# and I just really don't like the mesh
# but it has no gaps, so I tolerate this crap
