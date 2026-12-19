from morphology.xml_generator import generate_mesh
import mujoco
import numpy as np
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml

robot = generate_random_robot(
    cube_count=2,
    seed=42,
    voxel_size=0.3,
    count=(4, 4, 4),
    mass=0.5,
)

# Explicitly assign different materials
robot.cubes[0].voxel_type = "structural"
robot.cubes[0].young = 30000.0
robot.cubes[0].poisson = 0.2
robot.cubes[0].damping = 0.001

robot.cubes[1].voxel_type = "soft"
robot.cubes[1].young = 3000.0
robot.cubes[1].poisson = 0.2
robot.cubes[1].damping = 0.001

points, elements, voxel_vertex_map, voxel_element_map = generate_mesh(robot)

xml = generate_xml(
    robot,
    slope=False,
    heterogeneous=True,)

with open("heterogeneous_test.xml", "w") as file:
    file.write(xml)

print("XML generated.")

model = mujoco.MjModel.from_xml_string(xml)

for flex_id in range(model.nflex):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_FLEX,
        flex_id,
    )

    print(
        f"Flex {flex_id}: "
        f"name={name}, "
        f"vertices={model.flex_vertnum[flex_id]}, "
        f"elements={model.flex_elemnum[flex_id]}, "
        f"elasticity={model.flex_elemnum[flex_id]}"
    )

#for body_id in range(model.nbody):
#    name = mujoco.mj_id2name(
#        model,
#        mujoco.mjtObj.mjOBJ_BODY,
#        body_id,
#    )
#    if name and name.startswith("robot"):
#        print(body_id, name)

data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

# Map generated vertex bodies to their initial positions
body_ids = np.arange(1, len(points) + 1)

initial_positions = data.xpos[body_ids].copy()

def calculate_voxel_deformation(voxel_id):
    vertex_ids = voxel_vertex_map[voxel_id]
    positions = data.xpos[np.asarray(vertex_ids) + 1]

    original = np.asarray(points)[vertex_ids]

    original_distances = np.linalg.norm(
        original[:, None, :] - original[None, :, :],
        axis=2,
    )

    current_distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :],
        axis=2,
    )

    difference = current_distances - original_distances

    return float(np.sqrt(np.mean(difference ** 2)))

# Allow the robot to settle under gravity
settle_steps = 2500

for _ in range(settle_steps):
    mujoco.mj_step(model, data)

print("\nDeformation after settling:")

for cube in robot.cubes:
    print(
        f"Voxel {cube.cube_id} "
        f"({cube.voxel_type}): "
        f"{calculate_voxel_deformation(cube.cube_id):.8f} m"
    )

# Apply a controlled force to the structural voxel
structural_cube = next(
    cube for cube in robot.cubes
    if str(cube.voxel_type) in ("structural", "VoxelType.STRUCTURAL"))

structural_vertices = voxel_vertex_map[
    structural_cube.cube_id]

force = np.array([0.5, 0.0, 0.0])

target_bodies = np.asarray(structural_vertices) + 1

distributed_force = force / len(target_bodies)

np.add.at(
    data.xfrc_applied[:, :3],
    target_bodies,
    distributed_force,
)

# Record deformation before applying the force
before_force = {
    cube.cube_id: calculate_voxel_deformation(cube.cube_id)
    for cube in robot.cubes}

# Simulate the applied force
for _ in range(1000):
    mujoco.mj_step(model, data)

print("\nDeformation after structural force:")

for cube in robot.cubes:
    after = calculate_voxel_deformation(cube.cube_id)

    print(
        f"Voxel {cube.cube_id} "
        f"({cube.voxel_type}): "
        f"before={before_force[cube.cube_id]:.8f} m, "
        f"after={after:.8f} m")

print("\nMaterial deformation test completed.")
