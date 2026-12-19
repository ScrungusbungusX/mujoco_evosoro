import mujoco
import numpy as np
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml

robot = generate_random_robot(
    cube_count=3,
    seed=42,
    voxel_size=0.3,
    count=(4, 4, 4),
)

xml = generate_xml(robot)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print("\n FLEX MODEL INSPECTION")

print(f"MuJoCo version: {mujoco.__version__}")
print(f"Flex objects: {model.nflex}")
print(f"Flex vertices: {model.nflexvert}")
print(f"Flex elements: {model.nflexelem}")
print(f"Bodies: {model.nbody}")
print(f"Joints: {model.njnt}")
print(f"Position DOFs: {model.nv}")

flex_id = 0

vertex_start = model.flex_vertadr[flex_id]
vertex_count = model.flex_vertnum[flex_id]

print("\n VERTEX INFORMATION")

print(f"Vertex start: {vertex_start}")
print(f"Vertex count: {vertex_count}")

for vertex_id in range(vertex_start, vertex_start + min(vertex_count, 10)):

    body_id = model.flex_vertbodyid[vertex_id]
    position = data.flexvert_xpos[vertex_id]

    print(
        f"Vertex {vertex_id}: "
        f"Body {body_id}, "
        f"Position {np.round(position, 4)}"
    )

print("\n BODY INFORMATION")

for body_id in range(1, model.nbody):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id
    )

    joint_start = model.body_jntadr[body_id]
    joint_count = model.body_jntnum[body_id]

    print(
        f"Body {body_id}: {name}, "
        f"Joints: {joint_count}"
    )

    for joint_index in range(
        joint_start,
        joint_start + joint_count
    ):

        joint_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_index
        )

        dof_address = model.jnt_dofadr[joint_index]

        print(
            f"    Joint: {joint_name}, "
            f"DOF address: {dof_address}"
        )

print("\n FORCE ARRAY")
print("Applied force array shape:", data.xfrc_applied.shape)
print("\nInspection complete.")
