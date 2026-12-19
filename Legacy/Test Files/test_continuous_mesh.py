import mujoco
import numpy as np
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml, generate_mesh

robot = generate_random_robot(
    cube_count=3,
    seed=42,    # Sure thats a number
    voxel_size=0.3,
    count=(4, 4, 4),
)

points, elements, voxel_vertex_map, voxel_element_map = generate_mesh(robot)
xml = generate_xml(robot)

print("Generated morphology")
print("--------------------")
print("Voxels:", robot.voxel_count)
print("Unique vertices:", len(points))
print("Tetrahedral elements:", len(elements))
print("Flex objects expected: 1")

print("\nLoading MuJoCo model...")

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

print("MuJoCo model loaded successfully")
print("Flex objects:", model.nflex)
print("Flex vertices:", model.nflexvert)
print("Flex elements:", model.nflexelem)

assert model.nflex == 1
assert model.nflexvert == len(points)
assert model.nflexelem == len(elements)

print("\nTesting simulation...")

mujoco.mj_forward(model, data)

initial_positions = data.flexvert_xpos.copy()

for _ in range(1000):
    mujoco.mj_step(model, data)

final_positions = data.flexvert_xpos.copy()

assert np.all(np.isfinite(final_positions))

movement = np.linalg.norm(
    final_positions - initial_positions
)

# It's my birthday
# I might have a hangover tomorrow for the meteing
# Probably not gonna see this comment
# Why am I working on this crap
# Seriously hwat confinved me to do this on my bday

print("Simulation completed")
print("Total vertex movement:", movement)

print("\nVoxel mapping:")
for voxel_id, vertex_ids in voxel_vertex_map.items():
    print(
        f"Voxel {voxel_id}: "
        f"{len(vertex_ids)} shared-mesh vertices, "
        f"{len(voxel_element_map[voxel_id])} tetrahedra"
    )

print("\nAll basic mesh tests passed.")

from pathlib import Path

output_path = Path("generated_continuous_robot.xml")
output_path.write_text(xml, encoding="utf-8")   # Note to self, utf

print(f"\nXML saved to: {output_path.resolve()}")
