from pathlib import Path
import mujoco
import numpy as np
from morphology.cube import Cube
from morphology.robot import Robot
from morphology.xml_generator import generate_xml
robot = Robot()

robot.add_cube(
    Cube(
        cube_id=1,
        position=(-0.2, 0, 0.5),
        young=1000
    )
)

robot.add_cube(
    Cube(
        cube_id=2,
        position=(0.2, 0, 0.5),
        young=3000
    )
)

robot.connect(1, 2, axis="x")

# Generate the XML
xml = generate_xml(robot)

output_path = Path("generated_connected_soft_cubes.xml")
output_path.write_text(xml)

print(f"Generated: {output_path}")

# Load the generated model
model = mujoco.MjModel.from_xml_path(str(output_path))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

print(f"Flex vertices: {model.nflexvert}")
print(f"Degrees of freedom: {model.nv}")

# Evaluate the robot
slope_angle = np.radians(10)

downhill = np.array([
    np.cos(slope_angle),
    0,
    -np.sin(slope_angle)
])

start_position = None

for step in range(5000):
    mujoco.mj_step(model, data)

    if step == 1999:
        start_position = data.flexvert_xpos.reshape(-1, 3).mean(axis=0)

final_position = data.flexvert_xpos.reshape(-1, 3).mean(axis=0)

displacement = np.dot(
    final_position - start_position,
    downhill
)

print("\n--- Generated robot evaluation ---")
print(f"Starting position: {start_position}")
print(f"Final position: {final_position}")
print(f"Slope displacement: {displacement:.9f} metres")
print(f"Average speed: {displacement / 3:.9f} m/s")
