from pathlib import Path
import mujoco
from morphology.generator import generate_random_robot
from morphology.validation import validate_robot
from morphology.xml_generator import generate_xml

def main():
    print("Generating random morphology...")

    robot = generate_random_robot(
        cube_count=3,
        seed=42,
    )

    print("\nGenerated cubes:")

    for cube in robot.cubes:
        print(
            f"Cube {cube.cube_id}: "
            f"position={cube.position}, "
            f"dimensions={cube.dimensions}, "
            f"stiffness={cube.young}"
        )

    print("\nConnections:")

    for connection in robot.connections:
        print(connection)

    errors = validate_robot(robot)

    if errors:
        print("\nValidation failed:")

        for error in errors:
            print(f"- {error}")

        return

    print("\nMorphology validation passed.")

    xml = generate_xml(robot)

    output_path = Path("generated/random_morphology.xml")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(xml)

    print(f"\nXML written to: {output_path}")

    print("\nLoading morphology into MuJoCo...")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    print("MuJoCo model loaded successfully.")
    print(f"Flex vertices: {model.nflexvert}")
    print(f"Equality constraints: {model.neq}")

    print("\nGenerator test completed.")

if __name__ == "__main__":
    main()
