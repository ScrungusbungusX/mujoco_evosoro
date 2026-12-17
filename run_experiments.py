from pathlib import Path
from morphology.cube import Cube
from morphology.robot import Robot
from morphology.experiments import run_experiments, save_results
from morphology.xml_generator import generate_xml

def create_vertical_robot():
    robot = Robot()
    robot.add_cube(Cube(cube_id=1, position=(0, 0, 0.5)))
    robot.add_cube(Cube(cube_id=2, position=(0, 0, 0.8)))
    robot.connect(1, 2, axis="z")

    return robot

def create_horizontal_robot():
    robot = Robot()
    robot.add_cube(Cube(cube_id=1, position=(-0.2, 0, 0.5)))
    robot.add_cube(Cube(cube_id=2, position=(0.2, 0, 0.5)))
    robot.connect(1, 2, axis="x")

    return robot

def create_mixed_stiffness_robot():
    robot = Robot()
    robot.add_cube(Cube(cube_id=1, position=(-0.2, 0, 0.5), young=1000))
    robot.add_cube(Cube(cube_id=2, position=(0.2, 0, 0.5), young=3000))
    robot.connect(1, 2, axis="x")

    return robot

def create_single_cube_robot(young):
    robot = Robot()
    robot.add_cube(
        Cube(
            cube_id=1,
            position=(0, 0, 0.5),
            young=young
        )
    )

    return robot

def save_morphology_xml(robot, filename):
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "generated"

    output_dir.mkdir(parents=True, exist_ok=True)

    filepath = output_dir / filename

    xml = generate_xml(robot)
    filepath.write_text(xml, encoding="utf-8")

    print(f"XML saved: {filepath}")

if __name__ == "__main__":

    #experiments = {
    #    "Single cube - 1000": create_single_cube_robot(1000),
    #    "Single cube - 2000": create_single_cube_robot(2000),
    #    "Single cube - 3000": create_single_cube_robot(3000),
    #    "Vertical equal stiffness": create_vertical_robot(),
    #    "Horizontal equal stiffness": create_horizontal_robot(),
    #    "Horizontal mixed stiffness": create_mixed_stiffness_robot(),
    #}

    stiffness_values = [1000, 1500, 2000, 2250, 2500, 2750, 3000, 3500, 4000]
    # In short use 3000 for a standard cube
    # This is for a rolling test not active movement
    experiments = {
        f"Single cube - {stiffness}": create_single_cube_robot(stiffness)
        for stiffness in stiffness_values
    }

    experiments.update({
        "Vertical equal stiffness": create_vertical_robot(),
        "Horizontal equal stiffness": create_horizontal_robot(),
        "Horizontal mixed stiffness": create_mixed_stiffness_robot(),
    })

    # Save every experimental morphology as an XML file
    for name, robot in experiments.items():
        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "")
            + ".xml"
        )

        save_morphology_xml(robot, filename)

    # Run experiments once and save results
    results = run_experiments(experiments, trials=3)
    save_results(results)
