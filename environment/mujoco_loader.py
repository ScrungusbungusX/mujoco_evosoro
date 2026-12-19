from pathlib import Path
import mujoco
from morphology.xml_generator import generate_xml

def load_xml_string(xml: str) -> mujoco.MjModel:
    # Load a MuJoCo model directly from generated XML
    return mujoco.MjModel.from_xml_string(xml)

def load_xml_file(filename: str | Path) -> mujoco.MjModel:
    # Load a MuJoCo model from an existing XML file
    path = Path(filename).resolve()

    if not path.exists():
        raise FileNotFoundError(f"MuJoCo XML file not found: {path}")

    return mujoco.MjModel.from_xml_path(str(path))

def load_robot_model(robot, save_xml_to=None) -> mujoco.MjModel:
    # Generate XML for a robot and load it into MuJoCo
    # Optionally saves the generated XML to a file
    xml = generate_xml(robot)

    if save_xml_to is not None:
        path = Path(save_xml_to).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(xml, encoding="utf-8")

        return load_xml_file(path)

    return load_xml_string(xml)

    # Unrelated note thank you for being the easiest part of this project so far
