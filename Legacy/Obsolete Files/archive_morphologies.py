import csv
import json
import random
import shutil
import time
from pathlib import Path

from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml
from evaluation.morphology_evaluator import evaluate_passive_movement

# Configuration

PROJECT_ROOT = Path(__file__).resolve().parent

ARCHIVE_DIR = Path("archive_deformation")
CANDIDATES_DIR = ARCHIVE_DIR / "candidates"
ELITE_DIR = ARCHIVE_DIR / "elite"
RESULTS_FILE = ARCHIVE_DIR / "results.csv"
ELITE_RESULTS_FILE = ELITE_DIR / "elite_results.csv"

CANDIDATES_PER_RUN = 50
ELITE_COUNT = 10
MIN_CUBES = 4
MAX_CUBES = 5
MINIMUM_DIMENSIONS = (0.30, 0.30, 0.30)
MAXIMUM_DIMENSIONS = (0.50, 0.50, 0.50)

# Existing evaluator settings
SIMULATION_STEPS = 5000
START_STEP = 1999
SLOPE_ANGLE = 10.0

# Existing generator settings
FLEX_GRID_COUNT = (4, 4, 4)

# Archive setup
def prepare_directories():
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    ELITE_DIR.mkdir(parents=True, exist_ok=True)

def get_next_candidate_id():
    existing_ids = []

    for path in CANDIDATES_DIR.glob("candidate_*.json"):
        try:
            existing_ids.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue

    if RESULTS_FILE.exists():
        with RESULTS_FILE.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            for row in csv.DictReader(file):
                try:
                    existing_ids.append(int(row["candidate_id"]))
                except (KeyError, ValueError):
                    continue

    return max(existing_ids, default=0) + 1

# Morphology storage
# Because this robot is so arse at its job and definitely needs it
def serialize_robot(robot):
    return {
        "cubes": [
            {
                "cube_id": cube.cube_id,
                "position": list(cube.position),
                "dimensions": list(cube.dimensions),
                "count": list(cube.count),
                "mass": cube.mass,
                "radius": cube.radius,
                "young": cube.young,
                "poisson": cube.poisson,
                "damping": cube.damping,
                "contact_dimension": cube.contact_dimension,
                "self_collision": cube.self_collision,
                "rgba": cube.rgba,
            }
            for cube in robot.cubes
        ],
        "connections": [
            list(connection)
            for connection in robot.connections
        ],
    }

def save_candidate(candidate_id, robot, seed, xml):
    filename = f"candidate_{candidate_id:06d}"

    xml_path = CANDIDATES_DIR / f"{filename}.xml"
    json_path = CANDIDATES_DIR / f"{filename}.json"

    xml_path.write_text(xml, encoding="utf-8")

    metadata = {
        "candidate_id": candidate_id,
        "seed": seed,
        "cube_count": len(robot.cubes),
        "robot": serialize_robot(robot),
        "evaluation": None,
        "evaluation_time": None,
        "status": "generated",
        "error": None,
    }

    json_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    return xml_path, json_path, metadata

# Results CSV

CSV_FIELDS = [
    "candidate_id",
    "seed",
    "cube_count",
    "displacement",
    "average_speed",
    "fitness",
    "evaluation_time",
    "mean_abs_strain",
    "max_abs_strain",
    "p95_abs_strain",
    "extreme_strain_fraction",
    "status",
    "error",
]

def append_result(row):
    if RESULTS_FILE.exists():
        with RESULTS_FILE.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            reader = csv.DictReader(file)
            existing_fields = reader.fieldnames or []
            existing_rows = list(reader)

        # Upgrade an older CSV if its columns have changed
        # Defo not because I pissed about with measurements so much
        if existing_fields != CSV_FIELDS:
            temporary_file = RESULTS_FILE.with_suffix(".tmp")

            with temporary_file.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=CSV_FIELDS,
                    extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(existing_rows)

            temporary_file.replace(RESULTS_FILE)

    file_exists = RESULTS_FILE.exists()

    with RESULTS_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

# Candidate generation and evaluation
def evaluate_candidate(candidate_id, seed):
    cube_count = random.randint(MIN_CUBES, MAX_CUBES)

    print(
        f"\nCandidate {candidate_id:06d} "
        f"| Cubes={cube_count} "
        f"| Seed={seed}"
    )

    robot = None
    xml_path = None
    json_path = None
    metadata = None

    try:
        robot = generate_random_robot(
            cube_count=cube_count,
            seed=seed,
            count=FLEX_GRID_COUNT,
            minimum_dimensions=MINIMUM_DIMENSIONS,
            maximum_dimensions=MAXIMUM_DIMENSIONS,
            mass=0.5,
            young=3000.0,
            poisson=0.2,
            damping=0.001,
        )

        xml = generate_xml(robot)

        xml_path, json_path, metadata = save_candidate(
            candidate_id,
            robot,
            seed,
            xml
        )

        start_time = time.perf_counter()

        metrics = evaluate_passive_movement(
            robot,
            simulation_steps=SIMULATION_STEPS,
            start_step=START_STEP,
            slope_angle=SLOPE_ANGLE,
        )

        evaluation_time = time.perf_counter() - start_time

        # Use the existing fitness calculation
        fitness = (
            metrics["displacement"] * 100.0
            - 0.25 * max(0, len(robot.cubes) - 1)
        )

        metadata["evaluation"] = metrics
        metadata["evaluation"]["fitness"] = fitness
        metadata["evaluation_time"] = evaluation_time
        metadata["status"] = "evaluated"

        json_path.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

        row = {
            "candidate_id": candidate_id,
            "seed": seed,
            "cube_count": len(robot.cubes),
            "displacement": metrics["displacement"],
            "average_speed": metrics["average_speed"],
            "fitness": fitness,
            "evaluation_time": round(evaluation_time, 3),
            "mean_abs_strain": metrics["mean_abs_strain"],
            "max_abs_strain": metrics["max_abs_strain"],
            "p95_abs_strain": metrics["p95_abs_strain"],
            "extreme_strain_fraction": metrics["extreme_strain_fraction"],
            "status": "evaluated",
            "error": "",
        }

        append_result(row)
        # Why did I bother making it look pretty
        print(f"  Displacement: {metrics['displacement']:.6f} m")
        print(f"  Speed:        {metrics['average_speed']:.6f} m/s")
        print(f"  Fitness:      {fitness:.6f}")
        print(f"  Time:         {evaluation_time:.2f}s")
        print(f"  Saved:        {xml_path.name}")

        return row

    except Exception as error:
        message = str(error)

        print(f"  FAILED: {message}")

        if metadata is not None and json_path is not None:
            metadata["status"] = "failed"
            metadata["error"] = message

            json_path.write_text(
                json.dumps(metadata, indent=4),
                encoding="utf-8"
            )

        append_result({
            "candidate_id": candidate_id,
            "seed": seed,
            "cube_count": cube_count,
            "displacement": "",
            "average_speed": "",
            "fitness": "",
            "evaluation_time": "",
            "mean_abs_strain": "",
            "max_abs_strain": "",
            "p95_abs_strain": "",
            "extreme_strain_fraction": "",
            "status": "failed",
            "error": message,
        })

        return None

# Elite selection
# Not a Halo reference (it is)
def update_elite_archive():
    if not RESULTS_FILE.exists():
        print("No results available for elite selection.")
        return

    with RESULTS_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    successful = [
        row for row in rows
        if row["status"] == "evaluated"
    ]

    successful.sort(
        key=lambda row: float(row["fitness"]),
        reverse=True
    )

    selected = successful[:ELITE_COUNT]

    # Remove old elite files before rebuilding the shortlist
    for path in ELITE_DIR.iterdir():
        if path.is_file():
            path.unlink()

    for rank, row in enumerate(selected, start=1):
        candidate_id = int(row["candidate_id"])
        source_name = f"candidate_{candidate_id:06d}"

        source_xml = CANDIDATES_DIR / f"{source_name}.xml"
        source_json = CANDIDATES_DIR / f"{source_name}.json"

        elite_name = f"elite_{rank:03d}"

        if source_xml.exists():
            shutil.copy2(
                source_xml,
                ELITE_DIR / f"{elite_name}.xml"
            )

        if source_json.exists():
            shutil.copy2(
                source_json,
                ELITE_DIR / f"{elite_name}.json"
            )

        row["elite_rank"] = rank

        print(
            f"Elite {rank:02d}: Candidate {candidate_id:06d} "
            f"| Fitness={float(row['fitness']):.4f}"
        )

    if selected:
        fields = CSV_FIELDS + ["elite_rank"]

        with ELITE_RESULTS_FILE.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fields,
                extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(selected)

    print(f"\nElite archive updated: {len(selected)} candidates")

def main():
    prepare_directories()

    first_id = get_next_candidate_id()

    print("Starting morphology archive run")
    print(f"Candidates: {CANDIDATES_PER_RUN}")
    print(f"Cube range: {MIN_CUBES}–{MAX_CUBES}")
    print(f"Dimensions: {MINIMUM_DIMENSIONS}–{MAXIMUM_DIMENSIONS}")
    print(f"First candidate ID: {first_id}")

    run_start = time.perf_counter()

    successful = 0
    failed = 0

    for index in range(CANDIDATES_PER_RUN):
        candidate_id = first_id + index
        seed = random.randrange(0, 2**32)

        result = evaluate_candidate(candidate_id, seed)

        if result is not None:
            successful += 1
        else:
            failed += 1

        print(
            f"\nProgress: {index + 1}/{CANDIDATES_PER_RUN} "
            f"| Successful={successful} "
            f"| Failed={failed}"
        )

    total_time = time.perf_counter() - run_start

    print("\n========== RUN SUMMARY ==========")
    print(f"Successful: {successful}")
    print(f"Failed:     {failed}")
    print(f"Total time: {total_time / 60:.2f} minutes")

    update_elite_archive()

if __name__ == "__main__":
    main()
