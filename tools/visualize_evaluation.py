"""Render the selected evaluation as a 3D Sionna scene animation."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"
GIF_FPS = 4.0
RENDER_RESOLUTION = (700, 700)
RENDER_SAMPLES = 32

from sionna.rt import Camera  # noqa: E402

from uav_rl.scene import UAVScene  # noqa: E402


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing configuration file: {path}")

    with path.open("r", encoding="utf-8") as input_file:
        return yaml.safe_load(input_file)


def load_trajectory(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation trajectory: {path}")

    with path.open("r", encoding="utf-8", newline="") as input_file:
        trajectory = list(csv.DictReader(input_file))

    if not trajectory:
        raise ValueError(f"Evaluation trajectory is empty: {path}")

    return trajectory


def resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_selected_run_directory() -> Path:
    baseline_config = load_config(CONFIG_PATH)
    experiment_config = baseline_config["experiment"]

    return (
        resolve_project_path(experiment_config["output_root"])
        / experiment_config["run_name"]
    )


def create_scene(config: dict) -> UAVScene:
    scene_config = config["scene"]
    uav_config = config["uav"]

    uav_scene = UAVScene(
        scene_path=resolve_project_path(scene_config["path"]),
        frequency_hz=scene_config["frequency_hz"],
        initial_uav_position=uav_config["initial_position"],
        user_positions=config["users"]["positions"],
        building_bounds_path=resolve_project_path(
            scene_config["building_bounds_path"]
        ),
        minimum_altitude_m=uav_config["minimum_altitude_m"],
        maximum_altitude_m=uav_config["maximum_altitude_m"],
        horizontal_clearance_m=uav_config["horizontal_clearance_m"],
        vertical_clearance_m=uav_config["vertical_clearance_m"],
    )
    uav_scene.load()

    # Make the radio devices easier to see in the wide overhead view.
    uav_scene.uav.display_radius = 4.0
    for user in uav_scene.users:
        user.display_radius = 4.0

    return uav_scene


def create_camera(
    config: dict,
    trajectory: list[dict[str, str]],
) -> Camera:
    positions = [config["uav"]["initial_position"]]
    positions.extend(config["users"]["positions"])
    positions.extend(
        [
            float(row["uav_x"]),
            float(row["uav_y"]),
            float(row["uav_z"]),
        ]
        for row in trajectory
    )

    x_values = [float(position[0]) for position in positions]
    y_values = [float(position[1]) for position in positions]
    center_x = (min(x_values) + max(x_values)) / 2.0
    center_y = (min(y_values) + max(y_values)) / 2.0
    horizontal_span = max(
        max(x_values) - min(x_values),
        max(y_values) - min(y_values),
        100.0,
    )

    # A slightly angled overhead camera makes building heights visible while
    # keeping the complete UAV route and all users inside the frame.
    camera_position = [
        center_x - 0.35 * horizontal_span,
        center_y - 0.55 * horizontal_span,
        1.65 * horizontal_span,
    ]

    return Camera(
        position=camera_position,
        look_at=[center_x, center_y, 0.0],
    )


def add_information_panel(image_path: Path, row: dict[str, str]) -> None:
    with Image.open(image_path) as rendered_image:
        image = rendered_image.convert("RGB")

    panel_height = 58
    framed_image = Image.new(
        "RGB",
        (image.width, image.height + panel_height),
        color=(245, 245, 245),
    )
    framed_image.paste(image, (0, panel_height))

    draw = ImageDraw.Draw(framed_image)
    draw.text(
        (14, 10),
        (
            f"Step {int(row['step'])} | action: {row['action']} | "
            f"rate: {float(row['rate_mbps']):.2f} Mbps"
        ),
        fill=(10, 10, 10),
    )
    draw.text(
        (14, 32),
        (
            f"reward: {float(row['reward']):.3f} | "
            f"altitude: {float(row['uav_z']):.1f} m | "
            f"valid movement: {row['movement_valid']}"
        ),
        fill=(10, 10, 10),
    )
    framed_image.save(image_path)


def create_gif(frame_paths: list[Path], output_path: Path) -> None:
    duration_ms = round(1000.0 / GIF_FPS)
    images = [Image.open(path).convert("RGB") for path in frame_paths]

    try:
        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )
    finally:
        for image in images:
            image.close()


def main() -> None:
    run_directory = get_selected_run_directory()

    # The configuration stored with the run describes the exact experiment
    # being animated, even if baseline.yaml was edited afterward.
    config = load_config(run_directory / "config.yaml")
    trajectory = load_trajectory(
        run_directory / "evaluation_trajectory.csv"
    )

    print("Loading the Sionna scene...")
    uav_scene = create_scene(config)
    camera = create_camera(config, trajectory)
    gif_path = run_directory / "evaluation_animation.gif"

    with TemporaryDirectory(prefix="uav_sionna_frames_") as temporary_dir:
        temporary_directory = Path(temporary_dir)
        frame_paths = []

        for frame_index, row in enumerate(trajectory, start=1):
            position = [
                float(row["uav_x"]),
                float(row["uav_y"]),
                float(row["uav_z"]),
            ]
            if not uav_scene.move_uav(position):
                raise ValueError(
                    f"Saved UAV position is invalid at step {row['step']}: "
                    f"{position}"
                )

            frame_path = temporary_directory / f"frame_{frame_index:03d}.png"
            uav_scene.scene.render_to_file(
                camera=camera,
                filename=str(frame_path),
                resolution=RENDER_RESOLUTION,
                num_samples=RENDER_SAMPLES,
                show_devices=True,
                show_orientations=False,
            )
            add_information_panel(frame_path, row)
            frame_paths.append(frame_path)
            print(f"Rendered step {frame_index}/{len(trajectory)}")

        create_gif(frame_paths, gif_path)

    print(f"Created Sionna animation: {gif_path}")


if __name__ == "__main__":
    main()
