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

RUN_DIRECTORY = PROJECT_ROOT / "outputs" / "six_users_mixed_groups_seed41"
SCENARIO_ID = "validation_0001"
GIF_FPS = 4.0
RENDER_RESOLUTION = (700, 700)
RENDER_SAMPLES = 32

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sionna.rt import Camera
    from uav_rl.scene import UAVScene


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


def user_positions(rows: list[dict[str, str]]) -> list[list[float]]:
    return [[float(row[key]) for key in ("x", "y", "z")] for row in rows]


def group_user_frames(user_rows, trajectory, expected_users):
    """Require one complete, consistently ordered user frame per UAV frame."""
    frames = {}
    for row in user_rows:
        frames.setdefault(int(row["step"]), []).append(row)
    steps = [int(row["step"]) for row in trajectory]
    if len(steps) != len(set(steps)) or set(steps) != set(frames):
        raise ValueError("Missing or duplicate trajectory timesteps.")
    for uav_row in trajectory:
        step = int(uav_row["step"])
        rows = frames[step]
        rows.sort(key=lambda row: int(row["user_id"]))
        if [int(row["user_id"]) for row in rows] != list(range(expected_users)):
            raise ValueError(f"Step {step}: missing or duplicate user IDs.")
        for row in [uav_row, *rows]:
            if row["scenario_id"] != SCENARIO_ID:
                raise ValueError("Unexpected scenario ID.")
            if row["controller"] != uav_row["controller"]:
                raise ValueError("User and UAV controllers differ.")
            if abs(float(row["time_s"]) - float(uav_row["time_s"])) > 1e-6:
                raise ValueError(f"Step {step}: timestamps differ.")
    return frames


def create_scene(config: dict, initial_user_positions) -> UAVScene:
    from uav_rl.scene import UAVScene

    scene_config = config["scene"]
    uav_config = config["uav"]

    uav_scene = UAVScene(
        scene_path=resolve_project_path(scene_config["path"]),
        frequency_hz=scene_config["frequency_hz"],
        initial_uav_position=uav_config["initial_position"],
        user_positions=initial_user_positions,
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
    trajectory: list[dict[str, str]],
    user_rows: list[dict[str, str]],
) -> Camera:
    from sionna.rt import Camera

    positions = user_positions(user_rows)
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
        1.8 * horizontal_span,
    ]

    return Camera(
        position=camera_position,
        look_at=[center_x, center_y, 0.0],
    )


def add_information_panel(image_path: Path, row: dict[str, str], users) -> None:
    with Image.open(image_path) as rendered_image:
        image = rendered_image.convert("RGB")
    rates = [float(user["rate_mbps"]) for user in users]
    reward = f"{float(row['reward']):.3f}" if row["reward"] else "N/A"
    valid = row["movement_valid"] or "N/A"
    lines = [
        f"{SCENARIO_ID} | time: {float(row['time_s']):.0f} s | "
        f"step: {row['step']} | action: {row['action']}",
        f"Altitude: {float(row['uav_z']):.1f} m | "
        f"movement valid: {valid} | reward: {reward}",
        f"Calculated link rate: mean {sum(rates) / len(rates):.1f} Mbps | "
        f"minimum {min(rates):.1f} Mbps",
        " | ".join(f"U{user['user_id']}: {float(user['rate_mbps']):.1f}"
                   for user in users) + " Mbps",
    ]
    framed_image = Image.new("RGB", (image.width, image.height + 100),
                             color=(245, 245, 245))
    framed_image.paste(image, (0, 100))
    draw = ImageDraw.Draw(framed_image)
    for index, text in enumerate(lines):
        draw.text((12, 8 + index * 22), text, fill=(10, 10, 10))
    framed_image.save(image_path)


def create_gif(frame_paths: list[Path], output_path: Path) -> None:
    duration_ms = round(1000.0 / GIF_FPS)
    images = []
    for path in frame_paths:
        with Image.open(path) as frame:
            images.append(frame.convert("RGB"))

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
    run_directory = RUN_DIRECTORY
    recording_directory = run_directory / "detailed_evaluation" / SCENARIO_ID

    # The configuration stored with the run describes the exact experiment
    # being animated, even if baseline.yaml was edited afterward.
    config = load_config(run_directory / "config.yaml")
    trajectory = load_trajectory(
        recording_directory / "uav_trajectory.csv"
    )

    trajectory.sort(key=lambda row: int(row["step"]))
    user_rows = load_trajectory(recording_directory / "user_trajectories.csv")
    frames = group_user_frames(
        user_rows, trajectory, int(config["mobility"]["number_of_users"])
    )
    print("Loading the Sionna scene...")
    first_step = int(trajectory[0]["step"])
    uav_scene = create_scene(config, user_positions(frames[first_step]))
    camera = create_camera(trajectory, user_rows)
    gif_path = recording_directory / "evaluation_animation.gif"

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

            users = frames[int(row["step"])]
            uav_scene.set_user_positions(user_positions(users))

            frame_path = temporary_directory / f"frame_{frame_index:03d}.png"
            uav_scene.scene.render_to_file(
                camera=camera,
                filename=str(frame_path),
                resolution=RENDER_RESOLUTION,
                num_samples=RENDER_SAMPLES,
                show_devices=True,
                show_orientations=False,
            )
            add_information_panel(frame_path, row, users)
            frame_paths.append(frame_path)
            print(f"Rendered step {frame_index}/{len(trajectory)}")

        create_gif(frame_paths, gif_path)

    print(f"Created Sionna animation: {gif_path}")


if __name__ == "__main__":
    main()
