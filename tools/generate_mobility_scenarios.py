from pathlib import Path
import csv
import sys

import networkx as nx
import numpy as np
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.mobility import MobilityNetwork
from uav_rl.configuration import ProjectConfig

FIELD_NAMES = [
    "scenario_id",
    "split",
    "mover_id",
    "number_of_users",
    "start_node",
    "destination_node",
    "speed_mps",
    "member_spacing_m",
    "path_length_m",
    "path_node_count",
]

def calculate_path_length(network: MobilityNetwork, path_nodes: list[int],) -> float:
    """Calculate the total physical length of a graph path."""
    total_length_m = 0.0

    for start_node, end_node in zip(
        path_nodes,
        path_nodes[1:],
    ):
        edge = network.graph.edges[
            start_node,
            end_node,
        ]

        total_length_m += float(edge["length_m"])

    return total_length_m

def sample_path(
    network: MobilityNetwork,
    candidate_nodes: np.ndarray,
    rng: np.random.Generator,
    used_pairs: set[tuple[int, int]],
    unavailable_endpoints: set[int],
    minimum_path_length_m: float,
    maximum_path_length_m: float,
    maximum_sampling_attempts: int,
) -> tuple[int, int, list[int], float]:
    """Select one valid and previously unused movement path."""

    for _ in range(maximum_sampling_attempts):
        available_nodes = np.asarray(
            [
                node
                for node in candidate_nodes
                if int(node) not in unavailable_endpoints
            ],
            dtype=int,
        )

        if len(available_nodes) < 2:
            raise RuntimeError(
                "Not enough available endpoint nodes"
            )

        selected_nodes = rng.choice(
            available_nodes,
            size=2,
            replace=False,
        )

        start_node = int(selected_nodes[0])
        destination_node = int(selected_nodes[1])

        # Treat A -> B and B -> A as the same pair when checking
        # whether a route was already assigned to another split.
        pair_key = tuple(
            sorted((start_node, destination_node))
        )

        if pair_key in used_pairs:
            continue

        path_nodes = network.find_path(
            start_node=start_node,
            destination_node=destination_node,
        )

        path_length_m = calculate_path_length(
            network=network,
            path_nodes=path_nodes,
        )

        if path_length_m < minimum_path_length_m:
            continue

        if path_length_m > maximum_path_length_m:
            continue

        used_pairs.add(pair_key)

        return (
            start_node,
            destination_node,
            path_nodes,
            path_length_m,
        )

    raise RuntimeError(
        "Could not find a valid path after "
        f"{maximum_sampling_attempts} attempts. "
        "Try changing the path-length limits."
    )
def generate_split(
    network: MobilityNetwork,
    split_name: str,
    number_of_scenarios: int,
    candidate_nodes: np.ndarray,
    rng: np.random.Generator,
    used_pairs: set[tuple[int, int]],
    group_configurations: list[tuple[int, ...]],
    minimum_speed_mps: float,
    maximum_speed_mps: float,
    minimum_path_length_m: float,
    maximum_path_length_m: float,
    group_member_spacing_m: float,
    maximum_sampling_attempts: int,
) -> list[dict]:
    """Generate all rows belonging to one dataset split."""
    rows = []

    for scenario_index in range(number_of_scenarios):
        scenario_id = (
            f"{split_name}_{scenario_index:04d}"
        )

        # Prevent movers in the same scenario from having exactly
        # the same start or destination node.
        unavailable_endpoints: set[int] = set()

        # Randomly choose one configuration for this scenario.
        configuration_index = int(
            rng.integers(len(group_configurations))
        )
        group_sizes = group_configurations[configuration_index]

        for mover_id, number_of_users in enumerate(group_sizes):
            (
                start_node,
                destination_node,
                path_nodes,
                path_length_m,
            ) = sample_path(
                network=network,
                candidate_nodes=candidate_nodes,
                rng=rng,
                used_pairs=used_pairs,
                unavailable_endpoints=unavailable_endpoints,
                minimum_path_length_m=minimum_path_length_m,
                maximum_path_length_m=maximum_path_length_m,
                maximum_sampling_attempts=maximum_sampling_attempts,
            )

            unavailable_endpoints.add(start_node)
            unavailable_endpoints.add(destination_node)

            speed_mps = float(
                rng.uniform(
                    minimum_speed_mps,
                    maximum_speed_mps,
                )
            )

            if number_of_users == 1:
                member_spacing_m = 0.0
            else:
                member_spacing_m = (
                    group_member_spacing_m
                )

            formation_length_m = (
                (number_of_users - 1)
                * member_spacing_m
            )

            if formation_length_m > path_length_m:
                raise ValueError(
                    f"Scenario {scenario_id}, mover "
                    f"{mover_id}: the group formation is "
                    "longer than its path"
                )

            rows.append(
                {
                    "scenario_id": scenario_id,
                    "split": split_name,
                    "mover_id": mover_id,
                    "number_of_users": number_of_users,
                    "start_node": start_node,
                    "destination_node": destination_node,
                    "speed_mps": round(speed_mps, 3),
                    "member_spacing_m": (
                        member_spacing_m
                    ),
                    "path_length_m": round(
                        path_length_m,
                        3,
                    ),
                    "path_node_count": len(path_nodes),
                }
            )

    return rows


def save_split(
    split_name: str,
    rows: list[dict],
    output_directory: Path,
) -> Path:
    """Write one scenario split to a CSV file."""
    output_path = output_directory / f"{split_name}.csv"

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=FIELD_NAMES,
        )

        writer.writeheader()
        writer.writerows(rows)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "baseline.yaml",
    )
    args = parser.parse_args()
    settings = ProjectConfig(args.config)
    generation = settings.mobility_generation

    scenarios_per_split = {
        split: int(count)
        for split, count in generation["scenarios_per_split"].items()
    }
    group_configurations = [
        tuple(int(size) for size in configuration)
        for configuration in generation["group_configurations"]
    ]
    minimum_speed_mps = float(generation["minimum_speed_mps"])
    maximum_speed_mps = float(generation["maximum_speed_mps"])
    minimum_path_length_m = float(generation["minimum_path_length_m"])
    maximum_path_length_m = float(generation["maximum_path_length_m"])
    group_member_spacing_m = float(generation["group_member_spacing_m"])
    maximum_sampling_attempts = int(
        generation["maximum_sampling_attempts"]
    )

    rng = np.random.default_rng(settings.seed)

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )
    output_directory = settings.scenarios_directory

    connected_components = list(
        nx.connected_components(network.graph)
    )

    largest_component = max(
        connected_components,
        key=len,
    )

    candidate_nodes = np.asarray(
        sorted(largest_component),
        dtype=int,
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing = [
        output_directory / f"{split_name}.csv"
        for split_name in scenarios_per_split
        if (output_directory / f"{split_name}.csv").exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing scenario files: "
            + ", ".join(str(path) for path in existing)
        )

    # This set is shared across all splits. Therefore, the same
    # start-destination pair cannot appear in both training and test.
    used_pairs: set[tuple[int, int]] = set()

    print("Mobility scenario generation")
    print(f"Graph nodes: {network.graph.number_of_nodes()}")
    print(f"Graph edges: {network.graph.number_of_edges()}")
    print(
        "Connected components: "
        f"{len(connected_components)}"
    )
    print(
        "Nodes in largest component: "
        f"{len(candidate_nodes)}"
    )
    print(
        "Users per scenario: "
        f"{sum(group_configurations[0])}"
    )
    print()

    for split_name, number_of_scenarios in (
        scenarios_per_split.items()
    ):
        rows = generate_split(
            network=network,
            split_name=split_name,
            number_of_scenarios=number_of_scenarios,
            candidate_nodes=candidate_nodes,
            rng=rng,
            used_pairs=used_pairs,
            group_configurations=group_configurations,
            minimum_speed_mps=minimum_speed_mps,
            maximum_speed_mps=maximum_speed_mps,
            minimum_path_length_m=minimum_path_length_m,
            maximum_path_length_m=maximum_path_length_m,
            group_member_spacing_m=group_member_spacing_m,
            maximum_sampling_attempts=maximum_sampling_attempts,
        )

        output_path = save_split(
            split_name=split_name,
            rows=rows,
            output_directory=output_directory,
        )

        print(
            f"{split_name}: "
            f"{number_of_scenarios} scenarios, "
            f"{len(rows)} mover rows"
        )
        print(f"  Saved to: {output_path}")

    print()
    print("Scenario generation completed.")


if __name__ == "__main__":
    main()
