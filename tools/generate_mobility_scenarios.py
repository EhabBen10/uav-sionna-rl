from pathlib import Path
import csv
import sys

import networkx as nx
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.mobility import MobilityNetwork

MOBILITY_ROUTES_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "mobility_routes.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "mobility_scenarios"
    / "300steps"
)

RANDOM_SEED = 41

SCENARIOS_PER_SPLIT = {
    "train": 500,
    "validation": 50,
    "test": 50,
}

GROUP_CONFIGURATIONS = [
    (1, 1, 1, 1, 1, 1),  # Six independent users
    (1, 1, 1, 3),        # Three individuals + one group of three
    (1, 1, 2, 2),        # Two individuals + two pairs
    (1, 1, 4),           # Two individuals + one group of four
    (2, 2, 2),           # Three pairs
    (3, 3),              # Two groups of three
    (6,),                # One group of six
]

MIN_SPEED_MPS = 1.0
MAX_SPEED_MPS = 1.6

MIN_PATH_LENGTH_M = 340.0
MAX_PATH_LENGTH_M = 500.0

GROUP_MEMBER_SPACING_M = 1.0
MAX_SAMPLING_ATTEMPTS = 10_000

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
) -> tuple[int, int, list[int], float]:
    """Select one valid and previously unused movement path."""

    for _ in range(MAX_SAMPLING_ATTEMPTS):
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

        if path_length_m < MIN_PATH_LENGTH_M:
            continue

        if path_length_m > MAX_PATH_LENGTH_M:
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
        f"{MAX_SAMPLING_ATTEMPTS} attempts. "
        "Try changing the path-length limits."
    )
def generate_split(
    network: MobilityNetwork,
    split_name: str,
    number_of_scenarios: int,
    candidate_nodes: np.ndarray,
    rng: np.random.Generator,
    used_pairs: set[tuple[int, int]],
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
            rng.integers(len(GROUP_CONFIGURATIONS))
        )
        group_sizes = GROUP_CONFIGURATIONS[configuration_index]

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
            )

            unavailable_endpoints.add(start_node)
            unavailable_endpoints.add(destination_node)

            speed_mps = float(
                rng.uniform(
                    MIN_SPEED_MPS,
                    MAX_SPEED_MPS,
                )
            )

            if number_of_users == 1:
                member_spacing_m = 0.0
            else:
                member_spacing_m = (
                    GROUP_MEMBER_SPACING_M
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
) -> Path:
    """Write one scenario split to a CSV file."""
    output_path = (
        OUTPUT_DIRECTORY / f"{split_name}.csv"
    )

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
    rng = np.random.default_rng(RANDOM_SEED)

    network = MobilityNetwork.from_csv(
        MOBILITY_ROUTES_PATH
    )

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

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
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
        f"{sum(GROUP_CONFIGURATIONS[0])}"
    )
    print()

    for split_name, number_of_scenarios in (
        SCENARIOS_PER_SPLIT.items()
    ):
        rows = generate_split(
            network=network,
            split_name=split_name,
            number_of_scenarios=number_of_scenarios,
            candidate_nodes=candidate_nodes,
            rng=rng,
            used_pairs=used_pairs,
        )

        output_path = save_split(
            split_name=split_name,
            rows=rows,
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