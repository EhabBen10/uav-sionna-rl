from pathlib import Path
import sys

import networkx as nx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

MOBILITY_ROUTES_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "mobility_routes.csv"
)
NUMBER_OF_MOVEMENTS = 10

from uav_rl.mobility import MobilityNetwork, RouteFollower


def main() -> None:
    network = MobilityNetwork.from_csv(MOBILITY_ROUTES_PATH)

    # Use the longest exported route so that this small run demonstrates
    # movement over several connected segments.
    route_id, route_nodes = max(
        network.route_nodes.items(),
        key=lambda item: len(item[1]),
    )
    start_node = route_nodes[0]
    destination_node = route_nodes[-1]

    path_nodes = network.find_path(start_node, destination_node)
    follower = RouteFollower(network, path_nodes)
    movement_distance_m = (
        follower.total_length_m / NUMBER_OF_MOVEMENTS
    )

    print("Mobility network loaded")
    print(f"  Nodes: {network.graph.number_of_nodes()}")
    print(f"  Edges: {network.graph.number_of_edges()}")
    print(
        "  Connected components: "
        f"{nx.number_connected_components(network.graph)}"
    )
    print()
    print(f"Selected exported route: {route_id}")
    print(f"Start node: {start_node}")
    print(f"Destination node: {destination_node}")
    print(f"Shortest-path nodes: {len(path_nodes)}")
    print(f"Path length: {follower.total_length_m:.2f} m")
    print(f"Movement per step: {movement_distance_m:.2f} m")
    print()

    print(
        f"Step  0 | distance={follower.distance_along_path_m:8.2f} m "
        f"| position={follower.position} "
        f"| finished={follower.is_finished}"
    )

    for step in range(1, NUMBER_OF_MOVEMENTS + 1):
        if step == NUMBER_OF_MOVEMENTS:
            distance_to_move_m = (
                follower.total_length_m
                - follower.distance_along_path_m
            )
        else:
            distance_to_move_m = movement_distance_m

        position = follower.advance(distance_to_move_m)
        print(
            f"Step {step:2d} | "
            f"distance={follower.distance_along_path_m:8.2f} m "
            f"| position={position} "
            f"| finished={follower.is_finished}"
        )

    reset_position = follower.reset()
    print()
    print(
        "After reset: "
        f"distance={follower.distance_along_path_m:.2f} m, "
        f"position={reset_position}, "
        f"finished={follower.is_finished}"
    )


if __name__ == "__main__":
    main()
