from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


class MobilityNetwork:
    "Loads roads and finds connected paths"
    def __init__(self) -> None:
        self.graph = nx.Graph()

        # Preserve the ordered nodes belonging to each original CSV route.
        self.route_nodes: dict[int, list[int]] = {}

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
    ) -> "MobilityNetwork":
        df = pd.read_csv(csv_path)

        required_columns = {
            "route_id",
            "route_type",
            "point_order",
            "x",
            "y",
            "z",
        }
        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"{csv_path} is not an ordered route export; "
                f"missing {sorted(missing_columns)}. "
                "Use the Blender route CSV, not road_user_positions.csv."
            )

        if df.empty:
            raise ValueError(
                f"{csv_path} contains no routes. "
                "Check the Blender curve collections."
            )

        # The MobilityNetwork that is going to be returned.
        network = cls()

        # Map each physical coordinate to one integer graph node.
        coordinate_to_node_id: dict[
            tuple[float, float, float],
            int,
        ] = {}

        for route_id, route in df.groupby("route_id", sort=True):
            route = route.sort_values("point_order")

            if route["point_order"].duplicated().any():
                raise ValueError(
                    f"Route {route_id} has duplicate "
                    "point_order values."
                )

            if len(route) < 2:
                raise ValueError(
                    f"Route {route_id} contains fewer than two points."
                )

            route_types = route["route_type"].dropna().unique()
            if len(route_types) != 1:
                raise ValueError(
                    f"Route {route_id} must have exactly one route_type."
                )

            route_type = str(route_types[0])

            route_node_ids: list[int] = []

            # First convert every ordered route point into an integer node.
            for point in route.itertuples(index=False):
                position = np.asarray(
                    [point.x, point.y, point.z],
                    dtype=float,
                )

                if not np.all(np.isfinite(position)):
                    raise ValueError(
                        f"Route {route_id} contains a non-finite "
                        f"position: {position}."
                    )

                # Rounding only removes insignificant CSV floating-point
                # differences. It is not physical route snapping.
                coordinate_key = tuple(
                    float(value)
                    for value in np.round(position, decimals=6)
                )

                if coordinate_key not in coordinate_to_node_id:
                    node_id = len(coordinate_to_node_id)
                    coordinate_to_node_id[coordinate_key] = node_id

                    network.graph.add_node(
                        node_id,
                        position=tuple(float(value) for value in position),
                    )
                else:
                    node_id = coordinate_to_node_id[coordinate_key]

                # Do not put the same node into a route twice in a row.
                if not route_node_ids or route_node_ids[-1] != node_id:
                    route_node_ids.append(node_id)

            if len(route_node_ids) < 2:
                raise ValueError(
                    f"Route {route_id} contains fewer than two "
                    "distinct points."
                )

            route_id = int(route_id)
            network.route_nodes[route_id] = route_node_ids

            # Then connect every pair of consecutive route nodes.
            for start_node, end_node in zip(
                route_node_ids,
                route_node_ids[1:],
            ):
                start_position = np.asarray(
                    network.graph.nodes[start_node]["position"],
                    dtype=float,
                )
                end_position = np.asarray(
                    network.graph.nodes[end_node]["position"],
                    dtype=float,
                )

                length_m = float(
                    np.linalg.norm(end_position - start_position)
                )

                if length_m <= 1e-9:
                    continue

                if network.graph.has_edge(start_node, end_node):
                    # Preserve metadata when two exported routes share the
                    # same physical segment.
                    edge = network.graph.edges[start_node, end_node]
                    edge["route_ids"].add(route_id)
                    edge["route_types"].add(route_type)
                else:
                    network.graph.add_edge(
                        start_node,
                        end_node,
                        length_m=length_m,
                        route_ids={route_id},
                        route_types={route_type},
                    )

        return network

    def find_path(self, start_node: int, destination_node: int,) -> list[int]:

        if start_node not in self.graph:
            raise ValueError(
                f"Start node {start_node} does not exist in the "
                "mobility network."
            )

        if destination_node not in self.graph:
            raise ValueError(
                f"Destination node {destination_node} does not exist "
                "in the mobility network."
            )

        try:
            path = nx.shortest_path(
                self.graph,
                source=start_node,
                target=destination_node,
                weight="length_m",
                method="dijkstra",
            )
        except nx.NetworkXNoPath as error:
            raise ValueError(
                f"No connected path exists between nodes {start_node} "
                f"and {destination_node}."
            ) from error

        return [int(node_id) for node_id in path]


class RouteFollower:
    "Move the user along a seleced path by a physical distance"
    def __init__(self, network: MobilityNetwork, path_nodes: list[int]):
        if len(path_nodes) < 2:
            raise ValueError("A path mist contaon at least two nodes")

        self.network = network
        self.path_nodes = list(path_nodes)

        #Checking if all the nodes exists
        for node_id in self.path_nodes:
            if node_id not in self.network.graph:
                raise ValueError(f"Path node {node_id} does not exist in the mobility network")

        #Check pair and obtain its length
        segment_lengths = []

        for start_node, end_node in zip(self.path_nodes, self.path_nodes[1:]):
            if not self.network.graph.has_edge(start_node,end_node):
                raise ValueError(f"Nodes {start_node} and {end_node} are not directly connected")
            edge = self.network.graph.edges[start_node,end_node]
            length_m = float(edge["length_m"])
            if length_m <= 0.0:
                raise ValueError(f"Segment {start_node} -> {end_node} has invalid length")

            segment_lengths.append(length_m)

        self.segment_lengths_m = np.array(segment_lengths, dtype=float)

        # exsample_
        # segment lengths: [3,4,5]
        # cumulative distances: [0,3,7,12]
        self.cumulative_distances_m = np.concatenate(
            [
                np.array([0.0]),
                np.cumsum(self.segment_lengths_m),
            ]
        )
        self.total_length_m = float(self.cumulative_distances_m[-1])
        self.distance_along_path_m = 0

    @property
    def position(self) -> np.ndarray:
        return self.position_at(
            self.distance_along_path_m
        )

    def position_at(self, distance_m: float) -> np.ndarray:
        distance_m = float(distance_m)

        if not np.isfinite(distance_m):
            raise ValueError("Distance must be finite")

        #Keep the distance inside the path
        distance_m = float(np.clip(distance_m, 0.0, self.total_length_m))

        #At the distantion return the final node-
        if distance_m >= self.total_length_m:
            final_node = self.path_nodes[-1]
            return np.asanyarray(self.network.graph.nodes[
                final_node
            ]["position"], dtype=float).copy()
        
        # find the segment containing this distance
        segment_index = int(
            np.searchsorted(
                self.cumulative_distances_m,
                distance_m,
                side="right"
            )
            -1
        )

        start_node = self.path_nodes[
            segment_index
        ]

        end_node = self.path_nodes[
            segment_index + 1
        ]

        start_position = np.asanyarray(self.network.graph.nodes[start_node]["position"], dtype=float,)
        end_position = np.asanyarray(self.network.graph.nodes[end_node]["position"], dtype=float,)
        segment_start_distance = (self.cumulative_distances_m[segment_index])
        distance_on_segment = (distance_m - segment_start_distance)
        segment_length = self.segment_lengths_m[segment_index]
        fraction = (distance_on_segment / segment_length)
        return start_position + fraction * (end_position - start_position)

    def advance(self, distance_m: float) -> np.ndarray:
        distance_m = float(distance_m)
        if not np.isfinite(distance_m):
            raise ValueError("Mivement distance must be finite")
        if distance_m < 0.0:
            raise ValueError("Movement distance cannot be negative")

        self.distance_along_path_m = min(self.distance_along_path_m + distance_m, self.total_length_m)
        return self.position

    @property
    def is_finished(self) -> bool:
        return self.distance_along_path_m >= self.total_length_m

    def reset(self) -> np.ndarray:
        self.distance_along_path_m = 0.0
        return self.position

class UserMover:
    def __init__(self, network: MobilityNetwork, path_nodes: list[int], speed_mps: float,
                 number_of_users: int, member_spacing_m: float = 1.0) -> None:
        speed_mps = float(speed_mps)
        member_spacing_m = float(member_spacing_m)
        
        self.speed_mps = speed_mps
        self.member_spacing_m = member_spacing_m
        self.number_of_users = number_of_users
        self.route_follower = RouteFollower(network=network, path_nodes=path_nodes)
        self.member_offsets_m = (np.arange(number_of_users, dtype= float) * member_spacing_m)
        formation_length_m = float(self.member_offsets_m[-1])

        if (formation_length_m > self.route_follower.total_length_m):
            raise ValueError("The user group is longer than the path")

    @property
    def positions(self) -> np.ndarray:
        """Gets the user postions in x,y,z"""
        base_distance_m = (self.route_follower.distance_along_path_m)
        return np.vstack([
            self.route_follower.position_at(base_distance_m + offset_m)
            for offset_m in self.member_offsets_m
        ])

    def positions_after(self, time_ahead_s: float) -> np.ndarray:
        """Read exact future positions without advancing the route follower."""
        time_ahead_s = float(time_ahead_s)
        if not np.isfinite(time_ahead_s) or time_ahead_s < 0:
            raise ValueError("Lookahead seconds must be finite and nonnegative.")
        future_distance_m = (
            self.distance_along_path_m + self.speed_mps * time_ahead_s
        )
        return np.vstack([
            self.route_follower.position_at(future_distance_m + offset_m)
            for offset_m in self.member_offsets_m
        ])

    @property
    def distance_along_path_m(self) -> float:
        return self.route_follower.distance_along_path_m
    
    @property
    def total_length_m(self) -> float:
        return self.route_follower.total_length_m

    @property
    def is_finished(self) -> bool:
        return self.route_follower.is_finished

    def advance(self, time_step_s: float) -> np.ndarray:
        time_step_s = float(time_step_s)

        if not np.isfinite(time_step_s):
            raise ValueError("Time step must be finite")

        if time_step_s < 0.0:
            raise ValueError("Time step cannot be negative")


        distance_m = self.speed_mps * time_step_s
        self.route_follower.advance(distance_m)

        return self.positions

    def reset(self) -> np.ndarray:
        self.route_follower.reset()
        return self.positions

class MobilityManager:
    """Coordinate all independently moving users and groups."""

    def __init__(self, user_movers: list[UserMover]) -> None:
        if not user_movers:
            raise ValueError(
                "MobilityManager requires at least one UserMover"
            )

        for mover in user_movers:
            if not isinstance(mover, UserMover):
                raise TypeError(
                    "Every mobility manager item must be a UserMover"
                )

        # Copy the list so outside code cannot change which movers are
        # managed without going through the manager.
        self.user_movers = list(user_movers)
        self.number_of_users = sum(
            mover.number_of_users
            for mover in self.user_movers
        )

    @property
    def positions(self) -> np.ndarray:
        """Return every user position in stable mover/member order."""
        return np.vstack(
            [mover.positions for mover in self.user_movers]
        )

    def positions_after(self, time_ahead_s: float) -> np.ndarray:
        """Read future positions in the same stable user order as positions."""
        return np.vstack([
            mover.positions_after(time_ahead_s) for mover in self.user_movers
        ])

    @property
    def all_finished(self) -> bool:
        return all(
            mover.is_finished
            for mover in self.user_movers
        )

    def advance(self, time_step_s: float) -> np.ndarray:
        """Advance all movers by the same amount of simulation time."""
        time_step_s = float(time_step_s)

        if not np.isfinite(time_step_s):
            raise ValueError("Time step must be finite")

        if time_step_s < 0.0:
            raise ValueError("Time step cannot be negative")

        for mover in self.user_movers:
            mover.advance(time_step_s)

        return self.positions

    def reset(self) -> np.ndarray:
        """Return every mover to the beginning of its path."""
        for mover in self.user_movers:
            mover.reset()

        return self.positions
