"""
Blender utility script for exporting mobility routes.
Output:
    mobility_routes.csv
"""

import bpy
import csv
from pathlib import Path
from mathutils import Vector


OUTPUT_PATH = Path(
    bpy.path.abspath("//mobility_routes.csv")
)

USER_HEIGHT = 1.20

ROUTE_COLLECTIONS = {
    "map.osm_roads_unclassified": "unclassified",
    "map.osm_roads_tertiary": "tertiary",
    "map.osm_roads_residential": "residential",
    "map.osm_paths_steps": "steps",
    "map.osm_paths_cycleway": "cycleway",
    "map.osm_paths_footway": "footway",
    "map.osm_roads_service": "service",
    "map.osm_roads_pedestrian": "pedestrian",
}

ROUTE_COLLECTIONS_forest= {
    "map_12.osm_roads_unclassified": "unclassified",
    "map_12.osm_roads_tertiary": "tertiary",
    "map_12.osm_roads_residential": "residential",
    "map_12.osm_paths_steps": "steps",
    "map_12.osm_paths_cycleway": "cycleway",
    "map_12.osm_paths_footway": "footway",
    "map_12.osm_roads_service": "service",
    "map_12.osm_roads_pedestrian": "pedestrian",
}



# STORAGE

rows = []

route_id = 0


# EXTRACT ALL CURVE ROUTES

for collection_name, route_type in ROUTE_COLLECTIONS_forest.items():

    collection = bpy.data.collections.get(collection_name)

    if collection is None:
        print(f"WARNING: {collection_name} not found")
        continue

    curve_objects = [
        obj for obj in collection.objects
        if obj.type == "CURVE"
    ]

    print(
        f"{collection_name}: "
        f"{len(curve_objects)} curve objects"
    )

    for obj in curve_objects:

        for spline_id, spline in enumerate(obj.data.splines):

            # POLY and NURBS

            if spline.type in {"POLY", "NURBS"}:

                points = []

                for point in spline.points:

                    local_position = Vector((
                        point.co.x,
                        point.co.y,
                        point.co.z
                    ))

                    world_position = (
                        obj.matrix_world @ local_position
                    )

                    points.append(world_position)

            # BEZIER

            elif spline.type == "BEZIER":

                points = []

                for point in spline.bezier_points:

                    world_position = (
                        obj.matrix_world @ point.co
                    )

                    points.append(world_position)

            else:
                print(
                    f"Unsupported spline type: "
                    f"{spline.type}"
                )
                continue

            # Ignore routes that cannot form an edge
            if len(points) < 2:
                continue

            # Save ordered vertices
            for point_order, position in enumerate(points):

                rows.append([
                    route_id,
                    route_type,
                    obj.name,
                    spline_id,
                    point_order,
                    float(position.x),
                    float(position.y),
                    float(position.z + USER_HEIGHT),
                ])

            route_id += 1


# SAVE CSV

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "route_id",
        "route_type",
        "object_name",
        "spline_id",
        "point_order",
        "x",
        "y",
        "z",
    ])

    writer.writerows(rows)


# SUMMARY

print()
print("----------------------------------")
print("MOBILITY ROUTE EXPORT COMPLETE")
print("----------------------------------")
print(f"Routes:   {route_id}")
print(f"Vertices: {len(rows)}")
print(f"Saved to: {OUTPUT_PATH}")