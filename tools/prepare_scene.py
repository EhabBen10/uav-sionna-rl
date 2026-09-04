"""Prepare a Blender-exported Mitsuba scene for use with Sionna RT."""

from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "aarhustrøjborg.xml"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "aarhustrøjborg_sionna_ready.xml"
)
DEFAULT_OLD_MATERIAL = "mat-areas_pedestrian"
DEFAULT_NEW_MATERIAL = "mat-itu_concrete"


def prepare_scene(
    source_path: Path,
    output_path: Path,
    old_material: str,
    new_material: str,
) -> None:
    """Create a Sionna-compatible copy of a Blender scene XML file."""

    source_path = source_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()


    tree = ET.parse(source_path)
    root = tree.getroot()

    _validate_replacement_material(
        root=root,
        material_id=new_material,
    )

    replaced_references = _replace_material_references(
        root=root,
        old_material=old_material,
        new_material=new_material,
    )

    removed_definitions = _remove_material_definition(
        root=root,
        material_id=old_material,
    )

    _validate_result(
        root=root,
        unsupported_material=old_material,
    )

    _write_xml(
        tree=tree,
        output_path=output_path,
    )

    print("Scene preparation completed.")
    print(f"Source: {source_path}")
    print(f"Output: {output_path}")
    print(f"References replaced: {replaced_references}")
    print(f"Definitions removed: {removed_definitions}")




def _validate_replacement_material(
    root: ET.Element,
    material_id: str,
) -> None:
    """Confirm that the replacement material is defined."""

    material_ids = {
        material.get("id")
        for material in root.findall("bsdf")
    }

    if material_id not in material_ids:
        raise ValueError(
            f"Replacement material is not defined: {material_id}"
        )


def _replace_material_references(
    root: ET.Element,
    old_material: str,
    new_material: str,
) -> int:
    """Replace references to an unsupported material."""

    replacements = 0

    for reference in root.iter("ref"):
        if reference.get("id") == old_material:
            reference.set("id", new_material)
            replacements += 1

    return replacements


def _remove_material_definition(
    root: ET.Element,
    material_id: str,
) -> int:
    """Remove an unsupported material definition."""

    removed = 0

    for material in list(root.findall("bsdf")):
        if material.get("id") == material_id:
            root.remove(material)
            removed += 1

    return removed


def _validate_result(
    root: ET.Element,
    unsupported_material: str,
) -> None:
    """Confirm that the unsupported material is no longer referenced."""

    remaining_references = [
        reference
        for reference in root.iter("ref")
        if reference.get("id") == unsupported_material
    ]

    if remaining_references:
        raise RuntimeError(
            f"The prepared scene still references "
            f"{unsupported_material}."
        )


def _write_xml(
    tree: ET.ElementTree,
    output_path: Path,
) -> None:
    """Write the prepared XML to disk."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        ET.indent(tree, space="    ")
    except AttributeError:
        pass

    tree.write(
        output_path,
        encoding="utf-8",
        xml_declaration=False,
    )


def main() -> None:
    prepare_scene(
    source_path=SOURCE_PATH,
    output_path=OUTPUT_PATH,
    old_material=DEFAULT_OLD_MATERIAL,
    new_material=DEFAULT_NEW_MATERIAL,
)


if __name__ == "__main__":
    main()