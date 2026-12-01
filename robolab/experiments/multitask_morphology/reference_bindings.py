"""Check AMP reference manifest aliases without opening motion or USD files."""
from pathlib import Path
import re


def validate_reference_bindings(library, design_ids=None):
    from amp_engine.amp_references import native_weights

    expected = native_weights()
    if library["weights"] != expected:
        raise ValueError("AMP reference mixture differs from the eight native clips")
    rows = library["designs"]
    active = set(rows if design_ids is None else design_ids)
    if not active or not active.issubset(rows):
        raise ValueError("Unknown or empty AMP reference subset")
    directories = {name: Path(name).resolve() for name in {row["directory"] for row in rows.values()}}
    selected = {directories[rows[key]["directory"]] for key in active}
    bindings = {}
    for row in rows.values():
        directory = directories[row["directory"]]
        if directory not in selected:
            continue
        clips = row["clips"]
        if not isinstance(clips, dict) or clips.keys() != expected.keys():
            raise ValueError(f"Incorrect clip names for reference directory {directory}")
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
               for value in clips.values()):
            raise ValueError(f"Invalid clip SHA-256 for reference directory {directory}")
        signature = row["geometry_key"], clips
        if bindings.setdefault(directory, signature) != signature:
            raise ValueError(f"Conflicting binding for shared reference directory {directory}")
