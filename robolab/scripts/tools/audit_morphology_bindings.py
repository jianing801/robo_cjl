"""Independently verify native asset and AMP reference files for a frozen bank."""
import argparse
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[2]
EXPERIMENT = PACKAGE / "experiments" / "multitask_morphology"
sys.path[:0] = [str(PACKAGE), str(EXPERIMENT), str(EXPERIMENT / "engine"), str(EXPERIMENT / "amp_engine")]


def audit_references(bank, bank_path, manifest, design_ids=None):
    from amp_references import sha, validate_library

    from reference_bindings import validate_reference_bindings

    library = validate_library(bank, bank_path, manifest, design_ids)
    validate_reference_bindings(library, design_ids)
    active = set(library["designs"] if design_ids is None else design_ids)
    for design in bank["designs"]:
        if design["id"] in active and sha(design["urdf"]) != design["urdf_sha256"]:
            raise ValueError(f"URDF contents differ for {design['id']}")
    return library


def audit_cache_index(bank_path, index_path, design_ids=None):
    from hybrid_native_cache import sha, validate_cache

    index = json.loads(Path(index_path).read_bytes())
    cache = Path(index["cache"])
    if index["bank_sha256"] != sha(bank_path) or index["completed_sha256"] != sha(cache / "completed.json"):
        raise ValueError("Native cache index does not match bank or completion proof")
    return validate_cache(cache, bank_path, design_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--usd-index", type=Path, help="Launcher asset_cache JSON containing the completion proof hash")
    parser.add_argument("--design-id", action="append", help="Repeat to check several designs. Default is the entire bank.")
    args = parser.parse_args()
    if not (args.usd_index or args.reference_library):
        parser.error("Supply --usd-index or --reference-library")
    bank = json.loads(args.bank.read_bytes())
    if args.usd_index:
        audit_cache_index(args.bank, args.usd_index, args.design_id)
    if args.reference_library:
        audit_references(bank, args.bank, args.reference_library, args.design_id)
    count = len(bank["designs"]) if args.design_id is None else len(set(args.design_id))
    print(json.dumps(dict(verified_designs=count, usd=bool(args.usd_index), references=bool(args.reference_library))))


if __name__ == "__main__":
    main()
