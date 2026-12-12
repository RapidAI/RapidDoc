"""Build reviewed expected-output deltas from separate Python replay JSON files.

Never read Rust outputs. Retain the old files and all original test requests.
"""

import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
PDF = [
    "native-host-adapter",
    "native-host-tables",
    "native-pdf-acceptance",
    "native-pdf-document",
    "native-table-block-commit",
    "native-table-engine",
    "native-table-materialization",
    "table-styled-cell",
]
OFFICE = ["xlsx_cells", "xlsx_output", "xlsx_resources"]


def changes(old, new, path):
    if old == new:
        return
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            child = f"{path}/{key}"
            if key not in old:
                assert key == "native_display_formula" and new[key] is True
                yield [child, [], [True]]
            elif key not in new:
                assert key in {"failed_gutter_boundary", "failed_gutter_reason"}
                yield [child, [old[key]], []]
            else:
                yield from changes(old[key], new[key], child)
    elif isinstance(old, list) and isinstance(new, list):
        # Chart extraction can change the number of blocks on a worksheet.
        if len(old) != len(new) and path.startswith("/cases/") and (
            "/queries/" in path and "/pages/" in path
            or "/middle/pdf_info/" in path and path.endswith("/para_blocks")
            or "/exports/content_list_v2/" in path
            or path.endswith("/exports/content_list")
        ):
            yield [path, [old], [new]]
            return
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            yield from changes(a, b, f"{path}/{i}")
    else:
        if path.endswith("/font/weight"):
            assert (old, new) in {(0, -1), (400, 250), (400, 415)}
        else:
            assert isinstance(old, str) and isinstance(new, str), path
        yield [path, [old], [new]]


def replay_delta(name, current):
    if not __debug__:
        raise RuntimeError("Reference checks require Python assertions")
    if name in OFFICE:
        raw = gzip.decompress(
            (FIXTURES / "office_rust_reference_068" / f"{name}.json.gz").read_bytes()
        )
    else:
        raw = (ROOT / "build/migration" / f"{name}.json").read_bytes()
    old = json.loads(raw)
    new = json.loads((current / f"{name}.json").read_bytes())
    for group in ("cases", "pages", "renders", "recoveries"):
        if group not in old:
            continue
        for i, (a, b) in enumerate(zip(old[group], new[group], strict=True)):
            for key in (
                "request",
                "name",
                "label",
                "pdf",
                "page_index",
                "bbox",
                "angle",
                "operation",
                "package_hex",
                "source_index",
                "fixture",
                "error",
            ):
                assert a.get(key) == b.get(key), (name, group, i, key)
            for key in (
                "expected",
                "collected",
                "sheets",
                "full_cells_queries",
                "middle",
                "exports",
                "queries",
            ):
                if key not in a:
                    assert key not in b
                    continue
                if key == "middle":
                    # The test passes the frozen version explicitly to output::middle.
                    b[key]["_version_name"] = a[key]["_version_name"]
                if key in {"full_cells_queries", "queries"}:
                    for previous, replayed in zip(a[key], b[key], strict=True):
                        for option in ("include_hidden", "gap", "singleton", "error"):
                            assert previous.get(option) == replayed.get(option), (
                                name,
                                i,
                                option,
                            )
                yield from changes(a[key], b[key], f"/{group}/{i}/{key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing expectations without writing",
    )
    args = parser.parse_args()
    for name in PDF + OFFICE:
        data = list(replay_delta(name, args.replay))
        dest = FIXTURES / "current_python" / f"{name}.json.gz"
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        if args.check:
            if gzip.decompress(dest.read_bytes()) != encoded:
                raise ValueError(f"Unexpected replay differences: {name}")
        else:
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(gzip.compress(encoded, mtime=0))
        print(name, len(data), dest.stat().st_size)


if __name__ == "__main__":
    main()
