"""Re-run frozen requests through Python in a fresh directory, without Rust."""

import argparse
import gzip
import importlib
import json
from io import BytesIO
from pathlib import Path

from common import ROOT


def replay_resources(directory):
    from export_xlsx_resources_reference import normalize
    from rapid_doc._vendor.docvortex_core.analyzers.native.office.xlsx.xlsx_converter import (
        XlsxConverter,
    )

    src = ROOT / "tests/fixtures/office_rust_reference_068/xlsx_resources.json.gz"
    reference = json.loads(gzip.decompress(src.read_bytes()))
    for case in reference["cases"]:
        data = bytes.fromhex(case["package_hex"])
        for query in case["queries"]:
            engine = XlsxConverter(
                include_hidden_sheets=query["include_hidden"],
                gap_tolerance=query["gap"],
                treat_singleton_as_text=query["singleton"],
            )
            try:
                engine.convert(BytesIO(data))
            except Exception as exc:
                if type(exc).__name__ != query.get("error"):
                    raise
            else:
                assert "error" not in query
                query["pages"] = normalize(engine.pages)
    (directory / "xlsx_resources.json").write_text(
        json.dumps(reference), encoding="utf8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    from rapid_doc._vendor.docvortex_core._compute_backend import get_native

    if get_native() is not None:
        raise RuntimeError("Run with the Python implementation")
    args.directory.mkdir(parents=True, exist_ok=False)
    replay_resources(args.directory)
    for name in (
        "xlsx_cells_reference",
        "xlsx_output_reference",
        "native_host_tables",
        "native_pdf_document",
        "native_pdf_acceptance",
        "native_host_adapter",
        "table_styled_cell",
        "native_table_engine",
        "native_table_materialization",
        "native_table_block_commit",
    ):
        print("Replaying", name, flush=True)
        importlib.import_module(f"export_{name}").main(args.directory)


if __name__ == "__main__":
    main()
