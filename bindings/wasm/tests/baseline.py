"""Generate or verify Office expectations with the unpatched native crate."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parents[1]
FILES = [
    "demo/ms_office_docs/docx_01.doc",
    "demo/ms_office_docs/xlsx_01.xls",
    "demo/ms_office_docs/pptx_01.ppt",
    "demo/docx/equations.docx",
    "demo/xlsx/xlsx_05_table_with_title.xlsx",
    "demo/pptx/powerpoint_sample.pptx",
    "demo/docx/demo1-docx.docx",
    "demo/xlsx/xlsx_03_chartsheet.xlsx",
    "demo/docx/drawingml.docx",
]
EXTRA = [
    "demo/images/table_14_90.jpg",
    "rust/rapiddoc-office/src/metafile/aileron-default.ttf",
    "demo/pdfs/demo1.pdf",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    write = parser.parse_args().record
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *FILES, *EXTRA],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    dest = WEB / "tests/expected"
    dest.mkdir(exist_ok=True)
    for name in FILES:
        raw = subprocess.check_output(
            [
                "cargo",
                "run",
                "--quiet",
                "--locked",
                "--manifest-path",
                WEB / "tests/reference/Cargo.toml",
                "--",
                name,
            ],
            cwd=ROOT,
        )
        result = json.loads(raw)
        assert (
            result["sha256"] == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        )
        assert result["document"]["markdown"]
        path = dest / (Path(name).name + ".json")
        if write:
            path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
            )
        elif result != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit(f"Native output differs for {name}")
        print(name, result["document"]["source_page_count"], len(result["assets"]))


if __name__ == "__main__":
    main()
