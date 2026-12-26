"""Measure Python doc_analyze on the same real pages, including layout and OCR."""
import argparse
import json
import time
from pathlib import Path

from rapid_doc.backend.pipeline.pipeline_analyze import doc_analyze
from rapid_doc.cli.common import convert_pdf_to_bytes_by_pypdfium2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("mode", choices=["visual", "hybrid"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-source", type=int, default=6)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf8"))
    config = {"pdf_fastpath": False} if args.mode == "visual" else None
    with args.out.open("x", encoding="utf8") as out:
        for folder, lang in (("arxiv", "en"), ("zh_journal", "ch")):
            docs = [r for r in manifest if r["key"].startswith(folder + "-")]
            warm = next(r for r in docs[args.per_source:] if r["regions"])
            for record in [warm, *docs[:args.per_source]]:
                path = args.source / folder / record["file"]
                data, _ = convert_pdf_to_bytes_by_pypdfium2(path.read_bytes(), 1, 2)
                started = time.perf_counter()
                results = doc_analyze(
                    [data], lang_list=[lang], formula_config=config,
                    table_enable=False, pipeline_parallel=False,
                )[0][0]
                seconds = time.perf_counter() - started
                assert len(results) == 2
                if record is warm:
                    continue
                formulas = [r for page in results for r in page["layout_dets"]
                            if r.get("category_id") in (13, 14)]
                print(json.dumps(dict(key=record["key"], elapsed=seconds,
                                      formulas=len(formulas),
                                      empty=sum(not r.get("latex") for r in formulas))),
                      file=out, flush=True)


if __name__ == "__main__":
    main()
