"""Freeze real page detections for paired formula benchmarks (trusted local cache)."""
import argparse
import json
import pickle
import random
from pathlib import Path

import pypdfium2 as pdfium

from rapid_doc.backend.pipeline.batch_analyze import BatchAnalyze
from rapid_doc.backend.pipeline.pipeline_analyze import doc_analyze
from rapid_doc.cli.common import convert_pdf_to_bytes_by_pypdfium2
from rapid_doc.model.formula.rapid_formula_pdf import check_page_born_digital


class Collected(Exception):
    pass


def capture(self, formulas, pages, *args):
    # Discard OCR context and retain shared source bytes once per document.
    items = []
    for entry in formulas:
        page = entry.get("pdf_page", {})
        item = {k: entry[k] for k in (
            "formula_img", "page_idx", "page_image_shape", "crop_bounds",
            "formula_tag", "rotated", "ocr_enable", "scale"
        ) if k in entry}
        item["pdf_page"] = {k: page[k] for k in (
            "_source_pdf_bytes", "_source_page_index", "rotation", "rotate_label",
            "_layout_quarter_turns", "_layout_rectify"
        ) if k in page}
        item["formula_res"] = {k: entry["formula_res"][k] for k in ("category_id", "poly")}
        items.append(item)
    raise Collected(items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--per-source", type=int, default=36)
    parser.add_argument("--exclude", type=Path, help="Earlier manifest to exclude by filename")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    rng = random.Random(20261226)
    excluded = {x["file"] for x in json.loads(args.exclude.read_text(encoding="utf-8"))} if args.exclude else set()
    BatchAnalyze._run_formula_and_ocr = capture
    manifest = []
    for folder, lang in (("arxiv", "en"), ("zh_journal", "ch")):
        candidates = sorted((args.source / folder).glob("*.pdf"))
        rng.shuffle(candidates)
        count = 0
        for path in candidates:
            if path.name in excluded:
                continue
            if count == args.per_source:
                break
            try:
                with pdfium.PdfDocument(path) as doc:
                    if len(doc) < 3 or not all(check_page_born_digital(doc[i])[0] for i in (1, 2)):
                        continue
                data, _ = convert_pdf_to_bytes_by_pypdfium2(path.read_bytes(), 1, 2)
                doc_analyze([data], lang_list=[lang], table_enable=False, pipeline_parallel=False)
            except Collected as result:
                items = result.args[0]
            except pdfium.PdfiumError as exc:
                print("skip", path.name, exc)
                continue
            else:
                raise RuntimeError("Formula collection hook did not run")
            key = f"{folder}-{count:03d}"
            with (args.dest / (key + ".pkl")).open("xb") as stream:
                pickle.dump(items, stream, protocol=5)
            manifest.append(dict(key=key, file=path.name, pages=[2, 3], regions=len(items)))
            print(key, len(items), sum(x["regions"] for x in manifest), flush=True)
            count += 1
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
