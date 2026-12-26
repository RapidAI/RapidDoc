"""Stratify the trusted collect.py cache and save unlabelled proof sheets."""
import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=228171)
    parser.add_argument("--inline", type=int, default=48)
    parser.add_argument("--display", type=int, default=16)
    parser.add_argument("--exclude", type=Path, nargs="+", default=[],
                        help="Exclude previous sample.json records from the same cache")
    args = parser.parse_args()
    excluded = {(r["key"], r["index"]) for path in args.exclude
                for r in json.loads(path.read_text(encoding="utf8"))}
    args.out.mkdir(parents=True, exist_ok=False)
    pool = defaultdict(list)
    metadata = {}
    for path in sorted(args.cache.glob("*.pkl")):
        with path.open("rb") as stream:
            items = pickle.load(stream)
        for i, item in enumerate(items):
            key = (path.stem, i)
            if key in excluded:
                continue
            kind = int(item["formula_res"]["category_id"])
            pool[path.stem.split("-")[0], kind].append(key)
            metadata[key] = dict(key=path.stem, index=i, category=kind,
                                 page=2 + item["page_idx"], bounds=list(map(int, item["crop_bounds"])))
    rng = random.Random(args.seed)
    selected = []
    for group in sorted(pool):
        size = args.inline if group[1] == 13 else args.display
        selected.extend(rng.sample(pool[group], min(size, len(pool[group]))))
    records = [metadata[key] for key in selected]
    (args.out / "sample.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    for start in range(0, len(selected), 16):
        crops = []
        for name, i in selected[start:start + 16]:
            with (args.cache / (name + ".pkl")).open("rb") as stream:
                crops.append(Image.fromarray(pickle.load(stream)[i]["formula_img"]))
        height = sum(max(42, im.height) + 8 for im in crops)
        sheet = Image.new("RGB", (max(im.width for im in crops) + 80, height), "white")
        draw = ImageDraw.Draw(sheet)
        y = 0
        for j, crop in enumerate(crops):
            draw.text((4, y + 8), str(start + j), fill="blue", font_size=20)
            sheet.paste(crop, (60, y))
            y += max(42, crop.height) + 8
            draw.line((0, y - 2, sheet.width, y - 2), fill="#dddddd")
        sheet.save(args.out / f"sheet{start // 16}.png")


if __name__ == "__main__":
    main()
