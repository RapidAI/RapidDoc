"""Generate deterministic images, compare against real native RapidDoc CPU sessions."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

web = Path(__file__).resolve().parents[1]
root = web.parents[1]
dest = web / "target/ocr"
dest.mkdir(exist_ok=True, parents=True)
models = Path(sys.argv[1]).resolve()
runtime = Path(sys.argv[2]).resolve()
font = ImageFont.truetype(
    str(root / "rust/rapiddoc-pdf/resources/fonts/DroidSansFallbackFull.ttf"), 42
)
latin = ImageFont.truetype(
    str(root / "rust/rapiddoc-office/src/metafile/aileron-default.ttf"), 42
)
files = []


def save(name, im):
    path = dest / (name + ".png")
    im.save(path)
    files.append(path.name)


im = Image.new("RGB", (512, 224), "white")
draw = ImageDraw.Draw(im)
draw.text((28, 12), "文档识别", font=font, fill="black")
draw.text((28, 84), "RapidDoc 2026", font=latin, fill="black")
draw.text((28, 152), "中英文测试", font=font, fill="black")
save("mixed", im)
save("rotate", im.transpose(Image.Transpose.ROTATE_270))
save("tilt", im.rotate(-8, expand=True, fillcolor="white"))
save("blank", Image.new("RGB", (512, 224), "white"))
save("extreme", Image.new("RGB", (2048, 14), "white"))
im = Image.new("RGB", (448, 256), "white")
for y in range(4):
    for x in range(2):
        ImageDraw.Draw(im).text(
            (10 + 220 * x, 6 + 62 * y), "Test 123", font=latin, fill="black"
        )
save("repeated", im)
os.chdir(dest)
run = subprocess.check_output(
    [
        web / "tests/ocr-reference/target/debug/ocr-reference.exe",
        runtime,
        models,
        *files,
    ]
)
parsed = json.loads(run)
for name in files:
    parsed[name]["sha256"] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    print(
        name,
        parsed[name].get("error"),
        [v["text"] for v in parsed[name].get("lines", [])],
    )
Path("reference.json").write_text(
    json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf8"
)
