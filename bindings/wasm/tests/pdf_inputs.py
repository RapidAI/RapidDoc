"""Generate small native/browser PDF comparison fixtures using PyMuPDF."""

from pathlib import Path
import pymupdf as pdf

out = Path(__file__).parent / "pdf"
scan = (out.parent / "ocr/mixed.png").read_bytes()
repo = out.resolve().parents[3]
(out / "clip.pdf").write_bytes((repo / "tests/fixtures/text-clip.pdf").read_bytes())
for name in ("system", "text", "rotate", "scan", "mixed"):
    d = pdf.open()
    page = d.new_page(width=360, height=260)
    if name != "scan":
        style = {}
        if name != "system":
            style = dict(
                fontname="Aileron",
                fontfile=str(
                    repo / "rust/rapiddoc-office/src/metafile/aileron-default.ttf"
                ),
            )
            page.insert_text(
                (210, 42),
                "文档识别",
                fontname="Droid",
                fontfile=str(
                    repo / "rust/rapiddoc-pdf/resources/fonts/DroidSansFallbackFull.ttf"
                ),
                fontsize=18,
            )
        page.insert_text((22, 42), "RapidDoc 2026", fontsize=18, **style)
        page.insert_text(
            (22, 74), "Reading order and font metrics.", fontsize=12, **style
        )
        if name == "rotate":
            page.insert_image((10, 90, 200, 180), stream=scan)
            page.set_rotation(90)
        if name == "mixed":
            page = d.new_page(width=360, height=260)
    if name in ("scan", "mixed"):
        page.insert_image(page.rect, stream=scan)
    d.subset_fonts()
    d.save(out / (name + ".pdf"), no_new_id=True, garbage=4, deflate=True)
    if name == "text":
        d.save(
            out / "encrypted.pdf",
            encryption=pdf.PDF_ENCRYPT_AES_128,
            owner_pw="owner",
            user_pw="test",
        )
    d.close()

# One paragraph with a raster-only middle line. The surrounding text should
# keep this page on the native route until layout reveals the gap.
with pdf.open() as doc, pdf.open() as raster:
    page = doc.new_page(width=360, height=200)
    style = dict(
        fontname="Aileron",
        fontfile=str(repo / "rust/rapiddoc-office/src/metafile/aileron-default.ttf"),
        fontsize=13,
    )
    page.insert_text((22, 40), "First native line in the document.", **style)
    row = raster.new_page(width=310, height=18)
    row.insert_text((1, 13), "Missing line from the image.", **style)
    page.insert_image((21, 45, 331, 63), stream=row.get_pixmap(matrix=pdf.Matrix(3, 3)).tobytes())
    page.insert_text((22, 76), "Last native line in the document.", **style)
    doc.subset_fonts()
    doc.save(out / "partial.pdf", no_new_id=True, garbage=4, deflate=True)
