import collections
import hashlib
import posixpath
import re
import xml.etree.ElementTree as ET
from datetime import date, time, timedelta
from decimal import Decimal
from io import BytesIO
from typing import Any, BinaryIO, cast

from loguru import logger
from openpyxl import load_workbook
from openpyxl.cell.cell import Cell
from openpyxl.drawing.image import Image as XlsImage
from openpyxl.utils.cell import SHEETRANGE_RE, range_to_tuple
from openpyxl.utils.datetime import MAC_EPOCH, to_excel
from openpyxl.worksheet.worksheet import Worksheet
from PIL import Image
from ..image import serialize_office_image
from ..equation.image import OfficeImageEquationDecoder
from ..equation.ooxml import OoxmlEquationDecoder
from ..errors import LegacyOfficeResourceLimitError, OoxmlPackageError
from .....foundation.ooxml_zip import OoxmlZipFile
from .resource_budget import validate_xlsx_merge_budget
from .rich_images import rich_images
from .comments import sheet_comments
from .....content.spans import text_spans
from ..limits import MAX_ENTRY_BYTES
from ..equation.omml import oMath2Latex
from ..streams import read_stream_bytes_from_start, rewind_stream
from ..spreadsheet.html import EQUATION_BOOKENDS, render_spreadsheet_table
from ..spreadsheet.models import AnchoredBlock, FormulaMap, SheetImage
from ..spreadsheet.projector import SpreadsheetProjector
from ..xls.number_format import format_number
from .package_normalizer import normalize_xlsx_package, strip_xlsx_ole_objects_for_openpyxl
from .ooxml_ole import (
    XlsxOleEquationArtifact,
    package_has_sheet_ole_objects,
    read_sheet_image_artifacts,
    read_sheet_equation_artifacts,
    workbook_sheet_parts,
)
from .....schema import BlockType


_MAX_CHART_SLOTS = 1_000_000


def _merge_chart_ranges(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


class XlsxConverter(SpreadsheetProjector):
    def __init__(
        self,
        treat_singleton_as_text: bool = True,
        gap_tolerance: int | None = None,
        include_hidden_sheets: bool = False,
    ) -> None:
        super().__init__(
            treat_singleton_as_text=treat_singleton_as_text,
            gap_tolerance=gap_tolerance,
            include_hidden_sheets=include_hidden_sheets,
        )
        self._chart_slots = 0
        self.zf = None
        self.image_map = {}
        self.cell_image_map = {}
        self._sheet_part_by_title: dict[str, str] = {}
        self._ole_artifacts: list[XlsxOleEquationArtifact] = []
        self._omml_shape_ids: set[str] = set()
        self._omml_artifacts: list[tuple[int, int, str, int]] = []
        self._suppressed_ole_previews: set[tuple[tuple[int, int], str]] = set()
        self._ooxml_equation_decoder = OoxmlEquationDecoder()
        self._image_equation_decoder = OfficeImageEquationDecoder()
        self._reset_conversion_caches()

    def convert(
        self,
        file_stream: BinaryIO,
    ) -> None:
        if rewind_stream(file_stream):
            try:
                self._convert_package_stream(file_stream)
                return
            except (OoxmlPackageError, LegacyOfficeResourceLimitError, MemoryError):
                raise
            except Exception as exc:
                file_bytes = read_stream_bytes_from_start(file_stream)
                self._retry_convert_package_bytes_after_normalization(file_bytes, exc)
                return

        file_bytes = file_stream.read()
        try:
            self._convert_package_bytes(file_bytes)
        except (OoxmlPackageError, LegacyOfficeResourceLimitError, MemoryError):
            raise
        except Exception as exc:
            self._retry_convert_package_bytes_after_normalization(file_bytes, exc)

    def _reset_state(self) -> None:
        """重置解析状态，确保失败重试时不会残留上一次半解析结果。"""
        if self.zf:
            self.zf.close()
        self._chart_slots = 0
        self._reset_projection_state()
        self.zf = None
        self.image_map = {}
        self.cell_image_map = {}
        self._sheet_part_by_title = {}
        self._ole_artifacts = []
        self._omml_shape_ids = set()
        self._omml_artifacts = []
        self._suppressed_ole_previews = set()
        self._ooxml_equation_decoder = OoxmlEquationDecoder()
        self._image_equation_decoder = OfficeImageEquationDecoder()
        self._reset_conversion_caches()

    def _reset_conversion_caches(self) -> None:
        """释放只在当前 XLSX 只读投影期间有效的样式和成功媒体结果。"""
        self._projection_cache_enabled = False
        self._cell_style_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self._resolved_cell_image_cache: dict[str, str] = {}
        self._rich_cells: dict[str, dict[str, str]] = {}
        self._rich_images: dict[str, tuple[str, str]] = {}

    def _extract_cell_style(self, cell: Any) -> dict[str, Any]:
        """在当前工作簿投影期间复用相同样式值，并为每格返回独立字典。"""
        if not self._projection_cache_enabled or type(cell) is not Cell or cell.parent.parent is not self.workbook:
            return super()._extract_cell_style(cell)
        style_key = tuple(cell._style) if cell._style is not None else ()
        style = self._cell_style_cache.get(style_key)
        if style is None:
            style = super()._extract_cell_style(cell)
            self._cell_style_cache[style_key] = style
        return dict(style)

    def _cell_display_text(self, cell: Any) -> str:
        value = cell.value
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, (date, time, timedelta)):
            value = to_excel(value, self.workbook.epoch)
        if isinstance(value, (int, float)):
            code = cell.number_format
            text = format_number(value, code, date1904=self.workbook.epoch == MAC_EPOCH)
            if code.casefold() == "general" and 1e-10 <= abs(value) < 1e-4:
                return format(Decimal(text), "f")
            return text
        return super()._cell_display_text(cell)

    def _convert_package_bytes(self, file_bytes: bytes) -> None:
        """用独立字节流解析 XLSX 包，便于原始包失败后用规范化包重试。"""
        self._convert_package_stream(BytesIO(file_bytes))

    def _convert_package_stream(self, file_stream: BinaryIO) -> None:
        """直接使用可复位的 XLSX 流解析正常路径，避免提前复制完整包字节。"""
        self._reset_state()
        self._projection_cache_enabled = True
        try:
            self.zf = OoxmlZipFile(file_stream)
            if "xl/richData/rdrichvalue.xml" in self.zf.NameToInfo:
                self._rich_images = rich_images(self.zf)
            validate_xlsx_merge_budget(self.zf, rich_cells=self._rich_cells if self._rich_images else None)
            try:
                self._sheet_part_by_title = workbook_sheet_parts(self.zf)
            except (OoxmlPackageError, LegacyOfficeResourceLimitError, MemoryError):
                raise
            except Exception as exc:
                logger.warning(f"Failed to map XLSX worksheet resources: {exc}")
            workbook_stream: BinaryIO = file_stream
            if self.zf is not None and package_has_sheet_ole_objects(
                self.zf,
                self._sheet_part_by_title,
            ):
                file_bytes = read_stream_bytes_from_start(file_stream)
                workbook_stream = BytesIO(strip_xlsx_ole_objects_for_openpyxl(file_bytes))
                with OoxmlZipFile(workbook_stream) as sanitized:
                    validate_xlsx_merge_budget(sanitized)
                rewind_stream(workbook_stream)
            else:
                rewind_stream(file_stream)
            self.workbook = load_workbook(
                filename=workbook_stream,
                data_only=True,
                rich_text=True,
            )
            if self.workbook is not None:
                # 遍历需要参与转换的工作表，避免为隐藏表或尾部空页生成无效页面。
                sheet_pages = []
                people = {}
                for idx, sheet in enumerate(self.workbook._sheets, start=1):
                    if not self.include_hidden_sheets and sheet.sheet_state != "visible":
                        continue
                    logger.debug(f"正在处理第 {idx} 个工作表：{sheet.title}")
                    self.cur_page = []
                    if isinstance(sheet, Worksheet):
                        self._convert_sheet(sheet)
                        part = self._sheet_part_by_title.get(sheet.title)
                        if part:
                            for note in sheet_comments(self.zf, part, people):
                                self.cur_page.append({"type": BlockType.TEXT, "content": text_spans(note)})
                    else:
                        # A chartsheet has drawing anchors but no cell grid.
                        self.cur_page.extend(item[2] for item in self._find_charts_in_sheet(sheet))
                    sheet_pages.append((sheet.title, self.cur_page))
                if self._should_emit_sheet_titles([page for _, page in sheet_pages]):
                    self._prepend_sheet_titles(sheet_pages)
                self.pages.extend(page for _, page in sheet_pages)
            else:
                logger.error("工作簿未初始化。")
        finally:
            self._reset_conversion_caches()
            if self.zf:
                self.zf.close()
                self.zf = None

    def _retry_convert_package_bytes_after_normalization(
        self,
        file_bytes: bytes,
        exc: Exception,
    ) -> None:
        """首次解析失败后，仅在包规范化确实产生变化时使用规范化字节重试。"""
        normalized_bytes = normalize_xlsx_package(file_bytes)
        if normalized_bytes == file_bytes:
            raise exc
        logger.warning(f"Retrying XLSX parsing after package normalization: {exc}")
        self._convert_package_bytes(normalized_bytes)

    def _prepare_sheet_assets(self, sheet: Worksheet) -> None:
        """准备 XLSX 公式、图片与 OLE 素材，并保持既有预览抑制优先级。"""
        self.math_map = self._map_math_formulas_to_cells(sheet)
        self._ole_artifacts = self._read_ole_equation_artifacts(sheet)
        self._suppressed_ole_previews = {
            ((artifact.row, artifact.col), artifact.preview_base64)
            for artifact in self._ole_artifacts
            if artifact.shape_id in self._omml_shape_ids
            and artifact.row is not None
            and artifact.col is not None
            and artifact.preview_base64 is not None
        }
        self._ole_artifacts = [artifact for artifact in self._ole_artifacts if artifact.shape_id not in self._omml_shape_ids]
        for artifact in self._ole_artifacts:
            if artifact.latex is None or artifact.row is None or artifact.col is None:
                continue
            self.math_map.setdefault((artifact.row, artifact.col), []).append(artifact.latex)

        self.sheet_images = self._collect_sheet_images(sheet)
        ole_previews = self._suppressed_ole_previews | {
            ((artifact.row, artifact.col), artifact.preview_base64)
            for artifact in self._ole_artifacts
            if artifact.row is not None and artifact.col is not None and artifact.preview_base64
        }
        self.sheet_images = [image for image in self.sheet_images if (image.anchor, image.image_base64) not in ole_previews]
        self.table_image_map = collections.defaultdict(list)
        part = self._sheet_part_by_title.get(sheet.title)
        references = self._rich_cells.get(part) if part else None
        if references:
            for (row, col), cell in sheet._cells.items():
                if cell.data_type != "e" or cell.value != "#VALUE!":
                    continue
                image = self._rich_images.get(references.get(cell.coordinate))
                if image is None:
                    continue
                media = self._resolve_cell_image_part(image[0])
                if media:
                    cell.value = image[1]
                    cell.data_type = "s"
                    self.table_image_map[(row - 1, col - 1)].append(media)
        for image in self.sheet_images:
            row, col = image.anchor
            if row is None or col is None:
                continue
            if image.latex:
                self.table_image_map[(row, col)].append(EQUATION_BOOKENDS.format(EQ=image.latex))
            elif image.image_base64:
                self.table_image_map[(row, col)].append(f'<img src="{image.image_base64}" />')
        for artifact in self._ole_artifacts:
            if artifact.latex is not None or artifact.preview_base64 is None or artifact.row is None or artifact.col is None:
                continue
            self.table_image_map[(artifact.row, artifact.col)].append(f'<img src="{artifact.preview_base64}" />')

    def _find_additional_visual_artifacts(
        self,
        used_cells: set[tuple[int, int]],
    ) -> list[AnchoredBlock]:
        """输出未被表格吸收的 XLSX 公式、OLE 预览和图片公式。"""
        return [
            *self._find_equation_artifacts_in_sheet(used_cells),
            *self._find_image_equation_artifacts_in_sheet(used_cells),
        ]

    def _read_ole_equation_artifacts(
        self,
        sheet: Worksheet,
    ) -> list[XlsxOleEquationArtifact]:
        """从当前 worksheet part 读取 MathType/Equation 公式和预览。"""

        if self.zf is None:
            return []
        worksheet_part = self._sheet_part_by_title.get(sheet.title)
        if worksheet_part is None:
            return []
        return read_sheet_equation_artifacts(
            self.zf,
            worksheet_part,
            self._ooxml_equation_decoder,
            self._image_equation_decoder,
        )

    def _find_equation_artifacts_in_sheet(
        self,
        used_cells: set[tuple[int, int]],
    ) -> list[tuple[tuple[int, int], int, dict]]:
        """输出未被表格吸收的 OMML/MTEF 公式或缓存预览。"""

        artifacts: list[tuple[tuple[int, int], int, dict]] = []
        for row, col, latex, order in self._omml_artifacts:
            if (row, col) in used_cells:
                continue
            artifacts.append(
                (
                    (row, col),
                    15_000 + order,
                    {
                        "type": BlockType.EQUATION,
                        "content": latex,
                    },
                )
            )
        for artifact in self._ole_artifacts:
            coordinate = (
                artifact.row if artifact.row is not None else 10**9,
                artifact.col if artifact.col is not None else 10**9,
            )
            if artifact.row is not None and artifact.col is not None and (artifact.row, artifact.col) in used_cells:
                continue
            block = None
            if artifact.latex is not None:
                block = {
                    "type": BlockType.EQUATION,
                    "content": artifact.latex,
                }
            elif artifact.preview_base64 is not None:
                block = {
                    "type": BlockType.IMAGE,
                    "image_base64": artifact.preview_base64,
                }
            if block is not None:
                artifacts.append((coordinate, 20_000 + artifact.order, block))
        return artifacts

    def _find_image_equation_artifacts_in_sheet(
        self,
        used_cells: set[tuple[int, int]],
    ) -> list[tuple[tuple[int, int], int, dict]]:
        """按原始 drawing anchor 输出未被表格吸收的图片 comment 公式。"""

        artifacts: list[tuple[tuple[int, int], int, dict]] = []
        for image in self.sheet_images:
            if not image.latex:
                continue
            row, col = image.anchor
            if row is not None and col is not None and (row, col) in used_cells:
                continue
            coordinate = (
                row if row is not None else 10**9,
                col if col is not None else 10**9,
            )
            artifacts.append(
                (
                    coordinate,
                    25_000 + image.order,
                    {"type": BlockType.EQUATION, "content": image.latex},
                )
            )
        return artifacts

    def _read_xlsx_image_member(self, part_name: str) -> bytes | None:
        """从原始 XLSX ZIP 有界读取 media member。"""

        if self.zf is None:
            return None
        normalized = posixpath.normpath(part_name.lstrip("/"))
        if normalized.startswith("../") or normalized not in self.zf.namelist():
            return None
        info = self.zf.getinfo(normalized)
        if info.file_size > MAX_ENTRY_BYTES:
            raise LegacyOfficeResourceLimitError(f"XLSX image exceeds max_entry_bytes={MAX_ENTRY_BYTES}")
        with self.zf.open(info) as stream:
            payload = stream.read(MAX_ENTRY_BYTES + 1)
        if len(payload) > MAX_ENTRY_BYTES:
            raise LegacyOfficeResourceLimitError(f"XLSX image exceeds max_entry_bytes={MAX_ENTRY_BYTES}")
        return payload

    def _raw_sheet_image(
        self,
        image: XlsImage,
    ) -> tuple[bytes, str | None, str | None] | None:
        """有界读取 openpyxl 保留的原始流，避免把写出路径误当源 part。"""

        payload = None
        source = getattr(image, "ref", None)
        if all(callable(getattr(source, method, None)) for method in ("read", "tell", "seek")):
            try:
                position = source.tell()
                try:
                    source.seek(0)
                    payload = source.read(MAX_ENTRY_BYTES + 1)
                finally:
                    source.seek(position)
            except (LegacyOfficeResourceLimitError, MemoryError):
                raise
            except (AttributeError, OSError, TypeError, ValueError):
                payload = None
        if payload is None:
            try:
                payload = image._data()  # type: ignore[attr-defined]
            except (LegacyOfficeResourceLimitError, MemoryError):
                raise
            except Exception:
                return None
        if len(payload) > MAX_ENTRY_BYTES:
            raise LegacyOfficeResourceLimitError(f"XLSX image exceeds max_entry_bytes={MAX_ENTRY_BYTES}")
        # _data() 可能把 BMP/TIFF 转成 PNG，媒体类型必须来自返回的字节。
        try:
            with Image.open(BytesIO(payload)) as decoded:
                content_type = Image.MIME.get(decoded.format)
        except (OSError, ValueError):
            content_type = None
        return payload, None, content_type

    def _collect_sheet_images(self, sheet: Worksheet) -> list[SheetImage]:
        """读取当前工作表的原始图片并识别图片公式。"""
        images: list[SheetImage] = []
        if self.workbook is None:
            return images

        seen: set[tuple[tuple[int | None, int | None], bytes]] = set()
        worksheet_part = self._sheet_part_by_title.get(sheet.title)
        if self.zf is not None and worksheet_part is not None:
            for artifact in read_sheet_image_artifacts(
                self.zf,
                worksheet_part,
            ):
                anchor = (artifact.row, artifact.col)
                digest = hashlib.sha256(artifact.payload).digest()
                key = (anchor, digest)
                if key in seen:
                    continue
                seen.add(key)
                latex = self._image_equation_decoder.probe(
                    artifact.payload,
                    part_name=artifact.part_name,
                ).latex
                image_base64 = serialize_office_image(
                    artifact.payload,
                    equation_decoder=self._image_equation_decoder,
                    part_name=artifact.part_name,
                    content_type=None,
                )
                if latex is None and image_base64 is None:
                    continue
                images.append(
                    SheetImage(
                        anchor=anchor,
                        image_base64=image_base64,
                        latex=latex,
                        order=artifact.order,
                    )
                )

        for image_order, item in enumerate(
            getattr(sheet, "_images", []),  # type: ignore[attr-defined]
            start=10_000,
        ):
            try:
                image: XlsImage = cast(XlsImage, item)
                raw_image = self._raw_sheet_image(image)
                if raw_image is None:
                    continue
                payload, part_name, content_type = raw_image
                anchor = self._get_anchor_pos(item.anchor)
                key = (anchor, hashlib.sha256(payload).digest())
                if key in seen:
                    continue
                seen.add(key)
                latex = self._image_equation_decoder.probe(
                    payload,
                    part_name=part_name,
                    content_type=content_type,
                ).latex
                image_base64 = serialize_office_image(
                    payload,
                    equation_decoder=self._image_equation_decoder,
                    part_name=part_name,
                    content_type=content_type,
                )
                if latex is None and image_base64 is None:
                    continue
                images.append(
                    SheetImage(
                        anchor=anchor,
                        image_base64=image_base64,
                        latex=latex,
                        order=image_order,
                    )
                )
            except (LegacyOfficeResourceLimitError, MemoryError):
                raise
            except Exception as e:
                logger.error(f"无法从 Excel 工作表中提取图片，错误信息：{e}")

        return images

    def _map_math_formulas_to_cells(self, sheet: Worksheet) -> FormulaMap:
        """从 worksheet drawing 恢复按 cell anchor 分组的 OMML 公式。"""
        math_map = collections.defaultdict(list)
        self._omml_shape_ids = set()
        self._omml_artifacts = []
        if not self.zf:
            return math_map

        # Find drawing relation
        drawing_rel = None
        if hasattr(sheet, "_rels"):
            for rel in sheet._rels:
                if rel.Type.endswith("/relationships/drawing"):
                    drawing_rel = rel
                    break

        if not drawing_rel:
            return math_map

        # Resolve path
        # Assuming relative path from worksheets/sheetX.xml to drawings/drawingY.xml
        # Usually target is like "../drawings/drawing1.xml"
        target = drawing_rel.Target
        if target.startswith("../"):
            path = target.replace("../", "xl/")  # simplistic resolution
        elif target.startswith("/"):
            path = target[1:]
        else:
            path = f"xl/worksheets/{target}"  # unlikely but default relative

        # Check if file exists in zip
        if path not in self.zf.namelist():
            # Try generic match if simplistic resolution failed
            # drawing1.xml -> xl/drawings/drawing1.xml
            basename = target.split("/")[-1]
            path = f"xl/drawings/{basename}"
            if path not in self.zf.namelist():
                return math_map

        try:
            with self.zf.open(path) as f:
                tree = ET.parse(f)
                root = tree.getroot()

            # Namespaces
            ns = {
                "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
                "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
                "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
            }

            # Iterate TwoCellAnchor and OneCellAnchor
            for anchor_tag in ["twoCellAnchor", "oneCellAnchor"]:
                for anchor in root.findall(f".//xdr:{anchor_tag}", ns):
                    # Get position
                    from_node = anchor.find("xdr:from", ns)
                    if from_node is None:
                        continue
                    col_node = from_node.find("xdr:col", ns)
                    row_node = from_node.find("xdr:row", ns)
                    if col_node is None or row_node is None:
                        continue

                    r = int(row_node.text)
                    c = int(col_node.text)

                    # Look for math content
                    # Usually in graphicalFrame -> graphic -> graphicData -> oMathPara
                    # But simpler to search descendant m:oMath
                    maths = anchor.findall(".//m:oMath", ns)
                    anchor_latex: list[str] = []
                    for math in maths:
                        # # Simple text extraction
                        # text = "".join(math.itertext())
                        # if text.strip():
                        #     # Wrap in latex block indicator if needed, or just plain text
                        #     # User asked for formula, assuming latex-like visual or text is acceptable
                        #     # Adding simple latex-like wrapper
                        #     math_map[(r, c)].append(f"${text}$")
                        latex = str(oMath2Latex(math)).strip()
                        if latex:
                            math_map[(r, c)].append(latex)
                            anchor_latex.append(latex)
                            self._omml_artifacts.append((r, c, latex, len(self._omml_artifacts)))
                    if anchor_latex:
                        for node in anchor.findall(".//xdr:cNvPr", ns):
                            shape_id = node.get("id")
                            if shape_id:
                                self._omml_shape_ids.add(shape_id)

        except Exception as e:
            logger.warning(f"Error parsing math formulas: {e}")

        return math_map

    def _get_anchor_pos(self, anchor):
        """Helper to get (row, col) from anchor."""
        if hasattr(anchor, "_from"):
            return anchor._from.row, anchor._from.col
        return None, None

    def _extract_chart_range_formula(self, value_source) -> str | None:
        if value_source is None:
            return None

        for attr_name in ("numRef", "strRef", "multiLvlStrRef"):
            ref = getattr(value_source, attr_name, None)
            formula = getattr(ref, "f", None)
            if formula:
                return formula

        return None

    def _iter_chart_reference_formulas(self, chart):
        for series in getattr(chart, "ser", []):
            for attr_name in ("cat", "val", "xVal", "yVal", "bubbleSize"):
                formula = self._extract_chart_range_formula(getattr(series, attr_name, None))
                if formula:
                    yield formula

            tx = getattr(series, "tx", None)
            tx_formula = getattr(getattr(tx, "strRef", None), "f", None)
            if tx_formula:
                yield tx_formula

    def _parse_chart_reference_formula(self, formula: str, sheet_title: str) -> tuple[int, int, int, int] | None:
        if not SHEETRANGE_RE.fullmatch(formula):
            return None
        try:
            (
                formula_sheet_name,
                (
                    min_col,
                    min_row,
                    max_col,
                    max_row,
                ),
            ) = range_to_tuple(formula)
        except ValueError:
            logger.debug("Skip unsupported chart reference formula: {}", formula)
            return None

        if formula_sheet_name.replace("''", "'") != sheet_title:
            logger.debug(
                "Skip chart reference formula from different sheet: {} != {}",
                formula_sheet_name,
                sheet_title,
            )
            return None

        if not all(isinstance(bound, int) for bound in (min_col, min_row, max_col, max_row)):
            logger.debug(
                "Skip chart reference formula with open-ended bounds: {}",
                formula,
            )
            return None

        if not (1 <= min_row <= max_row <= 1_048_576 and 1 <= min_col <= max_col <= 16_384):
            return None
        return min_row - 1, max_row - 1, min_col - 1, max_col - 1

    def _collect_chart_source_axes(self, sheet: Worksheet, chart) -> tuple[list[int], list[int]] | None:
        rows, cols = [], []
        for formula in self._iter_chart_reference_formulas(chart):
            bounds = self._parse_chart_reference_formula(formula, sheet.title)
            if bounds is None:
                return None
            top, bottom, left, right = bounds
            rows.append((top, bottom))
            cols.append((left, right))
        if not rows:
            return None
        rows, cols = _merge_chart_ranges(rows), _merge_chart_ranges(cols)
        slots = sum(b-a+1 for a, b in rows) * sum(b-a+1 for a, b in cols)
        if self._chart_slots + slots > _MAX_CHART_SLOTS:
            raise LegacyOfficeResourceLimitError(f"XLSX chart selections exceed {_MAX_CHART_SLOTS} cells")
        return ([i for a, b in rows for i in range(a, b+1)],
                [i for a, b in cols for i in range(a, b+1)])

    def _find_charts_in_sheet(self, sheet: Worksheet) -> list[AnchoredBlock]:
        chart_artifacts = []
        for order, chart in enumerate(getattr(sheet, "_charts", [])):
            first = next(self._iter_chart_reference_formulas(chart), None)
            if not first:
                continue
            try:
                name = range_to_tuple(first)[0].replace("''", "'")
            except ValueError:
                continue
            if "[" in name or "]" in name:
                continue
            source = sheet
            if name != sheet.title:
                if self.workbook is None or name not in self.workbook.sheetnames:
                    continue
                source = self.workbook[name]
            if not isinstance(source, Worksheet) or (not self.include_hidden_sheets and source.sheet_state != "visible"):
                continue
            axes = self._collect_chart_source_axes(source, chart)
            if axes is None:
                logger.debug(
                    "Skip chart on sheet '{}' because chart source ranges are unsupported",
                    sheet.title,
                )
                continue

            rows, cols = axes
            self._chart_slots += len(rows) * len(cols)
            # Drawing and equation coordinates belong to the host sheet only.
            media, math = getattr(self, "table_image_map", {}), getattr(self, "math_map", {})
            if source is not sheet:
                self.table_image_map, self.math_map = {}, {}
            try:
                chart_table = self._build_synthetic_table_from_sheet_selection(source, rows, cols)
            finally:
                self.table_image_map, self.math_map = media, math
            anchor_row, anchor_col = self._get_anchor_pos(getattr(chart, "anchor", None))
            rich = getattr(getattr(getattr(chart, "title", None), "tx", None), "rich", None)
            title = "".join(run.t or "" for p in getattr(rich, "p", ()) for run in p.r)
            if title:
                chart_artifacts.append((
                    self._get_block_sort_anchor(anchor_row, anchor_col),
                    10_000 + order,
                    {"type": BlockType.TEXT, "content": text_spans(title)},
                ))
            chart_artifacts.append(
                (
                    self._get_block_sort_anchor(anchor_row, anchor_col),
                    10_000 + order,
                    {
                        "type": BlockType.CHART,
                        "content": render_spreadsheet_table(chart_table),
                    },
                )
            )

        return chart_artifacts

    def _resolve_cell_image(self, text: str) -> str:
        """解析 WPS DISPIMG 单元格函数并返回图片或公式 HTML。"""
        match = re.search(r'"([^"]+)"', text)
        if match:
            image_id = match.group(1)

        else:
            logger.error(f"无法从单元格文本中提取图片 ID，文本内容：{text}")
            return ""

        cell_image_map = self._load_cell_image_mappings()

        zip_target_path = posixpath.normpath(posixpath.join("xl", cell_image_map.get(image_id, "")))
        if self.zf is None or zip_target_path not in self.zf.namelist():
            logger.warning(f"图片目标文件不存在，image_id={image_id}, target={zip_target_path}")
            return ""

        return self._resolve_cell_image_part(zip_target_path)

    def _resolve_cell_image_part(self, zip_target_path: str) -> str:
        if self._projection_cache_enabled and zip_target_path in self._resolved_cell_image_cache:
            return self._resolved_cell_image_cache[zip_target_path]

        try:
            image_payload = self._read_xlsx_image_member(zip_target_path)
            if image_payload is None:
                return ""
            latex = self._image_equation_decoder.probe(
                image_payload,
                part_name=zip_target_path,
            ).latex
            if latex:
                result = EQUATION_BOOKENDS.format(EQ=latex)
                if self._projection_cache_enabled:
                    self._resolved_cell_image_cache[zip_target_path] = result
                return result
            img_base64 = serialize_office_image(
                image_payload,
                equation_decoder=self._image_equation_decoder,
                part_name=zip_target_path,
                content_type=None,
            )
            result = rf'<img src="{img_base64}" />' if img_base64 is not None else ""
            if result and self._projection_cache_enabled and self._is_cacheable_cell_bitmap(image_payload, zip_target_path):
                self._resolved_cell_image_cache[zip_target_path] = result
            return result
        except (LegacyOfficeResourceLimitError, MemoryError):
            raise
        except Exception as e:
            logger.warning(f"读取单元格图片失败，target={zip_target_path}, error={e}")
            return ""

    @staticmethod
    def _is_cacheable_cell_bitmap(image_payload: bytes, part_name: str) -> bool:
        """仅复用常见位图的成功序列化，保留矢量降级及部分渲染的逐次诊断。"""
        if posixpath.splitext(part_name)[1].casefold() not in {
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".bmp",
            ".tif",
            ".tiff",
            ".webp",
        }:
            return False
        return image_payload.startswith(
            (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*")
        ) or (image_payload.startswith(b"RIFF") and image_payload[8:12] == b"WEBP")

    def _load_cell_image_mappings(self):
        if self.cell_image_map:
            return self.cell_image_map

        if self.zf is None:
            return {}
        cell_image_embed_to_name = {}
        cellimages_path = "xl/cellimages.xml"
        rels_path = "xl/_rels/cellimages.xml.rels"
        if cellimages_path not in self.zf.namelist() or rels_path not in self.zf.namelist():
            return {}

        try:
            with self.zf.open(cellimages_path) as f:
                root = ET.parse(f).getroot()

            ns = {
                "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
                "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
                "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
                "etc": "http://www.wps.cn/officeDocument/2017/etCustomData",
            }

            for cell_image in root.findall(".//etc:cellImage", ns):
                c_nv_pr = cell_image.find(".//xdr:cNvPr", ns)
                blip = cell_image.find(".//a:blip", ns)
                if c_nv_pr is None or blip is None:
                    continue

                image_name = c_nv_pr.attrib.get("name")
                embed_id = blip.attrib.get(f"{{{ns['r']}}}embed")
                if image_name and embed_id:
                    cell_image_embed_to_name[embed_id] = image_name

            with self.zf.open(rels_path) as f:
                rel_root = ET.parse(f).getroot()

            rel_ns = {"pr": "http://schemas.openxmlformats.org/package/2006/relationships"}
            for rel in rel_root.findall("pr:Relationship", rel_ns):
                rel_id = rel.attrib.get("Id")
                target = rel.attrib.get("Target")
                if rel_id and target:
                    image_name = cell_image_embed_to_name.get(rel_id)
                    if not image_name:
                        logger.warning(f"跳过缺少 cellImage 名称映射的关系: {rel_id}")
                        continue
                    self.cell_image_map[image_name] = target

        except Exception as e:
            logger.warning(f"解析 cellimages 映射失败: {e}")
            return {}

        return self.cell_image_map

    @staticmethod
    def _get_sheet_content_layer(sheet: Worksheet):
        """根据工作表的可见性返回对应的内容层。

        若工作表可见，返回 None（默认层）；否则返回 INVISIBLE 层。

        参数：
            sheet: 待检查的工作表。

        返回：
            ContentLayer.INVISIBLE 或 None。
        """
        return None if sheet.sheet_state == Worksheet.SHEETSTATE_VISIBLE else "INVISIBLE"
