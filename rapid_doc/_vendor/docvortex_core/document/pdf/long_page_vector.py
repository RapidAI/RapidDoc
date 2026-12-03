# Derived from DocVortex c5aa46c, Copyright (c) 2026 DocVortex contributors (MIT).
"""在有界内容流中按视觉纵向位置分配绘制指令，共享原字体、图像与字形编码。"""

from __future__ import annotations

import base64
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from io import BytesIO
import math
import zlib

from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject, ByteStringObject, ContentStream, DictionaryObject, NameObject, NumberObject,
    StreamObject, TextStringObject,
)

from .native_coordinates import _multiply_pdf_matrices as _compose

_IDENTITY = (1, 0, 0, 1, 0, 0)
_MAX_STREAM = 64 * 1024 * 1024
_MAX_OPS = 100_000
_MAX_STREAM_COUNT = 1024
_MAX_SLICE_BYTES = 256 * 1024 * 1024
_SHOW = {b"Tj", b"TJ", b"'", b'"'}
_PATH = {b"m", b"l", b"c", b"v", b"y", b"h", b"re"}
_PAINT = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*"}
_STATE = set(b"Tf TL Tc Tw Tz Tr Ts rg RG g G k K sc SC scn SCN cs CS gs w J j M d ri i".split())


class VectorUnsupported(ValueError):
    """标记当前页无法验证为无损矢量切片的具体原因。"""


class PaginationLimitError(ValueError):
    """Pagination would exceed its byte, object, or page budget."""


def _entry(dictionary, key, default=None):
    return dictionary[key] if key in dictionary else default


def _inflate(data, limit):
    decoder = zlib.decompressobj()
    decoded = decoder.decompress(data, limit + 1)
    if len(decoded) > limit or decoder.unconsumed_tail:
        raise PaginationLimitError("decoded_content_byte_budget")
    if not decoder.eof or decoder.unused_data:
        raise VectorUnsupported("invalid_flate_stream")
    return decoded


def _bounded_stream(stream, limit):
    kind = _entry(stream, "/Filter")
    if isinstance(kind, list) and len(kind) == 1:
        kind = kind[0].get_object()
    if _entry(stream, "/DecodeParms") or kind not in (None, "/FlateDecode"):
        raise VectorUnsupported("unsupported_content_filter")
    data = stream._data
    if kind is not None:
        return _inflate(data, limit)
    if len(data) > limit:
        raise PaginationLimitError("content_byte_budget")
    return data


@dataclass
class _Budget:
    """所有页面内容及嵌套 Form 共用一次解析预算。"""

    remaining_bytes: int
    remaining_encoded: int
    remaining_ops: int


def _parse(contents, reader, budget, visit):
    """用 pypdf 解析语义并保留原始操作字节，防止 CID 字符串和浮点数二次序列化失真。"""
    streams = contents if isinstance(contents, list) else [contents]
    if len(streams) > _MAX_STREAM_COUNT:
        raise PaginationLimitError("content_stream_count")
    streams = [ref.get_object() for ref in streams]
    budget.remaining_encoded -= sum(len(stream._data) for stream in streams)
    if budget.remaining_encoded < 0:
        raise PaginationLimitError("content_byte_budget")
    data = BytesIO()
    for stream in streams:
        limit = budget.remaining_bytes - 1
        if limit < 0:
            raise PaginationLimitError("content_byte_budget")
        ascii85 = _entry(stream, "/Filter") == ["/ASCII85Decode", "/FlateDecode"] and not _entry(stream, "/DecodeParms")
        if ascii85:
            # ReportLab 的 ASCII85 外层可能用 z 压缩四个零字节，解码前核对扩展上界。
            encoded = stream._data
            if len(encoded) + 4 * encoded.count(b"z") > _MAX_STREAM:
                raise PaginationLimitError("ascii85_byte_budget")
        try:
            decoded = _inflate(base64.a85decode(encoded, adobe=True), limit) if ascii85 else _bounded_stream(stream, limit)
        except PaginationLimitError as exc:
            raise PaginationLimitError("content_byte_budget") from exc
        budget.remaining_bytes -= len(decoded) + 1
        data.write(decoded)
        data.write(b"\n")
    raw = memoryview(data.getvalue())
    start = 0

    class Operations:
        """接收解析器逐条读出的操作，在物化完整操作列表前执行预算检查。"""

        def append(self, operation):
            """记录当前操作在原流中的精确字节边界。"""
            nonlocal start
            budget.remaining_ops -= 1
            if budget.remaining_ops < 0:
                raise PaginationLimitError("content_operation_budget")
            end = data.tell()
            visit(*operation, raw[start:end])
            start = end

    parser = ContentStream(None, reader, forced_encoding="bytes")
    parser._operations = Operations()
    parser._parse_content_stream(data)


def _check_forms(resources, reader, budget, seen, reasons, ancestors=()):
    """递归核对 Form 并记录文字、循环或过深结构。"""
    if len(ancestors) > 16:
        reasons.append("form_depth")
        return
    objects = resources["/XObject"] if "/XObject" in resources else {}
    for ref in objects.values():
        obj = ref.get_object()
        if id(obj) in ancestors:
            reasons.append("cyclic_form")
            continue
        if obj.get("/Subtype") != "/Form" or id(obj) in seen:
            continue
        seen.add(id(obj))

        def check(operands, operator, raw):
            """Form 内文字无法随外层裁剪剔除，整页转入栅格路径。"""
            if not reasons and (operator in _SHOW or operator == b"BT"):
                reasons.append("text_in_form")

        _parse(obj, reader, budget, check)
        if "/Resources" in obj:
            _check_forms(obj["/Resources"], reader, budget, seen, reasons, (*ancestors, id(obj)))


def _geometry(page):
    """求媒体框与裁剪框交集的正交转正矩阵及其视觉尺寸。"""
    x0, y0 = map(max, page.mediabox[:2], page.cropbox[:2])
    x1, y1 = map(min, page.mediabox[2:], page.cropbox[2:])
    w, h = x1 - x0, y1 - y0
    rotation = _entry(page, "/Rotate", 0) % 360
    matrix = {
        0: (1, 0, 0, 1, -x0, -y0),
        90: (0, -1, 1, 0, -y0, x1),
        180: (-1, 0, 0, -1, x1, y1),
        270: (0, 1, -1, 0, y1, -x0),
    }.get(rotation)
    if matrix is None or min(w, h) <= 0:
        raise VectorUnsupported("page_geometry")
    return matrix, (w, h) if rotation in (0, 180) else (h, w)


@dataclass
class _State:
    """跟踪定位文字和描边所需的图形状态；其余设置由原始指令原样传递。"""

    ctm: tuple
    size: float = 0
    leading: float = 0
    rise: float = 0
    width: float = 1
    miter: float = 10

    def update(self, op, args, resources):
        """按原始次序记录会改变纵向文字位置或描边范围的持久设置。"""
        if op == b"Tf":
            self.size = args[1]
        elif op == b"TL":
            self.leading = args[0]
        elif op == b"Ts":
            self.rise = args[0]
        elif op == b"Tr" and args[0] >= 4:
            raise VectorUnsupported("text_clipping")
        elif op == b"w":
            self.width = args[0]
        elif op == b"M":
            self.miter = args[0]
        elif op == b"gs":
            gs = resources["/ExtGState"][args[0]]
            self.width = gs.get("/LW", self.width)
            self.miter = gs.get("/ML", self.miter)
            if set(gs) - {"/Type", "/ca", "/CA", "/BM", "/AIS", "/SA", "/OP", "/op", "/OPM", "/RI", "/LW", "/ML", "/LJ", "/LC"}:
                raise VectorUnsupported("complex_graphics_state")


@dataclass
class _MarkedContent:
    start: int
    graphics_depth: int
    in_text: bool
    ranges: list[tuple[int, int]] = field(default_factory=list)

    def merge_ranges(self):
        merged = []
        for first, end in sorted(self.ranges):
            if merged and first <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((first, end))
        self.ranges = merged

    def __contains__(self, index):
        i = bisect_right(self.ranges, (index, math.inf)) - 1
        return i >= 0 and index < self.ranges[i][1]


def _check_mark(op, args):
    """Accept inline paragraph and artifact metadata with no external dependencies."""
    if (len(args) != (2 if op == b"BDC" else 1) or not isinstance(args[0], NameObject)
            or args[0] not in {"/P", "/Artifact"}):
        raise VectorUnsupported("unsupported_marked_content")
    if op == b"BMC":
        return
    tag, props = args
    if type(props) is not DictionaryObject:
        raise VectorUnsupported("unsupported_marked_content")
    if tag == "/P":
        mcid = props.get("/MCID")
        valid = (set(props) <= {"/MCID", "/Lang"}
                 and ("/MCID" not in props or isinstance(mcid, NumberObject) and mcid >= 0)
                 and ("/Lang" not in props or isinstance(props.get("/Lang"), (TextStringObject, ByteStringObject))))
    else:
        attached = props.get("/Attached", ArrayObject())
        valid = (set(props) <= {"/Attached", "/Type", "/Subtype"}
                 and isinstance(attached, ArrayObject) and all(isinstance(v, NameObject) for v in attached)
                 and all(isinstance(props.get(key), NameObject) for key in ("/Type", "/Subtype") if key in props))
    if not valid:
        raise VectorUnsupported("unsupported_marked_content")


def _span(matrix, coords):
    """把路径控制点投影到转正后的纵轴，不以原坐标轴近似旋转物件。"""
    _, b, _, d, _, f = matrix
    ys = [x * b + y * d + f for x, y in zip(coords[::2], coords[1::2], strict=True)]
    return min(ys), max(ys)


def _corners(x0, y0, x1, y1):
    """列出矩形四角供旋转或剪切矩阵投影。"""
    return (x0, y0, x1, y0, x1, y1, x0, y1)


def check_resources(page, reader):
    """核对页面和 Form 的解析预算，返回页面操作及 Form 是否包含文字。"""
    budget = _Budget(_MAX_STREAM, _MAX_STREAM, _MAX_OPS)
    operations = []

    def collect(args, op, raw):
        """保留已核对的页面操作，分配切片时不再解压和解析内容流。"""
        operations.append((args, op, raw))

    _parse(_entry(page, "/Contents", []), reader, budget, collect)
    resources = _entry(page, "/Resources", {})
    reasons = []
    _check_forms(resources, reader, budget, set(), reasons)
    for reason in reasons:
        if reason != "text_in_form":
            raise VectorUnsupported(reason)
    if "/Group" in page or "/Pattern" in resources:
        raise VectorUnsupported("page_group_or_pattern")
    return operations, bool(reasons)


def _segments(page, norm, height, cuts, operations):
    """把保留原词法的片段分配给连续切片，文字显示操作只分配一次。"""
    resources = page["/Resources"]
    segments = []
    all_pages = (0, len(cuts) - 1)
    state = _State(norm)
    stack = []
    scopes = []
    marks = []
    tm = tlm = _IDENTITY
    in_text = False
    block = []
    path = bytearray()
    path_lo, path_hi = math.inf, -math.inf
    clip = False

    def extent(lo, hi):
        """边界相交的图形保留在两侧切片，由各页的裁剪框决定可见区域。"""
        return max(0, bisect_left(cuts, height - hi) - 1), min(all_pages[1], bisect_right(cuts, height - lo))

    def add(raw, pages=all_pages):
        """把状态片段和按页筛选的绘制片段按输入顺序保存。"""
        (block if in_text else segments).append((pages, raw))

    def painted(pages, *, record_mark=True):
        """汇总当前 q/Q 范围的实际绘制页，允许整体跳过没有外部副作用的状态。"""
        if scopes:
            scope = scopes[-1]
            scope[1] = min(scope[1], pages[0])
            scope[2] = max(scope[2], pages[1])
        if record_mark and marks and pages[0] < pages[1]:
            marks[-1].ranges.append(pages)

    def visit(args, op, raw):
        """解释图形与文字定位状态，保留隐藏显示操作对后续行定位的影响。"""
        nonlocal state, tm, tlm, in_text, path_lo, path_hi, clip
        if op in _PATH:
            coords = args
            if op == b"re":
                x, y, w, h = args
                coords = _corners(x, y, x + w, y + h)
            if coords:
                lo, hi = _span(state.ctm, coords)
                path_lo, path_hi = min(path_lo, lo), max(path_hi, hi)
            path.extend(raw)
            return
        if op in {b"W", b"W*"}:
            clip = True
            path.extend(raw)
            return
        if op in _PAINT or op == b"n":
            pages = all_pages
            if not clip and path_lo <= path_hi:
                stroke = op not in {b"f", b"F", b"f*", b"n"}
                pad = 2 + (abs(state.width) * max(1, state.miter) * math.hypot(state.ctm[1], state.ctm[3]) if stroke else 0)
                pages = extent(path_lo - pad, path_hi + pad)
            if op != b"n":
                painted(pages)
            path.extend(raw)
            add(bytes(path), pages)
            path.clear()
            path_lo, path_hi, clip = math.inf, -math.inf, False
            return
        if path:
            raise VectorUnsupported("interleaved_path")
        if op in {b"BDC", b"BMC"}:
            _check_mark(op, args)
            if len(marks) >= 256:
                raise VectorUnsupported("marked_content_depth")
            marks.append(_MarkedContent(len(block if in_text else segments), len(stack), in_text))
            add(raw)
            return
        if op == b"EMC":
            if not marks or args:
                raise VectorUnsupported("unbalanced_marked_content")
            mark = marks.pop()
            if mark.graphics_depth != len(stack) or mark.in_text != in_text:
                raise VectorUnsupported("unbalanced_marked_content")
            mark.merge_ranges()
            target = block if in_text else segments
            # Drop empty tags while keeping persistent graphics/text state in its original order.
            target[mark.start] = (mark, target[mark.start][1])
            add(raw, mark)
            if marks:
                marks[-1].ranges.extend(mark.ranges)
            return
        if op == b"q":
            if in_text:
                raise VectorUnsupported("graphics_scope_inside_BT")
            if len(stack) >= 256:
                raise VectorUnsupported("graphics_stack_depth")
            scopes.append([len(segments), all_pages[1], 0])
            stack.append(replace(state))
        elif op == b"Q":
            if in_text or not stack:
                raise VectorUnsupported("unbalanced_graphics_scope")
            if marks and marks[-1].graphics_depth == len(stack):
                raise VectorUnsupported("unbalanced_marked_content")
            state = stack.pop()
            start, first, end = scopes.pop()
            painted((first, end), record_mark=False)
            # 遇到不在该状态范围内的切片，可以直接跳到其 Q 操作之后。
            segments[start] = ("scope", (first, end, len(segments) + 1, segments[start][1]))
        elif op == b"cm":
            state.ctm = _compose(args, state.ctm)
        elif op == b"BT":
            if in_text:
                raise VectorUnsupported("nested_BT")
            tm = tlm = _IDENTITY
            in_text = True
            return
        elif op == b"ET":
            if not in_text:
                raise VectorUnsupported("unmatched_ET")
            if marks and marks[-1].in_text:
                raise VectorUnsupported("unbalanced_marked_content")
            # 只含位置和显示操作的文字块，在无字切片整块省略。状态设置跨 ET 保留。
            in_text = False
            segments.append((None, block.copy()))
            block.clear()
            return
        elif op == b"Tm":
            tm = tlm = args
        elif op in {b"Td", b"TD", b"T*", b"'", b'"'}:
            if op == b"TD":
                state.leading = -args[1]
            dx, dy = args if op in {b"Td", b"TD"} else (0, -state.leading)
            tm = tlm = _compose((1, 0, 0, 1, dx, dy), tlm)
        elif op in _STATE:
            state.update(op, args, resources)
        elif op == b"Do":
            obj = resources["/XObject"][args[0]]
            matrix = state.ctm
            if obj["/Subtype"] == "/Form":
                matrix = _compose(obj.get("/Matrix", _IDENTITY), matrix)
                coords = _corners(*obj["/BBox"])
            elif obj["/Subtype"] == "/Image":
                coords = _corners(0, 0, 1, 1)
            else:
                raise VectorUnsupported("unknown_xobject")
            pages = extent(*_span(matrix, coords))
            painted(pages)
            add(raw, pages)
            return
        elif op not in _SHOW and op not in {b"INLINE IMAGE", b"sh"}:
            raise VectorUnsupported("unsupported_operator_" + op.decode("ascii", "replace"))
        if op in _SHOW:
            if not in_text:
                raise VectorUnsupported("text_outside_BT")
            matrix = _compose(tm, state.ctm)
            y = matrix[5] + matrix[3] * (state.rise + 0.4 * state.size)
            owner = bisect_right(cuts, height - y) - 1
            if y == 0:
                owner = all_pages[1] - 1
            if op in {b"'", b'"'}:
                # 展开简写：行进和间距留在所有切片，字符串仍复用原始字节编码。
                if op == b'"':
                    add(f"\n{float(args[0]):.12f} Tw {float(args[1]):.12f} Tc".encode())
                block.append(("position", b"\nT*"))
                operand = BytesIO()
                args[-1].write_to_stream(operand)
                raw = b"\n" + operand.getvalue() + b" Tj"
            painted((owner, owner + 1))
            add(raw, (owner, owner + 1))
        else:
            if op in {b"sh", b"INLINE IMAGE"}:
                painted(all_pages)
            # 位置操作仅影响当前文字块，可随空文字块一起省略。
            if in_text and op in {b"Tm", b"Td", b"T*"}:
                block.append(("position", raw))
            else:
                add(raw)

    for args, op, raw in operations:
        visit(args, op, raw)
    if marks:
        raise VectorUnsupported("unbalanced_marked_content")
    if in_text or stack or path:
        raise VectorUnsupported("unbalanced_content")
    return segments


def _slice_bytes(segments, index):
    """依次写入当前切片可见的操作和所有持久状态，省略空文字块。"""
    def visible(pages):
        if isinstance(pages, _MarkedContent):
            return index in pages
        return pages[0] <= index < pages[1]

    buf = BytesIO()
    cursor = 0
    while cursor < len(segments):
        pages, raw = segments[cursor]
        cursor += 1
        if pages == "scope":
            first, end, after, token = raw
            if first <= index < end:
                buf.write(token)
                buf.write(b"\n")
            else:
                cursor = after
        elif pages is None:
            if any(p != "position" and visible(p) for p, _ in raw):
                buf.write(b"\nBT\n")
                for p, part in raw:
                    if p == "position" or visible(p):
                        buf.write(part)
                        buf.write(b"\n")
                buf.write(b"ET\n")
        elif visible(pages):
            buf.write(raw)
            buf.write(b"\n")
    return buf.getvalue()


def copy_metadata(reader, writer):
    """复制原件的标准字符串描述，保留标题、作者等读者可见信息。"""
    info = reader.metadata or {}
    keys = ("/Title", "/Author", "/Subject", "/Keywords", "/Creator")
    writer.add_metadata({key: info[key] for key in keys if key in info and isinstance(info[key], str)})


def clone_resources(page, writer):
    """使用目标写入器的源对象映射，保证多个原页共用的字体和图片只克隆一次。"""
    resources = page["/Resources"].clone(writer)
    if not isinstance(resources, DictionaryObject):
        raise VectorUnsupported("invalid_resources")
    return getattr(resources, "indirect_reference", None) or writer._add_object(resources)


def build_slices(page, reader, cuts, operations):
    """按源页视觉点区间平移原内容流，共用一次克隆的字体及图像资源。"""
    if "/StructParents" in page or "/StructParent" in page:
        raise VectorUnsupported("unsupported_marked_content")
    norm, (width, height) = _geometry(page)
    if not math.isclose(height, cuts[-1], abs_tol=0.01):
        raise VectorUnsupported("page_box_mismatch")
    cuts = (*cuts[:-1], height)
    segments = _segments(page, norm, height, cuts, operations)
    with PdfWriter() as writer, BytesIO() as output:
        writer.pdf_header = max(writer.pdf_header, reader.pdf_header)
        copy_metadata(reader, writer)
        ref = clone_resources(page, writer)
        total = 0
        for i, (top, bottom) in enumerate(zip(cuts, cuts[1:])):
            h = bottom - top
            dest = writer.add_blank_page(width, h)
            dest.cropbox = dest.mediabox
            dest[NameObject("/Rotate")] = NumberObject(0)
            dest[NameObject("/Resources")] = ref
            matrix = (*norm[:5], norm[5] - (height - bottom))
            cm = " ".join(f"{x:.10f}" for x in matrix)
            wrapper = f"q\n0 0 {width:.10f} {h:.10f} re W n\n{cm} cm\n".encode()
            content = _slice_bytes(segments, i)
            total += len(content)
            if total > _MAX_SLICE_BYTES:
                raise PaginationLimitError("slice_content_byte_budget")
            encoded = StreamObject()
            encoded._data = zlib.compress(wrapper + content + b"\nQ\n", level=1)
            encoded[NameObject("/Filter")] = NameObject("/FlateDecode")
            dest[NameObject("/Contents")] = writer._add_object(encoded)
        writer.write(output)
        return output.getvalue()


def _reading_position(point):
    """将同一字符的多次出现按行及横坐标排序，容忍原点的浮点舍入。"""
    return round(point[1], 1), point[0]


def verify_slices(original, source_index, payload, cuts, width):
    """逐页核对可见字符、数量及源坐标，最后实际渲染尾页以验证资源完整性。"""
    from . import PDFDocument

    expected = [defaultdict(list) for _ in cuts[1:]]
    for char in original.get_page_chars(source_index):
        if not char["char"].strip():
            continue
        x0, y0, x1, y1 = char["bbox"]
        y = (y0 + y1) / 2
        if not 0 <= y <= cuts[-1] and y0 < cuts[-1] and y1 > 0 and x0 < width and x1 > 0:
            # 页框可能只露出一截字形，按中心剔除会丢像素，保留绘制又会出现页外字符。
            raise VectorUnsupported("partially_cropped_character")
        if 0 <= y <= cuts[-1]:
            i = min(bisect_right(cuts, y) - 1, len(expected) - 1)
            origin = char.get("origin")
            if origin is None:
                raise VectorUnsupported("missing_character_origin")
            ox, oy = origin
            expected[i][char["char"]].append((ox, oy - cuts[i]))
    with PDFDocument(payload) as result:
        if result.page_count != len(expected):
            raise VectorUnsupported("slice_count_mismatch")
        for i, reference in enumerate(expected):
            height = cuts[i + 1] - cuts[i]
            if any(abs(a - b) > 0.02 for a, b in zip((width, height), result.page_size(i))):
                raise VectorUnsupported("slice_size_mismatch")
            actual = defaultdict(list)
            if result.page_char_count(i) > _MAX_OPS:
                raise VectorUnsupported("slice_character_budget")
            for char in result.get_page_chars(i):
                if not char["char"].strip():
                    continue
                _, y0, _, y1 = char["bbox"]
                y = (y0 + y1) / 2
                if not -2 <= y <= height + 2:
                    raise VectorUnsupported("off_page_character")
                origin = char.get("origin")
                if origin is None:
                    raise VectorUnsupported("missing_character_origin")
                actual[char["char"]].append(origin)
            if actual.keys() != reference.keys():
                raise VectorUnsupported("character_mismatch")
            for key, points in actual.items():
                # 先按纵轴再按横轴比较，保留相同 Unicode 的各个实际实例。
                a = sorted(points, key=_reading_position)
                b = sorted(reference[key], key=_reading_position)
                if len(a) != len(b) or any(math.dist(p, q) > 0.15 for p, q in zip(a, b)):
                    raise VectorUnsupported("character_geometry_mismatch")
        with result._open_page(result.page_count - 1) as page:
            with closing(page.render(scale=min(1, 256 / max(page.get_size())))):
                pass
