import base64
from concurrent.futures import ThreadPoolExecutor
import json
import mimetypes
import os
import requests
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv

load_dotenv()

from rapid_doc.backend.office.office_analyze import office_analyze
from rapid_doc.backend.office.office_middle_json_mkcontent import union_make as office_union_make
from rapid_doc.backend.pipeline.model_json_to_middle_json import result_to_middle_json as pipeline_result_to_middle_json
from rapid_doc.backend.pipeline.pipeline_analyze import ModelSingleton
from rapid_doc.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze
from rapid_doc.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
from rapid_doc.cli.common import image_suffixes, office_suffixes, prepare_env
from rapid_doc.data.data_reader_writer import FileBasedDataWriter
from rapid_doc.data.data_reader_writer.base import DataWriter
from rapid_doc.pdf_pagination import PreparedLongPagePdf
from rapid_doc.utils.draw_bbox import draw_layout_bbox, draw_span_bbox, draw_line_sort_bbox
from rapid_doc.utils.empty_office import normalize_empty_office_bytes
from rapid_doc.utils.enum_class import MakeMode
from rapid_doc.utils.config_reader import get_processing_window_size
from rapid_doc.utils.guess_suffix_or_lang import guess_suffix_by_bytes
from rapid_doc.utils.pdf_image_tools import images_bytes_to_pdf_bytes
from rapid_doc.utils.inference_locks import pdf_preparation
from rapid_doc.utils.schedule import document_schedule

DocumentInput = str | bytes | Path | BinaryIO | PreparedLongPagePdf

@dataclass
class RapidDocOutput:
    # 统一的解析输出对象，单文档调用时直接返回它；
    # 同时实现了可迭代协议，因此也支持：
    # markdown, images = engine(pdf_bytes)
    markdown: str = ""
    images: dict[str, bytes] = field(default_factory=dict)
    middle_json: dict[str, Any] | None = None
    content_list_json: list[Any] | None = None

    def __iter__(self):
        yield self.markdown
        yield self.images


class MemoryDataWriter(DataWriter):
    # 将写入的数据保存在内存中，便于直接返回给 Python 调用方。
    def __init__(self, parent_dir: str = "images") -> None:
        self._parent_dir = parent_dir
        self.data: dict[str, bytes] = {}

    def write(self, path: str, data: bytes) -> None:
        self.data[path.replace("\\", "/")] = data


class FanoutDataWriter(DataWriter):
    # 同时写入多个 writer。
    def __init__(self, *writers: DataWriter | None) -> None:
        self._writers = [writer for writer in writers if writer is not None]
        self._parent_dir = ""
        for writer in self._writers:
            parent_dir = getattr(writer, "_parent_dir", "")
            if parent_dir:
                self._parent_dir = parent_dir
                break

    def write(self, path: str, data: bytes) -> None:
        for writer in self._writers:
            writer.write(path, data)


class RapidDoc:
    def __init__(
        self,
        layout_config: dict[str, Any] | None = None,
        ocr_config: dict[str, Any] | None = None,
        formula_config: dict[str, Any] | None = None,
        table_config: dict[str, Any] | None = None,
        checkbox_config: dict[str, Any] | None = None,
        image_config: dict[str, Any] | None = None,
        parse_method: str = "auto",
        formula_enable: bool = True,
        table_enable: bool = True,
        lang: str = "ch",
        make_md_mode: str = MakeMode.MM_MD,
        output_dir: str | Path | None = None, # 如果有output_dir会覆盖image_writer和md_writer
        image_writer: DataWriter | None = None,
        md_writer: DataWriter | None = None,
        image_dir_name: str = "images",
        image_output_mode: str = "url", # url / data_uri
        preload_model: bool = False,
        pdf_pages_batch: int = 64,
        max_workers: int | str = "auto",
        pipeline_parallel: bool | str = "auto",
    ) -> None:
        if max_workers != "auto" and (type(max_workers) is not int or max_workers < 1):
            raise ValueError("max_workers must be a positive integer or 'auto'")
        if type(pipeline_parallel) is not bool and pipeline_parallel != "auto":
            raise ValueError("pipeline_parallel must be True, False or 'auto'")
        self.max_workers = max_workers
        self.pipeline_parallel = pipeline_parallel
        self.layout_config = layout_config or {}
        self.ocr_config = ocr_config or {}
        self.formula_config = formula_config or {}
        self.table_config = table_config or {}
        self.checkbox_config = checkbox_config or {}
        self.image_config = image_config or {}

        self.parse_method = parse_method
        self.formula_enable = formula_enable
        self.table_enable = table_enable
        self.lang = lang
        self.make_md_mode = make_md_mode
        self.default_output_dir = output_dir
        self.default_image_writer = image_writer
        self.default_md_writer = md_writer
        self.image_dir_name = image_dir_name or "images"
        self.image_output_mode = image_output_mode
        self.pdf_pages_batch = pdf_pages_batch

        self._validate_image_output_mode(self.image_output_mode)

        # 在实例化阶段主动预热模型，后续 __call__ 时能复用缓存。
        if preload_model:
            self.warmup(lang=lang)

    def warmup(
        self,
        lang: str | None = None,
        formula_enable: bool | None = None,
        table_enable: bool | None = None,
    ) -> None:
        warmup_lang = lang or self.lang
        warmup_formula_enable = (
            self.formula_enable if formula_enable is None else formula_enable
        )
        warmup_table_enable = (
            self.table_enable if table_enable is None else table_enable
        )

        ModelSingleton().get_model(
            lang=warmup_lang,
            formula_enable=warmup_formula_enable,
            table_enable=warmup_table_enable,
            layout_config=self.layout_config,
            ocr_config=self.ocr_config,
            formula_config=self.formula_config,
            table_config=self.table_config,
        )

    def __call__(
        self,
        inputs: DocumentInput | list[DocumentInput],
        output_dir: str | Path | None = None,
        image_writer: DataWriter | None = None,
        md_writer: DataWriter | None = None,
        image_output_mode: str | None = None,
        image_dir_name: str | None = None,
        parse_method: str | None = None,
        formula_enable: bool | None = None,
        table_enable: bool | None = None,
        lang: str | list[str] | None = None,
        start_page_id: int = 0,
        end_page_id: int | None = None,
        f_dump_middle_json: bool = True,
        f_dump_content_list: bool = True,
        f_draw_layout_bbox: bool = False,
        f_draw_span_bbox: bool = False,
        f_draw_line_sort_bbox: bool = False,
        f_dump_orig_pdf: bool = False,
    ) -> RapidDocOutput | list[RapidDocOutput]:
        is_batch = self._is_batch_input(inputs)
        normalized_inputs = list(inputs) if is_batch else [inputs]

        final_image_output_mode = image_output_mode or self.image_output_mode
        final_image_dir_name = image_dir_name or self.image_dir_name
        final_parse_method = parse_method or self.parse_method
        final_formula_enable = (
            self.formula_enable if formula_enable is None else formula_enable
        )
        final_table_enable = (
            self.table_enable if table_enable is None else table_enable
        )
        final_output_dir = output_dir or self.default_output_dir
        final_image_writer = image_writer or self.default_image_writer
        final_md_writer = md_writer or self.default_md_writer

        self._validate_image_output_mode(final_image_output_mode)

        lang_list = self._normalize_lang_list(lang, len(normalized_inputs))
        workers, batch_size = (document_schedule(len(normalized_inputs))
                               if self.max_workers == "auto" else (self.max_workers, len(normalized_inputs)))
        configs = (self.layout_config, self.ocr_config, self.table_config, self.formula_config,
                   self.checkbox_config, self.image_config)
        if (final_image_writer is not None or final_md_writer is not None
                or any(cfg.get("custom_model") is not None for cfg in configs)
                or any(hasattr(item, "read") for item in normalized_inputs)):
            workers = 1
        if workers > 1 and final_output_dir:
            # Match the names assigned by _normalize_single_input before opening writers.
            names = set()
            for index, item in enumerate(normalized_inputs):
                if isinstance(item, str) and self._is_url(item):
                    name = Path(self._infer_remote_name(item, index)).stem
                elif isinstance(item, (str, Path)):
                    name = Path(item).stem
                else:
                    name = f"document_{index + 1}"
                names.add(name.casefold())
            if len(names) != len(normalized_inputs):
                workers = 1

        def parse(index: int) -> RapidDocOutput:
            doc = self._normalize_single_input(normalized_inputs[index], index)
            options = dict(
                name=doc["name"],
                output_dir=final_output_dir,
                image_writer=final_image_writer,
                md_writer=final_md_writer,
                image_dir_name=final_image_dir_name,
                image_output_mode=final_image_output_mode,
                f_dump_middle_json=f_dump_middle_json,
                f_dump_content_list=f_dump_content_list,
            )
            if doc["suffix"] in office_suffixes:
                return self._parse_office(
                    file_bytes=doc["raw_bytes"], file_type=doc["suffix"], **options,
                )
            return self._parse_pipeline_document(
                pdf_bytes=doc["pdf_bytes"],
                lang=lang_list[index],
                parse_method=final_parse_method,
                formula_enable=final_formula_enable,
                table_enable=final_table_enable,
                start_page_id=start_page_id,
                end_page_id=end_page_id,
                f_draw_layout_bbox=f_draw_layout_bbox,
                f_draw_span_bbox=f_draw_span_bbox,
                f_draw_line_sort_bbox=f_draw_line_sort_bbox,
                f_dump_orig_pdf=f_dump_orig_pdf,
                pdf_pages_batch=self.pdf_pages_batch,
                **options,
            )

        outputs = _ordered_map(parse, range(len(normalized_inputs)), workers, batch_size)
        return outputs if is_batch else outputs[0]

    def _parse_pipeline_document(
        self,
        name: str,
        pdf_bytes: bytes | dict[str, Any],
        lang: str,
        parse_method: str,
        formula_enable: bool,
        table_enable: bool,
        output_dir: str | Path | None,
        image_writer: DataWriter | None,
        md_writer: DataWriter | None,
        image_dir_name: str,
        image_output_mode: str,
        start_page_id: int,
        end_page_id: int | None,
        f_dump_middle_json: bool,
        f_dump_content_list: bool,
        f_draw_layout_bbox: bool,
        f_draw_span_bbox: bool,
        f_draw_line_sort_bbox: bool,
        f_dump_orig_pdf: bool,
        pdf_pages_batch: int,
    ) -> RapidDocOutput:
        from rapid_doc.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2

        with pdf_preparation:
            sliced_pdf = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)

        if output_dir:
            local_image_dir, local_md_dir = prepare_env(output_dir, name, parse_method)
            image_writer = FileBasedDataWriter(local_image_dir)
            md_writer = FileBasedDataWriter(local_md_dir)
        memory_writer, combined_writer = self._build_image_writer(image_dir_name, image_writer)
        middle_json = None
        batch_idx = 0
        if not pdf_pages_batch:
            pdf_pages_batch = get_processing_window_size(default=64)

        while True:
            (infer_results, image_lists, page_dicts, languages, ocr_enabled, file_end) = pipeline_doc_analyze(
                [sliced_pdf],
                [lang],
                parse_method=parse_method,
                formula_enable=formula_enable,
                table_enable=table_enable,
                layout_config=self.layout_config,
                ocr_config=self.ocr_config,
                formula_config=self.formula_config,
                table_config=self.table_config,
                checkbox_config=self.checkbox_config,
                start_page_id=batch_idx * pdf_pages_batch,
                end_page_id=None,
                pdf_pages_batch=pdf_pages_batch,
                image_config=self.image_config,
                **({} if self.pipeline_parallel == "auto" else {"pipeline_parallel": self.pipeline_parallel}),
            )

            if not infer_results or (not file_end[0] and not infer_results[0]):
                raise RuntimeError(f"No pages parsed for {name} before reaching the end of the file.")
            window = pipeline_result_to_middle_json(
                infer_results[0], image_lists[0], page_dicts[0], combined_writer,
                languages[0], ocr_enabled[0], formula_enable,
                ocr_config=self.ocr_config,
                image_config=self.image_config,
                batch_idx=batch_idx,
                pdf_pages_batch=pdf_pages_batch,
            )
            if middle_json is None:
                middle_json = window
            else:
                middle_json["pdf_info"].extend(window["pdf_info"])
            if file_end[0]:
                break
            batch_idx += 1

        if f_dump_orig_pdf and md_writer is not None:
            md_writer.write(f"{name}_origin.pdf", self._extract_pdf_bytes(pdf_bytes))
        return self._build_pipeline_output(
            name=name,
            pdf_bytes=sliced_pdf,
            middle_json=middle_json,
            memory_image_writer=memory_writer,
            md_writer=md_writer,
            image_dir_name=image_dir_name,
            image_output_mode=image_output_mode,
            f_dump_middle_json=f_dump_middle_json,
            f_dump_content_list=f_dump_content_list,
            f_draw_layout_bbox=f_draw_layout_bbox,
            f_draw_span_bbox=f_draw_span_bbox,
            f_draw_line_sort_bbox=f_draw_line_sort_bbox,
        )

    def _build_pipeline_output(
        self,
        name: str,
        pdf_bytes: bytes | dict[str, Any],
        middle_json: dict[str, Any],
        memory_image_writer: MemoryDataWriter,
        md_writer: DataWriter | None,
        image_dir_name: str,
        image_output_mode: str,
        f_dump_middle_json: bool,
        f_dump_content_list: bool,
        f_draw_layout_bbox: bool,
        f_draw_span_bbox: bool,
        f_draw_line_sort_bbox: bool = False,
    ) -> RapidDocOutput:
        markdown = pipeline_union_make(
            middle_json["pdf_info"],
            self.make_md_mode,
            image_dir_name,
        )
        content_list_json = pipeline_union_make(
            middle_json["pdf_info"],
            MakeMode.CONTENT_LIST,
            image_dir_name,
        )

        image_bytes_map = dict(memory_image_writer.data)
        logical_image_map = self._build_logical_image_map(
            image_bytes_map,
            image_dir_name=image_dir_name,
        )

        if image_output_mode == "data_uri":
            markdown = self._replace_markdown_images_with_data_uri(
                markdown,
                logical_image_map,
            )

        output = RapidDocOutput(
            markdown=markdown,
            images=image_bytes_map,
            middle_json=middle_json,
            content_list_json=content_list_json,
        )

        self._dump_output_if_needed(
            output=output,
            pdf_bytes=self._extract_pdf_bytes(pdf_bytes),
            name=name,
            md_writer=md_writer,
            f_dump_middle_json=f_dump_middle_json,
            f_dump_content_list=f_dump_content_list,
            f_draw_layout_bbox=f_draw_layout_bbox,
            f_draw_span_bbox=f_draw_span_bbox,
            f_draw_line_sort_bbox=f_draw_line_sort_bbox,
        )
        return output

    def _parse_office(
        self,
        name: str,
        file_bytes: bytes,
        output_dir: str | Path | None,
        image_writer: DataWriter | None,
        md_writer: DataWriter | None,
        image_dir_name: str,
        image_output_mode: str,
        f_dump_middle_json: bool,
        f_dump_content_list: bool,
        file_type: str,
    ) -> RapidDocOutput:
        if output_dir:
            local_image_dir, local_md_dir = prepare_env(output_dir, name, f"office")
            image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)
        memory_image_writer, combined_image_writer = self._build_image_writer(
            image_dir_name=image_dir_name,
            extra_image_writer=image_writer,
        )

        middle_json, model_json = office_analyze(
            file_bytes,
            image_writer=combined_image_writer,
            file_type=file_type,
        )
        markdown = office_union_make(
            middle_json["pdf_info"],
            self.make_md_mode,
            image_dir_name,
        )
        content_list_json = office_union_make(
            middle_json["pdf_info"],
            MakeMode.CONTENT_LIST,
            image_dir_name,
        )

        image_bytes_map = dict(memory_image_writer.data)
        logical_image_map = self._build_logical_image_map(
            image_bytes_map,
            image_dir_name=image_dir_name,
        )

        if image_output_mode == "data_uri":
            markdown = self._replace_markdown_images_with_data_uri(
                markdown,
                logical_image_map,
            )

        output = RapidDocOutput(
            markdown=markdown,
            images=image_bytes_map,
            middle_json=middle_json,
            content_list_json=content_list_json,
        )

        self._dump_output_if_needed(
            output=output,
            pdf_bytes=file_bytes,
            name=name,
            md_writer=md_writer,
            f_dump_middle_json=f_dump_middle_json,
            f_dump_content_list=f_dump_content_list,
            f_draw_layout_bbox=False,
            f_draw_span_bbox=False,
        )
        return output

    def _dump_output_if_needed(
        self,
        output: RapidDocOutput,
        pdf_bytes: bytes,
        name: str,
        md_writer: DataWriter | None,
        f_dump_middle_json: bool,
        f_dump_content_list: bool,
        f_draw_layout_bbox: bool,
        f_draw_span_bbox: bool,
        f_draw_line_sort_bbox: bool = False,
    ) -> None:
        if md_writer is None:
            return
        if isinstance(pdf_bytes, dict):
            pdf_bytes = pdf_bytes["pdf_bytes"]
        md_writer.write_string(f"{name}.md", output.markdown)
        if f_dump_middle_json:
            md_writer.write_string(
                f"{name}_middle.json",
                json.dumps(output.middle_json, ensure_ascii=False, indent=4),
            )
        if f_dump_content_list:
            md_writer.write_string(
                f"{name}_content_list.json",
                json.dumps(output.content_list_json, ensure_ascii=False, indent=4),
            )
        if not (f_draw_layout_bbox or f_draw_span_bbox or f_draw_line_sort_bbox):
            return
        with pdf_preparation:
            if f_draw_layout_bbox:
                draw_layout_bbox(output.middle_json["pdf_info"], pdf_bytes, md_writer, f"{name}_layout.pdf")
            if f_draw_span_bbox:
                draw_span_bbox(output.middle_json["pdf_info"], pdf_bytes, md_writer, f"{name}_span.pdf")
            if f_draw_line_sort_bbox:
                draw_line_sort_bbox(output.middle_json["pdf_info"], pdf_bytes, md_writer, f"{name}_line_sort.pdf")

    def _build_image_writer(
        self,
        image_dir_name: str,
        extra_image_writer: DataWriter | None,
    ) -> tuple[MemoryDataWriter, DataWriter]:
        memory_image_writer = MemoryDataWriter(parent_dir=image_dir_name)
        return memory_image_writer, FanoutDataWriter(memory_image_writer, extra_image_writer)

    def _normalize_single_input(
        self,
        item: DocumentInput,
        index: int,
    ) -> dict[str, Any]:
        if isinstance(item, PreparedLongPagePdf):
            name = f"document_{index + 1}"
            doc = self._build_normalized_doc(item.pdf_bytes, name, "pdf", index)
            if item.prepared:
                if not item.page_mappings or any(
                    mapping.output_page_index != i for i, mapping in enumerate(item.page_mappings)
                ):
                    raise ValueError("Expected one ordered pagination mapping per output page")
                doc["pdf_bytes"] = {
                    "pdf_bytes": item.pdf_bytes,
                    "page_strategies": tuple(mapping.strategy for mapping in item.page_mappings),
                }
            return doc

        if isinstance(item, str) and self._is_url(item):
            return self._normalize_url_input(item, index)

        if isinstance(item, (str, Path)):
            path = Path(item)
            if not path.exists():
                raise FileNotFoundError(f"Input file not found: {path}")

            file_suffix = path.suffix.lower().lstrip(".")
            raw_bytes = path.read_bytes()
            return self._build_normalized_doc(
                raw_bytes=raw_bytes,
                name=path.stem,
                suffix=file_suffix,
                index=index,
            )

        if isinstance(item, bytearray):
            item = bytes(item)

        if hasattr(item, "read"):
            try:
                item.seek(0)
            except (AttributeError, OSError, ValueError):
                pass
            raw_bytes = item.read()
            if not isinstance(raw_bytes, bytes):
                raise TypeError("Document streams must return bytes")
            stream_name = getattr(item, "name", "")
            stream_path = Path(stream_name) if isinstance(stream_name, (str, Path)) else None
            return self._build_normalized_doc(
                raw_bytes=raw_bytes,
                name=stream_path.stem if stream_path and stream_path.stem else f"document_{index + 1}",
                suffix=stream_path.suffix if stream_path else "",
                index=index,
            )

        if isinstance(item, bytes):
            return self._build_normalized_doc(
                raw_bytes=item,
                name=f"document_{index + 1}",
                suffix="",
                index=index,
            )

        raise TypeError(f"Unsupported input type: {type(item)}")

    def _normalize_url_input(
        self,
        url: str,
        index: int,
    ) -> dict[str, Any]:
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        remote_name = self._infer_remote_name(url, index)
        return self._build_normalized_doc(
            raw_bytes=response.content,
            name=Path(remote_name).stem,
            suffix=Path(remote_name).suffix.lower().lstrip("."),
            index=index,
        )

    def _build_normalized_doc(
        self,
        raw_bytes: bytes,
        name: str,
        suffix: str,
        index: int,
    ) -> dict[str, Any]:
        doc_name = name or f"document_{index + 1}"
        file_suffix = suffix.lower().lstrip(".") if suffix else ""
        raw_bytes = normalize_empty_office_bytes(raw_bytes, file_suffix)
        if not file_suffix:
            file_suffix = guess_suffix_by_bytes(raw_bytes)

        if file_suffix in image_suffixes:
            pdf_bytes = images_bytes_to_pdf_bytes(raw_bytes)
        elif file_suffix in ["pdf", *office_suffixes]:
            pdf_bytes = raw_bytes
        else:
            raise ValueError(f"Unsupported input suffix: {file_suffix}")

        return {
            "name": doc_name,
            "suffix": file_suffix,
            "raw_bytes": raw_bytes,
            "pdf_bytes": pdf_bytes,
        }

    def _infer_remote_name(self, url: str, index: int) -> str:
        parsed = urlparse(url)
        remote_name = Path(unquote(parsed.path)).name
        if remote_name:
            return remote_name
        return f"document_{index + 1}"

    def _normalize_lang_list(
        self,
        lang: str | list[str] | None,
        doc_count: int,
    ) -> list[str]:
        if lang is None:
            return [self.lang] * doc_count
        if isinstance(lang, str):
            return [lang] * doc_count
        if len(lang) != doc_count:
            raise ValueError("The length of lang list must match the number of inputs.")
        return list(lang)

    def _replace_markdown_images_with_data_uri(
        self,
        markdown: str,
        logical_image_map: dict[str, bytes],
    ) -> str:
        updated_markdown = markdown
        replacements = sorted(logical_image_map.items(), key=lambda item: len(item[0]), reverse=True)
        for logical_ref, image_bytes in replacements:
            data_uri = self._to_data_uri(logical_ref, image_bytes)
            updated_markdown = updated_markdown.replace(logical_ref, data_uri)
        return updated_markdown

    def _build_logical_image_map(
        self,
        image_bytes_map: dict[str, bytes],
        image_dir_name: str,
    ) -> dict[str, bytes]:
        logical_image_map: dict[str, bytes] = {}
        for image_name, image_bytes in image_bytes_map.items():
            logical_ref = f"{image_dir_name}/{image_name}".replace("\\", "/")
            logical_image_map[logical_ref] = image_bytes
            logical_image_map[image_name] = image_bytes
        return logical_image_map

    def _extract_pdf_bytes(self, pdf_bytes: bytes | dict[str, Any]) -> bytes:
        if isinstance(pdf_bytes, dict):
            return pdf_bytes["pdf_bytes"]
        return pdf_bytes

    def _to_data_uri(self, logical_ref: str, image_bytes: bytes) -> str:
        suffix = Path(logical_ref).suffix.lower().lstrip(".") or "png"
        mime_type = mimetypes.guess_type(f"image.{suffix}")[0] or f"image/{suffix}"
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    def _validate_image_output_mode(self, image_output_mode: str) -> None:
        if image_output_mode not in {"url", "data_uri"}:
            raise ValueError(
                "image_output_mode only supports 'url' and 'data_uri'."
            )

    def _is_batch_input(self, inputs: Any) -> bool:
        if isinstance(inputs, (bytes, bytearray, str, Path)) or hasattr(inputs, "read"):
            return False
        return isinstance(inputs, Iterable)

    def _is_url(self, value: str) -> bool:
        try:
            parsed = urlparse(value)
        except Exception:
            return False
        return bool(parsed.scheme and parsed.netloc)


def _ordered_map(function, items, workers, batch_size):
    if workers <= 1 or len(items) <= 1:
        return list(map(function, items))

    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        results = []
        for start in range(0, len(items), batch_size):
            results.extend(pool.map(function, items[start:start + batch_size]))
        return results


if __name__ == '__main__':

    __dir__ = Path(__file__).resolve().parent.parent
    output_dir = os.path.join(__dir__, "output")

    doc_path_list = [
        __dir__ / "demo/pdfs/示例1-论文模板.pdf",
        __dir__ / "demo/docx/test.docx",
    ]
    engine = RapidDoc()
    outputs = engine(doc_path_list, output_dir=output_dir)
    for output in outputs:
        print(output.markdown)
