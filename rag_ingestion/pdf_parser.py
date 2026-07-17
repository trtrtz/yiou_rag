from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from rag_ingestion.chunker import DocumentChunker
    from rag_ingestion.mineru_parser import MinerUConfig, MinerUDocumentParser
    from rag_ingestion.models import BoundingBox, ParsedDocument, StructuralBlock, TocNode
else:
    from .chunker import DocumentChunker
    from .mineru_parser import MinerUConfig, MinerUDocumentParser
    from .models import BoundingBox, ParsedDocument, StructuralBlock, TocNode


HEADING_PATTERNS = [
    re.compile(r"^第[一二三四五六七八九十百]+[章节部分篇].*"),
    re.compile(r"^[一二三四五六七八九十]+、.*"),
    re.compile(r"^（[一二三四五六七八九十]+）.*"),
    re.compile(r"^\([一二三四五六七八九十]+\).*"),
    re.compile(r"^\d+[.、．]\s*.+"),
]


@dataclass(slots=True)
class PdfParserConfig:
    min_heading_length: int = 2
    max_heading_length: int = 40
    min_heading_font_ratio: float = 1.3
    strong_heading_font_ratio: float = 1.6
    min_style_heading_length: int = 6
    max_style_heading_tokens: int = 2
    max_heading_width_ratio: float = 0.72
    merge_line_gap_ratio: float = 1.6
    default_section_name: str = "正文"
    toc_min_candidate_lines: int = 4
    toc_max_pages: int = 6
    auto_ocr_fallback: bool = True
    ocr_lang: str = "chi_sim+eng"
    ocr_psm: int = 6
    garble_min_chars: int = 80
    garble_suspicious_ratio_threshold: float = 0.35
    garble_control_ratio_threshold: float = 0.02


@dataclass(slots=True)
class TocCandidateEntry:
    level: int
    title: str
    marker: str | None = None
    parent_marker: str | None = None
    page_no: int | None = None


@dataclass(slots=True)
class PdfLayoutElement:
    text: str
    page_no: int
    bbox: BoundingBox
    order: int
    element_type: str = "text"
    font_size: float | None = None
    font_name: str | None = None
    is_bold: bool | None = None
    line_height: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class PdfPageLayout:
    page_no: int
    width: float | None = None
    height: float | None = None
    elements: list[PdfLayoutElement] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class PdfOutlineItem:
    level: int
    title: str
    page_no: int


@dataclass(slots=True)
class PdfParseInput:
    report_id: str
    title: str
    summary: str = ""
    ai_summary: str = ""
    source: str = ""
    source_url: str = ""
    pub_time: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class PdfBackendResult:
    pages: list[PdfPageLayout]
    outline: list[PdfOutlineItem] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


class PdfLayoutBackend(ABC):
    @abstractmethod
    def extract(self, file_path: str | Path) -> PdfBackendResult:
        raise NotImplementedError


class PyMuPdfBackend(PdfLayoutBackend):
    def extract(self, file_path: str | Path) -> PdfBackendResult:
        try:
            import fitz
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "PyMuPdfBackend requires PyMuPDF. Install it with `pip install pymupdf`."
            ) from exc

        path = Path(file_path)
        pages: list[PdfPageLayout] = []
        outline: list[PdfOutlineItem] = []

        with fitz.open(path) as doc:
            outline = self._extract_outline(doc)
            for page_index, page in enumerate(doc, start=1):
                page_dict = page.get_text("dict")
                elements: list[PdfLayoutElement] = []
                raw_lines: list[str] = []
                order = 0

                for block in page_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    lines = block.get("lines", [])
                    text_parts: list[str] = []
                    font_sizes: list[float] = []
                    font_names: list[str] = []
                    is_bold = False
                    bbox_value = block.get("bbox")

                    for line in lines:
                        line_parts: list[str] = []
                        for span in line.get("spans", []):
                            span_text = str(span.get("text", "")).strip()
                            if not span_text:
                                continue
                            text_parts.append(span_text)
                            line_parts.append(span_text)
                            size = span.get("size")
                            if isinstance(size, (int, float)):
                                font_sizes.append(float(size))
                            font_name = span.get("font")
                            if font_name:
                                font_names.append(str(font_name))
                                if "bold" in str(font_name).lower():
                                    is_bold = True
                        line_text = self._merge_span_text(line_parts)
                        if line_text:
                            raw_lines.append(line_text)

                    text = self._merge_span_text(text_parts)
                    if not text or not bbox_value:
                        continue

                    x0, y0, x1, y1 = bbox_value
                    font_size = sum(font_sizes) / len(font_sizes) if font_sizes else None
                    font_name = font_names[0] if font_names else None
                    elements.append(
                        PdfLayoutElement(
                            text=text,
                            page_no=page_index,
                            bbox=BoundingBox(
                                page_no=page_index,
                                x0=float(x0),
                                y0=float(y0),
                                x1=float(x1),
                                y1=float(y1),
                            ),
                            order=order,
                            element_type="paragraph",
                            font_size=font_size,
                            font_name=font_name,
                            is_bold=is_bold,
                            metadata={
                                "backend": "pymupdf",
                                "page_width": float(page.rect.width),
                                "page_height": float(page.rect.height),
                                "block_width": float(x1 - x0),
                                "block_height": float(y1 - y0),
                            },
                        )
                    )
                    order += 1

                pages.append(
                    PdfPageLayout(
                        page_no=page_index,
                        width=float(page.rect.width),
                        height=float(page.rect.height),
                        elements=elements,
                        metadata={"backend": "pymupdf", "raw_lines": raw_lines},
                    )
                )

        return PdfBackendResult(
            pages=pages,
            outline=outline,
            metadata={"backend": "pymupdf"},
        )

    def _extract_outline(self, doc: object) -> list[PdfOutlineItem]:
        outline_items: list[PdfOutlineItem] = []
        toc = doc.get_toc(simple=True)
        for item in toc:
            if len(item) < 3:
                continue
            level, title, page_no = item[:3]
            if not title or not page_no:
                continue
            outline_items.append(
                PdfOutlineItem(
                    level=int(level),
                    title=str(title).strip(),
                    page_no=int(page_no),
                )
            )
        return outline_items

    def _merge_span_text(self, text_parts: list[str]) -> str:
        text = " ".join(part for part in text_parts if part)
        return re.sub(r"\s+", " ", text).strip()


class TesseractOcrBackend(PdfLayoutBackend):
    def __init__(self, lang: str = "chi_sim+eng", psm: int = 6):
        self.lang = lang
        self.psm = psm

    def extract(self, file_path: str | Path) -> PdfBackendResult:
        tesseract_bin = shutil.which("tesseract")
        if not tesseract_bin:
            raise RuntimeError("OCR fallback requires `tesseract` to be installed and in PATH.")
        self._ensure_lang_available(tesseract_bin)

        try:
            import fitz
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("OCR fallback requires PyMuPDF. Install it with `pip install pymupdf`.") from exc

        pages: list[PdfPageLayout] = []
        path = Path(file_path)
        with tempfile.TemporaryDirectory(prefix="pdf_ocr_") as tmpdir:
            tmpdir_path = Path(tmpdir)
            with fitz.open(path) as doc:
                for page_index, page in enumerate(doc, start=1):
                    image_path = tmpdir_path / f"page_{page_index:04d}.png"
                    output_base = tmpdir_path / f"page_{page_index:04d}_ocr"
                    pix = page.get_pixmap(dpi=200, alpha=False)
                    pix.save(str(image_path))
                    self._run_tesseract(tesseract_bin, image_path, output_base)
                    elements, raw_lines = self._load_tesseract_tsv(output_base.with_suffix(".tsv"), page_index)
                    pages.append(
                        PdfPageLayout(
                            page_no=page_index,
                            width=float(page.rect.width),
                            height=float(page.rect.height),
                            elements=elements,
                            metadata={"backend": "tesseract_ocr", "raw_lines": raw_lines},
                        )
                    )

        return PdfBackendResult(
            pages=pages,
            outline=[],
            metadata={"backend": "tesseract_ocr", "ocr_lang": self.lang, "ocr_psm": self.psm},
        )

    def _ensure_lang_available(self, tesseract_bin: str) -> None:
        result = subprocess.run(
            [tesseract_bin, "--list-langs"],
            capture_output=True,
            text=True,
            check=False,
        )
        available = set(line.strip() for line in result.stdout.splitlines()[1:] if line.strip())
        required = set(part for part in self.lang.split("+") if part)
        missing = sorted(required - available)
        if missing:
            raise RuntimeError(
                "OCR fallback requires tesseract language data missing from this machine: "
                + ", ".join(missing)
            )

    def _run_tesseract(self, tesseract_bin: str, image_path: Path, output_base: Path) -> None:
        cmd = [
            tesseract_bin,
            str(image_path),
            str(output_base),
            "-l",
            self.lang,
            "--psm",
            str(self.psm),
            "tsv",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"OCR fallback failed on {image_path.name}: {result.stderr.strip() or result.stdout.strip()}")

    def _load_tesseract_tsv(self, tsv_path: Path, page_no: int) -> tuple[list[PdfLayoutElement], list[str]]:
        rows = tsv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not rows:
            return [], []
        header = rows[0].split("\t")
        groups: dict[tuple[int, int, int], dict[str, object]] = {}
        for row in rows[1:]:
            cols = row.split("\t")
            if len(cols) != len(header):
                continue
            item = dict(zip(header, cols))
            text = item.get("text", "").strip()
            conf = item.get("conf", "-1").strip()
            if not text or conf in {"-1", ""}:
                continue
            key = (int(item["block_num"]), int(item["par_num"]), int(item["line_num"]))
            group = groups.setdefault(
                key,
                {
                    "words": [],
                    "left": int(item["left"]),
                    "top": int(item["top"]),
                    "right": int(item["left"]) + int(item["width"]),
                    "bottom": int(item["top"]) + int(item["height"]),
                },
            )
            group["words"].append(text)
            group["left"] = min(int(group["left"]), int(item["left"]))
            group["top"] = min(int(group["top"]), int(item["top"]))
            group["right"] = max(int(group["right"]), int(item["left"]) + int(item["width"]))
            group["bottom"] = max(int(group["bottom"]), int(item["top"]) + int(item["height"]))

        elements: list[PdfLayoutElement] = []
        raw_lines: list[str] = []
        for order, key in enumerate(sorted(groups.keys())):
            group = groups[key]
            text = " ".join(group["words"]).strip()
            if not text:
                continue
            raw_lines.append(text)
            elements.append(
                PdfLayoutElement(
                    text=text,
                    page_no=page_no,
                    bbox=BoundingBox(
                        page_no=page_no,
                        x0=float(group["left"]),
                        y0=float(group["top"]),
                        x1=float(group["right"]),
                        y1=float(group["bottom"]),
                        coordinate_space="image_pixels",
                    ),
                    order=order,
                    element_type="paragraph",
                    metadata={"backend": "tesseract_ocr"},
                )
            )
        return elements, raw_lines


class PdfDocumentParser:
    def __init__(
        self,
        backend: PdfLayoutBackend | None = None,
        ocr_backend: PdfLayoutBackend | None = None,
        config: PdfParserConfig | None = None,
    ):
        self.backend = backend
        self.ocr_backend = ocr_backend
        self.config = config or PdfParserConfig()

    def parse_file(self, file_path: str | Path, doc: PdfParseInput) -> ParsedDocument:
        if self.backend is None:
            raise RuntimeError(
                "PdfDocumentParser requires a PdfLayoutBackend. "
                "Inject a backend backed by pdfplumber, PyMuPDF, OCR, or another layout extractor."
            )
        backend_result = self.backend.extract(file_path)
        fallback_reason = self._detect_garble_reason(backend_result)
        if fallback_reason and self.config.auto_ocr_fallback:
            ocr_backend = self.ocr_backend or TesseractOcrBackend(
                lang=self.config.ocr_lang,
                psm=self.config.ocr_psm,
            )
            try:
                ocr_result = ocr_backend.extract(file_path)
                ocr_result.metadata["ocr_fallback_used"] = True
                ocr_result.metadata["ocr_fallback_reason"] = fallback_reason
                return self.parse_layout(ocr_result, doc, file_path=file_path)
            except RuntimeError as exc:
                backend_result.metadata["ocr_fallback_attempted"] = True
                backend_result.metadata["ocr_fallback_error"] = str(exc)
                backend_result.metadata["ocr_recommended"] = True
                backend_result.metadata["garble_detected"] = True
                backend_result.metadata["garble_reason"] = fallback_reason

        return self.parse_layout(backend_result, doc, file_path=file_path)

    def parse_layout(
        self,
        backend_result: PdfBackendResult,
        doc: PdfParseInput,
        file_path: str | Path | None = None,
    ) -> ParsedDocument:
        blocks: list[StructuralBlock] = []
        section_stack: list[str] = []
        char_cursor = 0
        block_order = 0

        toc_like_page_numbers = self._detect_toc_like_pages(backend_result.pages)
        toc_page_numbers = self._select_primary_toc_pages(toc_like_page_numbers)
        elements = self._flatten_elements(backend_result.pages)
        body_font_size = self._estimate_body_font_size(elements)
        native_outline = backend_result.outline if self._is_usable_native_outline(
            backend_result.outline,
            len(backend_result.pages),
        ) else []
        outline_items = (
            native_outline
            or self._extract_outline_from_toc_pages(backend_result.pages, toc_page_numbers, elements, toc_like_page_numbers)
            or self._infer_outline_from_elements(elements, body_font_size, skip_pages=toc_like_page_numbers)
        )
        toc_nodes = self._build_toc_nodes(outline_items, len(backend_result.pages))

        for element in elements:
            if element.page_no in toc_like_page_numbers:
                continue
            text = self._normalize_text(element.text)
            if not text:
                continue

            page_toc_node = self._find_toc_node_for_page(toc_nodes, element.page_no)
            matched_toc_node = self._match_toc_node_heading(toc_nodes, element.page_no, text)

            if matched_toc_node is not None:
                section_stack = matched_toc_node.path.copy()
                continue

            heading_level = self._detect_heading_level(element, text, body_font_size)
            if heading_level > 0:
                if page_toc_node is not None:
                    section_stack = self._append_local_heading(page_toc_node.path, text)
                else:
                    section_stack = self._update_section_stack(section_stack, heading_level, text)
                continue

            if not section_stack:
                if page_toc_node is not None:
                    section_stack = page_toc_node.path.copy()
                else:
                    section_stack = [self.config.default_section_name]

            char_start = char_cursor
            char_end = char_start + len(text)
            active_toc_node = page_toc_node

            blocks.append(
                StructuralBlock(
                    block_id=f"{doc.report_id}_blk_{block_order:05d}",
                    report_id=doc.report_id,
                    block_type=self._normalize_block_type(element.element_type),
                    text=text,
                    heading_level=len(section_stack),
                    page_no_start=element.page_no,
                    page_no_end=element.page_no,
                    char_start=char_start,
                    char_end=char_end,
                    order=block_order,
                    toc_node_id=active_toc_node.node_id if active_toc_node is not None else None,
                    bboxes=[element.bbox],
                    metadata={
                        "source_type": "pdf",
                        "font_size": element.font_size,
                        "font_name": element.font_name,
                        "is_bold": element.is_bold,
                        "line_height": element.line_height,
                        "page_no": element.page_no,
                        "toc_path": active_toc_node.path if active_toc_node is not None else None,
                        **element.metadata,
                    },
                )
            )
            char_cursor = char_end + 1
            block_order += 1

        content_text = "\n".join(block.text for block in blocks)
        metadata = {
            "content_source": "pdf",
            "page_count": len(backend_result.pages),
            "outline_count": len(backend_result.outline),
            "native_outline_used": bool(native_outline),
            "inferred_toc": not bool(native_outline) and bool(toc_nodes),
            "toc_like_pages": sorted(toc_like_page_numbers),
            "toc_pages": sorted(toc_page_numbers),
            "toc_node_count": len(toc_nodes),
            **backend_result.metadata,
            **doc.metadata,
        }
        if file_path is not None:
            metadata["file_path"] = str(file_path)

        return ParsedDocument(
            report_id=doc.report_id,
            title=doc.title,
            summary=doc.summary,
            ai_summary=doc.ai_summary,
            content_html="",
            content_text=content_text,
            source=doc.source,
            source_url=doc.source_url,
            pub_time=doc.pub_time,
            blocks=blocks,
            toc_nodes=toc_nodes,
            metadata=metadata,
        )

    def _flatten_elements(self, pages: list[PdfPageLayout]) -> list[PdfLayoutElement]:
        flattened: list[PdfLayoutElement] = []
        for page in sorted(pages, key=lambda item: item.page_no):
            flattened.extend(sorted(page.elements, key=lambda item: item.order))
        return flattened

    def _detect_toc_like_pages(self, pages: list[PdfPageLayout]) -> set[int]:
        toc_pages: set[int] = set()
        previous_was_toc = False

        for page in sorted(pages, key=lambda item: item.page_no):
            raw_lines = page.metadata.get("raw_lines", [])
            lines = [self._normalize_text(line) for line in raw_lines if self._normalize_text(str(line))]
            if not lines:
                previous_was_toc = False
                continue
            keyword_hit = any(self._is_toc_header(line) for line in lines)
            candidate_count = sum(
                1 for line in lines if self._is_candidate_toc_line(line) or self._is_page_label_only(line)
            )
            short_line_count = sum(1 for line in lines if len(line) <= 40)
            long_line_count = sum(1 for line in lines if len(line) >= 60)
            bullet_count = sum(1 for line in lines if line.startswith(("◆", "•", "-", "■")))
            is_toc = keyword_hit and candidate_count >= self.config.toc_min_candidate_lines
            if not is_toc and previous_was_toc:
                is_toc = (
                    candidate_count >= self.config.toc_min_candidate_lines
                    and short_line_count >= max(4, len(lines) // 2)
                    and long_line_count <= 2
                    and bullet_count == 0
                )
            if is_toc:
                toc_pages.add(page.page_no)
            previous_was_toc = is_toc
            if len(toc_pages) >= self.config.toc_max_pages:
                break

        return toc_pages

    def _select_primary_toc_pages(self, toc_like_pages: set[int]) -> set[int]:
        if not toc_like_pages:
            return set()
        sorted_pages = sorted(toc_like_pages)
        primary = [sorted_pages[0]]
        for page_no in sorted_pages[1:]:
            if page_no == primary[-1] + 1:
                primary.append(page_no)
            else:
                break
        return set(primary)

    def _build_toc_nodes(self, outline: list[PdfOutlineItem], page_count: int) -> list[TocNode]:
        if not outline:
            return []

        nodes: list[TocNode] = []
        for index, item in enumerate(outline):
            parent = self._find_parent_toc_node(nodes, item.level)
            path = parent.path + [item.title] if parent is not None else [item.title]
            end_page = page_count
            for next_item in outline[index + 1 :]:
                if next_item.level <= item.level:
                    end_page = max(item.page_no, next_item.page_no - 1)
                    break
            nodes.append(
                TocNode(
                    node_id=f"toc_{index:04d}",
                    level=item.level,
                    title=item.title,
                    start_page=item.page_no,
                    end_page=end_page,
                    path=path,
                    parent_node_id=parent.node_id if parent is not None else None,
                    metadata={"source": "toc_inferred"},
                )
            )
        return nodes

    def _find_parent_toc_node(self, nodes: list[TocNode], level: int) -> TocNode | None:
        for node in reversed(nodes):
            if node.level < level:
                return node
        return None

    def _find_toc_node_for_page(self, toc_nodes: list[TocNode], page_no: int) -> TocNode | None:
        candidates = [
            node for node in toc_nodes if node.start_page <= page_no <= node.end_page
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda node: (node.level, node.start_page), reverse=True)
        return candidates[0]

    def _match_toc_node_heading(self, toc_nodes: list[TocNode], page_no: int, text: str) -> TocNode | None:
        normalized_text = self._normalize_text(text)
        for node in toc_nodes:
            if node.start_page != page_no:
                continue
            if self._normalize_text(node.title) == normalized_text:
                return node
        return None

    def _estimate_body_font_size(self, elements: list[PdfLayoutElement]) -> float:
        sizes = [element.font_size for element in elements if element.font_size and element.font_size > 0]
        if not sizes:
            return 10.0
        sizes.sort()
        return sizes[len(sizes) // 2]

    def _is_usable_native_outline(self, outline: list[PdfOutlineItem], page_count: int) -> bool:
        if len(outline) >= 2:
            return True
        if len(outline) == 1 and outline[0].page_no <= max(3, int(page_count * 0.6)):
            return True
        return False

    def _infer_outline_from_elements(
        self,
        elements: list[PdfLayoutElement],
        body_font_size: float,
        skip_pages: set[int] | None = None,
    ) -> list[PdfOutlineItem]:
        outline: list[PdfOutlineItem] = []
        seen_titles: set[tuple[int, str]] = set()
        skip_pages = skip_pages or set()

        for element in elements:
            if element.page_no in skip_pages:
                continue
            text = self._normalize_text(element.text)
            if not text:
                continue
            level = self._detect_toc_heading_level(element, text, body_font_size)
            if level <= 0:
                continue
            normalized_title = self._normalize_toc_title(text)
            if not normalized_title or normalized_title in {"目录", "contents"}:
                continue
            dedupe_key = (element.page_no, normalized_title)
            if dedupe_key in seen_titles:
                continue
            seen_titles.add(dedupe_key)
            outline.append(
                PdfOutlineItem(
                    level=level,
                    title=normalized_title,
                    page_no=element.page_no,
                )
            )

        return outline

    def _extract_outline_from_toc_pages(
        self,
        pages: list[PdfPageLayout],
        toc_page_numbers: set[int],
        elements: list[PdfLayoutElement],
        skip_page_numbers: set[int],
    ) -> list[PdfOutlineItem]:
        if not toc_page_numbers:
            return []

        candidates = self._parse_toc_candidates(pages, toc_page_numbers)
        if not candidates:
            return []
        return self._locate_toc_candidates(candidates, elements, skip_page_numbers)

    def _parse_toc_candidates(
        self,
        pages: list[PdfPageLayout],
        toc_page_numbers: set[int],
    ) -> list[TocCandidateEntry]:
        candidates: list[TocCandidateEntry] = []
        current_top: TocCandidateEntry | None = None
        current_children: list[TocCandidateEntry] = []

        for page in sorted(pages, key=lambda item: item.page_no):
            if page.page_no not in toc_page_numbers:
                continue
            raw_lines = page.metadata.get("raw_lines", [])
            for raw_line in raw_lines:
                line = self._normalize_text(str(raw_line))
                if not line or self._is_toc_header(line):
                    continue

                inline_entry = self._parse_inline_toc_entry(line)
                if inline_entry is not None:
                    candidates.append(inline_entry)
                    if inline_entry.level == 1:
                        current_top = inline_entry
                        current_children = []
                    else:
                        current_children.append(inline_entry)
                    continue

                if self._is_page_label_only(line):
                    if current_top is not None and not current_top.marker:
                        current_top.marker = self._normalize_section_marker(line)
                        for child in current_children:
                            if not child.parent_marker:
                                child.parent_marker = current_top.marker
                    continue

                subsection_entry = self._parse_numbered_subsection_entry(line)
                if subsection_entry is not None:
                    if current_top is not None and current_top.marker and not subsection_entry.parent_marker:
                        subsection_entry.parent_marker = current_top.marker
                    candidates.append(subsection_entry)
                    current_children.append(subsection_entry)
                    continue

                top_entry = self._parse_plain_top_level_toc_entry(line)
                if top_entry is not None:
                    candidates.append(top_entry)
                    current_top = top_entry
                    current_children = []

        deduped: list[TocCandidateEntry] = []
        seen: set[tuple[int, str, str | None]] = set()
        for candidate in candidates:
            key = (candidate.level, candidate.title, candidate.marker)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(candidate)
        return deduped

    def _locate_toc_candidates(
        self,
        candidates: list[TocCandidateEntry],
        elements: list[PdfLayoutElement],
        skip_page_numbers: set[int],
    ) -> list[PdfOutlineItem]:
        matched_pages: dict[int, int] = {}

        for index, candidate in enumerate(candidates):
            if candidate.level > 1:
                page_no = self._locate_candidate_page(candidate, elements, skip_page_numbers)
                if page_no is not None:
                    matched_pages[index] = page_no

        for index, candidate in enumerate(candidates):
            if candidate.level == 1:
                page_no = self._locate_candidate_page(candidate, elements, skip_page_numbers)
                if page_no is not None:
                    matched_pages[index] = page_no
                    continue
                child_pages = [
                    matched_pages[child_index]
                    for child_index, child in enumerate(candidates)
                    if child.level > candidate.level
                    and child.parent_marker
                    and candidate.marker
                    and child.parent_marker == candidate.marker
                    and child_index in matched_pages
                ]
                if child_pages:
                    matched_pages[index] = min(child_pages)

        page_count = max((element.page_no for element in elements), default=1)
        self._fill_missing_child_pages(candidates, matched_pages, page_count)

        outline: list[PdfOutlineItem] = []
        for index, candidate in enumerate(candidates):
            page_no = matched_pages.get(index)
            if page_no is None:
                continue
            outline.append(
                PdfOutlineItem(
                    level=candidate.level,
                    title=candidate.title,
                    page_no=page_no,
                )
            )

        outline.sort(key=lambda item: (item.page_no, item.level))
        return outline

    def _fill_missing_child_pages(
        self,
        candidates: list[TocCandidateEntry],
        matched_pages: dict[int, int],
        page_count: int,
    ) -> None:
        top_level_indices = [index for index, candidate in enumerate(candidates) if candidate.level == 1]
        for top_pos, top_index in enumerate(top_level_indices):
            top_candidate = candidates[top_index]
            parent_page = matched_pages.get(top_index)
            if parent_page is None:
                continue
            next_top_page = None
            if top_pos + 1 < len(top_level_indices):
                next_top_page = matched_pages.get(top_level_indices[top_pos + 1])
            range_end = (next_top_page - 1) if next_top_page is not None else page_count
            child_indices = [
                idx
                for idx in range(top_index + 1, len(candidates))
                if candidates[idx].level > top_candidate.level
                and candidates[idx].parent_marker
                and top_candidate.marker
                and candidates[idx].parent_marker == top_candidate.marker
            ]
            cursor = parent_page
            for child_index in child_indices:
                if child_index in matched_pages:
                    cursor = max(cursor, matched_pages[child_index] + 1)
                    continue
                if cursor <= range_end:
                    matched_pages[child_index] = cursor
                    cursor += 1

    def _locate_candidate_page(
        self,
        candidate: TocCandidateEntry,
        elements: list[PdfLayoutElement],
        skip_page_numbers: set[int],
    ) -> int | None:
        marker_pattern = self._marker_to_heading_prefix(candidate.marker)
        title_normalized = self._normalize_toc_title(candidate.title)

        for element in elements:
            if element.page_no in skip_page_numbers:
                continue
            text = self._normalize_text(element.text)
            if not text:
                continue
            if marker_pattern and re.match(marker_pattern, text):
                return element.page_no
            if candidate.level == 1 and candidate.marker and text.startswith(f"{candidate.marker}.1"):
                return element.page_no
            if title_normalized and title_normalized == self._normalize_toc_title(text):
                return element.page_no
        return None

    def _detect_heading_level(
        self,
        element: PdfLayoutElement,
        text: str,
        body_font_size: float,
    ) -> int:
        if not (self.config.min_heading_length <= len(text) <= self.config.max_heading_length):
            return 0
        if text.endswith(("。", "；", ";", "？", "?", "！", "!", "：", ":")):
            return 0

        font_ratio = (element.font_size / body_font_size) if element.font_size and body_font_size else 1.0
        numbered_heading = any(pattern.match(text) for pattern in HEADING_PATTERNS)
        style_heading = bool(element.is_bold) or font_ratio >= self.config.min_heading_font_ratio

        if numbered_heading:
            return self._level_from_heading_text(text)
        if style_heading and self._looks_like_style_heading(element, text, font_ratio):
            return 2
        return 0

    def _detect_toc_heading_level(
        self,
        element: PdfLayoutElement,
        text: str,
        body_font_size: float,
    ) -> int:
        if not (self.config.min_heading_length <= len(text) <= self.config.max_heading_length):
            return 0
        if text.endswith(("。", "；", ";", "？", "?", "！", "!", "：", ":")):
            return 0
        if self._looks_like_tabular_row(text):
            return 0

        font_ratio = (element.font_size / body_font_size) if element.font_size and body_font_size else 1.0
        if any(pattern.match(text) for pattern in HEADING_PATTERNS):
            return self._level_from_heading_text(text)
        if self._looks_like_style_heading(element, text, font_ratio) and font_ratio >= self.config.strong_heading_font_ratio:
            return 2
        return 0

    def _parse_inline_toc_entry(self, text: str) -> TocCandidateEntry | None:
        normalized = self._normalize_text(text)
        numbered_sub = self._parse_numbered_subsection_entry(normalized)
        if numbered_sub is not None:
            return numbered_sub
        if re.match(r"^第[一二三四五六七八九十百]+[章节部分篇]\s*.+", normalized):
            return TocCandidateEntry(level=1, title=normalized, marker=normalized.split()[0] if " " in normalized else None)
        inline = re.match(r"^(.*?)(?:\.{2,}|\s{2,})(\d{1,3})$", normalized)
        if inline:
            title = self._normalize_toc_title(inline.group(1))
            marker = self._normalize_section_marker(inline.group(2))
            if title:
                return TocCandidateEntry(level=1, title=title, marker=marker)
        return None

    def _parse_numbered_subsection_entry(self, text: str) -> TocCandidateEntry | None:
        normalized = self._normalize_text(text)
        match = re.match(r"^(\d+(?:\.\d+)+)\s+(.+)$", normalized)
        if not match:
            return None
        marker = match.group(1)
        level = marker.count(".") + 1
        parent_marker = marker.rsplit(".", 1)[0] if "." in marker else None
        return TocCandidateEntry(
            level=level,
            title=normalized,
            marker=marker,
            parent_marker=parent_marker,
        )

    def _parse_plain_top_level_toc_entry(self, text: str) -> TocCandidateEntry | None:
        normalized = self._normalize_toc_title(text)
        if not normalized:
            return None
        if len(normalized) < 4:
            return None
        if self._is_page_label_only(normalized):
            return None
        if re.match(r"^\d+(?:\.\d+)+", normalized):
            return None
        if normalized.lower() in {"contents", "content"}:
            return None
        return TocCandidateEntry(level=1, title=normalized)

    def _level_from_heading_text(self, text: str) -> int:
        if re.match(r"^第[一二三四五六七八九十百]+[章节部分篇].*", text):
            return 1
        if re.match(r"^[一二三四五六七八九十]+、.*", text):
            return 2
        if re.match(r"^（[一二三四五六七八九十]+）.*", text) or re.match(r"^\([一二三四五六七八九十]+\).*", text):
            return 3
        if re.match(r"^\d+[.、．]\s*.+", text):
            return 2
        return 2

    def _update_section_stack(self, section_stack: list[str], level: int, heading_text: str) -> list[str]:
        normalized = heading_text.strip()
        if level <= 1:
            return [normalized]
        next_stack = section_stack[: level - 1]
        while len(next_stack) < level - 1:
            next_stack.append(f"section_{len(next_stack) + 1:02d}")
        next_stack.append(normalized)
        return next_stack

    def _append_local_heading(self, base_path: list[str], heading_text: str) -> list[str]:
        normalized = heading_text.strip()
        if not base_path:
            return [normalized]
        if base_path[-1] == normalized:
            return base_path.copy()
        return base_path + [normalized]

    def _normalize_block_type(self, element_type: str) -> str:
        if element_type in {"paragraph", "list_item", "table", "caption"}:
            return element_type
        return "paragraph"

    def _looks_like_style_heading(
        self,
        element: PdfLayoutElement,
        text: str,
        font_ratio: float,
    ) -> bool:
        if len(text) < self.config.min_style_heading_length:
            return False
        if self._space_separated_token_count(text) > self.config.max_style_heading_tokens:
            return False
        if self._looks_like_tabular_row(text):
            return False
        width_ratio = self._width_ratio(element)
        if width_ratio is not None and width_ratio > self.config.max_heading_width_ratio:
            return False
        if font_ratio >= self.config.strong_heading_font_ratio:
            return True
        return bool(element.is_bold) and font_ratio >= self.config.min_heading_font_ratio

    def _space_separated_token_count(self, text: str) -> int:
        parts = [part for part in text.split(" ") if part]
        return len(parts)

    def _looks_like_tabular_row(self, text: str) -> bool:
        if self._space_separated_token_count(text) >= 3:
            return True
        return False

    def _width_ratio(self, element: PdfLayoutElement) -> float | None:
        page_width = element.metadata.get("page_width")
        if not isinstance(page_width, (int, float)) or page_width <= 0:
            return None
        block_width = element.metadata.get("block_width")
        if not isinstance(block_width, (int, float)) or block_width <= 0:
            return None
        return float(block_width) / float(page_width)

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _normalize_toc_title(self, text: str) -> str:
        normalized = self._normalize_text(text)
        normalized = re.sub(r"[·•\.\-]{2,}$", "", normalized).strip()
        return normalized

    def _detect_garble_reason(self, backend_result: PdfBackendResult) -> str | None:
        sample_text = []
        for page in backend_result.pages[: min(5, len(backend_result.pages))]:
            raw_lines = page.metadata.get("raw_lines", [])
            sample_text.extend(str(line) for line in raw_lines[:20])
        text = "\n".join(sample_text)
        if len(text.strip()) < self.config.garble_min_chars:
            return None

        non_ws_chars = [ch for ch in text if not ch.isspace()]
        if not non_ws_chars:
            return None

        suspicious = sum(1 for ch in non_ws_chars if self._is_suspicious_char(ch))
        controls = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t")
        suspicious_ratio = suspicious / len(non_ws_chars)
        control_ratio = controls / max(1, len(text))

        if control_ratio >= self.config.garble_control_ratio_threshold:
            return f"control_char_ratio={control_ratio:.3f}"
        if suspicious_ratio >= self.config.garble_suspicious_ratio_threshold:
            return f"suspicious_char_ratio={suspicious_ratio:.3f}"
        return None

    def _is_suspicious_char(self, ch: str) -> bool:
        code = ord(ch)
        if ch.isascii():
            return False
        if 0x4E00 <= code <= 0x9FFF:
            return False
        if 0x3400 <= code <= 0x4DBF:
            return False
        if 0x3000 <= code <= 0x303F:
            return False
        if 0xFF00 <= code <= 0xFFEF:
            return False
        if 0x2000 <= code <= 0x206F:
            return False
        return True

    def _normalize_section_marker(self, text: str) -> str:
        normalized = self._normalize_text(text)
        normalized = normalized.lstrip("0")
        return normalized or "0"

    def _marker_to_heading_prefix(self, marker: str | None) -> str | None:
        if not marker:
            return None
        if "." in marker:
            return rf"^{re.escape(marker)}(?:\s|$)"
        return None

    def _is_toc_header(self, text: str) -> bool:
        normalized = self._normalize_text(text).lower().replace(" ", "")
        return normalized in {"目录", "contents", "content", "contents"}

    def _is_page_label_only(self, text: str) -> bool:
        normalized = self._normalize_text(text)
        return bool(re.match(r"^0?\d{1,3}$", normalized))

    def _is_candidate_toc_line(self, text: str) -> bool:
        normalized = self._normalize_text(text)
        if self._is_toc_header(normalized):
            return True
        if self._is_page_label_only(normalized):
            return True
        if re.match(r"^\d+(?:\.\d+)+\s+.+", normalized):
            return True
        if re.match(r"^第[一二三四五六七八九十百]+[章节部分篇].*", normalized):
            return True
        return 4 <= len(normalized) <= 40 and not normalized.endswith(("。", "；", ";", "？", "?", "！", "!", "：", ":"))


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse a PDF into the unified ParsedDocument schema.")
    parser.add_argument("--input", required=True, help="Path to the input PDF file")
    parser.add_argument(
        "--output",
        help="Path to save the parsed JSON; defaults to <input_stem>.parsed.json beside the PDF",
    )
    parser.add_argument("--report-id", help="Report ID to assign; defaults to the file stem")
    parser.add_argument("--title", help="Document title; defaults to the file stem")
    parser.add_argument("--summary", default="", help="Optional summary")
    parser.add_argument("--ai-summary", default="", help="Optional AI summary")
    parser.add_argument("--source", default="", help="Optional source name")
    parser.add_argument("--source-url", default="", help="Optional source URL")
    parser.add_argument("--pub-time", default="", help="Optional publication time")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print the JSON output")
    parser.add_argument("--stdout", action="store_true", help="Also print the JSON payload to stdout")
    parser.add_argument("--force-ocr", action="store_true", help="Force OCR fallback instead of native text extraction")
    parser.add_argument("--no-ocr-fallback", action="store_true", help="Disable automatic OCR fallback even when garble is detected")
    parser.add_argument(
        "--backend",
        choices=["native", "ocr", "mineru-auto", "mineru-agent", "mineru-precise", "mineru-zip"],
        default="native",
        help="Parsing backend to use",
    )
    parser.add_argument("--mineru-token", help="MinerU API token; defaults to MINERU_API_TOKEN")
    parser.add_argument("--mineru-language", default="ch", help="MinerU language parameter")
    parser.add_argument("--mineru-model-version", default="vlm", help="MinerU model_version for precise mode")
    parser.add_argument("--mineru-page-range", help="Optional MinerU page range, e.g. 1-5")
    parser.add_argument("--mineru-disable-table", action="store_true", help="Disable MinerU table parsing")
    parser.add_argument("--mineru-disable-formula", action="store_true", help="Disable MinerU formula parsing")
    parser.add_argument("--mineru-ocr", action="store_true", help="Ask MinerU to run OCR mode")
    parser.add_argument("--mineru-timeout", type=int, default=600, help="MinerU overall timeout in seconds")
    parser.add_argument("--mineru-poll-interval", type=int, default=5, help="MinerU poll interval in seconds")
    parser.add_argument("--mineru-upload-timeout", type=int, default=300, help="MinerU upload timeout in seconds")
    parser.add_argument("--mineru-upload-retries", type=int, default=2, help="MinerU upload retry count before curl fallback")
    parser.add_argument("--mineru-no-curl-fallback", action="store_true", help="Disable curl fallback for MinerU upload")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        parser.error(f"input file not found: {input_path}")

    doc = PdfParseInput(
        report_id=args.report_id or input_path.stem,
        title=args.title or input_path.stem,
        summary=args.summary,
        ai_summary=args.ai_summary,
        source=args.source,
        source_url=args.source_url,
        pub_time=args.pub_time,
    )

    if args.force_ocr and args.backend != "native":
        parser.error("--force-ocr only works with --backend native")

    config = PdfParserConfig(auto_ocr_fallback=not args.no_ocr_fallback)
    if args.backend.startswith("mineru-"):
        mode = args.backend.removeprefix("mineru-")
        mineru_parser = MinerUDocumentParser(
            MinerUConfig(
                mode="auto" if mode == "auto" else mode,
                token=args.mineru_token,
                model_version=args.mineru_model_version,
                language=args.mineru_language,
                enable_table=not args.mineru_disable_table,
                enable_formula=not args.mineru_disable_formula,
                is_ocr=args.mineru_ocr,
                page_range=args.mineru_page_range,
                timeout_seconds=args.mineru_timeout,
                poll_interval_seconds=args.mineru_poll_interval,
                upload_timeout_seconds=args.mineru_upload_timeout,
                upload_retry_count=args.mineru_upload_retries,
                upload_via_curl_fallback=not args.mineru_no_curl_fallback,
            )
        )
        mineru_parser.set_status_sink(lambda message: print(message, file=sys.stderr))
        parser_instance = None
    else:
        resolved_backend = TesseractOcrBackend(lang=config.ocr_lang, psm=config.ocr_psm) if (args.force_ocr or args.backend == "ocr") else PyMuPdfBackend()
        resolved_ocr_backend = None if (args.force_ocr or args.backend == "ocr") else TesseractOcrBackend(lang=config.ocr_lang, psm=config.ocr_psm)
        parser_instance = PdfDocumentParser(
            backend=resolved_backend,
            ocr_backend=resolved_ocr_backend,
            config=config,
        )
        mineru_parser = None

    try:
        if mineru_parser is not None:
            if args.backend == "mineru-zip":
                parsed = mineru_parser.parse_zip_file(input_path, report_id=doc.report_id, title=doc.title)
            else:
                parsed = mineru_parser.parse_file(input_path, report_id=doc.report_id, title=doc.title)
        else:
            assert parser_instance is not None
            parsed = parser_instance.parse_file(input_path, doc)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    chunks = DocumentChunker().build_chunks(parsed)

    indent = 2 if args.pretty else None
    output_path = Path(args.output).expanduser().resolve() if args.output else input_path.with_suffix(".parsed.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload_obj = {
        "document": asdict(parsed),
        "chunks": asdict(chunks),
        "stats": {
            "block_count": len(parsed.blocks),
            "toc_node_count": len(parsed.toc_nodes),
            "atomic_chunk_count": len(chunks.atomic_chunks),
            "parent_chunk_count": len(chunks.parent_chunks),
            "summary_chunk_count": len(chunks.summary_chunks),
        },
    }
    payload = json.dumps(payload_obj, ensure_ascii=False, indent=indent)
    output_path.write_text(payload, encoding="utf-8")
    print(f"Saved parsed JSON to {output_path}", file=sys.stderr)
    if args.stdout:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
