from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup
from bs4.element import Tag

from .models import ParsedDocument, StructuralBlock


HEADING_PATTERNS = [
    re.compile(r"^第[一二三四五六七八九十百]+[章节部分篇].*"),
    re.compile(r"^[一二三四五六七八九十]+、.*"),
    re.compile(r"^（[一二三四五六七八九十]+）.*"),
    re.compile(r"^\([一二三四五六七八九十]+\).*"),
    re.compile(r"^\d+[.、．]\s*.+"),
]


@dataclass(slots=True)
class ParserConfig:
    chars_per_page: int = 1500
    min_heading_length: int = 2
    max_heading_length: int = 40


class DocumentParser:
    def __init__(self, config: ParserConfig | None = None):
        self.config = config or ParserConfig()

    def parse(self, payload: dict[str, object]) -> ParsedDocument:
        report_id = str(payload.get("reportId", "")).strip()
        title = str(payload.get("title", "")).strip()
        summary = str(payload.get("summary", "")).strip()
        ai_summary = str(payload.get("aiSummary", "")).strip()
        content_html = str(payload.get("content", "")).strip()
        source = str(payload.get("source", "")).strip()
        source_url = str(payload.get("sourceUrl", "")).strip()
        pub_time = str(payload.get("pubTime", "")).strip()
        fallback_text = self._build_fallback_text(title=title, summary=summary, ai_summary=ai_summary)

        blocks: list[StructuralBlock] = []
        metadata = {
            "chars_per_page": str(self.config.chars_per_page),
            "content_source": "html" if content_html else "fallback",
        }

        if content_html:
            soup = BeautifulSoup(content_html, "html.parser")
            root = soup.body or soup
            section_stack: list[str] = []
            char_cursor = 0
            order = 0

            for node in root.descendants:
                if not isinstance(node, Tag):
                    continue
                if node.name not in {"h1", "h2", "h3", "h4", "p", "li"}:
                    continue
                if self._is_nested_supported_tag(node):
                    continue

                text = self._normalize_text(node.get_text(" ", strip=True))
                if not text:
                    continue

                heading_level = self._extract_heading_level(node, text)
                if heading_level > 0:
                    section_stack = self._update_section_stack(section_stack, heading_level, text)
                    continue

                if not section_stack:
                    section_stack = ["正文"]

                block_type = "list_item" if node.name == "li" else "paragraph"
                char_start = char_cursor
                char_end = char_start + len(text)
                page_no_start = self._page_no_for_char(char_start)
                page_no_end = self._page_no_for_char(max(char_end - 1, 0))

                blocks.append(
                    StructuralBlock(
                        block_id=f"{report_id}_blk_{order:05d}",
                        report_id=report_id,
                        block_type=block_type,
                        text=text,
                        heading_level=len(section_stack),
                        page_no_start=page_no_start,
                        page_no_end=page_no_end,
                        char_start=char_start,
                        char_end=char_end,
                        order=order,
                        toc_node_id=None,
                        metadata={"tag_name": node.name},
                    )
                )
                char_cursor = char_end + 1
                order += 1
        elif fallback_text:
            blocks.append(
                StructuralBlock(
                    block_id=f"{report_id}_blk_00000",
                    report_id=report_id,
                    block_type="fallback_summary",
                    text=fallback_text,
                    heading_level=1,
                    page_no_start=1,
                    page_no_end=self._page_no_for_char(max(len(fallback_text) - 1, 0)),
                    char_start=0,
                    char_end=len(fallback_text),
                    order=0,
                    toc_node_id=None,
                    metadata={"tag_name": "fallback", "fallback_reason": "empty_content"},
                )
            )

        content_text = "\n".join(block.text for block in blocks)
        return ParsedDocument(
            report_id=report_id,
            title=title,
            summary=summary,
            ai_summary=ai_summary,
            content_html=content_html,
            content_text=content_text,
            source=source,
            source_url=source_url,
            pub_time=pub_time,
            blocks=blocks,
            toc_nodes=[],
            metadata=metadata,
        )

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _is_nested_supported_tag(self, node: Tag) -> bool:
        parent = node.parent
        while parent is not None:
            if isinstance(parent, Tag) and parent.name in {"p", "li", "h1", "h2", "h3", "h4"}:
                return True
            parent = parent.parent
        return False

    def _extract_heading_level(self, node: Tag, text: str) -> int:
        if node.name in {"h1", "h2", "h3", "h4"}:
            return int(node.name[1])
        if self._looks_like_heading(text):
            return 2
        return 0

    def _looks_like_heading(self, text: str) -> bool:
        if not (self.config.min_heading_length <= len(text) <= self.config.max_heading_length):
            return False
        if text.endswith(("。", "；", ";", "？", "?", "！", "!", "：", ":")):
            return False
        return any(pattern.match(text) for pattern in HEADING_PATTERNS)

    def _update_section_stack(self, section_stack: list[str], level: int, heading_text: str) -> list[str]:
        normalized = heading_text.strip()
        if level <= 1:
            return [normalized]
        next_stack = section_stack[: level - 1]
        while len(next_stack) < level - 1:
            next_stack.append(f"section_{len(next_stack) + 1:02d}")
        next_stack.append(normalized)
        return next_stack

    def _page_no_for_char(self, char_offset: int) -> int:
        return (char_offset // self.config.chars_per_page) + 1

    def _build_fallback_text(self, title: str, summary: str, ai_summary: str) -> str:
        parts: list[str] = []
        if ai_summary:
            parts.append(ai_summary)
        if summary and summary not in parts:
            parts.append(summary)
        if not parts and title:
            parts.append(title)
        return "\n".join(part.strip() for part in parts if part.strip()).strip()
