from __future__ import annotations

from dataclasses import dataclass

from .models import ChunkBundle, ChunkRecord, ParsedDocument, StructuralBlock


LOGIC_CONNECTOR_PREFIXES = (
    "因此",
    "所以",
    "但是",
    "但",
    "同时",
    "另外",
    "此外",
    "其中",
    "例如",
    "比如",
    "具体来看",
    "进一步",
    "首先",
    "其次",
    "再次",
    "最后",
    "综上",
    "由此",
)

SENTENCE_ENDINGS = ("。", "！", "？", "；", ";", ".", "!", "?")
CONTINUATION_START_CHARS = tuple("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ%％+-*/≤≥.,，、)]}>")


@dataclass(slots=True)
class ChunkingConfig:
    target_chars: int = 550
    min_chars: int = 350
    max_chars: int = 900
    overlap_chars: int = 100
    parent_group_size: int = 3
    summary_max_chars: int = 1200
    soft_max_overflow_chars: int = 180
    section_lead_min_chars: int = 180
    paragraph_unit_max_chars: int = 420


@dataclass(slots=True)
class SemanticUnit:
    unit_type: str
    blocks: list[StructuralBlock]

    @property
    def text(self) -> str:
        if not self.blocks:
            return ""
        parts = [self.blocks[0].text.strip()]
        for block in self.blocks[1:]:
            text = block.text.strip()
            if not text:
                continue
            if parts and DocumentChunker._texts_are_continuous(parts[-1], text):
                parts[-1] = f"{parts[-1]}{text}"
            else:
                parts.append(text)
        return "\n".join(parts).strip()

    @property
    def chars(self) -> int:
        return sum(len(block.text) for block in self.blocks)

    @property
    def first_block(self) -> StructuralBlock:
        return self.blocks[0]

    @property
    def last_block(self) -> StructuralBlock:
        return self.blocks[-1]


class DocumentChunker:
    def __init__(self, config: ChunkingConfig | None = None):
        self.config = config or ChunkingConfig()

    def build_chunks(self, document: ParsedDocument) -> ChunkBundle:
        atomic_chunks = self._build_atomic_chunks(document)
        parent_chunks = self._build_parent_chunks(document, atomic_chunks)
        summary_chunks = self._build_summary_chunks(document)
        return ChunkBundle(
            report_id=document.report_id,
            atomic_chunks=atomic_chunks,
            parent_chunks=parent_chunks,
            summary_chunks=summary_chunks,
        )

    def _build_atomic_chunks(self, document: ParsedDocument) -> list[ChunkRecord]:
        if self._is_slide_like_document(document):
            return self._build_slide_page_chunks(document)
        units = self._build_semantic_units(document.blocks)
        chunks: list[ChunkRecord] = []
        current_units: list[SemanticUnit] = []
        current_blocks: list[StructuralBlock] = []
        current_chars = 0
        chunk_index = 0
        previous_tail: list[StructuralBlock] = []

        for index, unit in enumerate(units):
            next_unit = units[index + 1] if index + 1 < len(units) else None

            if current_blocks and self._should_flush_for_section_change(current_blocks, unit.first_block):
                chunks.append(self._make_chunk(document, current_blocks, chunk_index, "atomic", bool(previous_tail)))
                chunk_index += 1
                previous_tail = self._tail_overlap_blocks(current_blocks)
                current_units = []
                current_blocks = previous_tail.copy()
                current_chars = self._joined_text_len(current_blocks)

            if (
                current_blocks
                and current_chars + unit.chars > self.config.max_chars
                and not self._should_keep_unit_with_current(current_blocks, current_units, unit)
            ):
                chunks.append(self._make_chunk(document, current_blocks, chunk_index, "atomic", bool(previous_tail)))
                chunk_index += 1
                previous_tail = self._tail_overlap_blocks(current_blocks)
                current_units = []
                current_blocks = previous_tail.copy()
                current_chars = self._joined_text_len(current_blocks)

            current_units.append(unit)
            current_blocks.extend(unit.blocks)
            current_chars = self._joined_text_len(current_blocks)

            if current_chars >= self.config.target_chars and not self._should_wait_for_next_unit(
                current_blocks,
                current_units,
                next_unit,
                current_chars,
            ):
                chunks.append(self._make_chunk(document, current_blocks, chunk_index, "atomic", bool(previous_tail)))
                chunk_index += 1
                previous_tail = self._tail_overlap_blocks(current_blocks)
                current_units = []
                current_blocks = previous_tail.copy()
                current_chars = self._joined_text_len(current_blocks)

        if current_blocks:
            if chunks and current_chars < self.config.min_chars:
                chunks[-1] = self._merge_tail_chunk_with_blocks(document, chunks[-1], current_blocks)
            else:
                chunks.append(self._make_chunk(document, current_blocks, chunk_index, "atomic", bool(previous_tail)))

        return self._dedupe_chunk_sequence(chunks)

    def _build_slide_page_chunks(self, document: ParsedDocument) -> list[ChunkRecord]:
        pages: dict[int, list[StructuralBlock]] = {}
        for block in document.blocks:
            pages.setdefault(block.page_no_start, []).append(block)

        chunks: list[ChunkRecord] = []
        chunk_index = 0
        for page_no in sorted(pages):
            page_blocks = pages[page_no]
            if not page_blocks:
                continue
            representative_block = self._representative_block_for_page(page_blocks)
            chunks.append(
                self._make_chunk(
                    document,
                    page_blocks,
                    chunk_index,
                    "atomic",
                    False,
                    representative_block=representative_block,
                )
            )
            chunk_index += 1
        return self._dedupe_chunk_sequence(chunks)

    def _build_semantic_units(self, blocks: list[StructuralBlock]) -> list[SemanticUnit]:
        units: list[SemanticUnit] = []
        i = 0

        while i < len(blocks):
            block = blocks[i]

            if self._is_section_start(blocks, i):
                section_lead_blocks = [block]
                j = i + 1
                while j < len(blocks) and self._same_section(block, blocks[j]):
                    candidate = blocks[j]
                    if candidate.block_type in {"table", "caption"}:
                        break
                    section_lead_blocks.append(candidate)
                    if (
                        self._joined_text_len(section_lead_blocks) >= self.config.section_lead_min_chars
                        or len(section_lead_blocks) >= 2
                        or candidate.block_type == "list_item"
                    ):
                        break
                    j += 1
                units.append(SemanticUnit(unit_type="section_lead", blocks=section_lead_blocks))
                i += len(section_lead_blocks)
                continue

            if block.block_type in {"table", "caption"}:
                table_blocks = [block]
                j = i + 1
                while j < len(blocks) and self._same_section(block, blocks[j]) and blocks[j].block_type in {"table", "caption"}:
                    table_blocks.append(blocks[j])
                    j += 1
                if j < len(blocks) and self._same_section(block, blocks[j]) and self._looks_like_table_explanation(blocks[j]):
                    table_blocks.append(blocks[j])
                    j += 1
                units.append(SemanticUnit(unit_type="table_group", blocks=table_blocks))
                i = j
                continue

            if self._is_list_intro(blocks, i):
                list_blocks = [block]
                j = i + 1
                while j < len(blocks) and self._same_section(block, blocks[j]) and blocks[j].block_type == "list_item":
                    list_blocks.append(blocks[j])
                    j += 1
                units.append(SemanticUnit(unit_type="list_group", blocks=list_blocks))
                i = j
                continue

            if block.block_type == "list_item":
                list_blocks = [block]
                j = i + 1
                while j < len(blocks) and self._same_section(block, blocks[j]) and blocks[j].block_type == "list_item":
                    list_blocks.append(blocks[j])
                    j += 1
                units.append(SemanticUnit(unit_type="list_group", blocks=list_blocks))
                i = j
                continue

            paragraph_blocks = [block]
            j = i + 1
            while j < len(blocks) and self._can_extend_paragraph_unit(block, paragraph_blocks, blocks[j]):
                paragraph_blocks.append(blocks[j])
                if self._joined_text_len(paragraph_blocks) >= self.config.paragraph_unit_max_chars:
                    break
                j += 1
            units.append(SemanticUnit(unit_type="paragraph_group", blocks=paragraph_blocks))
            i = j

        return units

    def _build_parent_chunks(self, document: ParsedDocument, atomic_chunks: list[ChunkRecord]) -> list[ChunkRecord]:
        parent_chunks: list[ChunkRecord] = []
        size = max(2, self.config.parent_group_size)
        parent_index = 0

        for start in range(0, len(atomic_chunks), size):
            group = atomic_chunks[start : start + size]
            if not group:
                continue
            text = "\n".join(chunk.text for chunk in group).strip()
            parent_chunks.append(
                ChunkRecord(
                    chunk_id=f"{document.report_id}_parent_{parent_index:04d}",
                    report_id=document.report_id,
                    chunk_type="parent",
                    title=document.title,
                    page_no_start=group[0].page_no_start,
                    page_no_end=group[-1].page_no_end,
                    char_start=group[0].char_start,
                    char_end=group[-1].char_end,
                    block_ids=[block_id for chunk in group for block_id in chunk.block_ids],
                    toc_node_id=group[0].toc_node_id,
                    text=text,
                    token_count_estimate=self._estimate_tokens(text),
                    overlap_from_previous=False,
                    metadata={"child_chunk_ids": [chunk.chunk_id for chunk in group]},
                )
            )
            parent_index += 1

        return parent_chunks

    def _build_summary_chunks(self, document: ParsedDocument) -> list[ChunkRecord]:
        summary_parts = [document.title]
        if document.summary:
            summary_parts.append(document.summary)
        elif document.ai_summary:
            summary_parts.append(document.ai_summary)

        body_parts: list[str] = []
        body_chars = 0
        for block in document.blocks:
            if body_chars >= self.config.summary_max_chars:
                break
            body_parts.append(block.text)
            body_chars += len(block.text)

        summary_parts.extend(body_parts)
        text = "\n".join(part for part in summary_parts if part.strip()).strip()
        if not text:
            return []

        return [
            ChunkRecord(
                chunk_id=f"{document.report_id}_summary_0000",
                report_id=document.report_id,
                chunk_type="summary",
                title=document.title,
                page_no_start=document.blocks[0].page_no_start if document.blocks else 1,
                page_no_end=document.blocks[-1].page_no_end if document.blocks else 1,
                char_start=0,
                char_end=len(text),
                block_ids=[block.block_id for block in document.blocks[: min(5, len(document.blocks))]],
                toc_node_id=document.blocks[0].toc_node_id if document.blocks else None,
                text=text,
                token_count_estimate=self._estimate_tokens(text),
                overlap_from_previous=False,
                metadata={"source": "document_summary"},
            )
        ]

    def _make_chunk(
        self,
        document: ParsedDocument,
        blocks: list[StructuralBlock],
        chunk_index: int,
        chunk_type: str,
        overlap_from_previous: bool,
        representative_block: StructuralBlock | None = None,
    ) -> ChunkRecord:
        text = self._join_block_texts(blocks)
        anchor_block = representative_block or blocks[0]
        return ChunkRecord(
            chunk_id=f"{document.report_id}_{chunk_type}_{chunk_index:04d}",
            report_id=document.report_id,
            chunk_type=chunk_type,
            title=document.title,
            page_no_start=blocks[0].page_no_start,
            page_no_end=blocks[-1].page_no_end,
            char_start=blocks[0].char_start,
            char_end=blocks[-1].char_end,
            block_ids=[block.block_id for block in blocks],
            toc_node_id=anchor_block.toc_node_id,
            text=text,
            token_count_estimate=self._estimate_tokens(text),
            overlap_from_previous=overlap_from_previous,
            metadata={
                "source": document.source,
                "source_url": document.source_url,
                "pub_time": document.pub_time,
            },
        )

    def _merge_tail_chunk_with_blocks(
        self,
        document: ParsedDocument,
        tail_chunk: ChunkRecord,
        blocks: list[StructuralBlock],
    ) -> ChunkRecord:
        merged_blocks = [*blocks]
        text = self._join_text_parts([tail_chunk.text] + [block.text for block in merged_blocks])
        block_ids = tail_chunk.block_ids + [block.block_id for block in blocks]
        return ChunkRecord(
            chunk_id=tail_chunk.chunk_id,
            report_id=document.report_id,
            chunk_type=tail_chunk.chunk_type,
            title=tail_chunk.title,
            page_no_start=tail_chunk.page_no_start,
            page_no_end=blocks[-1].page_no_end if blocks else tail_chunk.page_no_end,
            char_start=tail_chunk.char_start,
            char_end=blocks[-1].char_end if blocks else tail_chunk.char_end,
            block_ids=block_ids,
            toc_node_id=tail_chunk.toc_node_id,
            text=text,
            token_count_estimate=self._estimate_tokens(text),
            overlap_from_previous=tail_chunk.overlap_from_previous,
            metadata=tail_chunk.metadata,
        )

    def _tail_overlap_blocks(self, blocks: list[StructuralBlock]) -> list[StructuralBlock]:
        overlap: list[StructuralBlock] = []
        chars = 0
        reversed_blocks = list(reversed(blocks))
        for index, block in enumerate(reversed_blocks):
            if block.block_type in {"table", "caption"}:
                break
            overlap.insert(0, block)
            chars += len(block.text)
            if chars >= self.config.overlap_chars:
                break
        if overlap:
            start_index = len(blocks) - len(overlap)
            while start_index > 0 and self._is_sentence_continuation(blocks[start_index - 1].text, overlap[0].text):
                start_index -= 1
                overlap.insert(0, blocks[start_index])
        return overlap

    def _joined_text_len(self, blocks: list[StructuralBlock]) -> int:
        if not blocks:
            return 0
        return sum(len(block.text) for block in blocks)

    def _crosses_primary_section(self, left: StructuralBlock, right: StructuralBlock) -> bool:
        if left.toc_node_id and right.toc_node_id and left.toc_node_id != right.toc_node_id:
            return True
        if left.toc_node_id is None and right.toc_node_id is None:
            return left.page_no_start != right.page_no_start
        return False

    def _should_flush_for_section_change(self, current: list[StructuralBlock], next_block: StructuralBlock) -> bool:
        last_block = current[-1]
        if self._crosses_primary_section(last_block, next_block):
            return True
        if not self._same_section(last_block, next_block) and self._joined_text_len(current) >= self.config.min_chars:
            return True
        return False

    def _should_keep_unit_with_current(
        self,
        current_blocks: list[StructuralBlock],
        current_units: list[SemanticUnit],
        next_unit: SemanticUnit,
    ) -> bool:
        current_chars = self._joined_text_len(current_blocks)
        if current_chars + next_unit.chars > self.config.max_chars + self.config.soft_max_overflow_chars:
            return False
        if next_unit.unit_type in {"table_group", "list_group", "section_lead"}:
            return True
        if current_units and current_units[-1].unit_type == "section_lead":
            return True
        last_text = current_blocks[-1].text.strip() if current_blocks else ""
        if last_text.endswith(("：", ":", "如下", "包括")):
            return True
        if next_unit.unit_type == "paragraph_group" and self._is_sentence_continuation(last_text, next_unit.first_block.text):
            return True
        return False

    def _should_wait_for_next_unit(
        self,
        current_blocks: list[StructuralBlock],
        current_units: list[SemanticUnit],
        next_unit: SemanticUnit | None,
        current_chars: int,
    ) -> bool:
        if next_unit is None:
            return False
        if current_chars + next_unit.chars > self.config.max_chars + self.config.soft_max_overflow_chars:
            return False
        if current_units and current_units[-1].unit_type == "section_lead":
            return True
        last_text = current_blocks[-1].text.strip() if current_blocks else ""
        if next_unit.unit_type in {"list_group", "table_group"} and last_text.endswith(("：", ":", "如下", "包括")):
            return True
        if next_unit.unit_type == "paragraph_group" and self._looks_like_logic_connector(next_unit.first_block.text):
            return True
        if next_unit.unit_type == "paragraph_group" and self._is_sentence_continuation(last_text, next_unit.first_block.text):
            return True
        return False

    def _same_section(self, left: StructuralBlock, right: StructuralBlock) -> bool:
        if left.toc_node_id or right.toc_node_id:
            return left.toc_node_id == right.toc_node_id
        return left.page_no_start == right.page_no_start

    def _is_section_start(self, blocks: list[StructuralBlock], index: int) -> bool:
        if index == 0:
            return True
        return not self._same_section(blocks[index - 1], blocks[index])

    def _is_list_intro(self, blocks: list[StructuralBlock], index: int) -> bool:
        if blocks[index].block_type != "paragraph":
            return False
        next_index = index + 1
        if next_index >= len(blocks):
            return False
        next_block = blocks[next_index]
        if not self._same_section(blocks[index], next_block):
            return False
        if next_block.block_type != "list_item":
            return False
        text = blocks[index].text.strip()
        return text.endswith(("：", ":", "如下", "包括", "如下所示"))

    def _can_extend_paragraph_unit(
        self,
        first_block: StructuralBlock,
        current_blocks: list[StructuralBlock],
        candidate: StructuralBlock,
    ) -> bool:
        if not self._same_section(first_block, candidate):
            return False
        if candidate.block_type != "paragraph":
            return False
        if self._joined_text_len(current_blocks) + len(candidate.text) > self.config.paragraph_unit_max_chars:
            return False
        last_block = current_blocks[-1]
        if self._looks_like_logic_connector(candidate.text):
            return True
        if last_block.text.strip().endswith(("：", ":", "如下", "包括")):
            return True
        if self._is_sentence_continuation(last_block.text, candidate.text):
            return True
        return False

    def _looks_like_table_explanation(self, block: StructuralBlock) -> bool:
        if block.block_type != "paragraph":
            return False
        text = block.text.strip()
        return text.startswith(("注：", "说明：", "备注：", "资料来源", "来源："))

    def _looks_like_logic_connector(self, text: str) -> bool:
        normalized = text.strip()
        return normalized.startswith(LOGIC_CONNECTOR_PREFIXES)

    @staticmethod
    def _is_sentence_continuation(left_text: str, right_text: str) -> bool:
        left = left_text.strip()
        right = right_text.strip()
        if not left or not right:
            return False
        if left.endswith(SENTENCE_ENDINGS):
            return False
        if right.startswith(LOGIC_CONNECTOR_PREFIXES):
            return True
        first_char = right[0]
        if first_char in CONTINUATION_START_CHARS:
            return True
        if first_char in ("（", "("):
            return True
        return False

    def _join_block_texts(self, blocks: list[StructuralBlock]) -> str:
        return self._join_text_parts([block.text for block in blocks])

    def _join_text_parts(self, parts: list[str]) -> str:
        normalized_parts = [part.strip() for part in parts if part and part.strip()]
        if not normalized_parts:
            return ""
        joined = [normalized_parts[0]]
        for part in normalized_parts[1:]:
            if self._texts_are_continuous(joined[-1], part):
                joined[-1] = f"{joined[-1]}{part}"
            else:
                joined.append(part)
        return "\n".join(joined).strip()

    @staticmethod
    def _texts_are_continuous(left_text: str, right_text: str) -> bool:
        return DocumentChunker._is_sentence_continuation(left_text, right_text)

    def _estimate_tokens(self, text: str) -> int:
        return max(1, int(len(text) * 0.7))

    def _dedupe_chunk_sequence(self, chunks: list[ChunkRecord]) -> list[ChunkRecord]:
        deduped: list[ChunkRecord] = []
        seen_keys: set[tuple[int, int, str]] = set()
        for chunk in chunks:
            key = (chunk.char_start, chunk.char_end, chunk.text)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(chunk)
        return deduped

    def _is_slide_like_document(self, document: ParsedDocument) -> bool:
        if not document.blocks:
            return False
        if document.metadata.get("force_page_chunks") is True:
            return True
        non_empty_pages = {block.page_no_start for block in document.blocks}
        if not non_empty_pages:
            return False
        toc_density = len(document.toc_nodes) / max(1, len(non_empty_pages))
        return toc_density >= 1.2

    def _representative_block_for_page(self, page_blocks: list[StructuralBlock]) -> StructuralBlock:
        meaningful = [
            block for block in page_blocks
            if block.toc_node_id
        ]
        if meaningful:
            meaningful.sort(
                key=lambda block: (
                    1 if block.toc_node_id else 0,
                    len(block.text),
                    -block.order,
                ),
                reverse=True,
            )
            return meaningful[0]
        return page_blocks[0]
