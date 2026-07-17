from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class BoundingBox:
    page_no: int
    x0: float
    y0: float
    x1: float
    y1: float
    coordinate_space: str = "pdf_points"


@dataclass(slots=True)
class TocNode:
    node_id: str
    level: int
    title: str
    start_page: int
    end_page: int
    path: list[str]
    parent_node_id: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class StructuralBlock:
    block_id: str
    report_id: str
    block_type: str
    text: str
    heading_level: int
    page_no_start: int
    page_no_end: int
    char_start: int
    char_end: int
    order: int
    toc_node_id: str | None = None
    bboxes: list[BoundingBox] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedDocument:
    report_id: str
    title: str
    summary: str
    ai_summary: str
    content_html: str
    content_text: str
    source: str
    source_url: str
    pub_time: str
    blocks: list[StructuralBlock]
    toc_nodes: list[TocNode] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    report_id: str
    chunk_type: str
    title: str
    page_no_start: int
    page_no_end: int
    char_start: int
    char_end: int
    block_ids: list[str]
    toc_node_id: str | None
    text: str
    token_count_estimate: int
    overlap_from_previous: bool
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkBundle:
    report_id: str
    atomic_chunks: list[ChunkRecord]
    parent_chunks: list[ChunkRecord]
    summary_chunks: list[ChunkRecord]
