from __future__ import annotations

import json
from pathlib import Path

from rag_ingestion.chunker import ChunkingConfig, DocumentChunker
from rag_ingestion.parser import DocumentParser, ParserConfig


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    sample_path = base_dir / "sample_document.json"
    payload = json.loads(sample_path.read_text(encoding="utf-8"))

    parser = DocumentParser(ParserConfig())
    parsed = parser.parse(payload)

    chunker = DocumentChunker(ChunkingConfig())
    chunks = chunker.build_chunks(parsed)

    print(f"document: {parsed.report_id} | title={parsed.title}")
    print(f"blocks: {len(parsed.blocks)}")
    print(f"atomic_chunks: {len(chunks.atomic_chunks)}")
    print(f"parent_chunks: {len(chunks.parent_chunks)}")
    print(f"summary_chunks: {len(chunks.summary_chunks)}")
    print("")
    print("sample atomic chunks:")
    for chunk in chunks.atomic_chunks[:3]:
        print(
            json.dumps(
                {
                    "chunk_id": chunk.chunk_id,
                    "toc_node_id": chunk.toc_node_id,
                    "page_no_start": chunk.page_no_start,
                    "page_no_end": chunk.page_no_end,
                    "text_preview": chunk.text[:120],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
