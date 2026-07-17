from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_ingestion.chunker import ChunkingConfig, DocumentChunker
from rag_ingestion.parser import DocumentParser, ParserConfig


def main() -> None:
    cli = argparse.ArgumentParser(description="检查 yiou 真实样本的 parser/chunker 表现")
    cli.add_argument("--input", default="real_samples.json", help="fetch_real_samples.py 输出文件")
    args = cli.parse_args()

    input_path = Path(args.input).resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    items = payload.get("items", [])

    parser = DocumentParser(ParserConfig())
    chunker = DocumentChunker(ChunkingConfig())

    for index, item in enumerate(items, start=1):
        parsed = parser.parse(item)
        chunks = chunker.build_chunks(parsed)
        print(f"[{index}] report_id={parsed.report_id} title={parsed.title}")
        content_source = parsed.metadata.get("content_source", "unknown")
        print(
            f"    content_source={content_source} blocks={len(parsed.blocks)} "
            f"atomic={len(chunks.atomic_chunks)} parent={len(chunks.parent_chunks)}"
        )
        if parsed.toc_nodes:
            print("    toc_nodes=" + " | ".join(node.title for node in parsed.toc_nodes[:6]))
        if chunks.atomic_chunks:
            preview = chunks.atomic_chunks[0].text[:100].replace("\n", " ")
            print(f"    first_chunk={preview}")
        print("")


if __name__ == "__main__":
    main()
