from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from rag_ingestion.chunker import DocumentChunker
    from rag_ingestion.mineru_parser import MinerUDocumentParser
else:
    from .chunker import DocumentChunker
    from .mineru_parser import MinerUDocumentParser


DEFAULT_SOURCE_URL = "https://static.iyiou.com/2026%E4%B8%AD%E5%9B%BD%E5%85%B7%E8%BA%AB%E6%99%BA%E8%83%BD%E6%95%B0%E6%8D%AE%E9%87%87%E9%9B%86%E4%B8%8E%E6%95%B0%E6%8D%AE%E4%BA%A7%E4%B8%9A%E5%8F%91%E5%B1%95%E5%B1%95%E6%9C%9B-.pdf"
DEFAULT_BASE_URL = "https://mineru.net"
STATUS_PATH_CANDIDATES = [
    "/api/v4/extract-results/task/{task_id}",
    "/api/v4/extract-results/{task_id}",
    "/api/v4/extract/task/{task_id}",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Submit a MinerU URL parse task, poll the result, and save artifacts.")
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL, help="Publicly accessible PDF URL for MinerU to parse")
    parser.add_argument("--model-version", default="vlm", choices=["pipeline", "vlm", "MinerU-HTML"], help="MinerU model version")
    parser.add_argument("--language", default="ch", help="MinerU language parameter")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="MinerU API base URL")
    parser.add_argument("--output-dir", default="parsed/mineru_task", help="Directory to store task metadata and downloaded artifacts")
    parser.add_argument("--timeout", type=int, default=600, help="Overall polling timeout in seconds")
    parser.add_argument("--poll-interval", type=int, default=5, help="Polling interval in seconds")
    parser.add_argument("--status-path", help="Optional explicit task status path, e.g. /api/v4/extract-results/task/{task_id}")
    parser.add_argument("--report-id", help="Report ID for downstream parsed document; defaults to task_id")
    parser.add_argument("--title", help="Document title for downstream parsed document")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    token = os.getenv("MINERU_API_TOKEN")
    if not token:
        print("MINERU_API_TOKEN is required", file=sys.stderr)
        return 2

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    submit_url = f"{args.base_url}/api/v4/extract/task"
    payload = {
        "url": args.source_url,
        "model_version": args.model_version,
        "language": args.language,
    }

    response = requests.post(submit_url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    create_result = response.json()
    print(response.status_code)
    print(create_result)

    if create_result.get("code") != 0:
        print("MinerU task creation failed", file=sys.stderr)
        return 2

    data = create_result.get("data", {})
    task_id = data.get("task_id")
    if not task_id:
        print("MinerU did not return task_id", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir).expanduser().resolve() / task_id
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "create_response.json", create_result)
    save_json(output_dir / "request_payload.json", payload)
    print({"task_id": task_id})
    print(f"saved task metadata to {output_dir}", file=sys.stderr)

    status_result, status_url = poll_task_result(
        base_url=args.base_url,
        task_id=task_id,
        headers=headers,
        timeout_seconds=args.timeout,
        poll_interval_seconds=args.poll_interval,
        explicit_status_path=args.status_path,
    )
    save_json(output_dir / "status_response.json", status_result)
    print(f"resolved task status via {status_url}", file=sys.stderr)

    downloaded = download_artifacts(status_result, output_dir)
    if downloaded:
        print("downloaded artifacts:")
        for path in downloaded:
            print(path)
        parse_downloaded_zip(downloaded, output_dir, report_id=args.report_id or task_id, title=args.title or task_id)
    else:
        print(f"no downloadable artifact url found; inspect {output_dir / 'status_response.json'}", file=sys.stderr)
    return 0


def poll_task_result(
    *,
    base_url: str,
    task_id: str,
    headers: dict[str, str],
    timeout_seconds: int,
    poll_interval_seconds: int,
    explicit_status_path: str | None,
) -> tuple[dict[str, Any], str]:
    candidate_paths = [explicit_status_path] if explicit_status_path else STATUS_PATH_CANDIDATES
    deadline = time.time() + timeout_seconds
    last_result: dict[str, Any] | None = None
    last_url = ""

    while time.time() < deadline:
        for path_template in candidate_paths:
            assert path_template is not None
            status_url = f"{base_url}{path_template.format(task_id=task_id)}"
            try:
                response = requests.get(status_url, headers=headers, timeout=60)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                result = response.json()
            except requests.RequestException:
                continue

            last_result = result
            last_url = status_url
            state = infer_state(result)
            print(f"task_id={task_id} state={state} status_url={status_url}", file=sys.stderr)

            if state in {"done", "success", "finished", "completed"} or contains_download_url(result):
                return result, status_url
            if state in {"failed", "error"}:
                raise RuntimeError(f"MinerU task failed: {json.dumps(result, ensure_ascii=False)}")
        time.sleep(poll_interval_seconds)

    if last_result is not None:
        return last_result, last_url
    raise RuntimeError(f"MinerU task polling timed out after {timeout_seconds}s with no usable status response")


def infer_state(payload: Any) -> str:
    for key in ("state", "status", "task_status"):
        value = find_first_key(payload, key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    if isinstance(payload, dict) and payload.get("code") == 0:
        return "pending"
    return "unknown"


def contains_download_url(payload: Any) -> bool:
    return any(candidate["url"] for candidate in collect_download_candidates(payload))


def collect_download_candidates(payload: Any) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []

    def walk(node: Any, path: str = "root") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                next_path = f"{path}.{key}"
                if isinstance(value, str) and value.startswith("http"):
                    lowered = value.lower()
                    if any(token in key.lower() for token in ("url", "markdown", "zip", "json")) or any(
                        lowered.endswith(suffix) for suffix in (".zip", ".md", ".json")
                    ):
                        found.append({"field": next_path, "url": value})
                walk(value, next_path)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")

    walk(payload)
    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in found:
        if item["url"] in seen:
            continue
        deduped.append(item)
        seen.add(item["url"])
    return deduped


def download_artifacts(status_result: dict[str, Any], output_dir: Path) -> list[Path]:
    downloaded: list[Path] = []
    for item in collect_download_candidates(status_result):
        url = item["url"]
        filename = derive_filename(url, item["field"])
        destination = output_dir / filename
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        destination.write_bytes(response.content)
        downloaded.append(destination)
        print(f"downloaded {item['field']} -> {destination}", file=sys.stderr)
    return downloaded


def parse_downloaded_zip(downloaded: list[Path], output_dir: Path, report_id: str, title: str) -> None:
    zip_path = next((path for path in downloaded if path.suffix.lower() == ".zip"), None)
    if zip_path is None:
        return
    parser = MinerUDocumentParser()
    parsed = parser.parse_zip_file(zip_path, report_id=report_id, title=title)
    chunks = DocumentChunker().build_chunks(parsed)
    payload = {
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
    output_path = output_dir / f"{report_id}.parsed.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved parsed document to {output_path}", file=sys.stderr)


def derive_filename(url: str, field: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    if name:
        return name
    sanitized = field.replace(".", "_").replace("[", "_").replace("]", "")
    return f"{sanitized}.bin"


def find_first_key(payload: Any, target_key: str) -> Any:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == target_key:
                return value
            nested = find_first_key(value, target_key)
            if nested is not None:
                return nested
    elif isinstance(payload, list):
        for item in payload:
            nested = find_first_key(item, target_key)
            if nested is not None:
                return nested
    return None


def save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
