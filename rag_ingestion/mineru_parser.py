from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .models import BoundingBox, ParsedDocument, StructuralBlock, TocNode


SKIP_CONTENT_TYPES = {"header", "footer", "page_number", "page_footnote", "aside_text"}
TOC_LINE_PATTERN = re.compile(r"^(?P<title>.+?)\s*[.．·…\s]+\s*(?P<page>\d{1,4})$")
PAGE_NUMBER_PATTERN = re.compile(r"(?P<current>\d{1,4})\s*/\s*(?P<total>\d{1,4})")
SENTENCE_ENDINGS = ("。", "！", "？", "；", ";", ".", "!", "?")
CONTINUATION_START_CHARS = tuple("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ%％+-*/≤≥.,，、)]}>")


@dataclass(slots=True)
class MinerUConfig:
    mode: str = "auto"
    token: str | None = None
    model_version: str = "vlm"
    language: str = "ch"
    enable_table: bool = True
    enable_formula: bool = True
    is_ocr: bool = False
    page_range: str | None = None
    timeout_seconds: int = 600
    poll_interval_seconds: int = 5
    base_url: str = "https://mineru.net"
    upload_timeout_seconds: int = 300
    upload_retry_count: int = 2
    upload_via_curl_fallback: bool = True


@dataclass(slots=True)
class MinerUArtifact:
    markdown: str
    content_list: list[dict[str, object]] | None = None
    layout_pages: list[dict[str, object]] | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class MinerUDocumentParser:
    def __init__(self, config: MinerUConfig | None = None):
        self.config = config or MinerUConfig()
        self._status_sink = None

    def parse_file(self, file_path: str | Path, report_id: str, title: str) -> ParsedDocument:
        artifact = self._fetch_artifact(file_path)
        return self.parse_artifact(artifact, report_id=report_id, title=title)

    def parse_zip_file(self, zip_path: str | Path, report_id: str, title: str) -> ParsedDocument:
        artifact = self.load_artifact_from_zip(zip_path)
        return self.parse_artifact(artifact, report_id=report_id, title=title)

    def parse_artifact(self, artifact: MinerUArtifact, report_id: str, title: str) -> ParsedDocument:
        if artifact.content_list:
            return self._parse_content_list(
                artifact.content_list,
                report_id=report_id,
                title=title,
                markdown=artifact.markdown,
                layout_pages=artifact.layout_pages,
                metadata=artifact.metadata,
            )
        return self._parse_markdown_only(
            artifact.markdown,
            report_id=report_id,
            title=title,
            metadata=artifact.metadata,
        )

    def load_artifact_from_zip(self, zip_path: str | Path) -> MinerUArtifact:
        resolved = Path(zip_path).expanduser().resolve()
        markdown, content_list, layout_pages = self._extract_zip_artifact(resolved.read_bytes())
        return MinerUArtifact(
            markdown=markdown,
            content_list=content_list,
            layout_pages=layout_pages,
            metadata={
                "mineru_mode": "zip",
                "mineru_zip_path": str(resolved),
                "content_source": "mineru_zip",
            },
        )

    def _fetch_artifact(self, file_path: str | Path) -> MinerUArtifact:
        resolved = Path(file_path).expanduser().resolve()
        token = self.config.token or os.getenv("MINERU_API_TOKEN")
        mode = self._resolve_mode(token)
        size_mb = resolved.stat().st_size / 1024 / 1024
        self._emit_status(f"MinerU mode={mode} file={resolved.name} size={size_mb:.2f}MB")
        if mode == "agent" and size_mb > 10:
            raise RuntimeError(
                f"MinerU agent mode only supports files up to 10MB; current file is {size_mb:.2f}MB. "
                "Please use --backend mineru-precise with MINERU_API_TOKEN."
            )
        if mode == "precise":
            return self._run_precise_local_upload(resolved, token)
        return self._run_agent_local_upload(resolved)

    def _resolve_mode(self, token: str | None) -> str:
        if self.config.mode == "auto":
            if not token:
                self._emit_status("MINERU_API_TOKEN not found; fallback to agent mode")
            return "precise" if token else "agent"
        if self.config.mode == "precise" and not token:
            raise RuntimeError("MinerU precise mode requires MINERU_API_TOKEN or config.token.")
        return self.config.mode

    def _run_agent_local_upload(self, file_path: Path) -> MinerUArtifact:
        create_url = f"{self.config.base_url}/api/v1/agent/parse/file"
        payload = {
            "file_name": file_path.name,
            "language": self.config.language,
            "enable_table": self.config.enable_table,
            "is_ocr": self.config.is_ocr,
            "enable_formula": self.config.enable_formula,
        }
        if self.config.page_range:
            payload["page_range"] = self.config.page_range
        self._emit_status(f"Creating MinerU agent task: {create_url}")
        response = requests.post(create_url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        if result.get("code") != 0:
            raise RuntimeError(f"MinerU agent create task failed: {result}")
        task_id = result["data"]["task_id"]
        upload_url = result["data"]["file_url"]
        self._emit_status(f"Uploading file to MinerU agent task_id={task_id}")
        self._upload_file(upload_url, file_path, label=f"agent task_id={task_id}")

        markdown_url = self._poll_agent_result(task_id)
        self._emit_status("Downloading MinerU agent markdown result")
        markdown = requests.get(markdown_url, timeout=120).text
        return MinerUArtifact(
            markdown=markdown,
            content_list=None,
            metadata={
                "mineru_mode": "agent",
                "mineru_task_id": task_id,
                "mineru_markdown_url": markdown_url,
                "content_source": "mineru_agent",
            },
        )

    def _poll_agent_result(self, task_id: str) -> str:
        status_url = f"{self.config.base_url}/api/v1/agent/parse/{task_id}"
        deadline = time.time() + self.config.timeout_seconds
        while time.time() < deadline:
            response = requests.get(status_url, timeout=60)
            response.raise_for_status()
            result = response.json()
            if result.get("code") != 0:
                raise RuntimeError(f"MinerU agent status failed: {result}")
            data = result.get("data", {})
            state = data.get("state")
            self._emit_status(f"MinerU agent task_id={task_id} state={state}")
            if state == "done":
                markdown_url = data.get("markdown_url")
                if not markdown_url:
                    raise RuntimeError(f"MinerU agent task finished without markdown_url: {result}")
                return markdown_url
            if state == "failed":
                raise RuntimeError(f"MinerU agent parse failed: {data.get('err_msg', 'unknown error')}")
            time.sleep(self.config.poll_interval_seconds)
        raise RuntimeError(f"MinerU agent parse timeout after {self.config.timeout_seconds}s")

    def _run_precise_local_upload(self, file_path: Path, token: str | None) -> MinerUArtifact:
        assert token is not None
        create_url = f"{self.config.base_url}/api/v4/file-urls/batch"
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        file_item: dict[str, object] = {"name": file_path.name, "data_id": file_path.stem}
        if self.config.page_range:
            file_item["page_ranges"] = self.config.page_range
        file_item["is_ocr"] = self.config.is_ocr
        payload = {
            "enable_formula": self.config.enable_formula,
            "enable_table": self.config.enable_table,
            "language": self.config.language,
            "files": [file_item],
            "model_version": self.config.model_version,
        }
        self._emit_status(f"Creating MinerU precise batch: {create_url}")
        response = requests.post(create_url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        if result.get("code") != 0:
            raise RuntimeError(f"MinerU precise create upload url failed: {result}")
        batch_id = result["data"]["batch_id"]
        upload_url = result["data"]["file_urls"][0]
        self._emit_status(f"Uploading file to MinerU precise batch_id={batch_id}")
        self._upload_file(upload_url, file_path, label=f"precise batch_id={batch_id}")

        zip_url = self._poll_precise_result(batch_id, headers=headers)
        self._emit_status("Downloading MinerU precise zip result")
        zip_res = requests.get(zip_url, timeout=300)
        zip_res.raise_for_status()
        markdown, content_list, layout_pages = self._extract_zip_artifact(zip_res.content)
        return MinerUArtifact(
            markdown=markdown,
            content_list=content_list,
            layout_pages=layout_pages,
            metadata={
                "mineru_mode": "precise",
                "mineru_batch_id": batch_id,
                "mineru_zip_url": zip_url,
                "mineru_model_version": self.config.model_version,
                "content_source": "mineru_precise",
            },
        )

    def _poll_precise_result(self, batch_id: str, headers: dict[str, str]) -> str:
        status_url = f"{self.config.base_url}/api/v4/extract-results/batch/{batch_id}"
        deadline = time.time() + self.config.timeout_seconds
        while time.time() < deadline:
            response = requests.get(status_url, headers=headers, timeout=60)
            response.raise_for_status()
            result = response.json()
            if result.get("code") != 0:
                raise RuntimeError(f"MinerU precise status failed: {result}")
            extract_results = result.get("data", {}).get("extract_result", [])
            if not extract_results:
                self._emit_status(f"MinerU precise batch_id={batch_id} state=pending_result")
                time.sleep(self.config.poll_interval_seconds)
                continue
            state = extract_results[0].get("state")
            self._emit_status(f"MinerU precise batch_id={batch_id} state={state}")
            if state == "done":
                zip_url = extract_results[0].get("full_zip_url")
                if not zip_url:
                    raise RuntimeError(f"MinerU precise task finished without full_zip_url: {result}")
                return zip_url
            if state == "failed":
                raise RuntimeError(f"MinerU precise parse failed: {extract_results[0].get('err_msg', 'unknown error')}")
            time.sleep(self.config.poll_interval_seconds)
        raise RuntimeError(f"MinerU precise parse timeout after {self.config.timeout_seconds}s")

    def _extract_zip_artifact(self, blob: bytes) -> tuple[str, list[dict[str, object]] | None, list[dict[str, object]] | None]:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            markdown_name = next((name for name in archive.namelist() if name.endswith("full.md")), None)
            if not markdown_name:
                raise RuntimeError("MinerU result zip missing full.md")
            markdown = archive.read(markdown_name).decode("utf-8", errors="ignore")
            content_list_name = next(
                (
                    name
                    for name in archive.namelist()
                    if name.endswith("_content_list.json") or name.endswith("content_list.json")
                ),
                None,
            )
            content_list = None
            if content_list_name:
                content_list = json.loads(archive.read(content_list_name).decode("utf-8", errors="ignore"))
            layout_name = next((name for name in archive.namelist() if name.endswith("layout.json")), None)
            layout_pages = None
            if layout_name:
                layout_payload = json.loads(archive.read(layout_name).decode("utf-8", errors="ignore"))
                if isinstance(layout_payload, dict):
                    raw_pages = layout_payload.get("pdf_info")
                    if isinstance(raw_pages, list):
                        layout_pages = raw_pages
            return markdown, content_list, layout_pages

    def set_status_sink(self, sink) -> None:
        self._status_sink = sink

    def _emit_status(self, message: str) -> None:
        if self._status_sink is not None:
            self._status_sink(message)
            return
        print(message, file=sys.stderr)

    def _upload_file(self, upload_url: str, file_path: Path, label: str) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.config.upload_retry_count + 2):
            try:
                self._emit_status(f"Upload attempt {attempt}: {label}")
                with file_path.open("rb") as handle:
                    response = requests.put(
                        upload_url,
                        data=handle,
                        timeout=self.config.upload_timeout_seconds,
                        headers={"Content-Type": "application/pdf"},
                    )
                if response.status_code not in {200, 201}:
                    raise RuntimeError(f"status={response.status_code} body={response.text[:300]}")
                self._emit_status(f"Upload success: {label}")
                return
            except Exception as exc:
                last_error = exc
                self._emit_status(f"Upload failed on attempt {attempt}: {exc}")
                if attempt <= self.config.upload_retry_count:
                    time.sleep(min(2 * attempt, 5))

        if self.config.upload_via_curl_fallback:
            self._emit_status(f"Falling back to curl upload: {label}")
            self._upload_file_with_curl(upload_url, file_path, label=label)
            return
        raise RuntimeError(f"MinerU upload failed after retries: {last_error}")

    def _upload_file_with_curl(self, upload_url: str, file_path: Path, label: str) -> None:
        cmd = [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--request",
            "PUT",
            "--header",
            "Content-Type: application/pdf",
            "--upload-file",
            str(file_path),
            upload_url,
        ]
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.upload_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"curl upload timeout for {label}") from exc
        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            stdout = (completed.stdout or "").strip()
            detail = stderr or stdout or f"exit={completed.returncode}"
            raise RuntimeError(f"curl upload failed for {label}: {detail}")
        self._emit_status(f"curl upload success: {label}")

    def _parse_content_list(
        self,
        content_list: list[dict[str, object]],
        report_id: str,
        title: str,
        markdown: str,
        layout_pages: list[dict[str, object]] | None,
        metadata: dict[str, object],
    ) -> ParsedDocument:
        heading_entries: list[dict[str, object]] = []
        current_heading_path: list[str] = []
        blocks: list[StructuralBlock] = []
        char_cursor = 0
        order = 0
        logical_to_physical = self._build_logical_page_map(content_list)
        toc_page_numbers, toc_entries = self._extract_toc_entries_from_content_list(content_list, logical_to_physical)
        if toc_entries:
            toc_nodes = self._build_toc_nodes_from_toc_entries(toc_entries, content_list)
            toc_nodes = self._augment_toc_nodes_with_layout_fallback(toc_nodes, layout_pages, content_list)
        elif layout_pages:
            toc_nodes = self._build_toc_nodes_from_layout_pages(layout_pages, content_list)
        else:
            toc_nodes = []
        toc_lookup = self._build_toc_lookup(toc_nodes)

        for item in content_list:
            item_type = str(item.get("type", "")).strip()
            if item_type in SKIP_CONTENT_TYPES:
                continue
            page_no = int(item.get("page_idx", 0)) + 1
            if page_no in toc_page_numbers:
                continue
            text_level = int(item.get("text_level", 0) or 0)

            if item_type == "text" and text_level >= 1:
                heading_text = self._normalize_text(str(item.get("text", "")))
                if not heading_text:
                    continue
                page_path = self._infer_heading_path_from_page(page_no, toc_nodes) if toc_nodes else None
                matched_toc = self._match_toc_node_for_heading(toc_nodes, page_no, heading_text) if toc_nodes else None
                if matched_toc is not None:
                    current_heading_path = matched_toc.path.copy()
                elif page_path is not None:
                    current_heading_path = page_path.copy()
                else:
                    current_heading_path = self._update_heading_stack(current_heading_path, text_level, heading_text)
                if not toc_nodes:
                    heading_entries.append(
                        {
                            "level": text_level,
                            "title": heading_text,
                            "page_no": page_no,
                            "path": current_heading_path.copy(),
                        }
                    )
                continue

            text = self._content_item_to_text(item)
            if not text:
                continue
            if not current_heading_path:
                current_heading_path = self._infer_heading_path_from_page(page_no, toc_nodes) or ["正文"]
            char_start = char_cursor
            char_end = char_start + len(text)
            block_type = self._map_content_type_to_block_type(item_type)
            if toc_nodes:
                toc_node = self._find_toc_node_dict_by_page(page_no, toc_lookup)
            else:
                toc_node = self._find_toc_node_for_heading_path(heading_entries, current_heading_path)
            blocks.append(
                StructuralBlock(
                    block_id=f"{report_id}_blk_{order:05d}",
                    report_id=report_id,
                    block_type=block_type,
                    text=text,
                    heading_level=len(current_heading_path),
                    page_no_start=page_no,
                    page_no_end=page_no,
                    char_start=char_start,
                    char_end=char_end,
                    order=order,
                    toc_node_id=toc_node["node_id"] if toc_node else None,
                    bboxes=self._bbox_to_boxes(item.get("bbox"), page_no),
                    metadata={"source_type": "mineru", "mineru_type": item_type},
                )
            )
            char_cursor = char_end + 1
            order += 1

        blocks = self._merge_continuation_blocks(blocks)
        if not toc_nodes:
            toc_nodes = self._build_toc_nodes_from_headings(heading_entries, blocks)
        self._assign_toc_node_ids(blocks, toc_nodes)
        self._reindex_blocks(blocks)
        content_text = "\n".join(block.text for block in blocks)
        metadata_out = {**metadata, "content_source": metadata.get("content_source", "mineru")}
        if layout_pages:
            page_size = self._extract_primary_page_size(layout_pages)
            if page_size is not None:
                width, height = page_size
                metadata_out["layout_page_width"] = width
                metadata_out["layout_page_height"] = height
                metadata_out["force_page_chunks"] = width > height * 1.25
        return ParsedDocument(
            report_id=report_id,
            title=title,
            summary="",
            ai_summary="",
            content_html="",
            content_text=content_text or markdown,
            source="",
            source_url="",
            pub_time="",
            blocks=blocks,
            toc_nodes=toc_nodes,
            metadata=metadata_out,
        )

    def _build_logical_page_map(self, content_list: list[dict[str, object]]) -> dict[int, int]:
        logical_to_physical: dict[int, int] = {}
        for item in content_list:
            if str(item.get("type", "")).strip() != "page_number":
                continue
            text = self._normalize_text(str(item.get("text", "")))
            match = PAGE_NUMBER_PATTERN.search(text)
            if not match:
                continue
            logical_to_physical[int(match.group("current"))] = int(item.get("page_idx", 0)) + 1
        return logical_to_physical

    def _extract_toc_entries_from_content_list(
        self,
        content_list: list[dict[str, object]],
        logical_to_physical: dict[int, int],
    ) -> tuple[set[int], list[dict[str, object]]]:
        toc_pages: set[int] = set()
        toc_entries: list[dict[str, object]] = []
        active_toc_page: int | None = None
        toc_page_offset = self._infer_logical_page_offset(logical_to_physical)
        section_stack: list[str] = []

        for item in content_list:
            page_no = int(item.get("page_idx", 0)) + 1
            item_type = str(item.get("type", "")).strip()
            raw_text = str(item.get("text", ""))
            text = self._normalize_text(raw_text)
            if item_type == "text" and text == "目录":
                active_toc_page = page_no
                toc_pages.add(page_no)
                continue
            if active_toc_page is None:
                continue
            if page_no != active_toc_page and page_no != active_toc_page + 1:
                active_toc_page = None
                continue
            if item_type != "text" or not text:
                continue
            if page_no == active_toc_page + 1:
                toc_pages.add(page_no)
            parsed_lines = self._parse_toc_text_block(raw_text)
            if not parsed_lines:
                continue
            toc_pages.add(page_no)
            for entry in parsed_lines:
                level = self._infer_toc_level(entry["title"])
                section_stack = self._update_heading_stack(section_stack, level, entry["title"])
                logical_page = entry["page_no"]
                physical_page = logical_to_physical.get(logical_page) or (logical_page + toc_page_offset if toc_page_offset is not None else logical_page)
                toc_entries.append(
                    {
                        "level": level,
                        "title": entry["title"],
                        "page_no": physical_page,
                        "logical_page_no": logical_page,
                        "path": section_stack.copy(),
                    }
                )
        return toc_pages, toc_entries

    def _infer_logical_page_offset(self, logical_to_physical: dict[int, int]) -> int | None:
        if not logical_to_physical:
            return None
        logical, physical = min(logical_to_physical.items(), key=lambda item: item[0])
        return physical - logical

    def _parse_toc_text_block(self, text: str) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        for raw_line in text.splitlines():
            line = self._normalize_text(raw_line)
            if not line or line == "目录":
                continue
            match = TOC_LINE_PATTERN.match(line)
            if not match:
                continue
            title = self._normalize_text(match.group("title"))
            if not title:
                continue
            entries.append({"title": title, "page_no": int(match.group("page"))})
        return entries

    def _infer_toc_level(self, title: str) -> int:
        if re.match(r"^\d+\.\d+(\.\d+)?\s*", title):
            return 2
        if re.match(r"^\d+\s*", title):
            return 2
        return 1

    def _build_toc_nodes_from_toc_entries(
        self,
        toc_entries: list[dict[str, object]],
        content_list: list[dict[str, object]],
    ) -> list[TocNode]:
        if not toc_entries:
            return []
        page_count = max((int(item.get("page_idx", 0)) + 1 for item in content_list), default=1)
        nodes: list[TocNode] = []
        for index, entry in enumerate(toc_entries):
            level = int(entry["level"])
            parent = next((node for node in reversed(nodes) if node.level < level), None)
            end_page = page_count
            for next_entry in toc_entries[index + 1 :]:
                if int(next_entry["level"]) <= level:
                    end_page = max(int(entry["page_no"]), int(next_entry["page_no"]) - 1)
                    break
            nodes.append(
                TocNode(
                    node_id=f"toc_{index:04d}",
                    level=level,
                    title=str(entry["title"]),
                    start_page=int(entry["page_no"]),
                    end_page=end_page,
                    path=list(entry["path"]),
                    parent_node_id=parent.node_id if parent else None,
                    metadata={
                        "source": "mineru_toc",
                        "logical_page_no": entry.get("logical_page_no"),
                    },
                )
            )
        return nodes

    def _build_toc_nodes_from_layout_pages(
        self,
        layout_pages: list[dict[str, object]],
        content_list: list[dict[str, object]],
    ) -> list[TocNode]:
        page_count = max((int(item.get("page_idx", 0)) + 1 for item in content_list), default=1)
        page_titles = self._extract_layout_page_titles(layout_pages)
        if not page_titles:
            return []
        nodes: list[TocNode] = []
        pending: list[dict[str, object]] = []
        for page_title in page_titles:
            if pending and pending[-1]["title"] == page_title["title"]:
                pending[-1]["end_page"] = page_title["page_no"]
                continue
            pending.append(
                {
                    "title": page_title["title"],
                    "page_no": page_title["page_no"],
                    "end_page": page_title["page_no"],
                }
            )
        for index, entry in enumerate(pending):
            nodes.append(
                TocNode(
                    node_id=f"toc_{index:04d}",
                    level=1,
                    title=str(entry["title"]),
                    start_page=int(entry["page_no"]),
                    end_page=int(entry["end_page"]),
                    path=["正文", str(entry["title"])],
                    parent_node_id=None,
                    metadata={"source": "mineru_layout_title"},
                )
            )
        if nodes:
            nodes[-1].end_page = max(nodes[-1].end_page, page_count)
        return nodes

    def _augment_toc_nodes_with_layout_fallback(
        self,
        toc_nodes: list[TocNode],
        layout_pages: list[dict[str, object]] | None,
        content_list: list[dict[str, object]],
    ) -> list[TocNode]:
        if not layout_pages:
            return toc_nodes
        page_titles = self._extract_layout_page_titles(layout_pages)
        if not page_titles:
            return toc_nodes
        existing_pages = {page for node in toc_nodes for page in range(node.start_page, node.end_page + 1)}
        next_index = len(toc_nodes)
        for page_title in page_titles:
            if page_title["page_no"] in existing_pages:
                continue
            toc_nodes.append(
                TocNode(
                    node_id=f"toc_{next_index:04d}",
                    level=1,
                    title=str(page_title["title"]),
                    start_page=int(page_title["page_no"]),
                    end_page=int(page_title["page_no"]),
                    path=["正文", str(page_title["title"])],
                    parent_node_id=None,
                    metadata={"source": "mineru_layout_fallback"},
                )
            )
            next_index += 1
        toc_nodes.sort(key=lambda node: (node.start_page, node.level, node.title))
        for index, node in enumerate(toc_nodes):
            node.node_id = f"toc_{index:04d}"
            if index + 1 < len(toc_nodes):
                node.end_page = max(node.start_page, min(node.end_page, toc_nodes[index + 1].start_page - 1))
        return toc_nodes

    def _extract_layout_page_titles(self, layout_pages: list[dict[str, object]]) -> list[dict[str, object]]:
        page_titles: list[dict[str, object]] = []
        for page in layout_pages:
            page_no = int(page.get("page_idx", 0)) + 1
            page_size = page.get("page_size", [1, 1])
            page_width = float(page_size[0]) if isinstance(page_size, list) and len(page_size) >= 2 else 1.0
            page_height = float(page_size[1]) if isinstance(page_size, list) and len(page_size) >= 2 else 1.0
            best_candidate: tuple[float, str] | None = None
            for block in page.get("para_blocks", []) or []:
                if not isinstance(block, dict):
                    continue
                block_type = str(block.get("type", "")).strip()
                if block_type not in {"title", "text"}:
                    continue
                text = self._extract_layout_block_text(block)
                if not text or self._should_skip_layout_title(text):
                    continue
                bbox = block.get("bbox", [0, 0, 0, 0])
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                x0, y0, x1, y1 = [float(value) for value in bbox]
                width_ratio = max(0.0, min(1.0, (x1 - x0) / max(page_width, 1.0)))
                height_ratio = max(0.0, min(1.0, (y1 - y0) / max(page_height, 1.0)))
                top_ratio = max(0.0, min(1.0, y0 / max(page_height, 1.0)))
                if top_ratio > 0.72:
                    continue
                score = width_ratio * 100 + height_ratio * 150 + (1 - top_ratio) * 120
                if block_type == "title":
                    score += 300
                if self._looks_like_major_heading(text):
                    score += 80
                if len(text) <= 32:
                    score += 20
                if best_candidate is None or score > best_candidate[0]:
                    best_candidate = (score, text)
            if best_candidate is not None:
                page_titles.append({"page_no": page_no, "title": best_candidate[1]})
        return page_titles

    def _extract_layout_block_text(self, block: dict[str, object]) -> str:
        parts: list[str] = []
        for line in block.get("lines", []) or []:
            if not isinstance(line, dict):
                continue
            for span in line.get("spans", []) or []:
                if not isinstance(span, dict):
                    continue
                content = self._normalize_text(str(span.get("content", "")))
                if content:
                    parts.append(content)
        return self._normalize_text(" ".join(parts))

    def _should_skip_layout_title(self, text: str) -> bool:
        normalized = self._normalize_text(text)
        if not normalized:
            return True
        if len(normalized) > 80:
            return True
        if re.fullmatch(r"\d{1,2}", normalized):
            return True
        if normalized in {"亿欧智库", "资料来源", "典型代表", "采集流程", "成本结构拆解", "数据质量", "数据质量评级"}:
            return True
        return False

    def _looks_like_major_heading(self, text: str) -> bool:
        normalized = self._normalize_text(text)
        return bool(
            re.match(r"^\d+\.\d+(\.\d+)?\s*", normalized)
            or re.match(r"^[一二三四五六七八九十]+、", normalized)
            or re.match(r"^第[一二三四五六七八九十百]+", normalized)
        )

    def _build_toc_lookup(self, toc_nodes: list[TocNode]) -> dict[int, TocNode]:
        return {node.start_page: node for node in toc_nodes}

    def _find_toc_node_dict_by_page(self, page_no: int, toc_lookup: dict[int, TocNode]) -> dict[str, object] | None:
        node = toc_lookup.get(page_no)
        if node is None:
            node = self._infer_toc_node_from_page(page_no, list(toc_lookup.values()))
        if node is None:
            return None
        return {"node_id": node.node_id}

    def _infer_heading_path_from_page(self, page_no: int, toc_nodes: list[TocNode]) -> list[str] | None:
        node = self._infer_toc_node_from_page(page_no, toc_nodes)
        return node.path.copy() if node else None

    def _infer_toc_node_from_page(self, page_no: int, toc_nodes: list[TocNode]) -> TocNode | None:
        matched = [node for node in toc_nodes if node.start_page <= page_no <= node.end_page]
        if not matched:
            return None
        matched.sort(key=lambda node: (node.level, node.start_page), reverse=True)
        return matched[0]

    def _match_toc_node_for_heading(self, toc_nodes: list[TocNode], page_no: int, heading_text: str) -> TocNode | None:
        normalized_heading = self._normalize_text(heading_text)
        exact = [
            node for node in toc_nodes
            if node.start_page == page_no and self._normalize_text(node.title) == normalized_heading
        ]
        if exact:
            exact.sort(key=lambda node: node.level, reverse=True)
            return exact[0]
        fuzzy = [
            node for node in toc_nodes
            if node.start_page <= page_no <= node.end_page and self._normalize_text(node.title) == normalized_heading
        ]
        if fuzzy:
            fuzzy.sort(key=lambda node: node.level, reverse=True)
            return fuzzy[0]
        return None

    def _merge_continuation_blocks(self, blocks: list[StructuralBlock]) -> list[StructuralBlock]:
        if not blocks:
            return []
        merged: list[StructuralBlock] = [blocks[0]]
        for block in blocks[1:]:
            previous = merged[-1]
            if self._should_merge_blocks(previous, block):
                previous.text = f"{previous.text.rstrip()}{block.text.lstrip()}"
                previous.page_no_end = max(previous.page_no_end, block.page_no_end)
                previous.char_end = max(previous.char_end, block.char_end)
                previous.bboxes.extend(block.bboxes)
                previous.metadata = {
                    **previous.metadata,
                    "merged_block_ids": [
                        *self._metadata_block_ids(previous.metadata, previous.block_id),
                        block.block_id,
                    ],
                }
                continue
            merged.append(block)
        return merged

    def _should_merge_blocks(self, left: StructuralBlock, right: StructuralBlock) -> bool:
        if left.block_type != "paragraph" or right.block_type != "paragraph":
            return False
        if left.toc_node_id != right.toc_node_id:
            return False
        if left.page_no_end != right.page_no_start:
            return False
        return self._is_sentence_continuation(left.text, right.text)

    def _metadata_block_ids(self, metadata: dict[str, object], fallback_block_id: str) -> list[str]:
        value = metadata.get("merged_block_ids")
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return list(value)
        return [fallback_block_id]

    def _reindex_blocks(self, blocks: list[StructuralBlock]) -> None:
        char_cursor = 0
        for order, block in enumerate(blocks):
            block.order = order
            block.char_start = char_cursor
            block.char_end = char_cursor + len(block.text)
            char_cursor = block.char_end + 1

    def _is_sentence_continuation(self, left_text: str, right_text: str) -> bool:
        left = left_text.strip()
        right = right_text.strip()
        if not left or not right:
            return False
        if left.endswith(SENTENCE_ENDINGS):
            return False
        first_char = right[0]
        if first_char in CONTINUATION_START_CHARS:
            return True
        return False

    def _extract_primary_page_size(self, layout_pages: list[dict[str, object]]) -> tuple[float, float] | None:
        for page in layout_pages:
            page_size = page.get("page_size")
            if isinstance(page_size, list) and len(page_size) >= 2:
                try:
                    return float(page_size[0]), float(page_size[1])
                except (TypeError, ValueError):
                    return None
        return None

    def _parse_markdown_only(
        self,
        markdown: str,
        report_id: str,
        title: str,
        metadata: dict[str, object],
    ) -> ParsedDocument:
        lines = markdown.splitlines()
        blocks: list[StructuralBlock] = []
        toc_nodes: list[TocNode] = []
        section_stack: list[str] = []
        char_cursor = 0
        order = 0
        heading_entries: list[dict[str, object]] = []
        paragraph_buffer: list[str] = []

        def flush_buffer() -> None:
            nonlocal char_cursor, order
            text = self._normalize_text("\n".join(paragraph_buffer))
            paragraph_buffer.clear()
            if not text:
                return
            current_path = section_stack.copy() if section_stack else ["正文"]
            char_start = char_cursor
            char_end = char_start + len(text)
            blocks.append(
                StructuralBlock(
                    block_id=f"{report_id}_blk_{order:05d}",
                    report_id=report_id,
                    block_type="paragraph",
                    text=text,
                    heading_level=len(current_path),
                    page_no_start=1,
                    page_no_end=1,
                    char_start=char_start,
                    char_end=char_end,
                    order=order,
                    toc_node_id=None,
                    metadata={"source_type": "mineru_markdown"},
                )
            )
            char_cursor = char_end + 1
            order += 1

        for line in lines:
            stripped = line.strip()
            heading_match = stripped and stripped.startswith("#")
            if heading_match:
                flush_buffer()
                hashes, heading_text = stripped.split(" ", 1) if " " in stripped else (stripped, "")
                level = min(len(hashes), 6)
                heading_text = self._normalize_text(heading_text)
                if not heading_text:
                    continue
                section_stack = self._update_heading_stack(section_stack, level, heading_text)
                heading_entries.append({"level": level, "title": heading_text, "page_no": 1, "path": section_stack.copy()})
                continue
            if not stripped:
                flush_buffer()
                continue
            paragraph_buffer.append(stripped)
        flush_buffer()

        toc_nodes = self._build_toc_nodes_from_headings(heading_entries, blocks)
        self._assign_toc_node_ids(blocks, toc_nodes)
        content_text = "\n".join(block.text for block in blocks)
        return ParsedDocument(
            report_id=report_id,
            title=title,
            summary="",
            ai_summary="",
            content_html="",
            content_text=content_text or markdown,
            source="",
            source_url="",
            pub_time="",
            blocks=blocks,
            toc_nodes=toc_nodes,
            metadata={**metadata, "content_source": metadata.get("content_source", "mineru_markdown")},
        )

    def _content_item_to_text(self, item: dict[str, object]) -> str:
        item_type = str(item.get("type", "")).strip()
        if item_type == "text":
            return self._normalize_text(str(item.get("text", "")))
        if item_type == "list":
            list_items = item.get("list_items", []) or []
            return "\n".join(self._normalize_text(str(entry)) for entry in list_items if self._normalize_text(str(entry)))
        if item_type == "table":
            parts: list[str] = []
            for key in ("table_caption", "table_body", "table_footnote", "content"):
                value = item.get(key)
                parts.extend(self._flatten_text_values(value))
            return "\n".join(parts).strip()
        if item_type in {"image", "chart"}:
            parts: list[str] = []
            for key in ("image_caption", "image_footnote", "chart_caption", "chart_footnote", "content"):
                value = item.get(key)
                parts.extend(self._flatten_text_values(value))
            return "\n".join(parts).strip()
        if item_type in {"equation", "code"}:
            return self._normalize_text(str(item.get("text", item.get("content", ""))))
        return self._normalize_text(str(item.get("text", item.get("content", ""))))

    def _flatten_text_values(self, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = self._normalize_text(value)
            return [text] if text else []
        if isinstance(value, list):
            result: list[str] = []
            for item in value:
                result.extend(self._flatten_text_values(item))
            return result
        if isinstance(value, dict):
            text = self._normalize_text(str(value.get("content", "")))
            return [text] if text else []
        return []

    def _map_content_type_to_block_type(self, item_type: str) -> str:
        if item_type == "list":
            return "list_item"
        if item_type == "table":
            return "table"
        if item_type in {"image", "chart"}:
            return "caption"
        return "paragraph"

    def _bbox_to_boxes(self, bbox: object, page_no: int) -> list[BoundingBox]:
        if not isinstance(bbox, list) or len(bbox) != 4:
            return []
        try:
            x0, y0, x1, y1 = [float(value) for value in bbox]
        except (TypeError, ValueError):
            return []
        return [BoundingBox(page_no=page_no, x0=x0, y0=y0, x1=x1, y1=y1, coordinate_space="mineru_norm")]

    def _build_toc_nodes_from_headings(
        self,
        heading_entries: list[dict[str, object]],
        blocks: list[StructuralBlock],
    ) -> list[TocNode]:
        if not heading_entries:
            return []
        page_count = max((block.page_no_end for block in blocks), default=1)
        nodes: list[TocNode] = []
        for index, heading in enumerate(heading_entries):
            level = int(heading["level"])
            parent = next((node for node in reversed(nodes) if node.level < level), None)
            path = list(heading["path"])
            end_page = page_count
            for next_heading in heading_entries[index + 1 :]:
                if int(next_heading["level"]) <= level:
                    end_page = max(int(heading["page_no"]), int(next_heading["page_no"]) - 1)
                    break
            nodes.append(
                TocNode(
                    node_id=f"toc_{index:04d}",
                    level=level,
                    title=str(heading["title"]),
                    start_page=int(heading["page_no"]),
                    end_page=end_page,
                    path=path,
                    parent_node_id=parent.node_id if parent else None,
                    metadata={"source": "mineru_heading"},
                )
            )
        return nodes

    def _assign_toc_node_ids(self, blocks: list[StructuralBlock], toc_nodes: list[TocNode]) -> None:
        for block in blocks:
            node = self._find_toc_node_for_block(block, toc_nodes)
            if node:
                block.toc_node_id = node.node_id

    def _find_toc_node_for_block(self, block: StructuralBlock, toc_nodes: list[TocNode]) -> TocNode | None:
        matched = [
            node
            for node in toc_nodes
            if node.start_page <= block.page_no_start <= node.end_page and block.toc_node_id == node.node_id
        ]
        if not matched:
            matched = [
                node
                for node in toc_nodes
                if node.start_page <= block.page_no_start <= node.end_page
            ]
        if not matched:
            return None
        matched.sort(key=lambda item: (item.level, item.start_page), reverse=True)
        return matched[0]

    def _find_toc_node_for_heading_path(
        self,
        heading_entries: list[dict[str, object]],
        heading_path: list[str],
    ) -> dict[str, object] | None:
        for index, heading in enumerate(reversed(heading_entries)):
            if heading["path"] == heading_path:
                return {"node_id": f"toc_{len(heading_entries) - index - 1:04d}"}
        return None

    def _normalize_text(self, text: str) -> str:
        return " ".join(text.replace("\u00a0", " ").split()).strip()

    def _update_heading_stack(self, heading_stack: list[str], level: int, heading_text: str) -> list[str]:
        normalized = heading_text.strip()
        if level <= 1:
            return [normalized]
        next_stack = heading_stack[: level - 1]
        while len(next_stack) < level - 1:
            next_stack.append(f"section_{len(next_stack) + 1:02d}")
        next_stack.append(normalized)
        return next_stack

    def _update_section_stack(self, section_stack: list[str], level: int, heading_text: str) -> list[str]:
        return self._update_heading_stack(section_stack, level, heading_text)
