from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests
from requests import HTTPError


DEFAULT_BASE_URL = "https://dev-api-open-data.iyiou.com"
LIST_PATH = "/internal/workflow/intelligence/list"
INFO_PATH = "/internal/workflow/intelligence/info"


def build_session(timeout: float) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Content-Type": "application/json",
            "User-Agent": "yiou-agentic-rag-sampler/0.1",
            "Accept": "application/json, text/plain, */*",
        }
    )
    session.request_timeout = timeout  # type: ignore[attr-defined]
    return session


def is_success_payload(payload: dict[str, Any]) -> bool:
    code = payload.get("code")
    success = payload.get("success")
    if success is True:
        return True
    return code in {0, 200, "0", "200"}


def fetch_list(
    session: requests.Session,
    base_url: str,
    page: int,
    page_size: int,
    param_str: str,
) -> dict[str, Any]:
    response = session.post(
        f"{base_url.rstrip('/')}{LIST_PATH}",
        json={"page": page, "pageSize": page_size, "param_str": param_str},
        timeout=session.request_timeout,  # type: ignore[attr-defined]
    )
    response.raise_for_status()
    payload = response.json()
    if not is_success_payload(payload):
        raise RuntimeError(f"list 接口返回异常: {payload}")
    return payload


def fetch_detail(session: requests.Session, base_url: str, report_id: str) -> dict[str, Any]:
    response = session.get(
        f"{base_url.rstrip('/')}{INFO_PATH}",
        params={"id": report_id},
        timeout=session.request_timeout,  # type: ignore[attr-defined]
    )
    response.raise_for_status()
    payload = response.json()
    if not is_success_payload(payload):
        raise RuntimeError(f"detail 接口返回异常: report_id={report_id}, payload={payload}")
    return payload.get("data", {})


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取 yiou 真实情报样本")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="内部情报 API 域名")
    parser.add_argument("--page", type=int, default=1, help="列表页码")
    parser.add_argument("--page-size", type=int, default=10, help="列表每页条数")
    parser.add_argument("--limit", type=int, default=20, help="实际拉取详情的样本数")
    parser.add_argument("--param-str", default="[]", help="高级筛选 JSON 字符串")
    parser.add_argument("--timeout", type=float, default=30.0, help="请求超时时间")
    parser.add_argument(
        "--skip-detail",
        action="store_true",
        help="只保存列表结果，不拉详情",
    )
    parser.add_argument(
        "--output",
        default="real_samples.json",
        help="输出文件，默认写到当前目录 real_samples.json",
    )
    args = parser.parse_args()

    output_path = Path(args.output).resolve()
    session = build_session(args.timeout)

    list_payload = fetch_list(
        session=session,
        base_url=args.base_url,
        page=args.page,
        page_size=args.page_size,
        param_str=args.param_str,
    )

    intelligences = list_payload.get("data", {}).get("intelligences", [])
    if not intelligences:
        raise RuntimeError("列表接口未返回任何数据，请检查筛选条件。")

    items: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item in intelligences[: args.limit]:
        report_id = str(item.get("reportId", "")).strip()
        if not report_id:
            continue

        if args.skip_detail:
            items.append(item)
            continue

        try:
            detail = fetch_detail(session, args.base_url, report_id)
            if detail:
                items.append(detail)
            else:
                fallback = dict(item)
                fallback["_detail_missing"] = True
                items.append(fallback)
                errors.append(
                    {
                        "report_id": report_id,
                        "stage": "detail",
                        "error": "detail 接口返回空 data，已回退为列表字段",
                    }
                )
        except HTTPError as exc:
            fallback = dict(item)
            fallback["_detail_missing"] = True
            items.append(fallback)
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            errors.append(
                {
                    "report_id": report_id,
                    "stage": "detail",
                    "error": f"HTTP {status_code}, 已回退为列表字段",
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            fallback = dict(item)
            fallback["_detail_missing"] = True
            items.append(fallback)
            errors.append(
                {
                    "report_id": report_id,
                    "stage": "detail",
                    "error": str(exc),
                }
            )

    output = {
        "meta": {
            "base_url": args.base_url,
            "page": args.page,
            "page_size": args.page_size,
            "limit": args.limit,
            "param_str": args.param_str,
            "fetched_count": len(items),
            "total": list_payload.get("data", {}).get("total", 0),
            "skip_detail": args.skip_detail,
            "error_count": len(errors),
        },
        "items": items,
        "errors": errors,
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {len(items)} items to {output_path}")
    if errors:
        print(f"completed with {len(errors)} recoverable errors")


if __name__ == "__main__":
    main()
