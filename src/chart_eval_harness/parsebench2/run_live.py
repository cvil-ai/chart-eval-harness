"""Run live audit of ParseBench-2 pure-line PDFs against `POST https://api.cvil.ai/v1/extract/pdf`."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from chart_eval_harness.parsebench2.official_scorer import DATA_REV


def run_live_parsebench2(
    data_dir: Path,
    out_jsonl: Path,
    *,
    api_base: str = "https://api.cvil.ai",
    api_key: str | None = None,
    limit: int | None = None,
    cache_dir: Path | None = None,
) -> Path:
    blind_inputs = json.loads((data_dir / "pure_line_blind_inputs.json").read_text(encoding="utf-8"))
    pages = blind_inputs["pages"][:limit] if limit else blind_inputs["pages"]
    pdf_cache = (cache_dir or (data_dir.parents[1] / ".cache" / "parsebench2")) / "pdfs"
    pdf_cache.mkdir(parents=True, exist_ok=True)

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with httpx.Client(follow_redirects=True, timeout=180.0) as dl_client, httpx.Client(
        base_url=api_base.rstrip("/"), timeout=180.0, headers=headers
    ) as api_client:
        for idx, row in enumerate(pages, 1):
            pid = row["page_id"]
            stem = row["stem"]
            doc = row["document"]
            pdf_path = pdf_cache / f"{stem}.pdf"
            if not pdf_path.is_file():
                encoded = "/".join(quote(part, safe="") for part in doc.split("/"))
                url = f"https://huggingface.co/datasets/llamaindex/ParseBench-2/resolve/{DATA_REV}/{encoded}"
                r = dl_client.get(url)
                r.raise_for_status()
                pdf_path.write_bytes(r.content)

            t0 = time.perf_counter()
            resp = api_client.post(
                "/v1/extract/pdf",
                files={"file": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")},
                data={"formats": "json,table,csv,markdown", "include_html": "true", "include_audit": "true"},
            )
            elapsed = time.perf_counter() - t0
            resp.raise_for_status()
            payload = resp.json()

            html_blocks = [
                ch["html_table"]
                for ch in (payload.get("charts") or [])
                if ch.get("status") == "ok" and ch.get("html_table")
            ]
            md_content = "\n\n".join(html_blocks) if html_blocks else (payload.get("markdown") or "")
            records.append(
                {
                    "id": pid,
                    "output": {"markdown": md_content},
                    "meta": {
                        "latency_s": round(elapsed, 3),
                        "charts_extracted": (payload.get("meta") or {}).get("charts_extracted", 0),
                        "billed_images": (payload.get("meta") or {}).get("billed_images", 0),
                    },
                }
            )
            print(f"[{idx}/{len(pages)}] {pid}: charts={len(html_blocks)} ({elapsed:.2f}s)")

    out_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return out_jsonl
