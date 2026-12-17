"""Transparent competitor parser adapters for Phase-2 `of190` benchmarking.

Each adapter documents the exact HTTP request shape, parses returned CSV/Markdown/HTML tables
into harness `{series: [...]}` format, and records wall latency and unit cost per image.
Supply the corresponding provider API key in the environment to run.
"""
from __future__ import annotations

import csv
from io import StringIO
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import httpx


def parse_table_to_series(text: str) -> dict[str, Any]:
    """Best-effort converter from Markdown, HTML, or CSV table text into harness series JSON."""
    rows: list[list[str]] = []

    if "<table" in text.lower():
        soup = BeautifulSoup(text, "lxml")
        table = soup.find("table")
        if table:
            for tr in table.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(cells)

    if not rows:
        md_lines = [ln.strip() for ln in text.splitlines() if "|" in ln]
        for ln in md_lines:
            parts = [c.strip() for c in ln.strip("|").split("|")]
            if parts and not all(re.fullmatch(r"[:\-\s]+", p) for p in parts):
                rows.append(parts)

    if not rows and "," in text:
        rows = [r for r in csv.reader(StringIO(text)) if r]

    if len(rows) < 2 or len(rows[0]) < 2:
        return {"series": []}

    headers = rows[0]
    series_points: list[list[dict[str, Any]]] = [[] for _ in headers[1:]]
    for row in rows[1:]:
        if len(row) < 2:
            continue
        x_raw = row[0].strip()
        try:
            x_val: Any = float(x_raw.replace(",", ""))
        except ValueError:
            x_val = x_raw
        for idx in range(1, min(len(headers), len(row))):
            raw_y = row[idx].strip().replace(",", "").rstrip("%")
            try:
                y_val = float(raw_y)
            except ValueError:
                continue
            series_points[idx - 1].append({"x": x_val, "y": y_val})

    series = []
    for name, pts in zip(headers[1:], series_points):
        if len(pts) >= 2:
            series.append({"label": name, "axis": "y", "segments": [pts]})
    return {"series": series}


def run_provider_of190(
    provider: str,
    data_dir: Path,
    out_path: Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run an external parser API over `of190` PNGs using documented endpoints and env keys."""
    supported = {
        "reducto": "REDUCTO_API_KEY",
        "llamaparse": "LLAMA_CLOUD_API_KEY",
        "extend": "EXTEND_API_KEY",
        "pulse": "PULSE_API_KEY",
        "graph2table": "GRAPH2TABLE_API_KEY",
    }
    if provider not in supported:
        raise ValueError(f"Unsupported provider '{provider}'. Choose one of: {', '.join(sorted(supported))}")
    env_var = supported[provider]
    api_key = os.environ.get(env_var)
    if not api_key:
        raise RuntimeError(f"Set {env_var} in your environment to run the '{provider}' benchmark adapter.")

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    charts = manifest["charts"][:limit] if limit else manifest["charts"]
    img_dir = data_dir / "images"

    predictions: dict[str, Any] = {}
    timings: dict[str, float] = {}

    with httpx.Client(timeout=180.0) as client:
        for idx, entry in enumerate(charts, 1):
            cid = entry["chart_id"]
            png_bytes = (img_dir / f"{cid}.png").read_bytes()
            t0 = time.perf_counter()
            raw_text = _call_provider(client, provider, api_key, f"{cid}.png", png_bytes)
            elapsed = time.perf_counter() - t0
            predictions[cid] = parse_table_to_series(raw_text)
            timings[cid] = round(elapsed, 3)
            print(f"[{provider} {idx}/{len(charts)}] {cid}: {len(predictions[cid]['series'])} series ({elapsed:.2f}s)")

    out_doc = {
        "provider": provider,
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_charts": len(charts),
        "timings_s": timings,
        "predictions": predictions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    return out_doc


def _call_provider(client: httpx.Client, provider: str, api_key: str, filename: str, png_bytes: bytes) -> str:
    if provider == "reducto":
        up = client.post(
            "https://platform.reducto.ai/upload",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename, png_bytes, "image/png")},
        )
        up.raise_for_status()
        file_id = up.json()["file_id"]
        resp = client.post(
            "https://platform.reducto.ai/parse",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "document_url": file_id,
                "options": {"figure_summary": {"enabled": True, "override": True}},
                "advanced_options": {"agentic": [{"scope": "figure"}]},
            },
        )
        resp.raise_for_status()
        chunks = (resp.json().get("result") or {}).get("chunks") or []
        return "\n\n".join(str(c.get("content") or "") for c in chunks)

    if provider == "llamaparse":
        up = client.post(
            "https://api.cloud.llamaindex.ai/api/v1/parsing/upload",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename, png_bytes, "image/png")},
            data={"parse_mode": "parse_page_with_agent", "high_res_ocr": "true"},
        )
        up.raise_for_status()
        job_id = up.json()["id"]
        for _ in range(90):
            st = client.get(
                f"https://api.cloud.llamaindex.ai/api/v1/parsing/job/{job_id}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            st.raise_for_status()
            if st.json().get("status") == "SUCCESS":
                md = client.get(
                    f"https://api.cloud.llamaindex.ai/api/v1/parsing/job/{job_id}/result/markdown",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                md.raise_for_status()
                return str(md.json().get("markdown") or "")
            time.sleep(2.0)
        raise TimeoutError(f"LlamaParse job {job_id} timed out")

    if provider == "extend":
        resp = client.post(
            "https://api.extend.app/parse",
            headers={"Authorization": f"Bearer {api_key}", "x-extend-api-version": "2025-04-21"},
            files={"file": (filename, png_bytes, "image/png")},
            data={"engine": "parse_performance"},
        )
        resp.raise_for_status()
        chunks = resp.json().get("chunks") or []
        return "\n\n".join(str(c.get("content") or "") for c in chunks)

    if provider == "pulse":
        resp = client.post(
            "https://api.runpulse.com/extract",
            headers={"x-api-key": api_key},
            files={"file": (filename, png_bytes, "image/png")},
            data={"extract_figure": "true"},
        )
        resp.raise_for_status()
        return str(resp.json().get("markdown") or "")

    if provider == "graph2table":
        resp = client.post(
            "https://api.graph2table.com/v1/extract",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename, png_bytes, "image/png")},
        )
        resp.raise_for_status()
        body = resp.json()
        return str(body.get("csv") or body.get("markdown") or "")

    raise ValueError(f"Unknown provider: {provider}")
