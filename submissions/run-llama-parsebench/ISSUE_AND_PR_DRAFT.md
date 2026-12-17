# Draft Submission / Discussion for `run-llama/ParseBench`

> **Status:** Prepared for review by CVIL maintainers. Do not open externally until approved.
> **Target repository:** `https://github.com/run-llama/ParseBench` (GitHub Discussion / Issue or PR)

---

## Title
`[Evaluation / Proposal] Dedicated Line-Chart Subset (pure_line_121) & Reproducible Outputs for DeepChart 9/Dec (7978a05)`

## Body

Hi ParseBench team,

Thank you for releasing **ParseBench 2** — the chart dimension (`chart_next.py`) has quickly become the clearest yardstick for numeric plot extraction in real-world PDFs.

We build **DeepChart** ([cvil.ai](https://cvil.ai/deepchart)), a dedicated **2D line-chart** extraction API (`$0.003` per extracted chart, pure CPU, zero GPU). Because DeepChart is a single-purpose line-chart extractor rather than a full-document parser (it does not extract prose, forms, or bar/pie/stacked charts), it is not eligible for a full-corpus row on `leaderboard-v2.csv`.

To evaluate DeepChart transparently against the published ParseBench 2 baselines without distorting scope, we isolated the **121 pure-line PDF pages** (`pure_line_121`: 254 line charts, 9,625 ground-truth values) from `llamaindex/ParseBench-2@66b38304` and scored both our blind end-to-end zero-cache run (`DeepChart 9/Dec`, commit `7978a05`, pure-CPU `c4d-standard-16`) and all 9 published ParseBench 2 competitors using the **unmodified upstream `chart_next.py`** (`run-llama/ParseBench@0725051c`).

### Reproducible Results (`pure_line_121`, Official `chart_next.py`)

| Rank | System | All 121 Pure-Line | Single-Line (71) | Single Unlab (63) | Multi-Line (50) | Median Latency | Cost / Page |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | LlamaParse (Agentic Plus) | 92.45 | 93.07 | 93.85 | 91.56 | 25.65 s | `$0.0563` |
| **2** | **DeepChart 9/Dec (`7978a05`)** | **88.23** | **92.09** | **92.57** | **82.75** | **10.34 s** | **`$0.0035`** |
| 3 | Reducto (agentic) | 84.43 | 89.20 | 89.59 | 77.67 | 14.56 s | `$0.0300` |
| 4 | Pulse (Ultra 2) | 81.16 | 88.54 | 89.01 | 70.69 | 30.87 s | `$0.0150` |
| 5 | Extend (Parse Light) | 80.61 | 89.49 | 89.15 | 68.01 | 10.57 s | `$0.0063` |
| 6 | Extend (Parse 2) | 79.37 | 87.05 | 86.58 | 68.47 | 16.57 s | `$0.0250` |
| 7 | LlamaParse (Agentic) | 69.78 | 77.22 | 76.91 | 59.21 | 3.43 s | `$0.0125` |
| 8 | Reducto (r-1) | 69.71 | 75.44 | 76.39 | 61.57 | 2.15 s | `$0.0100` |
| 9 | GPT-6.2 Sol (medium) | 63.51 | 70.83 | 72.68 | 53.13 | 18.33 s | `$0.0188` |
| 10 | Claude Opus 5.5 | 51.61 | 61.21 | 62.44 | 37.98 | 12.05 s | `$0.0451` |

### 1-Command Verification & Public Outputs
All 121 blind outputs (`results.jsonl`), SHA-256 hashes, run metadata, and a 1-command reproduction script fetching pinned upstream `chart_next.py` + `charts.jsonl` are published under MIT at:

- **Harness & outputs:** https://github.com/cvil-ai/chart-eval-harness
- **Public writeup:** https://cvil.ai/benchmarks
- **Reproduce locally:**
  ```bash
  git clone https://github.com/cvil-ai/chart-eval-harness.git
  cd chart-eval-harness && pip install -e .
  chart-eval reproduce-pb2 --assert-expected
  ```
- **Live audit:** `chart-eval run-live-pb2 --limit 5 --out live.jsonl` calls our public keyless PDF endpoint `POST https://api.cvil.ai/v1/extract/pdf`.

### Question for Maintainers
Would you be open to a PR adding a **`charts` sub-slice breakdown (e.g., `pure_line_121` or specialized chart-only pipelines)** or an external community-evaluations link in the ParseBench README? Happy to format our `results.jsonl` to match `pack.py` / `validate.py` conventions if helpful.

Thanks!
— Cambridge Visual Intelligence Labs (CVIL)
