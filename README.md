# `chart-eval-harness` — Open Chart-to-Data Evaluation Harness (CVIL / DeepChart)

Reproducible, zero-leakage evaluation harness and open benchmark dataset maintained by **Cambridge Visual Intelligence Labs (`cvil.ai`)** for auditing **DeepChart** (`DeepChart 9/Dec`, commit `7978a05`, live at [`https://api.cvil.ai`](https://api.cvil.ai)) against frontier multimodal LLMs and document parsers.

- **Public Benchmarks Page:** https://cvil.ai/benchmarks (Markdown mirror: https://cvil.ai/benchmarks.md)
- **Live Keyless API & MCP:** `POST https://api.cvil.ai/v1/extract` · `POST https://api.cvil.ai/v1/extract/pdf` · `https://mcp.cvil.ai/mcp` (`ai.cvil/deepchart`)
- **Licenses:** Code & evaluation harness under **MIT** (`LICENSE`); Scientific Styles `of190` PNGs & calibrated ground-truth geometries under **CC BY 4.0** (`DATA_LICENSE.md`). DeepChart's proprietary inference engine is not included here; every number below can be independently re-verified either offline from the committed blind outputs or live against `https://api.cvil.ai`.

---

## Quickstart — Reproduce Both Benchmarks in 1 Command

```bash
git clone https://github.com/cvil-ai/chart-eval-harness.git
cd chart-eval-harness
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1) Reproduce Scientific Styles `of190` (190 charts, CC BY 4.0) offline — verifies SHA-256 + scores
chart-eval reproduce-of190 --workers 4 --assert-expected

# 2) Reproduce live Document Parser runs (Reducto R-1 Chart Agent, LlamaParse v2, Extend 2.5, Pulse Ultra-2) on `of190`
chart-eval reproduce-parsers-of190 --workers 4 --assert-expected

# 3) Reproduce ParseBench 2 `pure_line_121` (121 PDFs, 254 pure-line charts) with unmodified upstream `chart_next.py`
chart-eval reproduce-pb2 --assert-expected
```

---

## 1. ParseBench 2 (`pure_line_121` — 121 PDFs, 254 Line Charts, 9,625 GT Values)

Evaluated strictly blind (raster PDF pages only; zero access to `charts.jsonl`) on **DeepChart 9/Dec (`7978a05`)** on pure-CPU GCP `c4d-standard-16` (`2026-12-13`, zero cache), scored with the **unmodified upstream `chart_next.py`** from `run-llama/ParseBench@0725051c` against `llamaindex/ParseBench-2@66b38304` (`charts.jsonl` SHA-256 `6a99cc08...`).

| Rank | System | All 121 Pure-Line | Single-Line (71) | Single Unlab (63) | Multi-Line (50) | Median Latency | Cost / Page |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | LlamaParse (Agentic Plus) | **92.45** | 93.07 | 93.85 | **91.56** | 25.65 s | `$0.0563` *(list `$0.0375`)* |
| **2** | **DeepChart 9/Dec (`7978a05`)** | **88.23** | **92.09** | **92.57** | **82.75** | **10.34 s** | **`$0.0035`** *(measured API)* |
| 3 | Reducto (agentic) | 84.43 | 89.20 | 89.59 | 77.67 | 14.56 s | `$0.0300` |
| 4 | Pulse (Ultra 2) | 81.16 | 88.54 | 89.01 | 70.69 | 30.87 s | `$0.0150` |
| 5 | Extend (Parse Light) | 80.61 | 89.49 | 89.15 | 68.01 | 10.57 s | `$0.0063` |
| 6 | Extend (Parse 2) | 79.37 | 87.05 | 86.58 | 68.47 | 16.57 s | `$0.0250` |
| 7 | LlamaParse (Agentic) | 69.78 | 77.22 | 76.91 | 59.21 | 3.43 s | `$0.0125` |
| 8 | Reducto (r-1) | 69.71 | 75.44 | 76.39 | 61.57 | 2.15 s | `$0.0100` |
| 9 | GPT-6.2 Sol (medium) | 63.51 | 70.83 | 72.68 | 53.13 | 18.33 s | `$0.0188` |
| 10 | Claude Opus 5.5 | 51.61 | 61.21 | 62.44 | 37.98 | 12.05 s | `$0.0451` |

> **Scope transparency:** ParseBench 2's full `charts` split contains 568 pages (1,025 charts across bar, pie, stacked, and line charts). DeepChart is a dedicated **2D line-chart** extractor; this benchmark transparently isolates the **121 pure-line PDF pages** and scores all 9 published competitors on the exact same 121 pages using the unmodified upstream scorer.

---

## 2. Document Parsers Head-to-Head on `of190` (Live API Runs, 2026-12-17..18)

On **2026-12-17..18**, we ran all **four leading document-parser APIs** with specialized chart extraction live on all **190 native PNGs** of `of190` using each vendor's highest chart-parsing configuration. All archived predictions live in `data/of190/predictions/` and are CI-verified via `chart-eval reproduce-parsers-of190 --assert-expected`.

| System | Valid | ChartInfo Mean | Median | Cont. F1 (h=5) | Cont. F1 (h=10) | Penalized NMAE | Coverage | Mean Latency | List Price / Img | Head-to-Head vs DeepChart |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepChart 9/Dec (`7978a05`)** | **190/190** | **96.40%** | **99.28%** | **94.68%** | **97.46%** | **0.684%** | **99.80%** | **2.49 s** | **`$0.0030`** *(COGS `$0.00039`)* | — |
| **Reducto (`r-1` + Adv. Chart Agent)** | 190/190 | 90.51% | 97.26% | 74.43% | 86.33% | 2.334% | 99.26% | 219.50 s | `$0.0709` *(`$0.01`+`$0.06`/ch)* | DeepChart **133–9** (48 ties) |
| **LlamaParse (Agentic Plus v2)** | 190/190 | 83.10% | 91.78% | 47.44% | 57.50% | 16.219% | 87.81% | 21.86 s | `$0.0375` *(25 credits)* | DeepChart **153–10** (27 ties) |
| **Extend 2.5 (Perf + Adv. Chart)** | 190/190 | 81.80% | 92.21% | 44.49% | 58.00% | 11.095% | 93.02% | 5.68 s | `$0.0100` *(1 credit)* | DeepChart **166–7** (17 ties) |
| **Pulse (Ultra-2 + `/charts`)** | 175/190 | 38.88% | 24.66% | 24.16% | 27.84% | 62.567% | 45.19% | 13.62 s | `$0.0302` *(2 credits)* | DeepChart **174–1** (15 ties) |

- **Exact vendor configurations tested:**
  - **Reducto `r-1` + Advanced Chart Agent:** `POST https://platform.reducto.ai/parse_async` with `settings={"model": "r-1"}`, `enhance={"advanced_chart_agent": true}` + fetched dense `block.chart_data` JSON (`0` HTTP errors, `1,348` credits / `$13.48`, server-reported `mean_api_duration_s = 219.50 s`, median `206.65 s`, P95 `332.08 s`).
  - **LlamaParse v2:** `POST /api/v2/parse` with `tier="agentic_plus"`, `version="latest"`, `processing_options={"specialized_chart_parsing": "agentic_plus"}` (`0` HTTP errors, `4,750` credits).
  - **Extend 2.5:** `POST https://api.extend.ai/parse` (`x-extend-api-version: 2026-02-09`) with `engine="parse_performance"`, `engineVersion="latest"`, `blockOptions.figures.advancedChartExtractionEnabled=true` (`0` HTTP errors, `190` credits).
  - **Pulse Ultra-2 + `/charts`:** `POST https://api.runpulse.com/parse` (`Pulse-Version: 2`, `model="ultra-2"`, `figures.describe=["all"]`) + `POST /charts` (`0` HTTP errors, `382` credits).
- **Fairness & zero-GT-leakage audit:** Every vendor table and native chart JSON response was parsed with a single deterministic post-processor ([`parser_adapters.py`](src/chart_eval_harness/of190/parser_adapters.py)) that resolves relative calendar/clock ticks strictly against the UTC origin printed inside each vendor's own response, supports dynamic JSON x/y keys (`date`, `timestamp`, `time_s`, `trading_day`, `quarter`, etc.), wide/transposed/tidy tables, HTML `colspan`/`rowspan` headers, European decimal commas, header scale factors, and right-axis `y2` hints — bringing **Reducto, LlamaParse, and Extend to `190/190` valid (`0` evaluation errors)**.
- **Key finding:** Reducto's iterative `Advanced Chart Agent` is the strongest of the four document parsers (`90.51%` ChartInfo, `74.43%` F1@5, `2.334%` NMAE), far ahead of sparse-table VLM parsers (`44.5%–47.4%` F1@5) and Pulse (`24.2%` F1@5). Yet **DeepChart still beats Reducto on every single axis**: **`+5.89 pp` ChartInfo**, **`+20.25 pp` F1@5**, **`3.4×` lower NMAE**, **`88×` faster (`2.49 s` vs `219.5 s`)**, and **`23.6×` cheaper (`$0.003` vs `$0.0709`)**, winning **133–9** head-to-head.

---

## 3. Scientific Styles `of190` — All 38 Frontier VLM & DeepChart Configurations (CC BY 4.0)

Full 38-configuration leaderboard lives in [`data/of190/leaderboard_38.json`](data/of190/leaderboard_38.json). Top configurations ranked by ChartInfo Task 6b (`metric6b.py`, `beta1=1`):

| Rank | Configuration | ChartInfo Mean | Median | Cont. F1 (h=5) | Cont. F1 (h=10) | Penalized NMAE | Mean Latency | Price / Image |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **DeepChart 9/Dec (`7978a05`)** | **96.40%** | 99.28% | 94.68% | 97.46% | 0.684% | **2.49 s** | **`$0.003`** *(COGS `$0.00039`)* |
| 2 | DeepChart 3/Dec | 96.29% | 99.07% | 94.22% | 97.36% | 0.620% | 3.45 s | *(COGS `$0.00047`)* |
| 3 | DeepChart 27/Nov | 95.75% | 98.37% | 89.67% | 93.29% | 4.318% | 6.06 s | *(COGS `$0.00288`)* |
| 4 | GPT 6.2 Astra (Max) | 95.69% | **99.38%** | **97.06%** | **98.99%** | **0.286%** | 333.09 s | `$0.793` |
| 5 | Claude Fable 5.2 (Low) | 95.60% | 98.88% | 89.73% | 95.47% | 0.562% | 13.16 s | `$0.090` |
| 6 | GPT 6.2 Sol (Max) | 95.41% | 99.37% | 97.00% | 98.89% | 0.337% | 207.63 s | `$0.190` |
| 7 | Claude Fable 5.2 (Medium) | 95.15% | 98.88% | 89.55% | 95.29% | 0.555% | 14.75 s | `$0.099` |
| 8 | Gemini 4 Neon (Max) | 94.99% | 98.56% | 88.43% | 95.22% | 0.544% | 613.22 s | `$1.246` |
| 9 | GPT 6.2 Astra (Medium) | 94.65% | 99.16% | 93.70% | 97.26% | 0.618% | 35.91 s | `$0.134` |
| 10 | Claude Fable 5.2 (Max) | 94.31% | 99.20% | 93.12% | 96.61% | 1.412% | 446.38 s | `$2.011` |

---

## 4. Where DeepChart Loses (Honest Limitations)

1. **Chart types outside 2D line plots:** DeepChart does not target bar charts, pie charts, heatmaps, or full-page OCR/forms. If you need full-document text/table/form parsing on mixed PDFs, pair DeepChart with a general parser or use LlamaParse/Reducto/Extend.
2. **Dense `multi_line` & inline-labeled panels in ParseBench 2:** On `pure_line_121`, LlamaParse Agentic Plus beats DeepChart `7978a05` overall (`92.45` vs `88.23`), driven by multi-panel pages (`91.56` vs `82.75`) and inline-labeled lines (`line_lab`: `73.47`) — at ~8×–16× higher per-page cost and 2.5× higher median latency.
3. **Individual `of190` charts where document parsers beat DeepChart:** On `of190`, Reducto (`r-1` + Advanced Chart Agent) beat DeepChart on `9/190` charts (largest margin: `style--audit-reactive-transport-front--r015--a`, `95.5%` vs `84.5%`, and `style--mat-approx-01--r002--a`, `93.2%` vs `88.3%`), LlamaParse Agentic Plus v2 beat DeepChart on `10/190` charts (`style--mat-integral-01--r009--a`: `75.0%` vs `54.2%`), Extend 2.5 on `7/190` (`style--mat-approx-02--r003--a`: `88.9%` vs `82.3%`), and Pulse on `1/190` (`style--phy-frequency-02--r004--b`: `94.1%` vs `93.3%`). All per-chart predictions are committed in `data/of190/predictions/`.
4. **High-frequency chirp / ringdown oscillations on `of190`:** DeepChart's lowest 5 charts in `of190` are rapidly oscillating damped sinusoids (`style--02-chirp-ringdown--r005--b`: `50.2%`, `r012--b`: `51.5%`, `r015--b`: `61.8%`) and dense crossings (`style--phy-time-04--r010--a`: `64.5%`).
5. **Tight continuous F1@5 & NMAE ceiling vs `max`-effort frontier models:** `GPT 6.2 Astra max` (`97.06%` F1@5, `0.286%` NMAE) and `GPT 6.2 Sol max` (`97.00%` F1@5, `0.337%` NMAE) exceed DeepChart (`94.68%` F1@5, `0.684%` NMAE) on fine-grained error when latency (`208–333 s/image`) and cost (`$0.19–$0.79/image`) are unconstrained.

---

## 5. Live API Audit & External Parser Adapters

```bash
# Audit DeepChart live against https://api.cvil.ai (keyless works up to 20 charts/day; set DEEPCHART_API_KEY for more)
chart-eval run-live-of190 --limit 10 --out out/live_of190_sample.json
chart-eval run-live-pb2 --limit 5 --out out/live_pb2_sample.jsonl

# Run external document parsers on the exact same CC BY 4.0 `of190` PNGs (bring your own provider API key)
REDUCTO_API_KEY=... chart-eval run-parser-of190 --provider reducto --out out/reducto_of190.json
chart-eval reproduce-of190 --predictions out/reducto_of190.json
```

Supported parser adapters: `reducto`, `llamaparse`, `extend`, `pulse`, `graph2table` (see [`src/chart_eval_harness/of190/parser_adapters.py`](src/chart_eval_harness/of190/parser_adapters.py) for exact request payloads).
