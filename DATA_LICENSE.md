# Dataset License — Scientific Styles `of190` (CC BY 4.0)

The **Scientific Styles `of190`** benchmark dataset located in `data/of190/`
(comprising 190 raster PNG chart images in `data/of190/images/`, their calibrated
ground-truth curve geometries in `data/of190/ground_truth/`, `data/of190/manifest.json`,
and DeepChart's published predictions in `data/of190/predictions/`) is licensed under
the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.

Full license text: https://creativecommons.org/licenses/by/4.0/legalcode

## Attribution

If you use `of190` or this evaluation harness in benchmarks, papers, or blog posts, please cite:

> Cambridge Visual Intelligence Labs (CVIL), *DeepChart Evaluation Harness & Scientific Styles `of190` Benchmark*, December 2026. https://cvil.ai/benchmarks · https://github.com/cvil-ai/chart-eval-harness

## Third-Party Assets Not Redistributed

ParseBench 2 PDFs, ground-truth `charts.jsonl`, and upstream scorer files (`chart_next.py`, `table_parsing.py`, `utils.py`) belong to **LlamaIndex (`run-llama/ParseBench` and `llamaindex/ParseBench-2`)** and are **not redistributed** in this repository. They are fetched on demand at pinned Git/Hugging Face revisions with SHA-256 verification when running `chart-eval reproduce-pb2`.
