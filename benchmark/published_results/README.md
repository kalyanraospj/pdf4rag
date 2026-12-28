# Published Raw Benchmark Evidence (200 Real-World PDFs — Upstage DP-Bench)

Every aggregate number cited in the documentation ([`pdf4rag.dev/benchmarks/`](https://pdf4rag.dev/benchmarks/)) comes from the committed raw evaluation files stored here:

| File | Scope | Rows / Tests | Engines |
| --- | --- | ---: | --- |
| [`opendataloader_official_eval.json`](opendataloader_official_eval.json) | Unmodified `opendataloader-bench/src/evaluator.py` across 200 PDFs (vs ML & CPU stacks) | 200 PDFs / 13 engines | `pdf4rag` (CPU), `opendataloader-hybrid`, `nutrient`, `docling`, `marker`, `unstructured-hires`, `edgeparse`, `opendataloader`, `mineru`, `pymupdf4llm`, `unstructured`, `markitdown`, `liteparse` |
| [`dp_bench_200pdfs_python.csv`](dp_bench_200pdfs_python.csv) | Upstage DP-Bench (MIT): Python (`pip`) vs. Python packages (200 real PDFs) | 2,600 rows | `pdf4rag` (PyO3 `w=4`/`w=1` & CLI), `pdf-inspector`, `PyMuPDF4LLM`, `pdfplumber`, `PyMuPDF`, `pdfminer.six`, `pypdf`, `pdftext`, `pypdfium2` |
| [`dp_bench_200pdfs_rust.csv`](dp_bench_200pdfs_rust.csv) | Upstage DP-Bench (MIT): Native Rust (`--release`) binaries (200 real PDFs) | 1,600 rows | `pdf4rag` (`-w 4`/`-w 1`, `--plain`/full), `pdf-inspector`, `pdf_oxide`, `pdf-extract`, `lopdf` |
| [`olmocr_bench_results.md`](olmocr_bench_results.md) / [`.json`](olmocr_bench_results.json) | Ai2 `olmOCR-bench` (ODC-BY-1.0): 120 real PDFs, 597 binary unit-test predicates | 597 tests | `pdf4rag` (PyO3 `w=1`), `PyMuPDF4LLM`, `pdf-inspector`, `pdfplumber` |

> **Provenance note:** `pdf4rag` rows in `dp_bench_200pdfs_python.csv`, `dp_bench_200pdfs_rust.csv`, and `olmocr_bench_results.*` were refreshed on `2026-12-28` on Apple Silicon ARM64 (10 CPUs, Python `3.12.13`, 2 measured runs + 1 warmup per `(engine, doc)`, `--no-llm`) against the pinned competitor baselines. `opendataloader_official_eval.json` was recorded on `2026-12-25` using the unmodified upstream evaluator against upstream published leaderboard baselines.

## Reproduce Everything Yourself

1. **Instant verification (0 downloads, 10 committed MIT DP-Bench PDFs):**
   ```bash
   python benchmark/verify_public_sample.py --compare
   ```
2. **Full 200-PDF reproduction:**
   ```bash
   ./benchmark/setup_env.sh
   benchmark/.venv-bench/bin/python benchmark/fetch_public_corpus.py --dataset opendataloader --limit 0
   benchmark/.venv-bench/bin/python benchmark/runner.py --tier b --runs 2 --warmup 1 --timeout 60
   ```
