# Design: LLM Chart-to-Table, Hybrid Table-to-Table Repair & RAG-Optimized Summarization Prompt

- **Status**: Approved (Brainstorming Complete)
- **Date**: 2026-12-28
- **Project**: `pdf4rag`
- **Architecture**: Option 1 — Worker-Integrated Vision Job Pipeline with Markdown-First Prompts & Deterministic Rust GFM Validator

---

## 1. Understanding Summary

- **What is being built**: Three coordinated Vision-LLM capabilities inside `pdf4rag`:
  1. **Unified Chart-to-Table + RAG-Optimized Figure Summarization**: A single Vision LLM call per cropped figure that classifies the visual, extracts a clean flat GFM Markdown data table whenever the visual is a chart, graph, or plot, and produces a heading-free, retrieval-dense factual summary grounded with nearby page heading and caption context.
  2. **Hybrid Table-to-Table Repair (`off` / `auto` / `all`)**: Crops detected tables to PNG bytes in memory and passes the image alongside the locally extracted table (plus nearby heading/caption context) to the Vision LLM to produce a cleaner, RAG-ready flat GFM Markdown table (flattening merged headers and repeating spanned row labels), updating `markdown`, `block.text`, and `TableBlockData`.
  3. **In-Memory & Multi-Surface Support**: Full parity across the Rust crate (`ParseOptions`), CLI flags, worker subprocesses (`--worker`, `--worker-persistent`, `--worker-batch`), and PyO3 Python bindings (`parse`, `parse_bytes`, `parse_batch`, `_pdf4rag.pyi`), with in-memory PNG cropping so `--format json` and `parse_bytes` (`write_files=false`) support LLM figure/chart and table workflows without writing PNGs to disk.
- **Why it exists**: Data plotted in charts is lost to text-only RAG search, complex PDF tables (multi-level `colspan`/`rowspan` headers, borderless grids, ragged columns) degrade embedding and LLM reasoning quality, and the current `RAG_PROMPT` in `src/summarizer.rs` emits `### 1./2./3.` headings and high-level narrative filler that pollute document outlines and underperform for dense + BM25 retrieval.
- **Who it is for**: Developers and AI/RAG engineers using `pdf4rag` via Rust, CLI, or Python to ingest real-world scientific, financial, regulatory, and technical PDFs containing charts and complex tables.
- **Key constraints**:
  - Offline determinism preserved: `--no-llm` / `PDF_NO_LLM=1` and runs without configured LLM credentials remain 100% local, zero-network, zero-ML, and zero-overhead.
  - Zero `unsafe` Rust (`unsafe_code = "deny"`) and zero new heavy ML/vision runtime dependencies; reuses the OpenAI-compatible Chat Completions client in `src/llm.rs`.
  - Full backwards compatibility for `ParseOptions::default()`, existing CLI flags, and existing Python positional/keyword signatures.
- **Explicit non-goals**:
  - Bundling or auto-downloading local ML OCR/chart models (e.g., DePlot, PaddleOCR, Docling).
  - Standalone non-PDF image/table conversion utilities outside the PDF parse pipeline.
  - Adding new MCP tool schemas or rewriting third-party agent framework wrappers (`langchain.py`, `llamaindex.py`, etc.) beyond inheriting safe defaults.

---

## 2. Assumptions & Non-Functional Requirements

### Assumptions

1. **Unified single-call figure pipeline**: Figure classification, optional chart-to-table extraction, and RAG summarization execute in a single Vision LLM request per unique figure crop (never two calls per figure).
2. **Flat RAG-friendly GFM Markdown tables**: Both `chart-to-table` and `table-to-table` default to flat GitHub-Flavored Markdown tables, flattening merged/multi-level headers into explicit compound names (e.g., `2024 - Q1`) and repeating `rowspan` group labels on covered rows so every row is self-contained for RAG chunking.
3. **In-memory table crops**: Cropped table PNGs for `table-to-table` are kept strictly in memory and are never saved into `extracted_assets/`, keeping the assets directory dedicated to figures.
4. **In-memory figure crops when `write_files=false`**: When `write_files=false` and an LLM is configured with `image_summary=true`, figures are cropped to in-memory PNG bytes and sent to the LLM, emitting their RAG summary / chart table directly without broken `extracted_assets/...` file links. When no LLM is configured and `write_files=false`, existing placeholder behavior is unchanged and zero page renders occur.
5. **Scanned-page OCR fallback integration**: Figures cropped during `call_vision_fallback` (`src/llm.rs`) automatically route through the upgraded RAG + `chart_to_table` summarizer; pages routed to scanned-page OCR skip pending local `table_repair` jobs so paid calls are not wasted on discarded local output.
6. **`--plain` mode interaction**: `--plain` continues skipping figure rendering and placeholders as today; if an LLM is explicitly configured (without `--no-llm`), `table_repair` still applies to detected tables.

### Non-Functional Requirements

- **Performance**: Reuse a single lazy PDFium page bitmap per page across both figures and tables slated for repair (clipping tightly to the union of needed bounding boxes). Share the existing bounded `llm_concurrency` worker thread pool (default `8`) and `fanout` in-flight deduplication. Zero overhead when `--no-llm` or no LLM is configured.
- **Scale**: Bounded memory on 1,000+ page documents and `parse_batch` via existing `sync_channel` backpressure, `MAX_PAGE_RENDER_PIXELS` (16 MP) bitmap cap, 12 KB `<local_extraction>` prompt cap, 400-char nearby context cap, and content-addressed disk caching.
- **Security & Privacy**: Zero outbound network calls unless `base_url`, `api_key`, and `model` all resolve and `PDF_NO_LLM` is unset. All error paths flow through `redact` and `scrub_key` so credentials never leak into logs or Markdown comments. Nearby page context is length-capped to avoid sending unrelated page content.
- **Reliability & Graceful Degradation**: `table-to-table` can only improve, never degrade, local extraction—on any network/API error, timeout, refusal, invalid GFM output, or severe content truncation (`> 75%` non-whitespace char loss), the original local table (`local_markdown` + local `TableBlockData`) is restored verbatim. Transient `429`/`5xx`/transport failures reuse the existing retry backoff and deadline in `src/llm.rs`.
- **Maintenance & Testing**: Prompt text is hashed directly into cache keys (no drift-prone manual version bumping), zero new crates, full CLI/Rust/Python parity, and 100% deterministic offline Rust + Python test coverage (including loopback mock-HTTP tests).

---

## 3. Decision Log

| ID | Decision | Alternatives Considered | Rationale |
| --- | --- | --- | --- |
| D1 | Worker-integrated Vision pipeline with Markdown-first prompts + deterministic Rust GFM parser | Strict JSON-schema Vision responses (`response_format: json_object`); post-stitch orchestrator pass | Works reliably across all OpenAI-compatible VLMs (OpenAI, Gemini, Ollama, vLLM, LiteLLM) without JSON-mode rejections/escaping failures, overlaps PDFium + network I/O, and avoids double page rendering. |
| D2 | Add `table_repair` (`off` / `auto` / `all`, default `auto`) + `chart_to_table` (`bool`, default `true`) | Single boolean toggle; always-on without opt-out | Delivers zero-config smart defaults when an LLM is configured while allowing cost-sensitive users to opt out or force `all`. |
| D3 | Encode crops to PNG bytes in memory once; never persist table crops to `extracted_assets/` | Write temp PNGs for tables; skip figures when `write_files=false` | Keeps `extracted_assets/` clean, eliminates double encode/disk read, and enables LLM workflows in `parse_bytes()` and `--format json`. |
| D4 | Cap nearby heading + caption grounding context at `400` chars | Send full page text; send no context | Resolves acronyms, units, and chart/table titles without token bloat, privacy leakage, or busting cache keys on unrelated prose changes. |
| D5 | Heading-free bold-label RAG prompt format + `parse_gfm_table` validation gate | Keep `### 1./2./3.` headings; trust raw LLM Markdown unvalidated | Eliminates outline/header-splitter pollution and guarantees structurally valid `TableBlockData` before replacing local tables. |
| D6 | Drop legacy bytes-only cache fallback for new prompt namespaces (`figure_v2`, `figure_v2_no_table`, `table_repair_v1`) | Migrate legacy bytes-only `.md` cache files forward | Prevents silently serving stale 3-section summaries (missing chart tables and new RAG structure) after upgrading. |
| D7 | Strict fallback to original local table on LLM error, invalid GFM, or `> 75%` content loss | Emit error comment in place of table; accept any non-empty LLM reply | Preserves `pdf4rag`'s local extraction reliability; LLM table repair is strictly additive. |

---

## 4. Final Design

### 4.1 Architecture & Public API Surface

Add `TableRepairMode` in `src/parser.rs` (re-exported from `src/lib.rs`):

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TableRepairMode {
    /// Never send tables to the LLM (100% local extraction).
    Off,
    /// When an LLM is configured, repair complex or low-confidence tables only.
    #[default]
    Auto,
    /// When an LLM is configured, repair every detected table.
    All,
}
```

Implement `FromStr` (`"off"`, `"auto"`, `"all"`, case-insensitive) and `as_str()` for CLI/Python/worker IPC parity.

Extend `ParseOptions` (`src/parser.rs`, backwards-compatible via `Default`):
- `pub table_repair: TableRepairMode` (default `TableRepairMode::Auto`)
- `pub chart_to_table: bool` (default `true`)

Extend metrics (`PageResult`, `Metrics`, and Python `ParseResult`):
- `pub tables_repaired: usize` — count of tables successfully replaced with a validated LLM repair.
- `summary_cache_hits` / `summary_cache_misses` (rolled up to `Metrics.cache_hits` / `Metrics.cache_misses`) account for both figure/chart and table-repair vision cache lookups.

**Surface Parity:**
- **CLI (`src/main.rs`)**:
  - `--table-repair <off|auto|all>` (default `auto`; `--no-llm` forces `off`).
  - `--no-chart-to-table` (sets `chart_to_table: false`).
  - Forward `--table-repair <mode>` and optional `--no-chart-to-table` to `--worker`, `--worker-persistent`, and `--worker-batch` children in `src/parser.rs`.
- **Python (`src/python.rs`, `python/pdf4rag/_pdf4rag.pyi`)**:
  - Add `table_repair: str = "auto"` and `chart_to_table: bool = True` keyword arguments to `parse()`, `parse_bytes()`, and `parse_batch()`.
  - Invalid `table_repair` strings raise `ValueError`.
  - Expose read-only `ParseResult.tables_repaired: int` (and include in `to_json()` metrics export).

---

### 4.2 Single-Render Cropping, Auto-Trigger Heuristic & Data Flow

```text
PdfPage ─► parse_page_local()
             ├─ Detect tables & figures, assemble reading order
             ├─ Select complex tables via should_repair_table(mode, spanned)
             ├─ Compute union clip rect across needed figures + selected tables
             ├─ Lazily render page_bitmap ONCE (at most one PDFium rasterization)
             ├─ Extract nearby context (<= 400 chars: active heading + adjacent caption)
             ├─ Figures ─► in-memory PNG bytes (+ write file iff write_files=true)
             │             ─► PendingSummary { token, image_bytes, context, chart_to_table }
             └─ Tables  ─► in-memory PNG bytes (padded 5pt, never written to disk)
                           ─► PendingTableRepair { token, block_idx, image_bytes,
                                                   local_markdown, local_table, context }
                                 │
                                 ▼
              Bounded sync_channel<Job> + llm_concurrency pool + fanout dedup
              ├─ Job::Figure      ─► summarizer::summarize_figure_cached(...)
              ├─ Job::TableRepair ─► summarizer::repair_table_cached(...)
              └─ Job::Fallback    ─► llm::call_vision_fallback(..., chart_to_table)
                                 │
                                 ▼
              Draft::finalize()
              ├─ Fill figure tokens (record summary_spans, attach optional chart block.table)
              └─ Validate & fill table tokens:
                   valid GFM & non-truncated ─► update markdown, block.text, block.table, tables_repaired += 1
                   invalid / error           ─► restore local_markdown & local TableBlockData verbatim
```

**1. `should_repair_table(mode, spanned)` (`src/page.rs`):**
- `Off` → `false`
- `All` → `true`
- `Auto` → `true` when any of the following hold:
  - `spanned.has_spans` (`colspan > 1` or `rowspan > 1`, where local output degrades to HTML `<table>`), OR
  - High sparsity: `num_rows >= 3 && num_cols >= 3` and empty slots cover `>= 40%` of `num_rows * num_cols`, OR
  - Fragmented columns: `num_cols >= 3` and `>= 35%` of non-empty cells have `<= 2` characters (a strong signal of split-glyph or mis-aligned borderless columns), OR
  - Dense embedded newlines: `>= 40%` of non-empty cells contain internal newlines (`\n`) in a `>= 2×2` grid (indicating merged/collapsed visual rows).

**2. `extract_nearby_context` (`src/page.rs`):**
- During the reading-order walk of `assembled` items, track `last_heading: Option<String>`.
- For each figure or selected table at index `i`, inspect the immediately preceding (`i - 1`) and following (`i + 1`) text items for a caption/short label (`<= 300` chars, prioritizing strings starting with `Figure`, `Fig.`, `Chart`, `Graph`, `Plot`, `Table`, `Exhibit`, `Panel`, case-insensitive).
- Format concisely (e.g., `Section: <heading>\nCaption: <caption>`) and truncate cleanly at a UTF-8 boundary to `<= 400` chars.

**3. Single-render clip union (`src/page.rs`):**
- Extend `figure_clip` into `render_clip(&clip_bboxes, page_width, page_height, scale)` covering both:
  - active figure bboxes (when `!plain` and (`write_files` or (`llm_enabled && image_summary`))), and
  - selected table bboxes (padded by `5.0` pt, clamped to page bounds, when `llm_enabled && table_repair != Off`).
- Each crop encodes to PNG bytes once via `image::codecs::png::PngEncoder`. When `write_files == true` for a figure, those exact bytes are written to `assets_dir/page_{n}_img_{i}.png` (no second encode or re-read). When `write_files == false` and `llm_enabled && image_summary`, the figure emits `\x00SUMMARY_{page}_{i}\x00` directly without a broken image link.

---

### 4.3 RAG Prompts, GFM Validator & Content-Addressed Caching

#### A. Unified RAG Figure + Chart-to-Table Prompt (`src/summarizer.rs`)

Temperature: `0.1`, `response_json = false`.

Core instructions:
- Role: multimodal document extraction assistant producing compact, retrieval-optimized Markdown for text-based RAG (vector + BM25).
- **Formatting constraints**:
  - Do **not** use Markdown headings (`#`, `##`, `###`).
  - Do **not** include conversational filler ("Here is the summary", "This image shows...").
  - Write self-contained factual statements using explicit entity names, metrics, units, time periods, and series labels (never dangling pronouns like "it" or "the chart").
- **Optional `<context>` block** (injected only when non-empty): nearby section heading and caption used to disambiguate titles, acronyms, and units without overriding visual evidence.
- **Chart-to-Table section** (included when `chart_to_table == true`):
  - If the image is a data chart, graph, plot, heatmap, or visual table: emit a clean, flat GFM Markdown table capturing the plotted series and values, with units in headers. Transcribe exact printed data labels when visible; prefix visually estimated axis values with `~` (e.g. `~42.5`). Never fabricate unshown categories or series.
  - If the image is a diagram, flowchart, photo, schematic, or screenshot: omit the table completely and describe components, directional flow, states, and exact key labels.
- **Required compact structure**:
  ```markdown
  **Visual:** <type> — <concise topic/title>
  **Summary:** <1–2 dense, self-contained sentences with the primary finding, trend, or relationship>

  <GFM Markdown data table ONLY if the visual is a chart/graph/plot>

  **Key Facts:**
  - <exact metrics, extrema, comparisons, thresholds, statistical markers (p, HR, CI, n), or critical labels/acronyms>
  - ...

  **Search Terms:** <5–8 comma-separated high-signal domain terms, acronyms, entities, and synonyms>
  ```

#### B. Hybrid Table-to-Table Repair Prompt (`src/summarizer.rs`)

Temperature: `0.1`, `response_json = false`.

Inputs:
- Table crop PNG image (layout ground truth).
- `<local_extraction>` containing the locally extracted Markdown or HTML `<table>`, safely truncated at `<= 12_000` bytes on a UTF-8 boundary (anchor for exact spelling, numbers, symbols, and footnotes).
- Optional `<context>` (active heading + table caption, `<= 400` chars).

Instructions:
- Reconstruct the table as **one single, valid, flat GitHub-Flavored Markdown table** optimized for RAG retrieval.
- Output **only** the Markdown table—no prose, no explanations, no headings, and no wrapping code fences.
- Flatten multi-level / `colspan` headers into explicit compound column headers (e.g., `2024 - Q1`, `Drug A (n=120)`).
- Repeat `rowspan` / grouped row labels down every covered row so each row is completely self-contained.
- Preserve exact numbers, units, signs, percentages, symbols, and footnote markers from the image + local extraction; leave genuinely empty cells blank and escape literal pipes as `\|`.

#### C. Deterministic Rust GFM Parser (`src/markdown.rs`)

Add `parse_gfm_table(raw: &str) -> Option<crate::tables::SpannedTable>`:
1. Strip optional leading/trailing fenced code blocks (```` ```markdown ... ``` ```` or ```` ``` ... ``` ````).
2. Scan lines for the first valid pipe-table run:
   - Header line containing `|`.
   - Immediately followed by a valid GFM separator line (`| --- | :---: | ---: |`, all cells matching `^:?-{3,}:?$`) with matching column count (`>= 2` columns, or `>= 1` column when explicitly piped on both ends).
   - Followed by `>= 1` non-empty data row lines until blank line or non-pipe line.
3. Split cells respecting escaped `\|` (unescaping `\|` → `|` in cell text), normalize ragged rows by padding/truncating to header column count, and drop all-empty trailing rows.
4. Return a flat `SpannedTable` (`has_spans: false`, `rowspan: 1`, `colspan: 1` for every cell, populated `grid_text`), from which canonical aligned Markdown (`table_to_markdown`) and HTML (`table_to_html`) are generated consistently.

Usage:
- **Table-to-table**: validates the LLM output; builds canonical aligned Markdown, updated `DocumentBlock.text` (`spanned_plain_text`), and updated `TableBlockData`.
- **Chart-to-table**: scans the returned figure Markdown for an embedded GFM table via `parse_gfm_table`; when found, attaches `TableBlockData` to the `"figure"` `DocumentBlock.table` field while keeping `block.kind == "figure"`.

#### D. Content-Addressed Cache (`src/summarizer.rs`)

Generalize `cache_key` with a task-tagged helper:

```rust
pub fn cache_key_for(
    task_tag: &str,
    image_bytes: &[u8],
    model: &str,
    prompt_and_inputs: &str,
) -> String
```

- Hashes `task_tag || 0x00 || image_bytes || 0x00 || model || 0x00 || prompt_and_inputs` with SHA-256.
- Namespaces:
  - `"figure_v2"` (unified RAG prompt with chart-to-table)
  - `"figure_v2_no_table"` (RAG prompt with `--no-chart-to-table`)
  - `"table_repair_v1"` (hybrid table-to-table prompt, where `prompt_and_inputs` includes the prompt template, `context`, and `<local_extraction>`)
- **No legacy bytes-only fallback**: new namespaces use `cached_summary(key)` directly (without falling back to `legacy_cache_key(image_bytes)`), preventing old 3-section summaries from masking new chart-to-table / RAG outputs. Atomic `tmp` + `rename` writes remain unchanged.

---

### 4.4 Error Handling, Edge Cases & Risks

#### Error Handling & Fallback Guarantees
- **Table-to-table rejection conditions**:
  1. HTTP/API/transport error, timeout, refusal, or worker failure.
  2. `parse_gfm_table` returns `None` or fewer than 2 total rows (header + 1 data row).
  3. **Truncation guard**: when the original local table has `>= 40` non-whitespace characters and the repaired table's non-whitespace character count is `< 25%` of the original (`> 75%` content loss), reject as truncated/hallucinated.
  - On any rejection: log a redacted warning to `stderr` (`[!] table repair fallback on page N: ...`) and restore `local_markdown` + original `TableBlockData` verbatim.
- **Figure/chart errors**: Retain existing non-fatal HTML comment (`<!-- Image summarization failed: <redacted> -->`).
- **Heading normalization protection**: `fill_tokens_with_spans` records byte spans for all substituted figure summaries **and** repaired tables so `normalize_document_headings` never mutates LLM-generated lines even if a model disobeys the no-heading rule.

#### Edge Cases
- **Scanned-page OCR fallback**: When `is_scanned_candidate(&local)` is true, pending local `table_repair` jobs on that page are skipped alongside figure summaries; `call_vision_fallback` passes `chart_to_table` into the updated figure summarizer for any figures cropped from the scanned page.
- **Bar-chart grids vs. tables**: `is_bar_chart_grid` in `src/page.rs` continues vetoing numeric chart grids from table detection so they remain figures and flow into `chart-to-table`.
- **Duplicate assets across pages**: `fanout` dedup by cache key ensures identical repeated figures or tables incur a single LLM request per worker slice.
- **Chunking compatibility**: Repaired tables become flat GFM Markdown, working cleanly with both `keep_tables_atomic = true` and `keep_tables_atomic = false` row-splitting in `src/chunking.rs`. Figures retain `kind == "figure"` and atomic chunking behavior while exposing optional `table` data in JSON/blocks.

#### Key Risks & Mitigations
| Risk | Mitigation |
| --- | --- |
| Hallucinated or estimated chart values treated as exact measurements | Prompt explicitly mandates `~` prefix for axis-estimated values and forbids inventing unseen series; original cropped figure PNG remains linked when `write_files=true`. |
| LLM strips or truncates rows on very large tables | 12 KB `<local_extraction>` cap + `> 75%` content-loss truncation guard automatically falls back to exact local extraction. |
| Added API latency/cost for existing LLM users | `table_repair` defaults to `auto` (skipping clean simple tables), shares `llm_concurrency`, reuses single page render, deduplicates identical crops in-flight, and caches results on disk. |
| Provider variance across OpenAI, Gemini, Ollama, vLLM | Markdown-first prompts avoid `response_format: json_object` incompatibilities; `parse_gfm_table` tolerates optional code fences and minor formatting quirks. |

---

### 4.5 Testing Strategy

All automated tests run 100% offline with zero live network calls:

1. **Rust Unit Tests**:
   - `src/markdown.rs`: `parse_gfm_table` covering clean GFM tables, fenced outputs, escaped pipes `\|`, ragged rows, single-column/multi-column tables, empty cells, non-table prose rejection, malformed separator rejection, and `TableBlockData` conversion.
   - `src/page_tests.rs`: `should_repair_table` across `Off`/`Auto`/`All` (spanned tables, sparse grids, fragmented columns, embedded newlines, and clean tables that must NOT trigger in `Auto`); `extract_nearby_context` (heading + caption detection, 400-char UTF-8 cap); `render_clip` union across figures + tables.
   - `src/summarizer.rs`: prompt assembly with/without `context` and `chart_to_table`; cache key isolation across `task_tag`, `image_bytes`, `model`, `context`, and `local_extraction`; verification that legacy bytes-only cache files do NOT satisfy new namespace keys.
   - `src/main.rs` / `src/parser_tests.rs`: `TableRepairMode::from_str`, CLI parsing (`--table-repair`, `--no-chart-to-table`, `--no-llm` override), and worker command-line flag forwarding.
2. **Rust Loopback Mock-HTTP Integration Tests** (local `std::net::TcpListener`, matching existing `src/llm.rs` tests):
   - Unified figure analysis returning a chart GFM table + heading-free RAG summary populates `markdown`, `block.text`, and `block.table`.
   - Hybrid table-to-table repair replacing a spanned local HTML `<table>` with flat GFM Markdown updates `markdown`, `block.text`, `block.table`, and `metrics.tables_repaired`.
   - Graceful fallback to original local table on HTTP 500, non-table prose reply, and `> 75%` truncated table reply.
   - In-memory `parse_pdf_bytes` with `write_files = false` executes figure + table LLM calls cleanly without creating directories or files on disk.
3. **Python Binding Tests (`tests/test_python_api.py`)**:
   - Verify `table_repair` and `chart_to_table` kwargs on `parse()`, `parse_bytes()`, and `parse_batch()`.
   - Verify invalid `table_repair` raises `ValueError`.
   - Verify `result.tables_repaired` and `to_json()` metrics field.

---

### 4.6 Affected Files

- `src/markdown.rs` — add `parse_gfm_table()` + unit tests.
- `src/summarizer.rs` — upgrade RAG figure prompt with unified `chart_to_table` and optional context; add hybrid `table-to-table` prompt & cached repair function; generalize content-addressed cache keys (dropping legacy fallback for new namespaces).
- `src/llm.rs` — thread `chart_to_table` into `call_vision_fallback()` so scanned-page figures use the unified prompt.
- `src/page.rs` — extend `PageOptions`, `PendingSummary` (in-memory bytes + context), add `PendingTableRepair`, `should_repair_table()`, `extract_nearby_context()`, unified single-render clip union, and in-memory PNG cropping when `write_files == false`.
- `src/parser.rs` — add `TableRepairMode`, extend `ParseOptions` / `Metrics` / `Job` / `Done` / `Draft` / `finalize()`, forward worker flags (`--table-repair`, `--no-chart-to-table`), and apply truncation-guarded table fallback + `summary_spans` protection.
- `src/lib.rs` — re-export `TableRepairMode`.
- `src/main.rs` — add `--table-repair` and `--no-chart-to-table` CLI flags and wire through worker & orchestrator modes.
- `src/python.rs` & `python/pdf4rag/_pdf4rag.pyi` — expose `table_repair`, `chart_to_table`, and `ParseResult.tables_repaired` across `parse`, `parse_bytes`, and `parse_batch`.
- `tests/test_python_api.py` & Rust unit/mock-HTTP test suites (`src/page_tests.rs`, `src/parser_tests.rs`, `src/summarizer.rs`, `src/markdown.rs`).
