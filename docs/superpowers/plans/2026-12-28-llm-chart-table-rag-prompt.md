# LLM Chart-to-Table, Hybrid Table-to-Table Repair & RAG Summarization Prompt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add unified Vision-LLM chart-to-table extraction, hybrid Vision + local table-to-table repair (`off`/`auto`/`all`), and a heading-free RAG-optimized summarization prompt with in-memory cropping across Rust, CLI, worker subprocesses, and Python bindings.

**Architecture:** Extend `pdf4rag`'s existing per-worker PDFium producer / `llm_concurrency` thread-pool pipeline with Markdown-first Vision prompts, a deterministic Rust GFM table parser/validator (`src/markdown.rs`), single-render in-memory PNG cropping across figures and complex tables (`src/page.rs`), task-namespaced SHA-256 caching (`src/summarizer.rs`), and truncation-guarded fallback to local extraction (`src/parser.rs`).

**Tech Stack:** Rust 1.88+ (`pdfium-render`, `image`, `reqwest`, `serde`, `sha2`, `clap`, `pyo3`), Python 3.9+ (`pytest`, `maturin`).

**Spec:** [docs/designs/llm-chart-to-table-table-repair-rag-prompt.md](../../designs/llm-chart-to-table-table-repair-rag-prompt.md)

## Global Constraints

- `unsafe_code = "deny"` and `missing_docs = "warn"` (`Cargo.toml` — every new `pub` type, variant, field, and function MUST have doc comments).
- Clippy lints enabled in `Cargo.toml`: `manual_let_else`, `uninlined_format_args`, `cloned_instead_of_copied`, `redundant_closure_for_method_calls`, `map_unwrap_or`, `unnested_or_patterns`, `items_after_statements` — keep `cargo clippy --all-targets` warning-free.
- Zero new Cargo/Python dependencies and zero local ML weights; reuse `crate::llm::generate_content`.
- Offline determinism: `--no-llm` / `PDF_NO_LLM=1` and `llm: None` must perform zero network calls, zero extra page renders, and produce byte-identical local output.
- All error strings emitted to logs or Markdown must pass through `crate::llm::redact` / `scrub_key`.
- Backwards compatibility: `ParseOptions::default()`, existing CLI flags, and Python `parse`/`parse_bytes`/`parse_batch` signatures must not break existing callers (`write_files=False` without an LLM keeps the existing `not saved: write_files=false` figure placeholder).

## Review Focus

- Escaped pipes (`\|`) and GFM alignment colons (`:---:`, `---:`) inside LLM-returned Markdown tables must parse into intact cells without splitting on `\|` (pinned in Task 1).
- Multi-byte UTF-8 characters (CJK, accents, math symbols, emoji) crossing the `400`-char context cap or `12_000`-byte `<local_extraction>` cap must never panic on invalid byte-boundary slicing (pinned in Task 2 and Task 3).
- In-memory figure summaries (`write_files = false` with LLM enabled) omit the `![...](path)` image prefix, so `finalize()` must still populate `block.text` from the substituted summary (pinned in Task 4).
- Stray `#` heading lines emitted by a non-compliant VLM inside either a figure summary or a repaired table must be recorded in `summary_spans` so `normalize_document_headings` never rewrites them (pinned in Task 4).
- A dead/panicked LLM worker thread during an in-flight `Job::TableRepair` must never leave a raw `\x00TABLE_REPAIR_...\x00` NUL placeholder in Markdown; `finalize()` must restore `local_markdown` and local `TableBlockData` cleanly (pinned in Task 4).

---

### Task 1: Deterministic GFM Markdown Table Parser & `TableBlockData` Converter

**Files:**
- Modify: `src/markdown.rs` (append `parse_gfm_table` after `table_to_markdown_or_html`, plus unit tests in `#[cfg(test)] mod tests`)
- Modify: `src/page.rs` (make `spanned_plain_text` and `make_table_block` `pub(crate)` or expose `table_block_data_from_spanned` in `src/page.rs` — define `TableBlockData::from_spanned` in `src/page.rs` in Task 3, while Task 1 owns `parse_gfm_table`)

**Interfaces:**
- Consumes: `crate::tables::{SpannedCell, SpannedTable}`, `table_to_markdown`, `table_to_html`
- Produces: `pub fn parse_gfm_table(raw: &str) -> Option<crate::tables::SpannedTable>` in `src/markdown.rs`

- [ ] **Step 1: Write failing unit tests for `parse_gfm_table` in `src/markdown.rs`**

Add tests in `src/markdown.rs` (`mod tests`) covering:
```rust
#[test]
fn parse_gfm_table_parses_clean_and_fenced_tables() {
    let raw = "```markdown\n| Metric | 2024 - Q1 | 2024 - Q2 |\n| :--- | :---: | ---: |\n| Revenue ($M) | 12.5 | 15.0 |\n| Margin (%) | 40% | 42% |\n```";
    let t = parse_gfm_table(raw).expect("valid fenced GFM table");
    assert_eq!((t.num_rows, t.num_cols), (3, 3));
    assert!(!t.has_spans);
    assert_eq!(t.grid_text[0][1].as_deref(), Some("2024 - Q1"));
    assert_eq!(t.grid_text[1][0].as_deref(), Some("Revenue ($M)"));
    assert_eq!(t.grid_text[2][2].as_deref(), Some("42%"));
}

#[test]
fn parse_gfm_table_preserves_escaped_pipes_and_normalizes_ragged_rows() {
    let raw = "| Key | Expression |\n| --- | --- |\n| A \\| B | x \\| y |\n| OnlyOne |\n";
    let t = parse_gfm_table(raw).expect("valid escaped pipe table");
    assert_eq!((t.num_rows, t.num_cols), (3, 2));
    assert_eq!(t.grid_text[1][0].as_deref(), Some("A | B"));
    assert_eq!(t.grid_text[1][1].as_deref(), Some("x | y"));
    assert_eq!(t.grid_text[2][0].as_deref(), Some("OnlyOne"));
    assert_eq!(t.grid_text[2][1], None);
}

#[test]
fn parse_gfm_table_extracts_embedded_chart_table_from_prose() {
    let raw = "**Visual:** Bar Chart — Sales\n**Summary:** Sales rose.\n\n| Year | Sales ($M) |\n| --- | ---: |\n| 2023 | 10 |\n| 2024 | ~14 |\n\n**Search Terms:** sales, revenue";
    let t = parse_gfm_table(raw).expect("embedded chart table");
    assert_eq!((t.num_rows, t.num_cols), (3, 2));
    assert_eq!(t.grid_text[2][1].as_deref(), Some("~14"));
}

#[test]
fn parse_gfm_table_rejects_prose_and_header_only_tables() {
    for bad in [
        "No table here at all.",
        "| A | B |\n| --- | --- |\n",
        "| A | B |\n| not a sep | --- |\n| 1 | 2 |",
        "| A | B |\n| --- |\n| 1 | 2 |",
    ] {
        assert!(parse_gfm_table(bad).is_none(), "must reject: {bad:?}");
    }
}
```

- [ ] **Step 2: Run unit tests to verify they fail**

Run: `cargo test --lib markdown::tests::parse_gfm_table`
Expected: FAIL with `cannot find function parse_gfm_table in this scope`.

- [ ] **Step 3: Implement `parse_gfm_table(raw: &str) -> Option<crate::tables::SpannedTable>` in `src/markdown.rs`**

Implement cleanly with helper functions:
- Strip optional fenced wrapper lines (` ``` ` / ` ```markdown `) while scanning line-by-line (so embedded tables inside multi-paragraph figure summaries also parse).
- Split pipe-delimited row respecting `\|` escapes (track backslash escape state; unescape `\|` → `|`, trim whitespace).
- Validate GFM separator cell (`^:?-{3,}:?$` — optional leading/trailing `:` around `>= 3` hyphens) matching header column count (`>= 2` cols, or `>= 1` col if row starts and ends with `|`).
- Collect subsequent pipe rows until a blank/non-pipe/fence line, padding short rows with empty cells and truncating extra trailing empty splits; drop completely empty rows.
- Require `>= 2` total rows (header + at least 1 data row) and at least one non-empty data cell; populate `SpannedTable` (`has_spans: false`, `rowspan: 1`, `colspan: 1`, `grid_text` with `None` for empty cells and `Some(text)` for non-empty cells).

- [ ] **Step 4: Run tests to verify pass and zero clippy warnings**

Run: `cargo test --lib markdown::tests && cargo clippy --lib -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/markdown.rs
git commit -m "feat(markdown): add deterministic GFM table parser and validator"
```

---

### Task 2: RAG Figure+Chart Prompt, Hybrid Table-to-Table Prompt, Caching & Scanned Fallback Threading

**Files:**
- Modify: `src/summarizer.rs`
- Modify: `src/llm.rs:600-725` (thread `chart_to_table: bool` through `call_vision_fallback`)

**Interfaces:**
- Consumes: `crate::llm::generate_content`, `crate::llm::LlmConfig`, `crate::markdown::parse_gfm_table`, `crate::markdown::table_to_markdown`
- Produces:
  - `pub const MAX_LOCAL_TABLE_PROMPT_BYTES: usize = 12_000;` in `src/summarizer.rs`
  - `pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str` in `src/summarizer.rs`
  - `pub fn build_figure_prompt(context: Option<&str>, chart_to_table: bool) -> String` in `src/summarizer.rs`
  - `pub fn build_table_repair_prompt(local_table: &str, context: Option<&str>) -> String` in `src/summarizer.rs`
  - `pub fn cache_key_for(task_tag: &str, image_bytes: &[u8], model: &str, prompt_and_inputs: &str) -> String` in `src/summarizer.rs`
  - `pub fn validate_repaired_table(raw_reply: &str, local_table_text: &str) -> Result<(crate::tables::SpannedTable, String), String>` in `src/summarizer.rs`
  - `pub(crate) fn summarize_figure_bytes_cached(key: &str, image_bytes: &[u8], mime_type: &str, context: Option<&str>, chart_to_table: bool, llm: &LlmConfig) -> Result<(String, bool)>` in `src/summarizer.rs`
  - `pub(crate) fn summarize_image_cached_with(image_path: &Path, context: Option<&str>, chart_to_table: bool, llm: &LlmConfig) -> Result<(String, bool)>` in `src/summarizer.rs`
  - `pub(crate) fn repair_table_bytes_cached(key: &str, image_bytes: &[u8], local_table: &str, context: Option<&str>, llm: &LlmConfig) -> Result<(String, bool)>` in `src/summarizer.rs`
  - Updated `call_vision_fallback(..., image_summary: bool, chart_to_table: bool, crop_and_save: F)` in `src/llm.rs` (temporarily update its single call site in `src/parser.rs` with `chart_to_table: true` so the crate compiles cleanly; Task 4 wires `opts.chart_to_table`).

- [ ] **Step 1: Write failing unit tests in `src/summarizer.rs`**

Add unit tests in `src/summarizer.rs` (`mod tests`):
```rust
#[test]
fn figure_prompt_is_heading_free_and_toggles_chart_to_table() {
    let with_table = build_figure_prompt(Some("Section: Results\nCaption: Fig 1"), true);
    assert!(!with_table.contains("### 1."), "old numbered headings removed");
    assert!(with_table.contains("**Visual:**"));
    assert!(with_table.contains("**Summary:**"));
    assert!(with_table.contains("**Search Terms:**"));
    assert!(with_table.contains("Section: Results"));
    assert!(with_table.contains("GFM Markdown table") || with_table.contains("Markdown table"));
    assert!(with_table.contains('~'));

    let no_table = build_figure_prompt(None, false);
    assert!(!no_table.contains("<context>"));
    assert!(!no_table.contains("prefix visually estimated"));
}

#[test]
fn table_repair_prompt_truncates_multibyte_local_table_safely() {
    let huge = "€".repeat(5_000); // 15,000 bytes, 3 bytes per char
    let prompt = build_table_repair_prompt(&huge, Some("Caption: Table 2"));
    assert!(prompt.contains("Caption: Table 2"));
    assert!(prompt.contains("<local_extraction>"));
    assert!(truncate_utf8_bytes(&huge, MAX_LOCAL_TABLE_PROMPT_BYTES).len() <= MAX_LOCAL_TABLE_PROMPT_BYTES);
}

#[test]
fn cache_key_for_isolates_task_context_and_drops_legacy_hit() {
    let k_fig = cache_key_for("figure_v2", b"img", "m1", "p1");
    let k_no_tbl = cache_key_for("figure_v2_no_table", b"img", "m1", "p1");
    let k_ctx = cache_key_for("figure_v2", b"img", "m1", "p1+ctx");
    let k_tbl = cache_key_for("table_repair_v1", b"img", "m1", "p1");
    assert_eq!(k_fig.len(), 64);
    assert_ne!(k_fig, k_no_tbl);
    assert_ne!(k_fig, k_ctx);
    assert_ne!(k_fig, k_tbl);

    let dir = std::env::temp_dir().join(format!("gs_sum_noleg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let legacy = hex(&Sha256::digest(b"img"));
    std::fs::write(dir.join(format!("{legacy}.md")), "### 1. Old Summary").expect("write legacy");
    assert_eq!(cached_summary_in(&dir, &k_fig), None, "must not fall back to legacy bytes-only key");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn validate_repaired_table_accepts_valid_and_rejects_truncated_or_non_table() {
    let local = "| Item | 2023 | 2024 |\n| --- | --- | --- |\n| Alpha Revenue | 100.0 | 125.0 |\n| Beta Operating Cost | 40.0 | 45.0 |";
    let good = "| Item | 2023 | 2024 |\n| --- | --- | --- |\n| Alpha Revenue | 100.0 | 125.0 |\n| Beta Operating Cost | 40.0 | 45.0 |";
    let (spanned, md) = validate_repaired_table(good, local).expect("valid repair");
    assert_eq!((spanned.num_rows, spanned.num_cols), (3, 3));
    assert!(md.contains("Alpha Revenue"));

    assert!(validate_repaired_table("Here is a description without pipes.", local).is_err());
    let truncated = "| A | B |\n| --- | --- |\n| 1 | 2 |";
    assert!(validate_repaired_table(truncated, local).is_err(), ">75% char loss must be rejected");
}
```

- [ ] **Step 2: Run unit tests to verify they fail**

Run: `cargo test --lib summarizer::tests`
Expected: FAIL with missing functions (`build_figure_prompt`, `build_table_repair_prompt`, `cache_key_for`, `validate_repaired_table`).

- [ ] **Step 3: Implement prompt builders, `cache_key_for`, `validate_repaired_table`, cached helpers in `src/summarizer.rs`, and thread `chart_to_table` in `src/llm.rs`**

- Keep `pub fn cache_key(image_bytes: &[u8], model: &str) -> String` delegating to `cache_key_for("figure_v2", image_bytes, model, &build_figure_prompt(None, true))` for public API backwards compatibility.
- Implement `build_figure_prompt` and `build_table_repair_prompt` strictly matching Section 4.3 of the spec (heading-free bold labels, explicit `~` axis-estimate convention, flat GFM table rules, `<context>` block when non-empty, `<= 12_000` byte UTF-8-safe `<local_extraction>`).
- In `validate_repaired_table(raw_reply, local_table_text)`: parse via `crate::markdown::parse_gfm_table`, reject if `None` or `num_rows < 2`; count non-whitespace chars in `local_table_text` (stripping HTML tags if `local_table_text` starts with `<table`) vs. repaired cell text, and reject if `local_non_ws >= 40 && repaired_non_ws * 4 < local_non_ws` (`> 75%` content loss); format canonical aligned Markdown via `crate::markdown::table_to_markdown(&spanned.grid_text)`.
- In `summarize_figure_bytes_cached` and `repair_table_bytes_cached`: consult `cached_summary(key)` directly (no legacy bytes-only fallback!), call `crate::llm::generate_content(..., false, 0.1)`, and `publish(key, &text)`.
- In `src/llm.rs`: add `chart_to_table: bool` param to `call_vision_fallback` and call `crate::summarizer::summarize_image_cached_with(&fig_path, None, chart_to_table, llm)`. Update the single call site in `src/parser.rs` (`page_fallback_from_image`) to pass `true` for now.

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --lib summarizer::tests && cargo test --lib llm::tests && cargo clippy --lib -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/summarizer.rs src/llm.rs src/parser.rs
git commit -m "feat(llm): add RAG figure+chart prompt, hybrid table repair prompt, and task-tagged cache"
```

---

### Task 3: `TableRepairMode`, Auto-Trigger Heuristics, Nearby Context, Single-Render Clip & In-Memory Cropping

**Files:**
- Modify: `src/page.rs`
- Modify: `src/page_tests.rs`

**Interfaces:**
- Consumes: `crate::markdown::{table_to_html, table_to_markdown}`, `crate::tables::SpannedTable`
- Produces:
  - `pub enum TableRepairMode { Off, Auto, All }` (`Default = Auto`, `FromStr`, `as_str(&self) -> &'static str`) in `src/page.rs`
  - `impl TableBlockData { pub(crate) fn from_spanned(spanned: &crate::tables::SpannedTable) -> Self }` and `pub(crate) fn spanned_plain_text(spanned: &crate::tables::SpannedTable) -> String` in `src/page.rs`
  - `pub(crate) fn should_repair_table(mode: TableRepairMode, spanned: &crate::tables::SpannedTable) -> bool` in `src/page.rs`
  - `pub(crate) fn extract_nearby_context(heading: Option<&str>, prev_text: Option<&str>, next_text: Option<&str>) -> Option<String>` in `src/page.rs` (`<= 400` chars UTF-8 safe)
  - Extended `PageOptions`: adds `pub llm_enabled: bool`, `pub image_summary: bool`, `pub table_repair: TableRepairMode`, `pub chart_to_table: bool`
  - Extended `PendingSummary`: `{ pub token: String, pub image_bytes: Vec<u8>, pub mime: &'static str, pub context: Option<String>, pub chart_to_table: bool }`
  - New `PendingTableRepair`: `{ pub token: String, pub block_idx: Option<usize>, pub image_bytes: Vec<u8>, pub local_markdown: String, pub local_table_text: String, pub local_table: Option<TableBlockData>, pub context: Option<String> }`
  - Extended `LocalParse`: adds `pub pending_table_repairs: Vec<PendingTableRepair>`
  - Extended `PageResult`: adds `#[serde(default)] pub tables_repaired: usize`

- [ ] **Step 1: Write failing unit tests in `src/page_tests.rs`**

Add unit tests in `src/page_tests.rs` covering:
```rust
#[test]
fn table_repair_mode_parses_case_insensitively_and_rejects_invalid() {
    assert_eq!("off".parse::<TableRepairMode>().unwrap(), TableRepairMode::Off);
    assert_eq!("AUTO".parse::<TableRepairMode>().unwrap(), TableRepairMode::Auto);
    assert_eq!("All".parse::<TableRepairMode>().unwrap(), TableRepairMode::All);
    assert!("never".parse::<TableRepairMode>().is_err());
    assert_eq!(TableRepairMode::default(), TableRepairMode::Auto);
}

#[test]
fn should_repair_table_respects_mode_and_complexity_heuristics() {
    // Clean 3x3 table with full cells -> Auto must NOT trigger, All MUST trigger, Off MUST NOT
    let clean = make_spanned(3, 3, false, &[
        ["Metric", "2023", "2024"],
        ["Revenue", "100", "120"],
        ["Profit", "25", "34"],
    ]);
    assert!(!should_repair_table(TableRepairMode::Off, &clean));
    assert!(!should_repair_table(TableRepairMode::Auto, &clean));
    assert!(should_repair_table(TableRepairMode::All, &clean));

    // Spanned table -> Auto triggers
    let mut spanned = clean.clone();
    spanned.has_spans = true;
    assert!(should_repair_table(TableRepairMode::Auto, &spanned));

    // Sparse >=3x3 (>=40% empty) -> Auto triggers
    let sparse = make_spanned(3, 3, false, &[
        ["A", "", "C"],
        ["", "1", ""],
        ["", "", "2"],
    ]);
    assert!(should_repair_table(TableRepairMode::Auto, &sparse));

    // Fragmented >=3 cols (>=35% non-empty cells <= 2 chars) -> Auto triggers
    let fragmented = make_spanned(2, 4, false, &[
        ["A", "B", "C", "Total"],
        ["1", "2", "3", "6"],
    ]);
    assert!(should_repair_table(TableRepairMode::Auto, &fragmented));

    // Embedded newlines >=40% of non-empty cells in >=2x2 -> Auto triggers
    let multiline = make_spanned(2, 2, false, &[
        ["Col A\nSub A", "Col B\nSub B"],
        ["Val 1", "Val 2"],
    ]);
    assert!(should_repair_table(TableRepairMode::Auto, &multiline));
}

#[test]
fn extract_nearby_context_prefers_captions_and_caps_utf8_at_400_chars() {
    let ctx = extract_nearby_context(
        Some("3. Financial Performance"),
        Some("Some long body paragraph."),
        Some("Figure 2: Quarterly revenue growth (€M) across EMEA."),
    ).expect("context");
    assert!(ctx.contains("Section: 3. Financial Performance"));
    assert!(ctx.contains("Caption: Figure 2: Quarterly revenue growth"));

    let long_heading = "日本語見出し".repeat(100);
    let capped = extract_nearby_context(Some(&long_heading), None, None).expect("capped");
    assert!(capped.chars().count() <= 400);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib page::tests::table_repair_mode`
Expected: FAIL with missing `TableRepairMode`, `should_repair_table`, `extract_nearby_context`.

- [ ] **Step 3: Implement `TableRepairMode`, heuristics, context extraction, single-render clip union, and in-memory PNG cropping in `src/page.rs`**

Key details in `src/page.rs`:
- Update `Assembled::Table` to also carry `SpannedTable` (or store `TableBlockData` + complexity bool) so `parse_page_local` can run `should_repair_table(opts.table_repair, &spanned)` cleanly without re-extracting.
- Replace `figure_clip` with `render_clip(boxes: &[BBox], page_width, page_height, scale)` computed over the union of:
  - active figure boxes when `!plain && (opts.write_files || (opts.llm_enabled && opts.image_summary))`
  - selected table boxes (padded by `5.0` pt, clamped to page bounds) when `opts.llm_enabled && opts.table_repair != TableRepairMode::Off`.
- Encode cropped `DynamicImage` directly to `Vec<u8>` PNG via `encode_png(&DynamicImage) -> Result<Vec<u8>>`:
  - For figures: if `opts.write_files`, write `png_bytes` to `full_path` and emit `![Extracted Asset from Page {page_num}]({rel})\n\n{token}`; if `!opts.write_files && opts.llm_enabled && opts.image_summary`, do NOT touch disk and emit `{token}` directly; if `!opts.write_files` and no LLM / `!opts.image_summary`, keep exact existing `<!-- Figure on Page {page_num} (not saved: write_files=false) -->`.
  - For selected tables: crop padded bbox from the same lazy `page_bitmap`, encode to `Vec<u8>` PNG in memory (never write to `assets_dir`), emit `\x00TABLE_REPAIR_{page_num}_{table_counter}\x00` in `elements` and `doc_blocks[block_idx].markdown`, and push `PendingTableRepair`.
- Update temporary `PageOptions` struct literal in `src/parser.rs` (setting `llm_enabled: llm.is_some()`, `image_summary: opts.image_summary`, `table_repair: TableRepairMode::Off`, `chart_to_table: true`) and `dispatch_summaries` to read `&pending.image_bytes` so the crate compiles cleanly before Task 4.

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --lib page::tests && cargo clippy --lib -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/page.rs src/page_tests.rs src/parser.rs
git commit -m "feat(page): add TableRepairMode heuristics, nearby context, and single-render in-memory cropping"
```

---

### Task 4: Orchestrator & Worker Pipeline Integration (`ParseOptions`, `Job`/`Done`/`fanout`, `finalize`, Subprocess Forwarding)

**Files:**
- Modify: `src/parser.rs`
- Modify: `src/parser_tests.rs`
- Modify: `src/lib.rs` (re-export `TableRepairMode`)

**Interfaces:**
- Consumes: `crate::page::{TableRepairMode, PendingSummary, PendingTableRepair, TableBlockData, spanned_plain_text}`, `crate::summarizer::{build_figure_prompt, build_table_repair_prompt, cache_key_for, cached_summary, summarize_figure_bytes_cached, repair_table_bytes_cached, validate_repaired_table}`, `crate::markdown::parse_gfm_table`
- Produces:
  - `pub use crate::page::TableRepairMode;` in `src/parser.rs` and `src/lib.rs`
  - `ParseOptions`: adds `pub table_repair: TableRepairMode` (default `TableRepairMode::Auto`), `pub chart_to_table: bool` (default `true`)
  - `Metrics`: adds `pub tables_repaired: usize`
  - `Draft` & `finalize()` handling both figure tokens (including `write_files = false` `block.text` + optional `block.table` from embedded chart GFM table) and table-repair tokens (truncation-guarded validation, local fallback on error/invalid/worker-loss, `summary_spans` protection, `tables_repaired` increment)
  - Worker subprocess spawning in both `run_workers_parallel` and `run_batch_workers_pool` forwarding `--table-repair <mode>` and optional `--no-chart-to-table`

- [ ] **Step 1: Write failing unit & pipeline tests in `src/parser_tests.rs`**

Add unit tests in `src/parser_tests.rs`:
```rust
#[test]
fn finalize_populates_figure_text_and_table_for_in_memory_chart() {
    let mut result = page(1);
    result.blocks.push(DocumentBlock {
        page: 1,
        kind: "figure".into(),
        bbox: [10.0, 20.0, 200.0, 150.0],
        text: String::new(),
        markdown: TOKEN.to_string(), // write_files=false has no ![...](path) prefix
        level: None,
        ordered: None,
        table: None,
        image_path: None,
        lines: Vec::new(),
    });
    let chart_reply = "**Visual:** Bar Chart — Revenue\n**Summary:** Revenue grew.\n\n| Year | Revenue ($M) |\n| --- | --- |\n| 2023 | 10 |\n| 2024 | 15 |\n\n**Search Terms:** revenue";
    let mut draft = Draft::new(result, TOKEN.to_string());
    draft.tokens = tokens(&[(TOKEN, chart_reply)]);
    let r = finalize(draft);
    assert!(r.success);
    assert!(r.blocks[0].text.contains("Revenue grew."));
    let tbl = r.blocks[0].table.as_ref().expect("chart GFM table attached to figure block");
    assert_eq!((tbl.num_rows, tbl.num_cols), (3, 2));
}

#[test]
fn finalize_replaces_repaired_table_and_falls_back_on_invalid_or_missing() {
    const TBL_TOK: &str = "\x00TABLE_REPAIR_1_1\x00";
    let local_md = "<table><thead><tr><th colspan=\"2\">2024</th></tr></thead><tbody><tr><td>Q1</td><td>10</td></tr></tbody></table>";
    let local_tbl = TableBlockData {
        num_rows: 2, num_cols: 2,
        rows: vec![vec![Some("2024".into()), None], vec![Some("Q1".into()), Some("10".into())]],
        cells: vec![], has_spans: true, html: local_md.into(),
    };
    let make_draft = || {
        let mut result = page(1);
        result.blocks.push(DocumentBlock {
            page: 1, kind: "table".into(), bbox: [0.0, 0.0, 100.0, 50.0],
            text: "2024\nQ1 | 10".into(), markdown: TBL_TOK.into(),
            level: None, ordered: None, table: Some(local_tbl.clone()),
            image_path: None, lines: Vec::new(),
        });
        let mut d = Draft::new(result, TBL_TOK.into());
        d.table_fallbacks.insert(TBL_TOK.into(), (local_md.into(), Some(local_tbl.clone())));
        d
    };

    // Valid repair updates markdown, text, TableBlockData, and tables_repaired
    let mut d_ok = make_draft();
    let repaired = validate_repaired_table("| Period | Value |\n| --- | --- |\n| 2024 - Q1 | 10 |", "2024\nQ1 | 10").unwrap();
    d_ok.table_repairs.insert(TBL_TOK.into(), repaired);
    let r_ok = finalize(d_ok);
    assert_eq!(r_ok.tables_repaired, 1);
    assert!(r_ok.markdown.contains("2024 - Q1"));
    assert!(!r_ok.blocks[0].table.as_ref().unwrap().has_spans);

    // Missing repair (e.g. worker crashed) restores local table verbatim — no raw NUL token
    let r_miss = finalize(make_draft());
    assert_eq!(r_miss.tables_repaired, 0);
    assert_eq!(r_miss.markdown, local_md);
    assert!(!r_miss.markdown.contains('\x00'));
    assert!(r_miss.blocks[0].table.as_ref().unwrap().has_spans);
}

#[test]
fn finalize_records_summary_spans_for_stray_headings_in_llm_outputs() {
    const TBL_TOK: &str = "\x00TABLE_REPAIR_1_1\x00";
    let mut draft = Draft::new(page(1), format!("# Real Title\n\n{TOKEN}\n\n{TBL_TOK}"));
    draft.tokens = tokens(&[(TOKEN, "### Stray Figure Heading\nBody")]);
    let repaired = validate_repaired_table("| # Col | Val |\n| --- | --- |\n| A | 1 |", "Col | Val\nA | 1").unwrap();
    draft.table_repairs.insert(TBL_TOK.into(), repaired);
    let r = finalize(draft);
    assert!(!r.summary_spans.is_empty(), "stray heading inside LLM output must be protected in summary_spans");
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib parser::tests::finalize_populates_figure`
Expected: FAIL with missing `table_fallbacks` / `table_repairs` fields and missing `tables_repaired`.

- [ ] **Step 3: Wire `ParseOptions`, `Job`/`Done`/`fanout`, `Draft`/`finalize`, `Metrics`, scanned-page fallback, and worker subprocess flags in `src/parser.rs` & `src/lib.rs`**

- Extend `ParseOptions` with `table_repair: TableRepairMode` (default `Auto`) and `chart_to_table: bool` (default `true`); re-export `TableRepairMode` in `src/parser.rs` and `src/lib.rs`.
- Extend `Job` with `Job::Figure { key, bytes, mime, context, chart_to_table }` and `Job::TableRepair { key, bytes, local_markdown, local_table_text, context }`; extend `Done` with `Done::TableRepair { key, outcome: Result<(SpannedTable, String), String> }`.
- In `process_loaded_range`:
  - Pass `table_repair: opts.table_repair`, `chart_to_table: opts.chart_to_table`, `llm_enabled: llm.is_some()`, `image_summary: opts.image_summary` into `PageOptions`.
  - When `scanned == true`, skip both pending figure summaries and pending table repairs (do not dispatch paid calls for discarded local output); pass `opts.chart_to_table` into `page_fallback_from_image` → `call_vision_fallback`.
  - Add `dispatch_table_repairs(...)` mirroring `dispatch_summaries(...)` using `cache_key_for("table_repair_v1", ...)`, `cached_summary(&key)` (validating cached reply via `validate_repaired_table` before accepting as hit!), and a `table_fanout` dedup map.
- In `finalize()`:
  - Generalize `fill_tokens_with_spans` (or run a single scan for both `\x00SUMMARY_...\x00` and `\x00TABLE_REPAIR_...\x00`) recording `summary_spans` for any substituted LLM text containing `#`.
  - For figure blocks: populate `block.text` cleanly whether `block.markdown` has a `![...](path)\n\n` prefix (`write_files = true`) OR starts directly with the summary (`write_files = false`); also parse embedded chart GFM table via `parse_gfm_table(&block.text)` and set `block.table = Some(TableBlockData::from_spanned(&spanned))` if present.
  - For table blocks: apply validated `(spanned, aligned_md)` updating `block.markdown`, `block.text = spanned_plain_text(&spanned)`, `block.table = Some(TableBlockData::from_spanned(&spanned))`, and `result.tables_repaired += 1`; on error/miss, restore `local_markdown` and original `TableBlockData` verbatim.
- Update `Collector::absorb` and `print_summary` to aggregate and display `metrics.tables_repaired`.
- Forward `--table-repair <opts.table_repair.as_str()>` and `if !opts.chart_to_table { cmd.arg("--no-chart-to-table"); }` in **both** `run_workers_parallel` and `run_batch_workers_pool`.

- [ ] **Step 4: Run full Rust library test suite & clippy**

Run: `cargo test --lib && cargo clippy --lib -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/parser.rs src/parser_tests.rs src/lib.rs
git commit -m "feat(parser): integrate unified chart-to-table and hybrid table-to-table into worker pipeline"
```

---

### Task 5: CLI Flags & Worker Mode Wiring (`src/main.rs`)

**Files:**
- Modify: `src/main.rs`

**Interfaces:**
- Consumes: `pdf4rag::TableRepairMode`, `ParseOptions { table_repair, chart_to_table, .. }`
- Produces: CLI flags `--table-repair <off|auto|all>` (default `"auto"`) and `--no-chart-to-table`

- [ ] **Step 1: Write failing CLI unit tests in `src/main.rs`**

Add tests in `src/main.rs` (`mod tests`):
```rust
#[test]
fn cli_parses_table_repair_and_chart_to_table_defaults_and_overrides() {
    let default_args = Args::try_parse_from(["pdf4rag", "-i", "a.pdf"]).expect("default");
    assert_eq!(default_args.table_repair, "auto");
    assert!(!default_args.no_chart_to_table);
    assert_eq!(parse_table_repair_arg(&default_args).unwrap(), TableRepairMode::Auto);

    let custom = Args::try_parse_from([
        "pdf4rag", "-i", "a.pdf", "--table-repair", "all", "--no-chart-to-table",
    ]).expect("custom");
    assert_eq!(parse_table_repair_arg(&custom).unwrap(), TableRepairMode::All);
    assert!(custom.no_chart_to_table);

    let no_llm = Args::try_parse_from([
        "pdf4rag", "-i", "a.pdf", "--table-repair", "all", "--no-llm",
    ]).expect("no-llm");
    assert_eq!(effective_table_repair(&no_llm).unwrap(), TableRepairMode::Off);

    let bad = Args::try_parse_from(["pdf4rag", "-i", "a.pdf", "--table-repair", "bogus"]).expect("clap parses string");
    assert!(validate(&bad).is_err());
}
```

- [ ] **Step 2: Run CLI tests to verify they fail**

Run: `cargo test --bin pdf4rag`
Expected: FAIL with missing `table_repair`, `no_chart_to_table`, `parse_table_repair_arg`, `effective_table_repair`.

- [ ] **Step 3: Wire CLI flags in `src/main.rs`**

- Add `--table-repair` (`default_value = "auto"`) and `--no-chart-to-table` (`bool`) to `Args`.
- Validate `--table-repair` via `TableRepairMode::from_str` in `validate(&args)`.
- Implement `effective_table_repair(args)` returning `TableRepairMode::Off` when `args.no_llm` is set, else parsed mode.
- Populate `table_repair` and `chart_to_table: !args.no_chart_to_table && !args.no_llm` in both `worker_options(args)` and `run_orchestrator(args)`.

- [ ] **Step 4: Run CLI tests & clippy**

Run: `cargo test --bin pdf4rag && cargo clippy --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/main.rs
git commit -m "feat(cli): expose --table-repair and --no-chart-to-table flags"
```

---

### Task 6: Python Bindings, Stubs & End-to-End Verification

**Files:**
- Modify: `src/python.rs`
- Modify: `python/pdf4rag/_pdf4rag.pyi`
- Modify: `tests/test_python_api.py`

**Interfaces:**
- Consumes: `crate::parser::{ParseOptions, TableRepairMode}`
- Produces:
  - `ParseResult.tables_repaired: Final[int]` (and `"tables_repaired"` in `to_json()` metrics)
  - `table_repair: str = "auto"` and `chart_to_table: bool = True` kwargs on `pdf4rag.parse`, `pdf4rag.parse_bytes`, and `pdf4rag.parse_batch`

- [ ] **Step 1: Write failing Python tests in `tests/test_python_api.py`**

Add tests in `tests/test_python_api.py`:
```python
def test_llm_table_repair_and_chart_to_table_kwargs_and_validation(tmp_path: Path) -> None:
    pdf = _make_sample_pdf(tmp_path / "llm_opts.pdf", "Report", "Body text.")

    res = pdf4rag.parse(
        pdf,
        output_dir=tmp_path / "out",
        workers=1,
        table_repair="off",
        chart_to_table=False,
    )
    assert res.tables_repaired == 0
    payload = json.loads(res.to_json())
    assert payload["metrics"]["tables_repaired"] == 0

    mem = pdf4rag.parse_bytes(
        pdf.read_bytes(),
        name="llm_opts.pdf",
        workers=1,
        table_repair="auto",
        chart_to_table=True,
    )
    assert mem.tables_repaired == 0

    batch = pdf4rag.parse_batch(
        [pdf],
        workers=1,
        write_files=False,
        table_repair="all",
        chart_to_table=False,
    )
    assert batch[0].tables_repaired == 0

    with pytest.raises(ValueError):
        pdf4rag.parse(pdf, table_repair="invalid-mode")
    with pytest.raises(ValueError):
        pdf4rag.parse_bytes(pdf.read_bytes(), table_repair="invalid-mode")
    with pytest.raises(ValueError):
        pdf4rag.parse_batch([pdf], table_repair="invalid-mode")
```

Also add a mock-HTTP end-to-end Python test (using `http.server.HTTPServer` on `127.0.0.1:0` with `monkeypatch.delenv("PDF_NO_LLM", raising=False)` and isolated `IMG_SUMMARY_CACHE_DIR`) verifying:
1. A synthetic PDF with a chart graphic + spanned/ruled table parsed with `write_files=False` (`parse_bytes`) hits the local stub server, attaches a chart GFM table to the figure block, repairs the table (`res.tables_repaired >= 1`), and writes zero PNG files to disk.
2. When the stub returns HTTP 500 or non-table prose for a table repair request, `parse_bytes` restores the local table without raising and keeps `res.tables_repaired == 0`.

- [ ] **Step 2: Implement PyO3 bindings in `src/python.rs` and type stubs in `python/pdf4rag/_pdf4rag.pyi`**

- Add `#[pyo3(get)] pub tables_repaired: usize` to `ParseResult`, wire from `metrics.tables_repaired`, and include in `PyMetricsExport` inside `to_json()`.
- Add `table_repair="auto", chart_to_table=true` to `#[pyo3(signature = ...)]` on `parse`, `parse_bytes`, and `parse_batch`; parse `table_repair` via `TableRepairMode::from_str` mapping invalid strings to `PyValueError` (validating before creating output dirs in `parse_batch`).
- Update `python/pdf4rag/_pdf4rag.pyi` signatures, `tables_repaired: Final[int]`, and docstrings to match `src/python.rs`.

- [ ] **Step 3: Rebuild Python extension + worker binary and run full test & lint suites**

Run:
1. `cargo test && cargo clippy --all-targets -- -D warnings`
2. Rebuild native PyO3 extension & bundled worker binary (per project workflow: `maturin develop` / `cargo build --release --bin pdf4rag` + copy binary if needed — verify exact active Python env first).
3. `pytest tests/test_python_api.py tests/test_integrations.py -v`

Expected: All Rust tests, clippy checks, and Python pytest suites PASS with 0 failures and 0 warnings.

- [ ] **Step 4: Commit**

```bash
git add src/python.rs python/pdf4rag/_pdf4rag.pyi tests/test_python_api.py
git commit -m "feat(python): expose table_repair, chart_to_table, and tables_repaired metrics"
```
