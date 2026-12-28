//! Vision-LLM figure/chart analysis and hybrid table-to-table repair with a
//! content-addressed disk cache. Cache keys hash the task namespace, image
//! bytes, model id, and full prompt/context payload; writes are atomic
//! (temp file + rename).

use anyhow::Result;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::llm::LlmConfig;

/// Maximum UTF-8 byte length of `<local_extraction>` embedded in the hybrid
/// table-to-table repair prompt so huge tables cannot blow model context windows.
pub const MAX_LOCAL_TABLE_PROMPT_BYTES: usize = 12_000;

/// Cache namespace for unified RAG figure analysis with automatic chart-to-table.
pub const FIGURE_CACHE_TAG: &str = "figure_v2";

/// Cache namespace for RAG figure analysis with chart-to-table disabled.
pub const FIGURE_NO_TABLE_CACHE_TAG: &str = "figure_v2_no_table";

/// Cache namespace for hybrid Vision + local table-to-table repair.
pub const TABLE_REPAIR_CACHE_TAG: &str = "table_repair_v1";

/// Return the longest prefix of `s` whose UTF-8 byte length is at most `max_bytes`.
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let end = (0..=max_bytes)
        .rev()
        .find(|&i| s.is_char_boundary(i))
        .unwrap_or(0);
    &s[..end]
}

/// Build the heading-free, RAG-optimized Vision prompt for a cropped figure.
///
/// When `chart_to_table` is `true`, charts/graphs/plots also emit a flat GFM
/// Markdown data table with exact labels or `~`-prefixed axis estimates. When
/// `context` is provided (nearby section heading / caption), it is injected in
/// a `<context>` block to ground acronyms, units, and titles.
pub fn build_figure_prompt(context: Option<&str>, chart_to_table: bool) -> String {
    let mut prompt = String::from(
        "You are a precision multimodal document-extraction assistant producing compact, retrieval-optimized Markdown for a text-based RAG index (dense vector + BM25 search).\n\n\
Rules:\n\
- Do NOT use Markdown headings (#, ##, ###) anywhere in your response.\n\
- Do NOT add conversational filler (e.g., \"Here is the summary\", \"This image shows\").\n\
- Write self-contained factual statements naming explicit entities, metrics, units, time periods, series/legend labels, extrema, comparisons, and statistical markers (p-values, HR, CI, n, R^2). Avoid dangling pronouns (\"it\", \"this chart\").\n\
- Transcribe critical titles, axis labels, legends, and acronyms faithfully for keyword retrieval.\n",
    );

    if chart_to_table {
        prompt.push_str(
            "- CHART-TO-TABLE: If the visual is a data chart, graph, plot, heatmap, or visual table (bar, line, scatter, pie, box, stacked, forest plot, etc.), extract its plotted data into a single clean, flat GFM Markdown table with explicit unit-labeled column headers. Transcribe exact printed data labels when visible; when reading values off axes without printed labels, prefix visually estimated values with `~` (e.g., `~42.5`). Never invent unshown series or categories.\n\
- If the visual is NOT a data chart (e.g., flowchart, architecture diagram, photo, schematic, UI screenshot, logo), omit any Markdown table and capture components, directional flow, states, and key labels under Key Facts.\n",
        );
    } else {
        prompt.push_str(
            "- Do not emit a Markdown data table; summarize the key quantitative takeaways, variables, structure, and labels concisely under Key Facts.\n",
        );
    }

    if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
        prompt.push_str(
            "\nUse the surrounding page context below only to disambiguate titles, acronyms, and units—never contradict what is visible in the image:\n<context>\n",
        );
        prompt.push_str(ctx);
        prompt.push_str("\n</context>\n");
    }

    prompt.push_str("\nOutput strictly using this compact, heading-free layout:\n\n**Visual:** <visual type> — <concise topic or title>\n**Summary:** <1–2 dense, self-contained sentences stating the core finding, trend, or relationship>\n");
    if chart_to_table {
        prompt.push_str(
            "\n<flat GFM Markdown table ONLY if the visual is a chart, graph, or plot>\n",
        );
    }
    prompt.push_str(
        "\n**Key Facts:**\n- <exact numbers, units, extrema, comparisons, workflow steps, or critical OCR labels/acronyms>\n\n**Search Terms:** <5–8 comma-separated high-signal domain keywords, entities, acronyms, and synonyms>",
    );
    prompt
}

/// Build the hybrid Vision + local table-to-table repair prompt.
///
/// The table image is treated as layout ground truth while `<local_extraction>`
/// (safely capped at [`MAX_LOCAL_TABLE_PROMPT_BYTES`]) anchors exact text,
/// numbers, symbols, and footnotes.
pub fn build_table_repair_prompt(local_table: &str, context: Option<&str>) -> String {
    let local_capped = truncate_utf8_bytes(local_table.trim(), MAX_LOCAL_TABLE_PROMPT_BYTES);
    let mut prompt = String::from(
        "You are a precision document table-reconstruction assistant producing a single RAG-ready flat GitHub-Flavored Markdown (GFM) table.\n\n\
Rules:\n\
- Output ONLY one valid flat GFM Markdown table. Do NOT output prose, explanations, Markdown headings (#), or wrapping code fences.\n\
- Treat the attached table image as the ground truth for visual layout, columns, rows, and alignment; use <local_extraction> to preserve exact spelling, numbers, units, signs, footnotes, and symbols.\n\
- Flatten multi-level or colspan headers into explicit compound column names (e.g., `2024 - Q1`, `Treatment A (n=120)`).\n\
- Repeat rowspan or grouped row labels down every covered row so each row is completely self-contained for chunked RAG retrieval.\n\
- Escape literal pipe characters inside cells as `\\|`. Keep genuinely empty cells blank—never fabricate values.\n",
    );

    if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
        prompt.push_str("\nSurrounding page context:\n<context>\n");
        prompt.push_str(ctx);
        prompt.push_str("\n</context>\n");
    }

    if !local_capped.is_empty() {
        prompt.push_str("\nLocal extraction reference (may contain merged-span HTML or alignment artifacts):\n<local_extraction>\n");
        prompt.push_str(local_capped);
        prompt.push_str("\n</local_extraction>\n");
    }

    prompt.push_str("\nReturn ONLY the reconstructed flat GFM Markdown table.");
    prompt
}

/// Cache directory. Resolved and created once per process — this is on the hot
/// path for every figure on every page, from several threads.
///
/// Precedence: `IMG_SUMMARY_CACHE_DIR` → `XDG_CACHE_HOME` → `$HOME/.cache` →
/// the system temp dir.
///
/// The default is deliberately **not** a relative path. It used to be plain
/// `"image_summaries_cache"`, which resolves against the *calling process's*
/// working directory — so importing this crate as a library and parsing a PDF
/// silently created a directory wherever the host application happened to be
/// running, and a second run from a different directory shared no cache. An
/// absolute per-user location is both correct library behaviour and a better
/// cache: content-addressed entries are reused across runs and across documents.
pub fn cache_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::var_os("IMG_SUMMARY_CACHE_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("XDG_CACHE_HOME")
                    .map(|c| PathBuf::from(c).join("pdf4rag/image_summaries"))
            })
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join(".cache/pdf4rag/image_summaries"))
            })
            .unwrap_or_else(|| std::env::temp_dir().join("pdf4rag-image-summaries"));
        std::fs::create_dir_all(&dir).ok();
        dir
    })
}

/// Guess a mime type from the file extension (png default), matching Python's
/// mimetypes.guess_type usage.
#[cfg(test)]
fn guess_mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
    {
        Some(ref e) if e == "jpg" || e == "jpeg" => "image/jpeg",
        Some(ref e) if e == "webp" => "image/webp",
        Some(ref e) if e == "bmp" => "image/bmp",
        Some(ref e) if e == "tiff" || e == "tif" => "image/tiff",
        _ => "image/png",
    }
}

/// Content-addressed cache key covering a task namespace, image bytes, model id,
/// and the full prompt/context payload separated by NUL bytes so distinct inputs
/// can never alias.
pub fn cache_key_for(
    task_tag: &str,
    image_bytes: &[u8],
    model: &str,
    prompt_and_inputs: &str,
) -> String {
    let mut h = Sha256::new();
    h.update(task_tag.as_bytes());
    h.update([0u8]);
    h.update(image_bytes);
    h.update([0u8]);
    h.update(model.as_bytes());
    h.update([0u8]);
    h.update(prompt_and_inputs.as_bytes());
    hex(&h.finalize())
}

/// Content-addressed cache key for the default unified RAG figure prompt
/// (no page context, chart-to-table enabled).
pub fn cache_key(image_bytes: &[u8], model: &str) -> String {
    let prompt = build_figure_prompt(None, true);
    cache_key_for(FIGURE_CACHE_TAG, image_bytes, model, &prompt)
}

/// The pre-model-keying key: sha256 of the image bytes alone.
fn legacy_cache_key(image_bytes: &[u8]) -> String {
    hex(&Sha256::digest(image_bytes))
}

/// Read an already-cached entry for `key`, if one is on disk. Cheap enough to
/// call on the parsing thread (one stat + one small read).
///
/// A blank file is a **miss**: a truncated write (a full disk mid-run) would
/// otherwise be a permanent, silent, empty summary.
pub fn cached_summary(key: &str) -> Option<String> {
    cached_summary_in(cache_dir(), key)
}

fn cached_summary_in(dir: &Path, key: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(format!("{key}.md")))
        .ok()
        .filter(|s| !s.trim().is_empty())
}

/// A cached summary for `key`, falling back to the legacy bytes-only key and
/// migrating any hit forward. Retained for legacy callers; new task namespaces
/// consult [`cached_summary`] directly so stale pre-upgrade summaries are never
/// served as chart-to-table or repaired-table outputs.
pub fn lookup_cached(key: &str, image_bytes: &[u8]) -> Option<String> {
    if let Some(hit) = cached_summary(key) {
        return Some(hit);
    }
    let legacy = cached_summary(&legacy_cache_key(image_bytes))?;
    publish(key, &legacy);
    Some(legacy)
}

/// Count content characters in a local table string (HTML, GFM, or plain text),
/// ignoring HTML markup tags, pipe delimiters, GFM separator rules, and whitespace.
fn local_table_content_chars(local_table_text: &str) -> usize {
    let trimmed = local_table_text.trim_start();
    if trimmed.to_ascii_lowercase().starts_with("<table") {
        let mut count = 0usize;
        let mut in_tag = false;
        for ch in trimmed.chars() {
            match ch {
                '<' => in_tag = true,
                '>' => in_tag = false,
                c if !in_tag && !c.is_whitespace() => count += 1,
                _ => {}
            }
        }
        return count;
    }

    let mut count = 0usize;
    for line in local_table_text.lines() {
        let t = line.trim();
        let is_sep = !t.is_empty()
            && t.contains('-')
            && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'));
        if is_sep {
            continue;
        }
        count += t
            .chars()
            .filter(|&c| !c.is_whitespace() && c != '|')
            .count();
    }
    count
}

/// Validate an LLM table-to-table reply against the original local table text.
///
/// Parses the reply via [`crate::markdown::parse_gfm_table`], verifies at least
/// 2 rows (header + 1 data row), guards against severe truncation (`> 75%`
/// non-whitespace content loss when the local table has `>= 40` content chars),
/// and returns `(spanned_table, canonical_aligned_markdown)`.
///
/// # Errors
///
/// Returns a concise diagnostic reason when the reply is not a valid GFM table
/// or fails the truncation sanity check.
pub fn validate_repaired_table(
    raw_reply: &str,
    local_table_text: &str,
) -> Result<(crate::tables::SpannedTable, String), String> {
    let Some(spanned) = crate::markdown::parse_gfm_table(raw_reply) else {
        return Err("LLM response did not contain a valid GFM Markdown table".to_string());
    };
    if spanned.num_rows < 2 {
        return Err("LLM table contained fewer than 2 rows".to_string());
    }
    let repaired_chars: usize = spanned
        .cells
        .iter()
        .map(|c| c.text.chars().filter(|ch| !ch.is_whitespace()).count())
        .sum();
    if repaired_chars == 0 {
        return Err("LLM table had no cell content".to_string());
    }
    let local_chars = local_table_content_chars(local_table_text);
    if local_chars >= 40 && repaired_chars * 4 < local_chars {
        return Err(format!(
            "LLM table lost >75% of local content ({repaired_chars} vs {local_chars} chars)"
        ));
    }
    let canonical_md = crate::markdown::table_to_markdown(&spanned.grid_text)
        .trim_end()
        .to_string();
    if canonical_md.is_empty() {
        return Err("LLM table rendered to empty Markdown".to_string());
    }
    Ok((spanned, canonical_md))
}

/// Summarize figure bytes under an already-computed cache key using the
/// unified RAG + optional chart-to-table prompt, without legacy bytes-only
/// fallback. Returns `(summary, was_cache_hit)`.
///
/// # Errors
///
/// When the summary is not cached and the LLM call fails.
pub(crate) fn summarize_figure_bytes_cached(
    key: &str,
    image_bytes: &[u8],
    mime_type: &str,
    context: Option<&str>,
    chart_to_table: bool,
    llm: &LlmConfig,
) -> Result<(String, bool)> {
    if let Some(cached) = cached_summary(key) {
        return Ok((cached, true));
    }
    let prompt = build_figure_prompt(context, chart_to_table);
    let summary = crate::llm::generate_content(
        llm,
        &prompt,
        Some((image_bytes, mime_type)),
        /* response_json = */ false,
        /* temperature = */ 0.1,
    )?;
    publish(key, &summary);
    Ok((summary, false))
}

/// Validate-before-publish table-to-table cache helper, parameterized on cache
/// directory and fetch closure so cache-poisoning prevention is unit-testable.
fn repair_table_with_in<F>(
    dir: &Path,
    key: &str,
    local_table_text: &str,
    fetch: F,
) -> Result<((crate::tables::SpannedTable, String), bool), String>
where
    F: FnOnce() -> Result<String, String>,
{
    if let Some(cached) = cached_summary_in(dir, key) {
        let valid = validate_repaired_table(&cached, local_table_text)?;
        return Ok((valid, true));
    }
    let raw = fetch()?;
    let (spanned, canonical_md) = validate_repaired_table(&raw, local_table_text)?;
    publish_in(dir, key, &canonical_md);
    Ok(((spanned, canonical_md), false))
}

/// Repair a cropped table image with local extraction context under an
/// already-computed cache key, validating the GFM output before publishing it
/// to the disk cache so invalid/truncated replies never poison future runs.
///
/// # Errors
///
/// When the LLM call fails or the returned text fails [`validate_repaired_table`].
pub(crate) fn repair_table_bytes_cached(
    key: &str,
    image_bytes: &[u8],
    local_table: &str,
    local_table_text: &str,
    context: Option<&str>,
    llm: &LlmConfig,
) -> Result<((crate::tables::SpannedTable, String), bool), String> {
    let prompt = build_table_repair_prompt(local_table, context);
    repair_table_with_in(cache_dir(), key, local_table_text, || {
        crate::llm::generate_content(
            llm,
            &prompt,
            Some((image_bytes, "image/png")),
            /* response_json = */ false,
            /* temperature = */ 0.1,
        )
        .map_err(|e| e.to_string())
    })
}

/// Write `summary` into the default cache dir under `key`, atomically and best-effort.
fn publish(key: &str, summary: &str) {
    publish_in(cache_dir(), key, summary);
}

/// Write `summary` into `dir` under `key`, atomically and best-effort.
///
/// Best-effort is the point: by the time this runs the LLM call has been made
/// and billed, so a failure to persist must not turn a good summary into
/// `<!-- Image summarization failed -->` -- which is exactly what propagating the
/// write error used to do, most easily on a full disk.
fn publish_in(dir: &Path, key: &str, summary: &str) {
    // A temp name unique per process AND per call: two threads can summarize
    // identical bytes concurrently.
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = dir.join(format!(
        "{key}.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if let Err(e) = std::fs::write(&tmp, summary) {
        eprintln!(
            "[!] summary cache write failed ({}): {e} -- keeping the summary, not caching it",
            tmp.display()
        );
        return;
    }
    if let Err(e) = std::fs::rename(&tmp, dir.join(format!("{key}.md"))) {
        eprintln!("[!] summary cache publish failed for {key}: {e}");
        std::fs::remove_file(&tmp).ok();
    }
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_legacy_cache_key_is_lowercase_sha256_hex() {
        // sha256("") — pins both the digest and the hex encoding.
        assert_eq!(
            legacy_cache_key(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(legacy_cache_key(b"a").len(), 64);
        assert_ne!(legacy_cache_key(b"a"), legacy_cache_key(b"b"));
    }

    /// The key must move when *anything* that determines the answer moves: the
    /// image, or the model asked about it. Keyed on bytes alone, switching `-m`
    /// silently served the old model's summaries.
    #[test]
    fn test_cache_key_covers_image_and_model() {
        let a = cache_key(b"image-a", "gemini-x");
        assert_eq!(a.len(), 64);
        assert_ne!(a, cache_key(b"image-b", "gemini-x"), "image must matter");
        assert_ne!(a, cache_key(b"image-a", "gemini-y"), "model must matter");
        assert_eq!(a, cache_key(b"image-a", "gemini-x"), "and be deterministic");
        // The prompt is hashed in, so the new key can never equal the old one.
        assert_ne!(a, legacy_cache_key(b"image-a"));
    }

    /// A blank cache file is a truncated write, not an answer. Treated as a hit it
    /// was a permanent silent empty summary.
    #[test]
    fn test_blank_cache_entry_is_a_miss() {
        let dir = std::env::temp_dir().join(format!("gs_sum_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(dir.join("blankkey.md"), "   \n").expect("write");
        assert_eq!(
            cached_summary_in(&dir, "blankkey"),
            None,
            "blank file must miss"
        );
        std::fs::write(dir.join("realkey.md"), "a summary").expect("write");
        assert_eq!(
            cached_summary_in(&dir, "realkey").as_deref(),
            Some("a summary")
        );
        assert_eq!(cached_summary_in(&dir, "absentkey"), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_guess_mime_from_extension() {
        assert_eq!(guess_mime(Path::new("x/page_1_img_1.png")), "image/png");
        assert_eq!(guess_mime(Path::new("x/a.JPEG")), "image/jpeg");
        assert_eq!(guess_mime(Path::new("x/noext")), "image/png");
    }

    #[test]
    fn figure_prompt_is_heading_free_and_toggles_chart_to_table() {
        let with_table = build_figure_prompt(Some("Section: Results\nCaption: Fig 1"), true);
        assert!(
            !with_table.contains("### 1."),
            "old numbered headings removed"
        );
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
        assert!(
            truncate_utf8_bytes(&huge, MAX_LOCAL_TABLE_PROMPT_BYTES).len()
                <= MAX_LOCAL_TABLE_PROMPT_BYTES
        );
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
        std::fs::write(dir.join(format!("{legacy}.md")), "### 1. Old Summary")
            .expect("write legacy");
        assert_eq!(
            cached_summary_in(&dir, &k_fig),
            None,
            "must not fall back to legacy bytes-only key"
        );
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
        assert!(
            validate_repaired_table(truncated, local).is_err(),
            ">75% char loss must be rejected"
        );

        let local_html = "<table><thead><tr><th colspan=\"2\">2024 Results</th></tr></thead><tbody><tr><td>Revenue</td><td>100</td></tr></tbody></table>";
        let repaired_flat =
            "| 2024 Results - Metric | 2024 Results - Value |\n| --- | --- |\n| Revenue | 100 |";
        assert!(validate_repaired_table(repaired_flat, local_html).is_ok());
    }

    #[test]
    fn validate_repaired_table_keeps_truncation_guard_on_lt_prefixed_plain_cell() {
        let local_plain =
            "<0.001 | Placebo Control Arm | 120.5 mg | <0.05 | Active Treatment Arm | 118.0 mg";
        let truncated = "| P | V |\n| --- | --- |\n| <0.001 | 1 |";
        assert!(
            validate_repaired_table(truncated, local_plain).is_err(),
            "leading '<' in plain cell text (e.g. '<0.001') must not trigger HTML tag stripping"
        );
    }

    #[test]
    fn repair_table_does_not_poison_cache_on_invalid_or_truncated_reply() {
        let dir = std::env::temp_dir().join(format!(
            "gs_tbl_poison_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let local =
            "Item | 2023 | 2024\nAlpha Revenue | 100.0 | 125.0\nBeta Operating Cost | 40.0 | 45.0";
        let key = "test_poison_key";

        // First call returns invalid non-table prose -> must error AND NOT write to cache
        let err = repair_table_with_in(&dir, key, local, || Ok("Not a table at all.".to_string()));
        assert!(err.is_err());
        assert_eq!(
            cached_summary_in(&dir, key),
            None,
            "invalid table reply must never be persisted to disk cache"
        );

        // Second call returns valid GFM -> succeeds and caches canonical GFM
        let good = "| Item | 2023 | 2024 |\n| --- | --- | --- |\n| Alpha Revenue | 100.0 | 125.0 |\n| Beta Operating Cost | 40.0 | 45.0 |";
        let ((spanned, md), hit1) =
            repair_table_with_in(&dir, key, local, || Ok(good.to_string())).expect("valid");
        assert!(!hit1);
        assert_eq!(spanned.num_rows, 3);
        assert!(md.contains("Alpha Revenue"));
        assert!(cached_summary_in(&dir, key).is_some());

        // Third call hits disk cache without calling closure
        let ((_, md2), hit2) =
            repair_table_with_in(&dir, key, local, || panic!("should hit cache")).expect("cached");
        assert!(hit2);
        assert_eq!(md2, md);

        std::fs::remove_dir_all(&dir).ok();
    }
}
