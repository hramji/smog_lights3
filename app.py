# app.py — SMOG-lights: multilingual LLM readability (textstat) web app (processed vs unprocessed)
# Run locally:
#   pip install -r requirements.txt
#   streamlit run app.py
import io
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

try:
    import textstat  # noqa: F401  (imported for the install check)
    import readability_core as rc
except ImportError as e:
    st.error(f"Missing dependency ({e.name}). In a terminal run: pip install -r requirements.txt")
    st.stop()

# ----------------- Helpers -----------------
AUTO = "Auto-detect per cell"
FIXED = "Same language for every cell"

def lang_label(code: str) -> str:
    return f"{rc.LANGUAGES[code].name} ({code})" if code != rc.OTHER else rc.LANGUAGES[code].name

def resolve_language(text: str, mode: str, default_lang: str, hint: Any = None) -> Dict[str, Any]:
    """Pick the language for one cell: explicit language column > detection > default."""
    code = rc.normalize_lang_code(hint)
    if code:
        return {"language": code, "language_source": "column", "detected_language": None, "detection_confidence": None}
    if mode == AUTO:
        d = rc.detect_language(rc.clean_text(text, strip_markdown=True))
        return {"language": d.code or default_lang,
                "language_source": "detected" if d.code else "fallback",
                "detected_language": d.name if d.code else None,
                "detection_confidence": round(d.confidence, 3)}
    return {"language": default_lang, "language_source": "selected", "detected_language": None, "detection_confidence": None}

def score_cells(cells: List[Tuple[Dict[str, Any], str, Any]], opts: Dict[str, Any]) -> pd.DataFrame:
    """cells: (id columns, text, language hint). Returns one row per cell."""
    if opts["mode"] == AUTO and "detector_warm" not in st.session_state:
        # lingua loads its language models on first use (~15 s on a fresh server)
        with st.spinner("Loading the language detector (first run only, ~15 seconds)…"):
            rc.detect_language("warm up the detector")
        st.session_state["detector_warm"] = True
    rows = []
    bar = st.progress(0.0, text="Scoring…") if len(cells) > 20 else None
    for i, (ids, text, hint) in enumerate(cells):
        lang = resolve_language(text, opts["mode"], opts["default_lang"], hint)
        metrics = rc.score_text(text, lang["language"], opts["strip_md"], opts["legacy"],
                                headline=opts["headlines"].get(lang["language"]),
                                ignore_short_sentences=opts["ignore_short"],
                                target_grade=opts["target_grade"],
                                extras=opts["extras"].get(lang["language"]))
        preview = " ".join(str(text).split())
        rows.append({**ids, "text_preview": preview[:80] + ("…" if len(preview) > 80 else ""), **lang, **metrics})
        if bar and (i % 10 == 0 or i == len(cells) - 1):
            bar.progress((i + 1) / len(cells), text=f"Scoring… {i + 1}/{len(cells)}")
    if bar:
        bar.empty()
    df = pd.DataFrame(rows)
    leading = list(cells[0][0].keys()) + ["text_preview", "language", "language_source",
                                          "detected_language", "detection_confidence"]
    return df[rc.ordered_columns(list(df.columns), leading)]

def _mean(s: pd.Series) -> float:
    # Columns can mix numbers / booleans with blanks (e.g. a language without a grade)
    return pd.to_numeric(s.dropna().astype(float), errors="coerce").mean()

def summarize(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    g = df.groupby(by + ["headline_metric"], dropna=False)
    out = g.agg(cells=("headline_score_processed", "size"),
                mean_headline_processed=("headline_score_processed", "mean"),
                mean_headline_unprocessed=("headline_score_unprocessed", "mean"),
                mean_difficulty_level_processed=("difficulty_level_processed", "mean"),
                mean_consensus_level_processed=("consensus_level_processed", "mean"),
                mean_grade_processed=("headline_grade_processed", _mean),
                share_meeting_target_processed=("meets_target_processed", _mean),
                metric2=("metric2", "first"),
                mean_metric2_processed=("metric2_score_processed", _mean),
                metric3=("metric3", "first"),
                mean_metric3_processed=("metric3_score_processed", _mean)).reset_index()
    out.insert(0, "language_name", out["language"].map(lambda c: rc.LANGUAGES[c].name))
    return out.round(2)

def to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as ew:
        for name, df in sheets.items():
            df.to_excel(ew, index=False, sheet_name=name[:31])
    buffer.seek(0)
    return buffer.read()

@st.cache_data(show_spinner=False)
def read_upload(data: bytes, name: str, sheet: Optional[str]) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(data))
    return pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0)

@st.cache_data(show_spinner=False)
def sheet_names(data: bytes) -> List[str]:
    return pd.ExcelFile(io.BytesIO(data)).sheet_names

def is_text_column(s: pd.Series) -> bool:
    # pandas ≥3 stores text as the 'str' dtype rather than object
    return s.dtype == object or pd.api.types.is_string_dtype(s.dtype)

def render_results(key: str, file_stem: str, extra_sheets: Optional[Dict[str, pd.DataFrame]] = None) -> None:
    res = st.session_state.get(key)
    if res is None:
        return
    df, summary = res["df"], res["summary"]
    st.success(res["message"])
    counts = df["language"].value_counts()
    st.markdown("**Scored as:** " + " · ".join(
        f"{rc.LANGUAGES[c].name} ({n} cell{'s' if n != 1 else ''})" for c, n in counts.items()))
    chosen = res.get("chosen")
    if chosen and chosen[0] == AUTO and chosen[1] != rc.OTHER:
        other = int((df["language"] != chosen[1]).sum())
        if other:
            st.warning(f"You picked {rc.LANGUAGES[chosen[1]].name}, but {other} cell(s) were detected as "
                       f"another language and scored with that language's formulas. To score every cell "
                       f"as {rc.LANGUAGES[chosen[1]].name}, choose 'Same language for every cell' in the "
                       f"sidebar and compute again.")
    if chosen and chosen[2] and (df["language"] != "en").any():
        st.info("SMOG / Flesch-Kincaid columns on non-English cells come from 'Also add English and "
                "Spanish formulas' in the sidebar. Untick it for language-specific results only.")
    if (df["language_source"] == "fallback").any():
        n = int((df["language_source"] == "fallback").sum())
        st.info(f"{n} cell(s) were too short or ambiguous to detect and used the default language "
                f"(language_source = 'fallback').")

    st.markdown("**Summary** (headline score = the chosen formula for each language; grade = its "
                "US grade equivalent; share meeting target = fraction of cells at or below the "
                "target grade; consensus level = median 1–5 level across that language's formulas)")
    st.dataframe(summary, width="stretch", hide_index=True)
    st.markdown("**Per-cell results**")
    st.dataframe(df, width="stretch", hide_index=True)

    sheets = {"Results": df, "Summary": summary, **(extra_sheets or {})}
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("⬇️ Download CSV", data=df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{file_stem}.csv", mime="text/csv", key=f"{key}_csv")
    with col2:
        st.download_button("⬇️ Download Excel", data=to_excel_bytes(sheets), file_name=f"{file_stem}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           key=f"{key}_xlsx")

    st.markdown("**For statistics:** one row per scored cell, identifier columns, then numbers "
                "only (processed text; true/false as 1/0), with a codebook sheet.")
    with_raw = st.checkbox("Also include unprocessed values (columns ending in _raw)", value=False,
                           key=f"{key}_raw")
    data = rc.numeric_export(df, include_unprocessed=with_raw)
    st.download_button("⬇️ Statistics-ready Excel (numbers only)",
                       data=to_excel_bytes({"Data": data, "Codebook": rc.export_codebook(data.columns)}),
                       file_name=f"{file_stem}_stats.xlsx", key=f"{key}_stats",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ----------------- UI -----------------
st.set_page_config(page_title="SMOG-lights — multilingual readability", layout="wide")
st.title("SMOG-lights — multilingual readability (raw vs processed)")

LANG_CODES = list(rc.LANGUAGES)

with st.sidebar:
    st.header("Options")
    st.subheader("Language")
    can_detect = rc.detection_available()
    mode = st.radio("How to choose the language", [AUTO, FIXED], index=0 if can_detect else 1,
                    disabled=not can_detect,
                    help="Auto-detect scores each cell in the language it is written in, whatever you pick "
                         "below. To force one language's formulas on every cell, choose 'Same language for "
                         "every cell'.")
    if not can_detect:
        st.caption("Auto-detect needs `pip install lingua-language-detector`.")
    default_lang = st.selectbox(
        "Fallback language (only for cells too short to detect)" if mode == AUTO else "Score every cell as",
        options=LANG_CODES, index=LANG_CODES.index("es"), format_func=lang_label,
        help="With auto-detect this does NOT override detection: it is only used for cells too short "
             "or ambiguous to detect.")

    legacy = st.checkbox(
        "Also add English and Spanish formulas (SMOG, Flesch-Kincaid…) to every language", value=False,
        help="Adds SMOG, Flesch-Kincaid, Fernández-Huerta, etc. to cells in every language, as the "
             "first version of the app did. Leave off for Spanish-only, French-only… results: these "
             "formulas are calibrated for English or Spanish, so they are rough comparisons elsewhere.")
    st.divider()
    strip_md = st.checkbox("Strip Markdown (**bold**, _italics_, # headings, links)", value=True)
    st.caption("Every metric is computed twice: *_unprocessed* (raw) and *_processed* "
               "(every line without end punctuation — bullets, numbered lists, headings — gets a "
               "full stop so each counts as a sentence).")
    count_short = st.checkbox(
        "Count 1–2 word sentences", value=False,
        help="textstat does not count sentences of two words or fewer (e.g. a bullet like "
             "'Drink water.'), although their words still count, which makes text look harder. "
             "Off = textstat's behaviour, matching earlier results.")

    target_grade = st.number_input(
        "Target grade level", min_value=1, max_value=16, value=6, step=1,
        help="`meets_target` is true when the headline formula's grade equivalent is at or "
             "below this grade. Patient materials are commonly aimed at 6th grade or below. "
             "Flesch-family scores are converted with Flesch's table (80+ ≈ 6th grade or below).")

    st.divider()
    st.subheader("Formulas")
    st.caption("Every formula calibrated for a cell's language is computed, each with a 1–5 "
               "`*_level_*` column (1 = easiest). `consensus_level` is the median across them; "
               "the headline formula below also gets a labelled difficulty band.")
    headlines: Dict[str, str] = {}
    extras: Dict[str, Tuple[str, ...]] = {}
    with st.expander("Metrics per language (headline + 2)"):
        st.caption("The headline and two more formulas appear in the Summary and the "
                   "'Original + scores' sheet. Every formula is still in the per-cell results.")
        for code in LANG_CODES:
            options = rc.formula_options(code)
            if len(options) > 1:
                default = rc.LANGUAGES[code].headline
                headlines[code] = st.selectbox(
                    lang_label(code), options, index=options.index(default) if default in options else 0,
                    format_func=lambda k: rc.METRICS_BY_KEY[k].label, key=f"headline_{code}")
                others = [k for k in options if k != headlines[code]]
                extras[code] = tuple(st.multiselect(
                    "Plus", others, default=[k for k in rc.default_extra_metrics(code) if k in others],
                    max_selections=2, format_func=lambda k: rc.METRICS_BY_KEY[k].label,
                    key=f"extras_{code}"))
    with st.expander("Formula reference"):
        st.dataframe(pd.DataFrame([
            {"formula": m.label, "column": m.key,
             "languages": ", ".join(sorted(m.langs)) if m.langs else "all",
             "source": rc.REFERENCES.get(m.key, ("", ""))[0],
             "audit": rc.REFERENCES.get(m.key, ("", ""))[1]}
            for m in rc.METRICS if m.formula]), hide_index=True, width="stretch")

opts = {"mode": mode, "default_lang": default_lang, "strip_md": strip_md, "legacy": legacy,
        "headlines": headlines, "extras": extras, "ignore_short": not count_short,
        "target_grade": target_grade}

@st.cache_resource(show_spinner="Downloading the English syllable dictionary…")
def english_dictionary_ready() -> bool:
    return rc.english_dictionary_ok(download=True)

if not english_dictionary_ready() and (default_lang == "en" or mode == AUTO):
    st.warning("NLTK's English pronunciation dictionary (cmudict) is not available, so English syllable "
               "metrics (SMOG, Flesch…) will be blank. Run: `python -m nltk.downloader cmudict`")

paste_tab, file_tab = st.tabs(["📋 Paste text", "📁 Upload file"])

# --------- Paste Tab ---------
with paste_tab:
    st.subheader("Paste text")
    paste_mode = st.radio("Paste handling", options=["Each line = one cell", "Entire block = one cell"],
                          index=0, horizontal=True, key="paste_mode_choice")
    text_block = st.text_area(
        "Paste here", height=300,
        placeholder=("If 'Each line = one cell', paste one cell per line.\n"
                     "If 'Entire block = one cell', paste the whole output exactly as-is."))
    if st.button("Compute metrics for pasted text", type="primary"):
        if paste_mode == "Entire block = one cell":
            rows = [text_block] if text_block.strip() else []
        else:
            rows = [r for r in text_block.splitlines() if r.strip()]
        if not rows:
            st.session_state.pop("paste_results", None)
            st.warning("No non-empty text detected.")
        else:
            out_df = score_cells([({"row": i}, cell, None) for i, cell in enumerate(rows, start=1)], opts)
            st.session_state["paste_results"] = {"chosen": (mode, default_lang, legacy),
                "df": out_df, "summary": summarize(out_df, ["language"]),
                "message": f"Scored {len(out_df)} row(s)"}
    render_results("paste_results", "readability_paste")

# --------- File Tab ---------
with file_tab:
    st.subheader("Upload Excel/CSV and pick columns")
    up = st.file_uploader("Choose an Excel (.xlsx/.xls) or CSV file", type=["xlsx", "xls", "csv"])
    if up is not None:
        data = up.getvalue()
        try:
            sheet = None
            if not up.name.lower().endswith(".csv"):
                names = sheet_names(data)
                sheet = st.selectbox("Sheet", names) if len(names) > 1 else names[0]
            df = read_upload(data, up.name, sheet)
        except Exception as e:
            st.error(f"Failed to read file: {e}")
            st.stop()

        st.write("Preview:")
        st.dataframe(df.head(20), width="stretch")

        text_candidates = [c for c in df.columns if is_text_column(df[c])]
        # Default to the column with the longest text, not the first one (often an id or language code)
        longest = sorted(text_candidates, key=lambda c: -df[c].dropna().astype(str).str.len().mean())[:1]
        sel_cols = st.multiselect("Select columns to score", options=text_candidates, default=longest)
        lang_col = st.selectbox(
            "Language column (optional)", options=[None] + [c for c in df.columns if c not in sel_cols],
            format_func=lambda c: "— none —" if c is None else str(c),
            help="A column holding a language code or name per row (e.g. 'es', 'fr-CA', 'German'). "
                 "Overrides detection for those rows; unrecognised values fall back to the setting in the sidebar.")

        # Short, non-empty columns (prompt style, prompt #, condition…) identify each row
        others = [c for c in df.columns if c not in sel_cols]
        short = [c for c in others if df[c].notna().any() and c != lang_col
                 and df[c].dropna().astype(str).str.len().mean() <= 60]
        id_cols = st.multiselect(
            "Identifier columns to keep with each score", options=others, default=short,
            help="Copied into the results next to every score, e.g. prompt style, prompt #, condition. "
                 "A `run` column numbers repeated rows with the same identifiers (1, 2, 3…).")
        fill_down = st.checkbox(
            "Fill blank identifier cells from the row above", value=True,
            help="For labels written only on the first row of a group, such as the condition.")

        if st.button("Compute metrics for selected columns", type="primary"):
            if not sel_cols:
                st.warning("Pick at least one column.")
            else:
                ids_df = df[id_cols].ffill() if fill_down else df[id_cols]
                run = (ids_df.astype(str).groupby(id_cols, sort=False).cumcount() + 1
                       if id_cols else None)
                cells = []
                for c in sel_cols:
                    series = df[c].fillna("").astype(str)
                    for idx, txt in series.items():
                        if txt.strip():
                            hint = df.at[idx, lang_col] if lang_col is not None else None
                            # row_index: 1-based data row; sheet_row: row number in Excel (header = row 1)
                            ids = {"file": up.name, "sheet": sheet or "",
                                   "row_index": int(idx) + 1, "sheet_row": int(idx) + 2,
                                   **{str(k): ids_df.at[idx, k] for k in id_cols}}
                            if run is not None:
                                ids["run"] = int(run.at[idx])
                            ids["column"] = c
                            cells.append((ids, txt, hint))
                if not cells:
                    st.session_state.pop("file_results", None)
                    st.warning("No non-empty cells in selected columns.")
                else:
                    out_df = score_cells(cells, opts)
                    # Original sheet with the headline score appended next to each scored column
                    annotated = df.copy()
                    for c in sel_cols:
                        part = out_df[out_df["column"] == c].set_index(out_df[out_df["column"] == c]["row_index"] - 1)
                        pos = annotated.columns.get_loc(c) + 1
                        for j, (src, suffix) in enumerate([("language", "language"),
                                                           ("headline_metric", "headline metric"),
                                                           ("headline_score_processed", "headline score"),
                                                           ("metric2", "metric 2"),
                                                           ("metric2_score_processed", "metric 2 score"),
                                                           ("metric3", "metric 3"),
                                                           ("metric3_score_processed", "metric 3 score"),
                                                           ("headline_grade_processed", "grade"),
                                                           ("meets_target_processed", "meets target"),
                                                           ("difficulty_processed", "difficulty"),
                                                           ("consensus_level_processed", "consensus level")]):
                            annotated.insert(pos + j, f"{c} | {suffix}", part[src].reindex(annotated.index))
                    st.session_state["file_results"] = {"chosen": (mode, default_lang, legacy),
                        "df": out_df, "summary": summarize(out_df, ["column", "language"]),
                        "annotated": annotated,
                        "message": f"Scored {len(out_df)} cells across {len(sel_cols)} column(s)"}

        if "file_results" in st.session_state:
            render_results("file_results", "readability_file",
                           {"Original + scores": st.session_state["file_results"]["annotated"]})
