# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains an **intelligent adaptive teaching system** (智能教学系统) built on Claude Desktop + MCP servers. The primary design document is `智能教学系统架构框架.md`; the MCP server is fully implemented in `mcp_server/`.

## Architecture

The system uses a four-layer stack:

| Layer | Responsibility |
|-------|---------------|
| Teaching Layer | Claude decides teaching strategy dynamically per session |
| State Layer | Student profile, mastery levels, misconceptions, learning history (MCP-managed) |
| Evidence Layer | Learning signals, error types, confidence scores (MCP-managed) |
| Knowledge Layer | Concept graphs, task maps, raw materials, assessment criteria |

**Two operating modes share the same knowledge base and student state:**
- **Structured Teaching Mode** — Claude drives a full teaching loop (outline → explanation → questions → exercises → feedback → tracking)
- **Instant Assistant Mode** — student-initiated Q&A, Claude retrieves context and updates state silently

**Core design principle:** The system does not dictate a learning path. It tracks where the student goes and adapts. Teaching strategy is determined entirely by Claude at runtime based on current student state.

## MCP Server Interface

When implementing the MCP server, these are the planned tool signatures:

**Knowledge base:** `search_concepts(query)`, `get_prerequisites(concept)`, `get_exercises(concept, difficulty)`, `get_raw_material(concept)`, `get_context_for_query(query)`, `get_page_image(source_id, page)`, `get_study_questions(query)`, `get_chapter_study_questions(chapter)`

**State management:** `get_student_profile()`, `get_knowledge_graph_status()`, `get_learning_history(n_sessions)`, `update_concept_signal(concept, signal, error_type, confidence)`, `update_student_profile(field, value)`

**Session recording:** `log_session_summary(summary)`, `mark_concept_status(concept, mastery)`

### get_page_image

`get_page_image(source_id, page)` renders a single PDF page as an image using PyMuPDF and returns it to Claude.

- `source_id`: chapter ID (`"ch01"`, `"ch02"`, ..., `"quiz"`). Maps to the PDF file via `build_progress.json`.
- `page`: 1-indexed PDF page number within that chapter's file.

**Page number conventions:**
- `ch01`: `page_ref` = printed slide number (ch01 starts at slide 1, so they match directly).
- `ch02`–`ch20`: `page_ref` = printed slide number − chapter start offset. E.g. ch02 slides 35–72 → `page_ref` 1–38 (offset = 34).
- `quiz`: `page_ref` = page number as printed in `AltfragenBiochemie.pdf` (1–24).

**When to call it:** Each slide and exercise in the knowledge base JSON files has a `page_ref` field. When `has_key_figure: true`, the original page contains a structural diagram (chemical structure, reaction pathway, biological diagram) that is difficult to convey in text alone. Claude should call `get_page_image` and show the student the original slide whenever the visual would materially help understanding.

## Key Data Structures

### Knowledge base JSON fields (slides and exercises)

| Field | Type | Meaning |
|-------|------|---------|
| `page_ref` | int or int[] | PDF page number(s) within the chapter file (1-indexed). Always present. |
| `has_key_figure` | bool | True when the page contains a structural/pathway diagram worth showing the student. Absent means false. |

### Concept mastery scale

Concept mastery uses a four-level scale: `none → partial → solid → transferred`

The student profile tracks: autonomy level, learning style, pace, active chapters, open misconceptions, and per-concept status objects.

Session summaries record: mode, topics covered, teaching strategy used, unresolved issues, and learning signals — this is what persists cross-session memory.

## Knowledge Base Sources

| Source | File | Type | Count |
|--------|------|------|-------|
| `ch01`–`ch20`, `ch16b` | chapter N_2018.pdf (+ ch16 AW version) | lecture slides | 618 slides |
| `quiz` | AltfragenBiochemie.pdf + past exams (2013–2017) | graded exercises with model answers | 38 exercises |
| `problem_set` | Problem Set all (1-20).doc | chapter study questions (no answers) | 306 questions |

- **Exercises** (`quiz.json`) — loaded into `kb.exercises`, searched via `search_exercises()` / `get_exercises()`
- **Study questions** (`problem_set.json`) — loaded into `kb.study_questions`, searched via `search_study_questions()` / `get_study_questions_for_chapter()`
- Study questions have no model answers; Claude answers them using KB slide content

## Semantic Search Index

The knowledge base uses **hybrid search**: semantic retrieval (fastembed + pre-built embeddings) re-ranked by keyword overlap.

**Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim, multilingual — supports Chinese queries against English slide content).

**Index files** (in `knowledge_base/embeddings/`):
- `slides.npy` — L2-normalised float32 matrix (618 × 384)
- `slides_meta.json` — slide metadata aligned row-for-row with the matrix

**To rebuild the index** after editing any `knowledge_base/pages/ch*.json`:
```
W:\anaconda\envs\study-mcp\python.exe mcp_server\build_index.py
```

The first run downloads ~120 MB (model ONNX weights); subsequent runs use the fastembed cache. If the index is out of sync (slide count mismatch), `kb.py` logs a warning and falls back to keyword-only search automatically.

**Hybrid score formula:** `0.7 × semantic_norm + 0.3 × keyword_norm` over the top-60 semantic candidates.

## Environment

- **Conda environment:** `study-mcp` (`W:\anaconda\envs\study-mcp\python.exe`)
- **MCP server entry point:** `W:\work\study\mcp_server\server.py`
- **Claude Desktop config:** `C:\Users\Administrator\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Claude\claude_desktop_config.json`
- **Run tests:** `W:\anaconda\envs\study-mcp\python.exe -m pytest mcp_server\tests.py -v`

Always use the `study-mcp` conda environment when running or debugging the MCP server.

## Operational Constraints

- All data stays local — no cloud storage. MCP servers run on the student's machine.
- The system is domain-agnostic; no subject-specific logic should be hardcoded.
- Only record evidence that Claude actually needs to make a teaching decision (evidence minimalism).
