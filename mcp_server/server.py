"""
Biochemistry I MCP Server (CHE.147, TU Graz)

Tools expose:
  - Knowledge base search over extracted lecture slides + quiz exercises
  - Student state management (profile, concept mastery, session logs)
  - PDF page rendering for key diagrams

Run via: python server.py
Or register in claude_desktop_config.json (see README).
"""

import json
import sys
from pathlib import Path

# Ensure sibling modules are importable regardless of cwd
sys.path.insert(0, str(Path(__file__).parent))

from mcp.server.fastmcp import FastMCP
from kb import KnowledgeBase
from db import StudentDB
from renderer import PDFRenderer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_BASE = Path(__file__).parent.parent
KB_DIR   = _BASE / "knowledge_base"
PDF_DIR  = _BASE / "data" / "biochemistry I - pdf files"
DB_PATH  = _BASE / "student_data" / "student.db"

# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------
mcp = FastMCP(
    "biochemistry-tutor",
    instructions=(
        "You are an intelligent tutor for Biochemistry I (CHE.147, TU Graz). "
        "Use the tools to retrieve course content, track student mastery, and log sessions. "
        "Call get_page_image whenever has_key_figure is true — show the student the original diagram."
    ),
)

kb       = KnowledgeBase(str(KB_DIR))
db       = StudentDB(str(DB_PATH))
renderer = PDFRenderer(str(PDF_DIR), str(KB_DIR))

# ---------------------------------------------------------------------------
# Knowledge-base tools
# ---------------------------------------------------------------------------

@mcp.tool()
def search_concepts(query: str) -> str:
    """Search lecture slides for content matching query. Returns up to 5 most relevant slides."""
    return json.dumps(kb.search(query, n=5), ensure_ascii=False, indent=2)


@mcp.tool()
def get_context_for_query(query: str) -> str:
    """Return combined teaching context (slides + graded exercises + study questions) relevant to query. Call before explaining a topic."""
    return json.dumps(kb.get_context_for_query(query), ensure_ascii=False, indent=2)


@mcp.tool()
def get_chapter_slides(chapter: str) -> str:
    """Return all slides for a chapter in order (e.g. 'ch12'). Use in structured teaching mode to browse a full chapter."""
    return json.dumps(kb.get_chapter_slides(chapter), ensure_ascii=False, indent=2)


@mcp.tool()
def get_raw_material(concept: str) -> str:
    """Return all slides that directly teach a concept (exact concept-tag match)."""
    return json.dumps(kb.get_by_concept(concept), ensure_ascii=False, indent=2)


@mcp.tool()
def get_prerequisites(concept: str) -> str:
    """Return prerequisite concepts (from slides earlier in the course) for a given concept."""
    return json.dumps(kb.get_prerequisites(concept), ensure_ascii=False, indent=2)


@mcp.tool()
def get_exercises(concept: str, difficulty: str = "any") -> str:
    """Return practice exercises from the exam question bank related to concept."""
    results = kb.search_exercises(concept, n=5)
    if difficulty != "any":
        results = [e for e in results if e.get("difficulty") == difficulty]
    return json.dumps(results, ensure_ascii=False, indent=2)


@mcp.tool()
def get_study_questions(query: str) -> str:
    """Return study questions from the official course problem set matching query."""
    return json.dumps(kb.search_study_questions(query, n=8), ensure_ascii=False, indent=2)


@mcp.tool()
def get_chapter_study_questions(chapter: str) -> str:
    """Return all study questions for a chapter (e.g. 'ch12'). Use for chapter review."""
    return json.dumps(kb.get_study_questions_for_chapter(chapter), ensure_ascii=False, indent=2)


@mcp.tool()
def get_page_image(source_id: str, page: int):
    """
    Render a PDF slide as an image.
    source_id: chapter id ('ch01'–'ch20', 'ch16b') or 'quiz'.
    page: 1-indexed page number within that chapter's PDF file (= page_ref field in slide data).
    """
    return renderer.render(source_id, page)


# ---------------------------------------------------------------------------
# Student-state tools
# ---------------------------------------------------------------------------

@mcp.tool()
def get_student_profile() -> str:
    """Return the current student profile (autonomy_level, learning_style, pace, etc.)."""
    return json.dumps(db.get_profile(), ensure_ascii=False, indent=2)


@mcp.tool()
def get_knowledge_graph_status() -> str:
    """Return mastery level of all tracked concepts. Scale: none → partial → solid → transferred."""
    return json.dumps(db.get_all_mastery(), ensure_ascii=False, indent=2)


@mcp.tool()
def get_learning_history(n_sessions: int = 5) -> str:
    """Return the last n_sessions session summaries."""
    return json.dumps(db.get_sessions(n_sessions), ensure_ascii=False, indent=2)


@mcp.tool()
def update_concept_signal(
    concept: str,
    signal: str,
    error_type: str = "",
    confidence: float = 0.5,
) -> str:
    """
    Record a learning signal for a concept and recompute mastery.
    signal: 'correct' | 'incorrect' | 'hint_needed'
    error_type: optional, e.g. 'misconception', 'recall_failure', 'terminology_confusion'
    confidence: 0.0–1.0, Claude's estimate of answer quality
    Returns updated mastery level.
    """
    new_mastery = db.update_signal(concept, signal, error_type, confidence)
    return json.dumps({"concept": concept, "new_mastery": new_mastery})


@mcp.tool()
def update_student_profile(field: str, value: str) -> str:
    """
    Update a field in the student profile.
    Common fields: autonomy_level (low/medium/high), learning_style, pace (slow/medium/fast),
    active_chapters (JSON array), open_misconceptions (JSON array).
    """
    db.update_profile(field, value)
    return json.dumps({"updated": field, "value": value})


# ---------------------------------------------------------------------------
# Session-recording tools
# ---------------------------------------------------------------------------

@mcp.tool()
def log_session_summary(summary: str) -> str:
    """
    Persist a session summary as JSON.
    Expected keys: mode, topics (list), strategy, unresolved_issues (list), signals (dict).
    Example: '{"mode":"structured","topics":["ATP","glycolysis"],"strategy":"worked_example",...}'
    """
    session_id = db.log_session(summary)
    return json.dumps({"session_id": session_id, "logged": True})


@mcp.tool()
def mark_concept_status(concept: str, mastery: str) -> str:
    """
    Directly set a concept's mastery level (teacher override or self-report).
    mastery: 'none' | 'partial' | 'solid' | 'transferred'
    """
    db.set_mastery(concept, mastery)
    return json.dumps({"concept": concept, "mastery": mastery})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
