"""
Regression test suite for the Biochemistry I MCP server.

Run:
    W:\\anaconda\\envs\\study-mcp\\python.exe -m pytest tests.py -v

Covers:
  - KnowledgeBase: loading, semantic search, keyword fallback, concept lookup
  - StudentDB: mastery state machine, profile, session logs
  - PDFRenderer: source map, render, error cases
"""

import sys
import json
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

BASE    = Path(__file__).parent.parent
KB_DIR  = BASE / "knowledge_base"
PDF_DIR = BASE / "data" / "biochemistry I - pdf files"


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def kb():
    from kb import KnowledgeBase
    return KnowledgeBase(str(KB_DIR))


@pytest.fixture()
def db(tmp_path):
    from db import StudentDB
    return StudentDB(str(tmp_path / "test.db"))


@pytest.fixture(scope="module")
def renderer():
    from renderer import PDFRenderer
    return PDFRenderer(str(PDF_DIR), str(KB_DIR))


# ============================================================
# KnowledgeBase — loading
# ============================================================

class TestKBLoading:
    def test_slide_count(self, kb):
        # Regression anchor: update this number whenever slides are intentionally added/removed
        assert len(kb.slides) == 618

    def test_exercise_count(self, kb):
        assert len(kb.exercises) == 38

    def test_study_question_count(self, kb):
        assert len(kb.study_questions) == 306

    def test_study_questions_have_required_fields(self, kb):
        for q in kb.study_questions:
            for field in ("id", "question", "chapter", "type"):
                assert field in q, f"study_question missing field '{field}': {q}"

    def test_study_questions_span_all_chapters(self, kb):
        chapters = {q["chapter"] for q in kb.study_questions}
        for n in range(1, 21):
            assert f"ch{n:02d}" in chapters, f"ch{n:02d} missing from study_questions"

    def test_search_study_questions_returns_results(self, kb):
        results = kb.search_study_questions("glycolysis ATP", n=5)
        assert len(results) > 0

    def test_search_study_questions_empty_query(self, kb):
        assert kb.search_study_questions("") == []

    def test_get_chapter_study_questions(self, kb):
        results = kb.get_study_questions_for_chapter("ch12")
        assert len(results) > 0
        assert all(q["chapter"] == "ch12" for q in results)

    def test_all_slides_have_required_fields(self, kb):
        required = {"title", "content", "concepts", "page_ref", "_source", "_chapter_title"}
        for slide in kb.slides:
            missing = required - slide.keys()
            assert not missing, (
                f"Slide {slide.get('slide')} in {slide.get('_source')} is missing fields: {missing}"
            )

    def test_all_slide_concepts_are_lists(self, kb):
        for slide in kb.slides:
            assert isinstance(slide.get("concepts"), list), (
                f"Slide {slide.get('slide')} in {slide.get('_source')}: 'concepts' is not a list"
            )

    def test_slides_span_all_chapters(self, kb):
        sources = {s["_source"] for s in kb.slides}
        expected = {f"ch{n:02d}" for n in range(1, 21)} | {"ch16b"}
        missing = expected - sources
        assert not missing, f"These chapter sources are absent from loaded slides: {missing}"

    def test_page_refs_are_valid(self, kb):
        # page_ref may be an int or a list of ints (some slides span multiple PDF pages)
        for slide in kb.slides:
            pr = slide.get("page_ref")
            if isinstance(pr, list):
                assert pr and all(isinstance(p, int) and p >= 1 for p in pr), (
                    f"Slide {slide.get('slide')} in {slide.get('_source')} has invalid page_ref list: {pr!r}"
                )
            else:
                assert isinstance(pr, int) and pr >= 1, (
                    f"Slide {slide.get('slide')} in {slide.get('_source')} has invalid page_ref: {pr!r}"
                )


# ============================================================
# KnowledgeBase — semantic search
# ============================================================

class TestSemanticSearch:
    def test_index_is_available(self, kb):
        assert kb._sem.available, (
            "Semantic index is not loaded. Run build_index.py to generate it."
        )

    def test_returns_requested_count(self, kb):
        for n in (1, 3, 5):
            results = kb.search("ATP synthesis", n=n)
            assert len(results) == n

    def test_result_has_all_required_fields(self, kb):
        r = kb.search("glycolysis", n=1)[0]
        for field in ("source", "chapter", "slide", "title", "content",
                      "concepts", "page_ref", "has_key_figure", "score"):
            assert field in r, f"Search result missing field '{field}'"

    def test_scores_are_valid_cosine_values(self, kb):
        for r in kb.search("metabolism", n=10):
            assert -1.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"

    # --- pinned regression results ---

    def test_g6pdh_malaria_top_result(self, kb):
        # Very specific query — must hit the G6PDH/malaria adaptation slide in ch13
        top = kb.search("G6PDH deficiency malaria protection", n=1)[0]
        assert top["source"] == "ch13"
        title = top["title"].lower()
        assert "g6pdh" in title or "malaria" in title

    def test_atp_synthase_in_top3(self, kb):
        results = kb.search("ATP synthase F1 F0 proton channel rotary catalysis", n=3)
        sources = {r["source"] for r in results}
        assert sources & {"ch16", "ch16b"}, (
            f"Expected ch16 or ch16b in top-3 for ATP synthase query, got: {sources}"
        )

    def test_urea_cycle_in_results(self, kb):
        results = kb.search("urea cycle ornithine citrulline arginine", n=5)
        sources = [r["source"] for r in results]
        assert "ch18" in sources, (
            f"ch18 (amino acid catabolism) should appear in urea cycle query, got: {sources}"
        )

    # --- cross-lingual (Chinese queries against English content) ---

    def test_chinese_atp_synthesis(self, kb):
        results = kb.search("ATP合成机制", n=3)
        # Top-3 should include at least one ATP synthase / Complex V slide
        assert any(
            "ATP" in r["title"] or "synthase" in r["title"].lower()
            for r in results
        ), f"Chinese ATP合成机制 query failed to find ATP synthase slides. Got: {[r['title'] for r in results]}"

    def test_chinese_urea_cycle(self, kb):
        results = kb.search("尿素循环", n=5)
        assert any(r["source"] == "ch18" for r in results), (
            f"Chinese urea cycle query should find ch18 slides. Got sources: {[r['source'] for r in results]}"
        )

    def test_chinese_glycolysis(self, kb):
        results = kb.search("糖酵解", n=5)
        assert any(r["source"] in ("ch12", "ch13") for r in results), (
            f"Chinese glycolysis query should find ch12/ch13. Got: {[r['source'] for r in results]}"
        )


# ============================================================
# KnowledgeBase — keyword fallback
# ============================================================

class TestKeywordSearch:
    def test_finds_pfk_slides(self, kb):
        results = kb._keyword_search("PFK ATP AMP allosteric", n=5)
        assert len(results) > 0
        assert any("PFK" in r["title"] for r in results), (
            f"Expected a PFK slide in results, got: {[r['title'] for r in results]}"
        )

    def test_empty_query_returns_empty(self, kb):
        assert kb._keyword_search("") == []

    def test_gibberish_query_returns_empty(self, kb):
        assert kb._keyword_search("xyzxyz123notaword") == []

    def test_result_has_score_field(self, kb):
        results = kb._keyword_search("glucose", n=3)
        assert all("score" in r for r in results)


# ============================================================
# KnowledgeBase — concept lookup
# ============================================================

class TestConceptLookup:
    def test_known_concept_tag_returns_results(self, kb):
        results = kb.get_by_concept("PFK_regulation")
        assert len(results) > 0

    def test_result_contains_matching_concept(self, kb):
        results = kb.get_by_concept("PFK_regulation")
        # Results come from slides that have PFK_regulation in their concepts;
        # verify by checking the title or source (get_by_concept omits the concepts field)
        assert all(r["source"] in ("ch12", "ch13") for r in results), (
            f"PFK_regulation slides should be in ch12/ch13, got sources: {[r['source'] for r in results]}"
        )

    def test_unknown_concept_returns_empty(self, kb):
        assert kb.get_by_concept("xyz_totally_unknown_concept_abc") == []

    def test_concept_lookup_case_insensitive(self, kb):
        a = kb.get_by_concept("pfk_regulation")
        b = kb.get_by_concept("PFK_REGULATION")
        c = kb.get_by_concept("PFK_regulation")
        assert len(a) == len(b) == len(c)

    def test_prerequisites_known_concept(self, kb):
        result = kb.get_prerequisites("PFK_regulation")
        assert result["found"] is True
        assert result["first_taught_in"] == "ch13"
        assert isinstance(result["prerequisites"], list)

    def test_prerequisites_unknown_concept(self, kb):
        result = kb.get_prerequisites("xyz_not_a_concept")
        assert result["found"] is False
        assert result["prerequisites"] == []

    def test_get_context_structure(self, kb):
        ctx = kb.get_context_for_query("glycolysis")
        assert "slides" in ctx and "exercises" in ctx and "study_questions" in ctx
        assert isinstance(ctx["slides"], list)
        assert isinstance(ctx["exercises"], list)
        assert isinstance(ctx["study_questions"], list)
        assert len(ctx["slides"]) > 0

    def test_search_exercises_returns_results(self, kb):
        results = kb.search_exercises("fatty acid oxidation", n=3)
        assert len(results) > 0

    def test_search_exercises_empty_query(self, kb):
        assert kb.search_exercises("") == []


# ============================================================
# StudentDB — mastery state machine
# ============================================================

class TestStudentDB:
    def test_fresh_db_has_default_profile(self, db):
        profile = db.get_profile()
        assert profile["autonomy_level"] == "medium"
        assert profile["pace"] == "medium"
        assert isinstance(profile["active_chapters"], list)
        assert isinstance(profile["open_misconceptions"], list)

    def test_update_profile_persists(self, db):
        db.update_profile("autonomy_level", "high")
        assert db.get_profile()["autonomy_level"] == "high"

    def test_fresh_db_has_no_mastery_rows(self, db):
        assert db.get_all_mastery() == []

    def test_first_correct_gives_partial(self, db):
        # 1 correct, 0 incorrect → ratio=1.0 but correct<3 → partial
        mastery = db.update_signal("concept_a", "correct", confidence=0.9)
        assert mastery == "partial"

    def test_four_corrects_give_solid(self, db):
        for _ in range(4):
            mastery = db.update_signal("concept_b", "correct", confidence=0.9)
        assert mastery == "solid"

    def test_incorrect_prevents_solid(self, db):
        concept = "concept_c"
        for _ in range(3):
            db.update_signal(concept, "correct", confidence=0.8)
        mastery = db.update_signal(concept, "incorrect")
        # 3 correct, 1 incorrect → ratio=0.75 < 0.85 → partial
        assert mastery == "partial"

    def test_zero_signals_stays_none(self, db):
        # hint_needed on brand-new concept: 0 correct, 1 incorrect
        mastery = db.update_signal("concept_d", "hint_needed")
        assert mastery == "none"

    def test_set_mastery_valid_values(self, db):
        for level in ("none", "partial", "solid", "transferred"):
            db.set_mastery("concept_e", level)
            rows = {r["concept"]: r["mastery"] for r in db.get_all_mastery()}
            assert rows["concept_e"] == level

    def test_set_mastery_invalid_raises(self, db):
        with pytest.raises(ValueError):
            db.set_mastery("concept_e", "excellent")

    def test_log_session_returns_int_id(self, db):
        sid = db.log_session('{"mode":"structured","topics":["ATP"]}')
        assert isinstance(sid, int) and sid >= 1

    def test_log_and_retrieve_session(self, db):
        payload = '{"mode":"instant","topics":["glycolysis"],"strategy":"socratic"}'
        db.log_session(payload)
        sessions = db.get_sessions(n=1)
        assert sessions[0]["mode"] == "instant"
        assert "glycolysis" in sessions[0]["summary"]["topics"]

    def test_get_sessions_respects_limit(self, db):
        for i in range(6):
            db.log_session(f'{{"mode":"test","n":{i}}}')
        assert len(db.get_sessions(n=4)) == 4

    def test_log_invalid_json_does_not_raise(self, db):
        # Malformed JSON should be stored gracefully, not crash
        sid = db.log_session("not valid json {{ }")
        assert isinstance(sid, int)

    def test_sessions_ordered_newest_first(self, db):
        for i in range(3):
            db.log_session(f'{{"mode":"test","seq":{i}}}')
        sessions = db.get_sessions(n=3)
        ids = [s["id"] for s in sessions]
        # Most-recently inserted session should appear first (highest id)
        assert ids[0] == max(ids), (
            f"Most recent session (id={max(ids)}) should be first, got order: {ids}"
        )

    def test_transferred_survives_correct(self, db):
        db.set_mastery("concept_f", "transferred")
        mastery = db.update_signal("concept_f", "correct", confidence=0.9)
        assert mastery == "transferred"

    def test_transferred_drops_to_solid_on_incorrect(self, db):
        db.set_mastery("concept_g", "transferred")
        mastery = db.update_signal("concept_g", "incorrect")
        assert mastery == "solid"

    def test_transferred_never_drops_below_solid(self, db):
        # Multiple incorrect answers after transferred — must not go below solid
        db.set_mastery("concept_h", "transferred")
        for _ in range(5):
            mastery = db.update_signal("concept_h", "incorrect")
        assert mastery == "solid"

    def test_avg_confidence_rolling_average(self, db):
        # Feed 3 correct signals with known confidences; verify avg_confidence
        concept = "concept_conf"
        db.update_signal(concept, "correct", confidence=0.6)
        db.update_signal(concept, "correct", confidence=0.8)
        db.update_signal(concept, "correct", confidence=1.0)
        rows = {r["concept"]: r for r in db.get_all_mastery()}
        avg = rows[concept]["avg_confidence"]
        expected = (0.6 + 0.8 + 1.0) / 3
        assert abs(avg - expected) < 0.001, f"Expected avg_confidence≈{expected:.3f}, got {avg}"

    def test_set_mastery_preserves_counts(self, db):
        # Build up some counts, then override mastery — counts must be unchanged
        concept = "concept_preserve"
        for _ in range(3):
            db.update_signal(concept, "correct", confidence=0.8)
        rows = {r["concept"]: r for r in db.get_all_mastery()}
        before = rows[concept]
        db.set_mastery(concept, "transferred")
        rows = {r["concept"]: r for r in db.get_all_mastery()}
        after = rows[concept]
        assert after["mastery"] == "transferred"
        assert after["correct_count"] == before["correct_count"]
        assert after["incorrect_count"] == before["incorrect_count"]
        assert abs(after["avg_confidence"] - before["avg_confidence"]) < 0.001

    def test_context_manager_closes_db(self, tmp_path):
        from db import StudentDB
        with StudentDB(str(tmp_path / "cm_test.db")) as d:
            d.update_profile("pace", "fast")
        # After __exit__, the connection should be closed
        import sqlite3
        try:
            d.conn.execute("SELECT 1")
            assert False, "Expected connection to be closed after context manager exit"
        except Exception:
            pass  # expected — connection closed


# ============================================================
# KnowledgeBase — get_by_concept concepts field
# ============================================================

class TestGetByConceptFields:
    def test_result_includes_concepts_field(self, kb):
        results = kb.get_by_concept("PFK_regulation")
        assert len(results) > 0
        for r in results:
            assert "concepts" in r, f"get_by_concept result missing 'concepts' field: {r}"
            assert isinstance(r["concepts"], list)

    def test_stale_index_disables_semantic(self, tmp_path):
        """If slide count differs from index count, semantic search must be disabled."""
        import json, numpy as np
        from kb import KnowledgeBase

        # Build a minimal fake KB directory
        pages_dir = tmp_path / "pages"
        pages_dir.mkdir()
        emb_dir = tmp_path / "embeddings"
        emb_dir.mkdir()

        # One slide in pages
        (pages_dir / "ch01.json").write_text(json.dumps({
            "source": "ch01", "title": "Test", "slides": [{
                "slide": 1, "title": "Slide 1", "content": "content",
                "concepts": ["test"], "page_ref": 1, "has_key_figure": False,
            }]
        }), encoding="utf-8")

        # Index claims 99 slides — deliberate mismatch
        fake_matrix = np.zeros((99, 4), dtype=np.float32)
        np.save(str(emb_dir / "slides.npy"), fake_matrix)
        (emb_dir / "slides_meta.json").write_text(json.dumps({
            "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "count": 99,
            "slides": [{"source": "ch01", "slide": i} for i in range(99)],
        }), encoding="utf-8")

        kb_stale = KnowledgeBase(str(tmp_path))
        assert not kb_stale._sem.available, (
            "Semantic index should be disabled when count mismatches"
        )


# ============================================================
# PDFRenderer
# ============================================================

class TestRenderer:
    def test_source_map_has_all_chapters(self, renderer):
        keys = set(renderer.source_map.keys())
        expected = {f"ch{i:02d}" for i in range(1, 21)} | {"ch16b", "quiz"}
        missing = expected - keys
        assert not missing, f"Source map is missing: {missing}"

    def test_render_ch01_page2_returns_png(self, renderer):
        img = renderer.render("ch01", 2)
        assert img is not None
        assert img._mime_type == "image/png"
        assert len(img.data) > 5_000  # non-trivial image

    def test_render_page_out_of_range_raises(self, renderer):
        with pytest.raises((ValueError, Exception)):
            renderer.render("ch01", 9999)

    def test_render_unknown_source_raises(self, renderer):
        with pytest.raises(ValueError, match="Unknown source_id"):
            renderer.render("ch99", 1)
