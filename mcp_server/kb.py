"""Knowledge base loader and search over extracted chapter JSON files."""

import json
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Semantic index (fastembed + pre-built .npy embeddings)
# ---------------------------------------------------------------------------

class SemanticIndex:
    """
    Loads a pre-built embedding matrix and metadata produced by build_index.py.
    Falls back silently if the index files are missing or fastembed is not installed.
    """

    def __init__(self, emb_dir: Path):
        self.available = False
        emb_path  = emb_dir / "slides.npy"
        meta_path = emb_dir / "slides_meta.json"
        if not (emb_path.exists() and meta_path.exists()):
            return
        try:
            import numpy as np
            from fastembed import TextEmbedding

            self._np     = np
            self._matrix = np.load(str(emb_path))   # (N, D) float32, L2-normalised
            with open(meta_path, encoding="utf-8") as f:
                info = json.load(f)
            self._meta  = info["slides"]
            self._count = info["count"]
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._model = TextEmbedding(model_name=info["model"])
            self.available = True
        except Exception as exc:
            print(f"[kb] Semantic index unavailable: {exc}", file=sys.stderr)

    def search(self, query: str, n: int = 5) -> list[dict]:
        if not self.available:
            raise RuntimeError("SemanticIndex.search() called but index is not available")
        np = self._np
        qvec = np.array(next(iter(self._model.embed([query]))), dtype=np.float32)
        qvec /= max(float(np.linalg.norm(qvec)), 1e-10)
        scores  = self._matrix @ qvec
        top_idx = np.argsort(scores)[::-1][:n]
        return [{**self._meta[i], "score": round(float(scores[i]), 4)} for i in top_idx]


# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------

class KnowledgeBase:
    def __init__(self, kb_dir: str):
        self.slides: list[dict] = []
        self.exercises: list[dict] = []
        self.study_questions: list[dict] = []
        self._sem = SemanticIndex(Path(kb_dir) / "embeddings")
        self._load(Path(kb_dir) / "pages")
        self._check_index_freshness()

    def _load(self, pages_dir: Path):
        for json_file in sorted(pages_dir.glob("ch*.json")):
            with open(json_file, encoding="utf-8") as f:
                data = json.load(f)
            source = data["source"]
            chapter_title = data.get("title", "")
            for slide in data.get("slides", []):
                slide["_source"] = source
                slide["_chapter_title"] = chapter_title
                self.slides.append(slide)

        quiz_file = pages_dir / "quiz.json"
        if quiz_file.exists():
            with open(quiz_file, encoding="utf-8") as f:
                data = json.load(f)
            for ex in data.get("exercises", []):
                self.exercises.append(ex)

        ps_file = pages_dir / "problem_set.json"
        if ps_file.exists():
            with open(ps_file, encoding="utf-8") as f:
                data = json.load(f)
            for q in data.get("questions", []):
                self.study_questions.append(q)

    def _check_index_freshness(self):
        """Warn and disable the semantic index if it is out of sync with the JSON files."""
        if not self._sem.available:
            return
        idx_count  = self._sem._count
        live_count = len(self.slides)
        if idx_count != live_count:
            print(
                f"[kb] WARNING: semantic index has {idx_count} entries but "
                f"{live_count} slides are loaded. Run build_index.py to rebuild.",
                file=sys.stderr,
            )
            self._sem.available = False
        else:
            print(f"[kb] Semantic index ready: {live_count} slides", file=sys.stderr)

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    def _score_slide(self, slide: dict, terms: list[str]) -> float:
        text = " ".join([
            slide.get("title", ""),
            slide.get("content", ""),
            " ".join(slide.get("concepts", [])),
        ]).lower()
        score = sum(1.0 for t in terms if t in text)
        concepts_flat = " ".join(c.lower().replace("_", " ") for c in slide.get("concepts", []))
        score += sum(1.5 for t in terms if t in concepts_flat)
        return score

    def _score_exercise(self, ex: dict, terms: list[str]) -> float:
        text = " ".join([
            ex.get("question", ""),
            ex.get("answer", ""),
            " ".join(ex.get("concepts", [])),
        ]).lower()
        return sum(1.0 for t in terms if t in text)

    @staticmethod
    def _terms(query: str) -> list[str]:
        return [t.lower() for t in re.findall(r"\w+", query) if len(t) > 1]

    # ------------------------------------------------------------------
    # Public search API
    # ------------------------------------------------------------------

    def search(self, query: str, n: int = 5) -> list[dict]:
        """Return top-n slides for query.

        When the semantic index is available, runs hybrid search:
        semantic retrieval over a larger candidate pool, then re-ranked
        by a combined semantic + keyword score.  Falls back to keyword-only
        when the index is unavailable.
        """
        if self._sem.available:
            return self._hybrid_search(query, n)
        return self._keyword_search(query, n)

    def _hybrid_search(self, query: str, n: int = 5) -> list[dict]:
        """Semantic retrieval + keyword re-ranking."""
        pool = min(n * 4, 60)
        candidates = self._sem.search(query, n=pool)
        if not candidates:
            return []

        terms = self._terms(query)
        if not terms:
            return candidates[:n]

        # Keyword score on candidate text (title + content + concepts)
        def kw(r: dict) -> float:
            text = " ".join([
                r.get("title", ""),
                r.get("content", ""),
                " ".join(r.get("concepts", [])).replace("_", " "),
            ]).lower()
            base  = sum(1.0 for t in terms if t in text)
            bonus = sum(1.5 for t in terms
                        if t in " ".join(c.lower().replace("_", " ")
                                         for c in r.get("concepts", [])))
            return base + bonus

        sem_max = candidates[0]["score"] or 1.0
        kw_scores = [kw(r) for r in candidates]
        kw_max = max(kw_scores) or 1.0

        for r, k in zip(candidates, kw_scores):
            r["score"] = round(
                0.7 * (r["score"] / sem_max) + 0.3 * (k / kw_max), 4
            )

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:n]

    def _keyword_search(self, query: str, n: int = 5) -> list[dict]:
        """Pure keyword overlap (fallback when semantic index is absent)."""
        terms = self._terms(query)
        if not terms:
            return []
        scored = [(self._score_slide(s, terms), s) for s in self.slides]
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, slide in scored[:n]:
            if score <= 0:
                break
            results.append({
                "source":        slide["_source"],
                "chapter":       slide["_chapter_title"],
                "slide":         slide.get("slide"),
                "title":         slide.get("title"),
                "content":       slide.get("content"),
                "concepts":      slide.get("concepts", []),
                "page_ref":      slide.get("page_ref"),
                "has_key_figure": slide.get("has_key_figure", False),
                "score":         round(score, 1),
            })
        return results

    def get_context_for_query(
        self, query: str, n_slides: int = 4, n_exercises: int = 2, n_study_questions: int = 3
    ) -> dict:
        """Combined slides + graded exercises + study questions for a query."""
        return {
            "slides":          self.search(query, n=n_slides),
            "exercises":       self.search_exercises(query, n=n_exercises),
            "study_questions": self.search_study_questions(query, n=n_study_questions),
        }

    def get_chapter_slides(self, chapter: str) -> list[dict]:
        """Return all slides for a chapter source id (e.g. 'ch12'), ordered by slide number."""
        results = [
            {
                "source":        s["_source"],
                "chapter":       s["_chapter_title"],
                "slide":         s.get("slide"),
                "title":         s.get("title"),
                "content":       s.get("content"),
                "concepts":      s.get("concepts", []),
                "page_ref":      s.get("page_ref"),
                "has_key_figure": s.get("has_key_figure", False),
            }
            for s in self.slides if s["_source"] == chapter
        ]
        results.sort(key=lambda x: x["slide"] or 0)
        return results

    def get_by_concept(self, concept: str) -> list[dict]:
        """Return all slides whose concepts list contains concept."""
        concept_norm = concept.lower().replace(" ", "_")
        results = []
        for slide in self.slides:
            if any(concept_norm in c.lower() for c in slide.get("concepts", [])):
                results.append({
                    "source":        slide["_source"],
                    "chapter":       slide["_chapter_title"],
                    "slide":         slide.get("slide"),
                    "title":         slide.get("title"),
                    "content":       slide.get("content"),
                    "concepts":      slide.get("concepts", []),
                    "page_ref":      slide.get("page_ref"),
                    "has_key_figure": slide.get("has_key_figure", False),
                })
        return results

    def get_prerequisites(self, concept: str) -> dict:
        """Return concepts from the slides immediately before the first slide that teaches concept."""
        concept_norm = concept.lower().replace(" ", "_")
        first_idx = next(
            (i for i, s in enumerate(self.slides)
             if any(concept_norm in c.lower() for c in s.get("concepts", []))),
            None,
        )
        if first_idx is None:
            return {"found": False, "concept": concept, "prerequisites": []}

        prereqs: set[str] = set()
        for slide in self.slides[max(0, first_idx - 8): first_idx]:
            prereqs.update(slide.get("concepts", []))
        prereqs.discard(concept)
        prereqs.discard(concept_norm)

        teaching_slide = self.slides[first_idx]
        return {
            "found":           True,
            "concept":         concept,
            "first_taught_in": teaching_slide["_source"],
            "prerequisites":   sorted(prereqs)[:20],
        }

    def search_exercises(self, query: str, n: int = 5) -> list[dict]:
        """Return top-n exercises matching query."""
        terms = self._terms(query)
        if not terms:
            return []
        scored = [(self._score_exercise(e, terms), e) for e in self.exercises]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for score, e in scored[:n] if score > 0]

    def search_study_questions(self, query: str, n: int = 5) -> list[dict]:
        """Return top-n study questions matching query (keyword search over question text)."""
        terms = self._terms(query)
        if not terms:
            return []
        def score(q: dict) -> float:
            text = q.get("question", "").lower()
            return sum(1.0 for t in terms if t in text)
        scored = [(score(q), q) for q in self.study_questions]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [q for s, q in scored[:n] if s > 0]

    def get_study_questions_for_chapter(self, chapter: str) -> list[dict]:
        """Return all study questions for a given chapter source id (e.g. 'ch12')."""
        return [q for q in self.study_questions if q.get("chapter") == chapter]
