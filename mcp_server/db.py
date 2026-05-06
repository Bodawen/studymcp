"""SQLite-backed student state: profile, concept mastery, session logs."""

import json
import sqlite3
from pathlib import Path

MASTERY_LEVELS = ["none", "partial", "solid", "transferred"]

# "transferred" is the highest level and can only be set manually via set_mastery().
# update_signal() tops out at "solid" and will never downgrade a "transferred" concept
# below "solid", even if subsequent answers are incorrect.

SCHEMA = """
CREATE TABLE IF NOT EXISTS student_profile (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS concept_mastery (
    concept         TEXT PRIMARY KEY,
    mastery         TEXT    DEFAULT 'none',
    avg_confidence  REAL    DEFAULT 0.0,
    correct_count   INTEGER DEFAULT 0,
    incorrect_count INTEGER DEFAULT 0,
    last_error_type TEXT    DEFAULT '',
    updated_at      TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS session_logs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    mode         TEXT DEFAULT '',
    summary_json TEXT DEFAULT '{}',
    created_at   TEXT DEFAULT (datetime('now'))
);
"""

PROFILE_DEFAULTS = {
    "autonomy_level": "medium",
    "learning_style": "unknown",
    "pace": "medium",
    "active_chapters": "[]",
    "open_misconceptions": "[]",
}


class StudentDB:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()
        self._init_profile()

    def _migrate(self):
        """Rename legacy 'confidence' column to 'avg_confidence' if needed."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(concept_mastery)")}
        if "confidence" in cols and "avg_confidence" not in cols:
            self.conn.execute(
                "ALTER TABLE concept_mastery RENAME COLUMN confidence TO avg_confidence"
            )

    def close(self):
        """Explicitly close the database connection."""
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _init_profile(self):
        for key, value in PROFILE_DEFAULTS.items():
            self.conn.execute(
                "INSERT OR IGNORE INTO student_profile (key, value) VALUES (?, ?)",
                (key, value),
            )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Student profile
    # ------------------------------------------------------------------

    def get_profile(self) -> dict:
        rows = self.conn.execute("SELECT key, value FROM student_profile").fetchall()
        result = {r["key"]: r["value"] for r in rows}
        for field in ("active_chapters", "open_misconceptions"):
            if field in result:
                try:
                    result[field] = json.loads(result[field])
                except json.JSONDecodeError:
                    pass
        return result

    def update_profile(self, field: str, value: str):
        self.conn.execute(
            "INSERT OR REPLACE INTO student_profile (key, value, updated_at) "
            "VALUES (?, ?, datetime('now'))",
            (field, value),
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Concept mastery
    # ------------------------------------------------------------------

    def get_all_mastery(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM concept_mastery ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def update_signal(
        self, concept: str, signal: str, error_type: str = "", confidence: float = 0.5
    ) -> str:
        row = self.conn.execute(
            "SELECT correct_count, incorrect_count, avg_confidence, mastery "
            "FROM concept_mastery WHERE concept = ?",
            (concept,),
        ).fetchone()

        correct   = row["correct_count"]   if row else 0
        incorrect = row["incorrect_count"] if row else 0
        old_avg   = row["avg_confidence"]  if row else 0.0
        current_mastery = row["mastery"]   if row else "none"

        if signal == "correct":
            correct += 1
        elif signal in ("incorrect", "hint_needed"):
            incorrect += 1

        total = correct + incorrect
        ratio = correct / total if total else 0.0

        # Rolling average confidence (weighted by total signals seen so far)
        avg_confidence = (old_avg * (total - 1) + confidence) / total if total > 0 else confidence

        # Mastery thresholds:
        #   solid  requires ratio >= 0.85 AND correct >= 3 AND avg_confidence >= 0.5
        #          OR ratio >= 0.85 AND correct >= 5  (fallback for low-confidence answers)
        if total == 0 or correct == 0:
            computed = "none"
        elif ratio >= 0.85 and (
            (correct >= 3 and avg_confidence >= 0.5) or correct >= 5
        ):
            computed = "solid"
        else:
            computed = "partial"

        # "transferred" is manually set and must not be silently downgraded.
        # An incorrect answer on a transferred concept drops it to "solid" at most.
        # Once at "solid" with no earned correct answers (was manually set), maintain
        # the solid floor so subsequent incorrects can't erase the prior achievement.
        if current_mastery == "transferred":
            new_mastery = "transferred" if signal == "correct" else "solid"
        elif current_mastery == "solid" and correct == 0:
            new_mastery = "solid"
        else:
            new_mastery = computed

        self.conn.execute(
            "INSERT OR REPLACE INTO concept_mastery "
            "(concept, mastery, avg_confidence, correct_count, incorrect_count, "
            "last_error_type, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
            (concept, new_mastery, avg_confidence, correct, incorrect, error_type),
        )
        self.conn.commit()
        return new_mastery

    def set_mastery(self, concept: str, mastery: str):
        """Directly set mastery level (teacher override or self-report).
        Preserves existing correct/incorrect counts and avg_confidence.
        """
        if mastery not in MASTERY_LEVELS:
            raise ValueError(f"mastery must be one of {MASTERY_LEVELS}")
        # ON CONFLICT DO UPDATE touches only mastery + updated_at,
        # leaving counts and avg_confidence intact.
        self.conn.execute(
            "INSERT INTO concept_mastery (concept, mastery, updated_at) "
            "VALUES (?, ?, datetime('now')) "
            "ON CONFLICT(concept) DO UPDATE SET "
            "  mastery     = excluded.mastery, "
            "  updated_at  = excluded.updated_at",
            (concept, mastery),
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Session logs
    # ------------------------------------------------------------------

    def log_session(self, summary: str) -> int:
        try:
            obj = json.loads(summary)
            mode = obj.get("mode", "")
        except (json.JSONDecodeError, AttributeError):
            obj = {"raw": summary}
            mode = ""
        cursor = self.conn.execute(
            "INSERT INTO session_logs (mode, summary_json) VALUES (?, ?)",
            (mode, json.dumps(obj, ensure_ascii=False)),
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_sessions(self, n: int = 5) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, mode, summary_json, created_at FROM session_logs "
            "ORDER BY id DESC LIMIT ?",
            (n,),
        ).fetchall()
        result = []
        for row in rows:
            s = dict(row)
            try:
                s["summary"] = json.loads(s.pop("summary_json"))
            except (json.JSONDecodeError, KeyError):
                pass
            result.append(s)
        return result
