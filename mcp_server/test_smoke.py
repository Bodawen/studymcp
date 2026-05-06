"""Quick smoke test — run once to verify all modules load and work."""
import sys
import json

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from kb import KnowledgeBase
from db import StudentDB
from renderer import PDFRenderer

BASE = __import__("pathlib").Path(__file__).parent.parent
KB_DIR  = BASE / "knowledge_base"
PDF_DIR = BASE / "data" / "biochemistry I - pdf files"
DB_PATH = BASE / "student_data" / "test_smoke.db"

print("=== Knowledge Base ===")
kb = KnowledgeBase(str(KB_DIR))
print(f"  Loaded: {len(kb.slides)} slides, {len(kb.exercises)} exercises")

print("\n--- search: 'ATP energy currency' ---")
for r in kb.search("ATP energy currency", n=3):
    print(f"  [{r['source']}] slide {r['slide']}: {r['title']}  score={r['score']}")

print("\n--- search_exercises: 'fatty acid' ---")
for e in kb.search_exercises("fatty acid", n=2):
    print(f"  [{e.get('id')}] {e.get('question', '')[:80]}")

print("\n--- get_prerequisites: 'phospholipid' ---")
pre = kb.get_prerequisites("phospholipid")
print(f"  first_taught_in={pre.get('first_taught_in')}, "
      f"prereqs (first 5)={pre.get('prerequisites', [])[:5]}")

print("\n=== Student DB ===")
db = StudentDB(str(DB_PATH))
print("  Profile:", db.get_profile())
m = db.update_signal("ATP", "correct", confidence=0.9)
print(f"  ATP signal=correct → mastery={m}")
m = db.update_signal("ATP", "correct", confidence=0.9)
m = db.update_signal("ATP", "correct", confidence=0.9)
m = db.update_signal("ATP", "correct", confidence=0.9)
print(f"  ATP after 4 corrects → mastery={m}")
sid = db.log_session('{"mode":"structured","topics":["ATP"],"strategy":"worked_example"}')
print(f"  Session logged id={sid}")
db.conn.close()

print("\n=== PDF Renderer ===")
renderer = PDFRenderer(str(PDF_DIR), str(KB_DIR))
print(f"  Source map keys: {sorted(renderer.source_map.keys())}")
img = renderer.render("ch01", 2)
print(f"  Rendered ch01 p2: {type(img).__name__}, mime={img._mime_type}, "
      f"data_len={len(img.data)} bytes")

print("\n=== ALL OK ===")

# Clean up test db
DB_PATH.unlink(missing_ok=True)
