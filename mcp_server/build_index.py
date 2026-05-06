"""
One-time script: build semantic embedding index for all lecture slides.

Run:
    W:\\anaconda\\envs\\study-mcp\\python.exe build_index.py

Writes two files to knowledge_base/embeddings/:
  slides.npy       — L2-normalised float32 matrix (N × D)
  slides_meta.json — slide metadata aligned row-for-row with the matrix
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import numpy as np
from pathlib import Path

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

PAGES_DIR = Path(__file__).parent.parent / "knowledge_base" / "pages"
OUT_DIR   = Path(__file__).parent.parent / "knowledge_base" / "embeddings"


def slide_to_text(slide: dict) -> str:
    """Produce a single string that represents the slide content for embedding."""
    parts = []
    if slide.get("title"):
        parts.append(slide["title"])
    if slide.get("content"):
        parts.append(slide["content"])
    concepts = [c.replace("_", " ") for c in slide.get("concepts", [])]
    if concepts:
        parts.append("Concepts: " + ", ".join(concepts))
    return ". ".join(parts)


def load_slides() -> tuple[list[str], list[dict]]:
    texts, meta = [], []
    for json_file in sorted(PAGES_DIR.glob("ch*.json")):
        with open(json_file, encoding="utf-8") as f:
            data = json.load(f)
        source        = data["source"]
        chapter_title = data.get("title", "")
        for slide in data.get("slides", []):
            texts.append(slide_to_text(slide))
            meta.append({
                "source":        source,
                "chapter":       chapter_title,
                "slide":         slide.get("slide"),
                "title":         slide.get("title"),
                "content":       slide.get("content"),
                "concepts":      slide.get("concepts", []),
                "page_ref":      slide.get("page_ref"),
                "has_key_figure": slide.get("has_key_figure", False),
            })
    return texts, meta


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading slides from {PAGES_DIR} ...")
    texts, meta = load_slides()
    print(f"  {len(texts)} slides loaded.")

    print(f"Loading model: {MODEL_NAME}")
    print("  (First run downloads ~120 MB — subsequent runs use the cache)")
    from fastembed import TextEmbedding
    model = TextEmbedding(model_name=MODEL_NAME)

    print("Embedding slides ...")
    embeddings = np.array(list(model.embed(texts)), dtype=np.float32)

    # L2-normalise so cosine similarity = dot product (faster at query time)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= np.maximum(norms, 1e-10)

    np.save(OUT_DIR / "slides.npy", embeddings)
    with open(OUT_DIR / "slides_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {"model": MODEL_NAME, "count": len(meta), "slides": meta},
            f, ensure_ascii=False, indent=2,
        )

    print(f"Done. Saved {len(texts)} embeddings {embeddings.shape} → {OUT_DIR}")


if __name__ == "__main__":
    main()
