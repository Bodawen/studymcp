"""PDF page renderer using PyMuPDF. Returns base64-encoded PNG."""

import json
from pathlib import Path


class PDFRenderer:
    def __init__(self, pdf_dir: str, kb_dir: str):
        self.pdf_dir = Path(pdf_dir)
        bp = Path(kb_dir) / "build_progress.json"
        with open(bp, encoding="utf-8") as f:
            data = json.load(f)
        self.source_map: dict[str, str] = {
            s["id"]: s["file"]
            for s in data["sources"]
            if s["file"].lower().endswith(".pdf")
        }

    def render(self, source_id: str, page: int) -> "Image":
        """Render page (1-indexed) of the given source as a FastMCP Image."""
        import fitz  # PyMuPDF — lazy import so server starts without it installed
        from mcp.server.fastmcp import Image

        if source_id not in self.source_map:
            raise ValueError(
                f"Unknown source_id '{source_id}'. Available: {sorted(self.source_map)}"
            )
        pdf_path = self.pdf_dir / self.source_map[source_id]
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(str(pdf_path))
        try:
            if not (1 <= page <= len(doc)):
                raise ValueError(f"Page {page} out of range (1–{len(doc)})")
            pdf_page = doc[page - 1]
            mat = fitz.Matrix(2.0, 2.0)  # 2× zoom → ~150 dpi readable on screen
            pix = pdf_page.get_pixmap(matrix=mat)
            img_bytes: bytes = pix.tobytes("png")
        finally:
            doc.close()

        return Image(data=img_bytes, format="png")
