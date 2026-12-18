"""Dependency-free PDF export for audit reports.

Produces a simple, valid single-font PDF (Helvetica) with automatic page
breaks — enough for academic submission attachments without pulling in
reportlab/fpdf.
"""

from __future__ import annotations


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _wrap(text: str, width: int = 92) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines() or [""]:
        line = raw.rstrip()
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            lines.append(line[:cut])
            line = line[cut:].lstrip()
        lines.append(line)
    return lines


def render_pdf(title: str, sections: list[tuple[str, list[str]]]) -> bytes:
    """Build a PDF from a title and (heading, lines) sections. Returns bytes."""
    pages: list[list[str]] = []
    current: list[str] = []
    max_lines = 48

    def new_page():
        nonlocal current
        pages.append(current)
        current = []

    current.append(title)
    current.append("")
    for heading, lines in sections:
        if len(current) + 2 > max_lines:
            new_page()
        current.append(heading)
        for line in _wrap("\n".join(lines)):
            if len(current) >= max_lines:
                new_page()
            current.append(line)
        current.append("")
    new_page()

    objects: list[bytes] = []
    page_ids: list[int] = []

    def add_object(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_object(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = len(objects) + 1 + len(pages)
    for page_lines in pages:
        content = []
        y = 756
        for line in page_lines:
            content.append(f"BT /F1 10 Tf 56 {y} Td ({_escape(line)}) Tj ET")
            y -= 15
        stream = "\n".join(content).encode("latin-1", "replace")
        content_id = add_object(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        page_ids.append(
            add_object(
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
            )
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    add_object(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode())
    catalog_id = add_object(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)
