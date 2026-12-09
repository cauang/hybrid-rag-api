import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    section: str
    content: str


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")


def split_markdown_sections(text: str, default_section: str) -> list[tuple[str, str]]:
    """Split markdown text by headings while preserving section titles."""
    sections: list[tuple[str, str]] = []
    current_title = default_section
    current_lines: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    trailing = "\n".join(current_lines).strip()
    if trailing:
        sections.append((current_title, trailing))

    return sections


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks aligned to word boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_floor = max(1, chunk_size - chunk_overlap)

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start + step_floor // 2:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def load_directory(
    docs_dir: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Load all .md and .txt files in a directory into indexed DocumentChunk items."""
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        return []

    chunks: list[DocumentChunk] = []
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )

    for file_path in files:
        raw = file_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        rel_source = file_path.relative_to(root).as_posix()
        sections = split_markdown_sections(raw, default_section=file_path.stem)
        idx = 0
        for section_title, section_body in sections:
            pieces = chunk_text(
                section_body, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for piece in pieces:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_source}#chunk-{idx}",
                        source=rel_source,
                        section=section_title,
                        content=piece,
                    )
                )
                idx += 1

    return chunks
