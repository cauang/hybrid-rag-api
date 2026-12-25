import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = frozenset({".md", ".txt"})


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    section: str
    content: str
    parents: tuple[str, ...] = ()  # headings above the section, document title first

    @property
    def heading_path(self) -> str:
        return " > ".join((*self.parents, self.section))


class DocsDirNotAllowedError(ValueError):
    """The requested directory is outside the allowed documentation root."""


class DocsDirNotFoundError(ValueError):
    """The requested directory is allowed but does not exist."""


class NoDocumentsError(ValueError):
    """The directory has nothing to index."""


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


def resolve_docs_dir(requested: str, allowed_root: str | Path) -> Path:
    """Resolve a caller-supplied directory, refusing anything outside `allowed_root`.

    Symlinks and `..` are resolved before the check. Containment is verified before existence, so
    a caller cannot use the error to probe which paths exist outside the root.
    """
    root = Path(allowed_root).resolve()
    try:
        target = Path(requested).resolve()
        if not target.is_relative_to(root):
            raise DocsDirNotAllowedError("docs_dir must be inside the configured DOCS_DIR")
        is_directory = target.is_dir()
    except DocsDirNotAllowedError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:  # NUL bytes, symlink loops, long names
        raise DocsDirNotAllowedError("docs_dir is not a valid path") from exc
    if not is_directory:
        raise DocsDirNotFoundError("docs_dir does not exist or is not a directory")
    return target


def split_markdown_sections(
    text: str, default_section: str
) -> list[tuple[tuple[str, ...], str, str]]:
    """Split markdown text by H1-H3 headings, ignoring `#` lines inside fenced code blocks.

    Returns (parent headings, title, body). A heading without text of its own yields no section,
    but still shows up as a parent of the sections below it.
    """
    sections: list[tuple[tuple[str, ...], str, str]] = []
    open_headings: list[tuple[int, str]] = []
    parents: tuple[str, ...] = ()
    current_title = default_section
    current_lines: list[str] = []
    open_fence: str | None = None

    for line in text.splitlines():
        stripped = line.strip()
        fence = _FENCE_RE.match(stripped)
        if fence:
            marker = fence.group(1)
            if open_fence is None:
                open_fence = marker
            elif marker.startswith(open_fence):
                open_fence = None

        heading = _HEADING_RE.match(stripped) if open_fence is None else None
        if heading:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((parents, current_title, body))
            level = len(heading.group(1))
            current_title = heading.group(2).strip()
            open_headings = [item for item in open_headings if item[0] < level]
            parents = tuple(title for _, title in open_headings)
            open_headings.append((level, current_title))
            current_lines = []
        else:
            current_lines.append(line)

    trailing = "\n".join(current_lines).strip()
    if trailing:
        sections.append((parents, current_title, trailing))

    return sections


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks of at most `chunk_size` characters.

    Chunks start and end at word boundaries; only a word longer than a chunk is cut.
    """
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks: list[str] = []
    start = 0

    while len(cleaned) - start > chunk_size:
        end = start + chunk_size
        for candidate in range(end, start, -1):
            if cleaned[candidate].isspace():
                end = candidate
                break
        chunks.append(cleaned[start:end].strip())

        # A large overlap must not stop the window from moving forward.
        start = max(end - chunk_overlap, start + 1)
        for candidate in range(start - 1, end + 1):
            if cleaned[candidate].isspace():
                start = candidate + 1
                break

    chunks.append(cleaned[start:].strip())
    return [chunk for chunk in chunks if chunk]


def _find_documents(root: Path) -> list[Path]:
    resolved_root = root.resolve()
    documents = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        if not path.resolve().is_relative_to(resolved_root):
            logger.warning("Skipping %s: symlink points outside the docs directory", path.name)
            continue
        documents.append(path)
    return documents


def load_directory(
    docs_dir: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Load every .md and .txt file under a directory as DocumentChunk items."""
    root = Path(docs_dir)
    if not root.is_dir():
        logger.warning("Docs directory not found")
        return []

    chunks: list[DocumentChunk] = []
    for file_path in _find_documents(root):
        rel_source = file_path.relative_to(root).as_posix()
        try:
            # utf-8-sig drops the BOM, which would otherwise hide a heading on the first line.
            raw = file_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping %s: %s", rel_source, type(exc).__name__)
            continue

        idx = 0
        for parents, section_title, section_body in split_markdown_sections(raw, file_path.stem):
            for piece in chunk_text(section_body, chunk_size, chunk_overlap):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_source}#chunk-{idx}",
                        source=rel_source,
                        section=section_title,
                        content=piece,
                        parents=parents,
                    )
                )
                idx += 1

    return chunks
