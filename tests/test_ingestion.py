import pytest

from src.ingestion.loader import (
    DocsDirNotAllowedError,
    DocsDirNotFoundError,
    chunk_text,
    load_directory,
    resolve_docs_dir,
    split_markdown_sections,
)


def test_chunk_text_returns_short_text_untouched_and_nothing_for_blank():
    assert chunk_text("curto") == ["curto"]
    assert chunk_text("  \n ") == []


@pytest.mark.parametrize("size, overlap", [(120, 0), (120, 30), (120, 100), (50, 49)])
def test_chunks_respect_size_and_word_boundaries(size, overlap):
    words = [f"palavra{i}" for i in range(120)]
    chunks = chunk_text(" ".join(words), chunk_size=size, chunk_overlap=overlap)

    assert all(len(chunk) <= size for chunk in chunks)
    emitted = [word for chunk in chunks for word in chunk.split()]
    assert set(emitted) == set(words), "no word may be lost or cut in half"
    assert len(chunks) <= len(words), "every chunk has to make progress"


def test_consecutive_chunks_overlap():
    chunks = chunk_text(" ".join(f"palavra{i}" for i in range(60)), 120, 30)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.split()[0] in previous.split()


@pytest.mark.parametrize("overlap", [0, 3])
def test_word_longer_than_a_chunk_is_cut_without_losing_characters(overlap):
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunk_text(text, chunk_size=10, chunk_overlap=overlap)
    assert chunks[0] + "".join(chunk[overlap:] for chunk in chunks[1:]) == text


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_chunk_text_rejects_invalid_configuration(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("texto", chunk_size=size, chunk_overlap=overlap)


def test_sections_ignore_comments_inside_code_fences():
    text = "# Deploy\n```bash\n# instala\nmake install\n```\nfim\n## Rollback\nvolta"
    assert split_markdown_sections(text, "doc") == [
        ((), "Deploy", "```bash\n# instala\nmake install\n```\nfim"),
        (("Deploy",), "Rollback", "volta"),
    ]


def test_text_before_the_first_heading_uses_the_default_section():
    assert split_markdown_sections("intro\n# A\ncorpo", "doc") == [
        ((), "doc", "intro"),
        ((), "A", "corpo"),
    ]


def test_sections_carry_the_headings_above_them():
    text = "# X\n## Preço\n10\n### Anual\n100\n## Suporte\nchat\n# Y\n### Preço\n20"
    assert split_markdown_sections(text, "doc") == [
        (("X",), "Preço", "10"),
        (("X", "Preço"), "Anual", "100"),
        (("X",), "Suporte", "chat"),
        (("Y",), "Preço", "20"),
    ]


def test_load_directory_filters_files_and_survives_bad_encoding(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("# Título\ncorpo", encoding="utf-8-sig")
    (tmp_path / "b.txt").write_text("texto", encoding="utf-8")
    (tmp_path / "latin1.txt").write_bytes("ação".encode("latin-1"))
    (tmp_path / "empty.md").write_text("")
    (tmp_path / "secrets.env").write_text("KEY=1")

    chunks = load_directory(tmp_path)

    assert [(c.chunk_id, c.section) for c in chunks] == [
        ("b.txt#chunk-0", "b"),
        ("sub/a.md#chunk-0", "Título"),
    ]


def test_load_directory_skips_symlinks_that_leave_the_root(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "private.md").write_text("segredo")
    (docs / "ok.md").write_text("publico")
    (docs / "leak.md").symlink_to(tmp_path / "private.md")
    (docs / "alias.md").symlink_to(docs / "ok.md")

    assert [c.source for c in load_directory(docs)] == ["alias.md", "ok.md"]


def test_load_directory_returns_nothing_when_missing(tmp_path):
    assert load_directory(tmp_path / "nope") == []


def test_resolve_docs_dir_accepts_the_root_and_directories_inside_it(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    (docs / "guides").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    assert resolve_docs_dir("docs", "docs") == docs.resolve()
    assert resolve_docs_dir("docs/guides", "docs") == (docs / "guides").resolve()
    assert resolve_docs_dir(str(docs / "guides"), "docs") == (docs / "guides").resolve()
    assert resolve_docs_dir("docs/guides/..", "docs") == docs.resolve()


@pytest.mark.parametrize(
    "requested",
    ["/etc", "..", ".", "docs/../..", "docs-private", "docs/escape", "missing", "docs\0", "~"],
)
def test_resolve_docs_dir_rejects_everything_outside_the_root(tmp_path, monkeypatch, requested):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs-private").mkdir()
    (tmp_path / "docs" / "escape").symlink_to(tmp_path / "docs-private")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(DocsDirNotAllowedError):
        resolve_docs_dir(requested, "docs")


def test_resolve_docs_dir_reports_missing_directories_and_files(tmp_path):
    (tmp_path / "file.md").write_text("x")
    for name in ("missing", "file.md"):
        with pytest.raises(DocsDirNotFoundError):
            resolve_docs_dir(str(tmp_path / name), tmp_path)
