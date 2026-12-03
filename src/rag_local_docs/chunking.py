"""Heading-aware chunking with stable chunk ids (<slug>#<NNN>)."""

import re
from dataclasses import dataclass

from .corpus import Doc

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    title: str
    heading: str  # heading path at the start of the chunk
    text: str

    @property
    def context_text(self) -> str:
        """Text fed to the embedder / the LLM: title and heading give the chunk its context."""
        head = " > ".join(p for p in (self.title, self.heading) if p)
        return f"{head}\n\n{self.text}"


def _blocks(text: str) -> list[tuple[str, str]]:
    """Split into ('heading'|'text', content). Fenced code blocks stay in one block."""
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        if buf and "".join(buf).strip():
            out.append(("text", "\n".join(buf).strip("\n")))
        buf.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
        elif in_fence:
            buf.append(line)
        elif _HEADING.match(line):
            flush()
            out.append(("heading", line))
        elif not line.strip():
            flush()
        else:
            buf.append(line)
    flush()
    return out


def _split_long(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    parts, cur = [], ""
    for line in block.splitlines(keepends=True):
        if cur and len(cur) + len(line) > max_chars:
            parts.append(cur.rstrip("\n"))
            cur = ""
        cur += line
    if cur.strip():
        parts.append(cur.rstrip("\n"))
    return parts


def chunk_doc(doc: Doc, max_chars: int = 1200, min_chars: int = 300) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    cur: list[str] = []
    cur_heading = ""

    def heading_path() -> str:
        return " > ".join(h for _, h in path)

    def emit() -> None:
        nonlocal cur, cur_heading
        text = "\n\n".join(cur).strip()
        if text:
            chunks.append(
                Chunk(f"{doc.slug}#{len(chunks) + 1:03d}", doc.slug, doc.title, cur_heading, text)
            )
        cur = []

    for kind, content in _blocks(doc.text):
        if kind == "heading":
            m = _HEADING.match(content)
            assert m is not None
            level, name = len(m.group(1)), m.group(2)
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, name))
            if cur and len("\n\n".join(cur)) >= min_chars:
                emit()
            # keep the heading line inside the chunk text so quotes/answers can see it
            if not cur:
                cur_heading = heading_path()
            cur.append(content)
            continue
        for piece in _split_long(content, max_chars):
            size = len("\n\n".join(cur)) + len(piece) + 2
            if cur and size > max_chars:
                emit()
                cur_heading = heading_path()
            if not cur:
                cur_heading = heading_path()
            cur.append(piece)
    emit()
    return chunks


def chunk_corpus(docs: list[Doc], max_chars: int = 1200, min_chars: int = 300) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_doc(d, max_chars, min_chars))
    ids = [c.id for c in out]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    return out
