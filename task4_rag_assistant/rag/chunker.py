"""Heading-aware chunking.

Each "##" section is a natural unit of meaning. Sections longer than the word
budget are split at sentence boundaries with overlap. The document title and
section heading are prefixed to every chunk so it still makes sense on its own.
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MAX_WORDS = 120
OVERLAP_SENTENCES = 1


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "pump_troubleshooting#1"
    source: str
    title: str
    section: str
    text: str

    @property
    def embedding_text(self) -> str:
        return f"{self.title} - {self.section}\n{self.text}"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]


def pack(sentences: list[str], max_words: int, overlap: int) -> list[str]:
    """Greedily pack sentences. One sentence longer than the budget stays whole."""
    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence]).split()) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            if len(" ".join([*current, sentence]).split()) > max_words:
                current = []  # the overlap itself would break the budget
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_markdown(source: str, markdown: str, max_words: int = MAX_WORDS,
                   overlap: int = OVERLAP_SENTENCES) -> list[Chunk]:
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    title_match = re.search(r"^# (.+)$", markdown, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else source

    # re.split with a capture group gives [preamble, heading1, body1, heading2, body2, ...]
    parts = re.split(r"^## (.+)$", markdown, flags=re.MULTILINE)
    preamble = re.sub(r"^# .+$", "", parts[0], flags=re.MULTILINE)
    sections = [("General", preamble), *zip(parts[1::2], parts[2::2])]

    chunks = []
    for heading, body in sections:
        for text in pack(split_sentences(body), max_words, overlap):
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, title, heading.strip(), text))
    return chunks


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    files = sorted(p for p in Path(docs_dir).glob("*") if p.suffix.lower() in {".md", ".txt"})
    if not files:
        raise FileNotFoundError(f"no .md or .txt documents in {docs_dir}")
    stems = Counter(f.stem for f in files)
    return [
        c
        for f in files  # "m.md" and "m.txt" would otherwise produce the same ids
        for c in chunk_markdown(f.stem if stems[f.stem] == 1 else f.name, f.read_text(encoding="utf-8"))
    ]
