"""Loads raw documents from the corpus directory.

Supports plain text, markdown, and MDX (Mintlify-style docs, e.g. LangChain's docs repo).
One logical document per file. If your chosen corpus is PDFs, add a loader here that
extracts text (see the pdf skill for extraction patterns) and normalizes to the same
Document structure below, so nothing downstream needs to know the source format.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SUPPORTED_EXTENSIONS = (".txt", ".md", ".mdx")

# Matches YAML frontmatter block at the top of a file: --- ... ---
_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
# Matches JS/TS import statements common at the top of MDX files
_IMPORT_RE = re.compile(r"^import\s+.*?from\s+['\"].*?['\"];?\s*$", re.MULTILINE)
# Matches JSX-style component tags, e.g. <Tip>, </Tip>, <CodeGroup dedent> (PascalCase = safe
# to assume these are always components, never real content).
_JSX_COMPONENT_RE = re.compile(r"</?[A-Z][A-Za-z0-9]*(?:\s+[^>]*?)?/?>")
# Matches a whitelist of common plain HTML tags (e.g. <img src="..." />, <br/>). Deliberately
# NOT a catch-all lowercase pattern — that would also eat TS/generic syntax like Array<string>.
_HTML_TAG_RE = re.compile(
    r"</?(?:img|br|hr|div|span|p|a|code|pre|table|tr|td|th|ul|ol|li|b|i|em|strong)"
    r"(?:\s+[^>]*?)?/?>",
    re.IGNORECASE,
)
# Matches Mintlify ::: tab-fence markers, e.g. ":::python" or bare ":::" closing a fence
_COLON_FENCE_RE = re.compile(r"^:::[A-Za-z0-9_-]*\s*$", re.MULTILINE)


def _clean_mdx(text: str) -> str:
    """Strip MDX-specific syntax that isn't part of the actual document content.

    Keeps plain markdown (headers, lists, code blocks, links) intact since those carry
    real semantic structure that's fine for chunking/retrieval — only strips frontmatter,
    import statements, and JSX component tags, which are rendering artifacts, not content.
    """
    text = _FRONTMATTER_RE.sub("", text, count=1)
    text = _IMPORT_RE.sub("", text)
    text = _JSX_COMPONENT_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _COLON_FENCE_RE.sub("", text)
    # Collapse the extra blank lines left behind by stripped tags/imports
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_corpus(corpus_dir: str) -> list[Document]:
    """Load every .txt/.md/.mdx file in corpus_dir as a Document.

    doc_id is the filename stem. metadata carries the source path and, if present,
    a 'version' or 'date' inferred from filename conventions like `policy_2025-03.md`,
    which matters later for detecting superseded documents.
    """
    corpus_path = Path(corpus_dir)
    docs: list[Document] = []

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus dir '{corpus_dir}' does not exist. "
            f"Add your source documents there (see data/corpus/README.md)."
        )

    for path in sorted(corpus_path.glob("**/*")):
        if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            continue
        raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw_text:
            continue

        text = _clean_mdx(raw_text) if path.suffix.lower() == ".mdx" else raw_text
        if not text:
            continue

        docs.append(
            Document(
                doc_id=path.stem,
                text=text,
                metadata={"source_path": str(path)},
            )
        )

    if not docs:
        raise ValueError(
            f"No {'/'.join(_SUPPORTED_EXTENSIONS)} documents found in '{corpus_dir}'. "
            f"Drop some source documents there before building the index."
        )

    return docs


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)