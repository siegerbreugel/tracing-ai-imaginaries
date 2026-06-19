"""
extract.py — Extract plain text from PDF files.

Usage
-----
    from corpus.extract import extract_text, extract_corpus

    # Single file
    text = extract_text("data/raw/paper.pdf")

    # Whole directory → {filename: text, ...}
    corpus = extract_corpus("data/raw", "data/extracted")
"""
from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any
import pymupdf

logger = logging.getLogger(__name__)

_TERMS_PATH = Path(__file__).parent.parent.parent / "data" / "terms.txt"

EXCLUSION_TERMS = [
    "//doi.",
    "doi.org",
    "arXiv",
    "isbn",
    "issn",
    "abs/",
]

def load_terms(terms_path: str | Path = _TERMS_PATH) -> list[str]:
    """Load search terms from a plain-text file (one term per line)."""
    terms_path = Path(terms_path)
    return [line.strip() for line in terms_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_filename(stem: str) -> dict[str, str]:
    """Parse a Zotero-style filename into author, year and title components.

    Expected pattern: ``Author(s) - YYYY - Title``
    Falls back gracefully when the pattern does not match.
    """
    parts = [p.strip() for p in stem.split(" - ", 2)]
    if len(parts) == 3:
        return {"authors_raw": parts[0], "year": parts[1], "title": parts[2]}
    if len(parts) == 2:
        return {"authors_raw": parts[0], "year": parts[1], "title": ""}
    return {"authors_raw": "", "year": "", "title": stem}


def extract_metadata(pdf_path: str | Path) -> dict[str, Any]:
    """Extract bibliographic metadata for a single PDF file.

    Combines information from:
    * The filename (Zotero ``Author - Year - Title`` convention)
    * The PDF document properties (``/Author``, ``/Title``, ``/Subject``, etc.)

    Parameters
    ----------
    pdf_path:
        Path to the PDF file.

    Returns
    -------
    dict with keys:
        ``stem``, ``filename``, ``authors_raw``, ``year``, ``title``,
        ``pdf_author``, ``pdf_title``, ``pdf_subject``, ``pdf_keywords``,
        ``page_count``, ``journal`` (parent folder name).
    """
    pdf_path = Path(pdf_path)
    meta: dict[str, Any] = {
        "stem": pdf_path.stem,
        "filename": pdf_path.name,
        "journal": pdf_path.parent.name,
    }
    meta.update(_parse_filename(pdf_path.stem))

    with pymupdf.open(pdf_path) as pdf:
        meta["page_count"] = pdf.page_count
        props = pdf.metadata or {}
        meta["pdf_author"]   = props.get("author", "")
        meta["pdf_title"]    = props.get("title", "")
        meta["pdf_subject"]  = props.get("subject", "")
        meta["pdf_keywords"] = props.get("keywords", "")
        meta["pdf_creator"]  = props.get("creator", "")

    return meta


def extract_corpus_metadata(
    raw_dir: str | Path,
    save_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Collect metadata for every PDF in *raw_dir*.

    Parameters
    ----------
    raw_dir:
        Directory that contains the source PDF files.
    save_path:
        Optional ``.json`` or ``.csv`` path where the metadata list is saved.
        The format is chosen by the file extension.

    Returns
    -------
    list of metadata dicts (one per PDF).
    """
    raw_dir = Path(raw_dir)
    records: list[dict[str, Any]] = []

    for pdf_path in sorted(raw_dir.rglob("*.pdf")):
        try:
            records.append(extract_metadata(pdf_path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read metadata from %s: %s", pdf_path.name, exc)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if save_path.suffix == ".csv":
            if records:
                with save_path.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
                    writer.writeheader()
                    writer.writerows(records)
        else:
            save_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved corpus metadata to %s", save_path)

    return records


def load_metadata(path: str | Path) -> list[dict[str, Any]]:
    """Load previously saved metadata from a ``.json`` or ``.csv`` file."""
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    return json.loads(path.read_text(encoding="utf-8"))


def extract_text(pdf_path: str | Path, terms: list[str] | None = None) -> tuple[str, int]:
    """Extract all text from a single PDF file.

    Parameters
    ----------
    pdf_path:
        Path to the PDF file.
    terms:
        Optional list of terms; only text blocks that contain at least one
        term are kept.  If *None*, the terms are loaded from
        ``data/terms.txt`` automatically.

    Returns
    -------
    tuple[str, int]
        ``(text, block_count)`` where *text* is the concatenated plain-text
        content of every matching block and *block_count* is the number of
        kept blocks.

    Raises
    ------
    FileNotFoundError
        If *pdf_path* does not exist.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if terms is None:
        terms = load_terms()

    kept_blocks: list[str] = []

    with pymupdf.open(pdf_path) as pdf:
        for page in pdf:
            blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
            for block in blocks:
                block_type = block[6]  # 0 = text, 1 = image
                if block_type != 0:
                    continue  # skip non-text blocks

                block_text = block[4]

                # Exclusion
                if any(term in block_text for term in EXCLUSION_TERMS):
                    continue
                if re.search("([A-Z][a-z]+,\s[A-Z]\.)+|(pp. \d+[-–]\d+)|(\d+\(\d+\): \d+–\d+\.)", block_text):
                    # Likely reference list
                    continue

                # Inclusion
                if any(term in block_text for term in terms):
                    kept_blocks.append(block_text)

    return "\n".join(kept_blocks), len(kept_blocks)


def extract_corpus(
    raw_dir: str | Path,
    extracted_dir: str | Path | None = None,
) -> dict[str, str]:
    """Extract text from every PDF in *raw_dir*.

    Parameters
    ----------
    raw_dir:
        Directory that contains the source PDF files.
    extracted_dir:
        Optional directory where extracted ``.txt`` files are saved.
        If *None*, the text is only returned in memory.
        A ``_stats.csv`` file is also saved alongside the text files with
        per-document block counts and an empty-document flag.

    Returns
    -------
    dict[str, str]
        Mapping of ``{stem: text}`` where *stem* is the PDF filename without
        extension.
    """
    raw_dir = Path(raw_dir)
    pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in %s", raw_dir)

    if extracted_dir is not None:
        extracted_dir = Path(extracted_dir)
        extracted_dir.mkdir(parents=True, exist_ok=True)

    terms = load_terms()
    stats: list[dict[str, Any]] = []

    corpus: dict[str, str] = {}
    for pdf_path in pdf_files:
        logger.info("Extracting %s", pdf_path.name)
        text, block_count = extract_text(pdf_path, terms=terms)
        is_empty = block_count == 0
        corpus[pdf_path.stem] = text

        stats.append({
            "stem": pdf_path.stem,
            "journal": raw_dir.name,
            "blocks_kept": block_count,
            "empty": is_empty,
        })

        if is_empty:
            logger.warning("No matching blocks found in %s", pdf_path.name)
        else:
            logger.info("  → kept %d blocks", block_count)

        if extracted_dir is not None:
            out_path = extracted_dir / f"{pdf_path.stem}.txt"
            out_path.write_text(text, encoding="utf-8")
            logger.info("Saved extracted text to %s", out_path)

    # Summary
    empty_count = sum(1 for s in stats if s["empty"])
    logger.info(
        "Extraction summary for '%s': %d/%d documents empty",
        raw_dir.name, empty_count, len(pdf_files),
    )
    print(
        f"[{raw_dir.name}] Extracted {len(pdf_files)} documents — "
        f"{empty_count} empty, "
        f"{sum(s['blocks_kept'] for s in stats)} total blocks kept."
    )

    if extracted_dir is not None and stats:
        stats_path = extracted_dir / "_stats.csv"
        with stats_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
            writer.writeheader()
            writer.writerows(stats)
        logger.info("Saved extraction stats to %s", stats_path)

    return corpus

def load_extracted(extracted_dir: Path) -> dict[str, str]:
    extracted_dir = Path(extracted_dir)
    corpus: dict[str, str] = {}
    for txt_path in sorted(extracted_dir.glob("*.txt")):
        corpus[txt_path.stem] = txt_path.read_text(encoding="utf-8")
    return corpus