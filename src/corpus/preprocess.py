"""
preprocess.py — Clean and tokenise raw text for NLP analysis.

This module handles all text normalisation steps:
  * lower-casing
  * punctuation / number removal
  * tokenisation
  * stopword removal (NLTK English list + optional custom words)
  * (optional) stemming or lemmatisation

Usage
-----
    from corpus.preprocess import preprocess, preprocess_corpus

    tokens = preprocess("Hello, World! This is a test.")
    # ['hello', 'world', 'test']

    processed = preprocess_corpus({"doc1": "...", "doc2": "..."})
    # {"doc1": [...], "doc2": [...]}
"""
from __future__ import annotations

import re
import logging
from typing import Iterable
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

# Download required NLTK data the first time the module is imported.
_NLTK_RESOURCES = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
]

for _resource_path, _resource_id in _NLTK_RESOURCES:
    try:
        nltk.data.find(_resource_path)
    except LookupError:
        nltk.download(_resource_id, quiet=True)


def preprocess(
    text: str,
    extra_stopwords: Iterable[str] = (),
    lemmatize: bool = False,
    min_token_length: int = 2,
) -> list[str]:
    """Normalise and tokenise a single document.

    Parameters
    ----------
    text:
        Raw input text.
    extra_stopwords:
        Additional words to remove on top of the default NLTK English list.
    lemmatize:
        When *True* (default), apply WordNet lemmatisation.
    min_token_length:
        Tokens shorter than this value are discarded.

    Returns
    -------
    list[str]
        List of cleaned tokens.
    """
    # Lower-case
    text = text.lower()

    # Remove other soft hyphens (SHY, U+00AD)
    text = text.replace("\u00ad", "-")

    # Remove hyphenated line-breaks (common in PDFs)
    text = re.sub(r"-\n", "", text)

    # Replace NBSP (U+00A0) and thin space / THSP (U+2009) with regular spaces
    text = text.replace("\u00a0", " ").replace("\u2009", " ")

    # Replace newlines / tabs with spaces
    text = re.sub(r"[\n\t\r]+", " ", text)

    # Remove anything that is not a letter or whitespace
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", text)

    # Tokenise
    tokens: list[str] = word_tokenize(text)

    # Build stopword set
    stop_words: set[str] = set(stopwords.words("english"))
    stop_words.update(extra_stopwords)

    # Filter: stopwords, short tokens, non-alpha
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words and len(t) >= min_token_length]

    if lemmatize:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return tokens


def preprocess_corpus(
    corpus: dict[str, str],
    target_dir: str | Path,
    **kwargs,
) -> dict[str, list[str]]:
    """Apply :func:`preprocess` to every document in *corpus*.

    Parameters
    ----------
    corpus:
        Mapping of ``{doc_id: raw_text}``.
    **kwargs:
        Forwarded to :func:`preprocess`.

    Returns
    -------
    dict[str, list[str]]
        Mapping of ``{doc_id: token_list}``.
    """
    processed: dict[str, list[str]] = {}
    for doc_id, text in corpus.items():
        logger.info("Preprocessing document: %s", doc_id)
        processed[doc_id] = preprocess(text, **kwargs)

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for doc_id, tokens in processed.items():
        if target_dir is not None:
            out_path = target_dir / f"{doc_id}.txt"
            out_path.write_text(','.join(tokens), encoding="utf-8")
            logger.info("Saved processed text to %s", out_path)
    return processed


def load_processed(processed_dir: Path) -> dict[str, str]:
    processed_dir = Path(processed_dir)
    corpus: dict[str, str] = {}
    for txt_path in sorted(processed_dir.glob("*.txt")):
        file_content = txt_path.read_text(encoding="utf-8")
        corpus[txt_path.stem] = file_content.split(",")

    return corpus
