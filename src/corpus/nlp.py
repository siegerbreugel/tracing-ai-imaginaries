"""
nlp.py — N-grams, TF-IDF, and CSV export utilities.

This module provides:
  * :func:`compute_ngrams`  — frequency distribution of n-grams for one document
  * :func:`corpus_ngrams`   — n-gram frequencies across every document
  * :func:`compute_tfidf`   — TF-IDF matrix (pandas DataFrame) for the whole corpus
  * :func:`export_csv`      — save any DataFrame to CSV

Usage
-----
    from corpus.nlp import compute_ngrams, compute_tfidf, export_csv

    bigrams = compute_ngrams(tokens, n=2, top_n=20)
    tfidf_df = compute_tfidf(processed_corpus)
    export_csv(tfidf_df, "data/exports/tfidf.csv")
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import pandas as pd
from nltk.util import ngrams as nltk_ngrams
from sklearn.feature_extraction.text import TfidfVectorizer


def compute_ngrams(
    tokens: list[str],
    n: int = 2,
    top_n: int | None = 20,
    term: str | None = None,
) -> pd.DataFrame:
    """Compute n-gram frequency for a single document.

    Parameters
    ----------
    tokens:
        Pre-processed token list (output of :func:`corpus.preprocess.preprocess`).
    n:
        Size of n-grams (2 = bigrams, 3 = trigrams, …).
    top_n:
        Return only the *top_n* most frequent n-grams.
        Pass *None* to return all.
    term:
        If provided, only n-grams that contain this term are returned.

    Returns
    -------
    pd.DataFrame
        Columns: ``ngram`` (tuple), ``count`` (int).
        Sorted descending by count.
    """
    gram_counts = Counter(tuple(gram) for gram in nltk_ngrams(tokens, n))
    df = pd.DataFrame(gram_counts.items(), columns=["ngram", "count"])
    if df.empty:
        return df
    if term is not None:
        df = df[df["ngram"].apply(lambda g: term.lower() in g)]
    df = df.sort_values("count", ascending=False).reset_index(drop=True)
    if top_n is not None:
        df = df.head(top_n)
    return df


def corpus_ngrams(
    processed_corpus: dict[str, list[str]],
    n: int = 2,
    top_n: int | None = 20,
    term: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute n-gram frequencies for every document in the corpus.

    Parameters
    ----------
    processed_corpus:
        Mapping of ``{doc_id: token_list}``.
    n:
        N-gram size.
    top_n:
        Number of top n-grams per document.
    term:
        If provided, only n-grams containing this term are returned per document.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of ``{doc_id: ngram_df}``.
    """
    return {
        doc_id: compute_ngrams(tokens, n=n, top_n=top_n, term=term)
        for doc_id, tokens in processed_corpus.items()
    }


def compute_tfidf(
    processed_corpus: dict[str, list[str]],
    max_features: int | None = 500,
    **vectorizer_kwargs,
) -> pd.DataFrame:
    """Compute TF-IDF scores for the whole corpus.

    Parameters
    ----------
    processed_corpus:
        Mapping of ``{doc_id: token_list}``.  Each document is represented by
        its space-joined token list so that sklearn's tokeniser is bypassed.
    max_features:
        Maximum number of features (vocabulary size) passed to
        :class:`~sklearn.feature_extraction.text.TfidfVectorizer`.
        *None* keeps all terms.
    **vectorizer_kwargs:
        Additional keyword arguments forwarded to
        :class:`~sklearn.feature_extraction.text.TfidfVectorizer`.

    Returns
    -------
    pd.DataFrame
        Rows = documents, columns = terms, values = TF-IDF scores.
    """
    doc_ids = list(processed_corpus.keys())
    # Join token lists back to strings so sklearn's analyser can process them
    raw_docs = [" ".join(tokens) for tokens in processed_corpus.values()]

    vectorizer = TfidfVectorizer(
        analyzer="word",
        max_features=max_features,
        **vectorizer_kwargs,
    )
    tfidf_matrix = vectorizer.fit_transform(raw_docs)
    feature_names = vectorizer.get_feature_names_out()

    return pd.DataFrame(
        tfidf_matrix.toarray(),
        index=doc_ids,
        columns=feature_names,
    )


def top_tfidf_terms(
    tfidf_df: pd.DataFrame,
    top_n: int = 20,
) -> pd.DataFrame:
    """Return the *top_n* highest-scoring TF-IDF terms for each document.

    Parameters
    ----------
    tfidf_df:
        Output of :func:`compute_tfidf`.
    top_n:
        Number of top terms to return per document.

    Returns
    -------
    pd.DataFrame
        Rows = documents, columns = rank-1 … rank-N term names.
    """
    results: dict[str, list[str]] = {}
    for doc_id, row in tfidf_df.iterrows():
        top_terms = row.nlargest(top_n).index.tolist()
        results[str(doc_id)] = top_terms

    return pd.DataFrame.from_dict(
        results,
        orient="index",
        columns=[f"rank_{i + 1}" for i in range(top_n)],
    )


def export_csv(
    df: pd.DataFrame,
    path: str | Path,
    index: bool = True,
) -> Path:
    """Save *df* to a CSV file.

    Parameters
    ----------
    df:
        DataFrame to export.
    path:
        Destination file path.
    index:
        Whether to write the row index.  Defaults to *True*, which is
        appropriate when the index carries meaning (e.g. document IDs in the
        TF-IDF matrix).  Pass ``index=False`` for DataFrames with a plain
        integer RangeIndex (e.g. n-gram frequency tables).

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    return path.resolve()
