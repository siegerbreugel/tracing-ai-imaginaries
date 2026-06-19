from corpus.preprocess import load_processed
from corpus.nlp import *

from pathlib import Path

corpus = {}
for folder in Path('../data/processed').iterdir():
    if folder.is_dir():
        journal = load_processed(folder)
        corpus.update(journal)

ngrams = corpus_ngrams(corpus, term='ai')
import pdb; pdb.set_trace()