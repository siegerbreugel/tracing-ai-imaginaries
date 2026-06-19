from corpus.extract import extract_corpus, load_extracted, extract_corpus_metadata
from corpus.preprocess import preprocess_corpus, load_processed
from pathlib import Path

RAW_DIR = 'data/raw'
EXTRACTED_DIR = 'data/extracted'
PROCESSED_DIR = 'data/processed'
EXPORTS_DIR = 'data/exports'

# 1. Extract text from PDFs
# corpus = load_extracted(EXTRACTED_DIR)
# if len(corpus) < 1:

for folder in Path(RAW_DIR).iterdir():
    if folder.is_dir():
        journal_name = folder.stem
        extract_corpus(folder.as_posix(), EXTRACTED_DIR + '/' + journal_name)

# 0. Extract and save corpus-wide metadata
print("Extracting corpus metadata...")
extract_corpus_metadata(RAW_DIR, save_path= EXPORTS_DIR + "/corpus_metadata.csv")
print("Metadata saved.")

# 2. Preprocess
# processed = load_processed(PROCESSED_DIR)
# if len(processed) < 1:
for folder in Path(EXTRACTED_DIR).iterdir():
    if folder.is_dir():
        journal_name = folder.stem
        corpus = load_extracted(folder.as_posix())
        preprocess_corpus(corpus, PROCESSED_DIR + '/' + journal_name, extra_stopwords=["et", "al"])