import os
from dotenv import load_dotenv

import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.cluster import KMeans, HDBSCAN
from scipy.spatial.distance import jensenshannon
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

load_dotenv()
# hf_token = os.getenv("HF_TOKEN")
tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")

# Utility methods
def extract_window(tokens, target_idx, window_size=40):
    half_window_size = window_size // 2
    start = max(0, target_idx - half_window_size)
    end = min(len(tokens), target_idx + half_window_size)
    return tokens[start:end]

def get_context_windows(tokens, target_word, window_size=40):
    target_word = target_word.lower()
    extracted = []
    for stem, tokens in tokens.items():
        matches = [key for key, value in enumerate(tokens) if value == target_word]
        for match in matches:
            window = extract_window(tokens, match, window_size=window_size)
            extracted.append(' '.join(window))
        print(f"found {len(matches)} matches for {target_word} in stem {stem}")

    return extracted


# Get prototypes using word vector aggregation using for example clustering, or averaging test what it does/means
# Apply prototype function
def get_word_occurrence_representations(window_slices: list, target_word: str):
    target_word = target_word.lower()

    # Calculate embeddings for all slices in the list
    all_embeddings = []
    text_with_embeddings = []

    for i, context in enumerate(window_slices):
        if i % 100 == 0:
            print(f"Processing context {i}/{len(window_slices)}")

        text, embedding = get_embeddings(context, target_word)
        if embedding is not None:
            all_embeddings.append(embedding)
            text_with_embeddings.append(text)

    # return np.array(all_embeddings) if all_embeddings else None
    all_embeddings = np.array(all_embeddings)
    representations = aggregate_word_vectors(all_embeddings) # Aggregate into target word representations

    return representations, text_with_embeddings

# Word occurrence representation stage
def get_embeddings(text: list, target_word: str):
    # print(f"Getting embeddings for {target_word}")

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        outputs = model(**inputs)

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    # print("Converted input to tokens")

    # find indices of target word
    indices = [i for i, tok in enumerate(tokens) if target_word in tok.lower()]

    if not indices:
        # print("No tokens found for target word")
        return None, None
    # print("Found indices")

    # Only select the vectors of the target word through its indices
    vectors = outputs.last_hidden_state[0, indices, :]
    # print("Returning vectors")
    return text, vectors.mean(dim=0).numpy()

# TODO: Apply clustering to find similar vectors (optional), align overall?
# This is the same as the clustering I apply later in the notebook
def aggregate_word_vectors(embeddings):
    return embeddings

# Word vector clustering to get shared space.
def cluster_kmeans(representations: dict, k_clusters: int = 10, random_state: int = 0):
    all_representations = np.vstack(list(representations.values()))

    # Track labels for each embedding
    labels = []
    for year, embeddings in representations.items():
        labels.extend([year] * len(embeddings))

    kmeans = KMeans(n_clusters=k_clusters, random_state=random_state)
    kmeans_cluster_ids = kmeans.fit_predict(all_representations)

    return kmeans_cluster_ids, labels

# Word vector clustering to get shared space.
def cluster_hdbscan(representations: dict, **kwargs):
    all_representations = np.vstack(list(representations.values()))

    # Track labels for each embedding
    labels = []
    for year, embeddings in representations.items():
        labels.extend([year] * len(embeddings))

    hdbscan = HDBSCAN(copy=True, **kwargs)
    hdbscan_cluster_ids = hdbscan.fit_predict(all_representations)

    return hdbscan_cluster_ids, labels

# Semantic change assessment stage
def build_distributions(cluster_ids, year_labels):
    distributions = {}
    k = len(set(cluster_ids))

    for year in set(year_labels):
        counts = np.zeros(k)

        for cid, y in zip(cluster_ids, year_labels):
            if y == year:
                counts[cid] += 1

        distributions[year] = counts / counts.sum()

    return distributions

def get_semantic_shift(dist1, dist2):
    return jensenshannon(dist1, dist2)


def reduce_dimensions(embeddings, perplexity=5, learning_rate="auto"):
    all_reduced_embeddings = {}
    for key, values in embeddings.items():
        # First reduce to 50 dimensions using PCA
        pca = PCA(n_components=50)
        pca_embeddings = pca.fit_transform(values)

        # Then apply t-SNE on the PCA-reduced embeddings
        reduced_embeddings = TSNE(n_components=2, learning_rate=learning_rate,
                      init='random', perplexity=perplexity).fit_transform(pca_embeddings)
        all_reduced_embeddings[key] = reduced_embeddings

    return all_reduced_embeddings

def get_semantic_timeline(distributions):
    semantic_shift_values = {}
    for key, value in distributions.items():
        if key == len(distributions)-1:
            continue
        semantic_shift = get_semantic_shift(value, distributions[key + 1])
        print(f"Semantic shift between {key} and {key + 1}: {semantic_shift}")

        # Save the shift value to 'next year'
        semantic_shift_values[int(key + 1)] = semantic_shift

    return semantic_shift_values