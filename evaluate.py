# evaluate.py
"""
Evaluation helpers: compute cosine similarities between embeddings,
top-k neighbor comparisons, aggregated metrics for reporting.
"""

import numpy as np
from numpy import dot
from numpy.linalg import norm

def cosine_similarity(a, b):
    return float(dot(a, b) / (norm(a) * norm(b) + 1e-12))

def compare_embeddings(serial_model, parallel_model, topk=1000):
    """
    Compute cosine similarities for common vocabulary between two models.
    Returns:
      - list of (word, similarity)
      - average similarity
    """
    serial_keys = set(serial_model.wv.index_to_key)
    parallel_keys = set(parallel_model.wv.index_to_key)
    common = list(serial_keys.intersection(parallel_keys))
    # limit to topk words (if topk < len(common))
    common = common[:min(topk, len(common))]
    sims = []
    for w in common:
        v1 = serial_model.wv[w]
        v2 = parallel_model.wv[w]
        sims.append((w, cosine_similarity(v1, v2)))
    avg_sim = float(np.mean([s for _, s in sims])) if sims else 0.0
    return sims, avg_sim

def topk_neighbors(model, word, k=10):
    if word not in model.wv:
        return []
    return model.wv.most_similar(word, topn=k)
