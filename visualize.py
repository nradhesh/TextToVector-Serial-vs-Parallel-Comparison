# visualize.py
"""
Plots for experiments:
 - training time comparison
 - similarity histogram
 - top-k neighbor comparison chart
 - speedup curve across worker counts (if multiple runs)
 - t-SNE visualization for sample words
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

def plot_time_comparison(serial_time, parallel_time, label_serial="Serial (1 thread)", label_parallel="Parallel"):
    plt.figure(figsize=(7,4))
    plt.bar([label_serial, label_parallel], [serial_time, parallel_time], color=['orange','green'])
    plt.ylabel("Training time (s)")
    plt.title("Word2Vec Training Time: Serial vs Parallel")
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_similarity_hist(similarities, bins=30):
    vals = [s for _, s in similarities]
    plt.figure(figsize=(7,4))
    plt.hist(vals, bins=bins, edgecolor='black', alpha=0.75)
    plt.xlabel("Cosine similarity (serial vs parallel)")
    plt.ylabel("Frequency")
    plt.title("Distribution of embedding cosine similarities")
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_topk_comparison(serial_topk, parallel_topk, target_word):
    # serial_topk, parallel_topk: lists of (word, score)
    s_words, s_scores = zip(*serial_topk) if serial_topk else ([],[])
    p_words, p_scores = zip(*parallel_topk) if parallel_topk else ([],[])
    # align labels for plot: show serial list and parallel list separately
    y = np.arange(max(len(s_words), len(p_words)))
    plt.figure(figsize=(9,5))
    # serial
    if s_words:
        plt.barh(y[:len(s_words)] + 0.2, s_scores, height=0.35, label='Serial', color='orange', alpha=0.8)
    # parallel
    if p_words:
        plt.barh(y[:len(p_words)] - 0.2, p_scores, height=0.35, label='Parallel', color='green', alpha=0.7)
    # labels
    labels = []
    for i in range(max(len(s_words), len(p_words))):
        s = s_words[i] if i < len(s_words) else ""
        p = p_words[i] if i < len(p_words) else ""
        labels.append(f"S:{s}\nP:{p}")
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Similarity score")
    plt.title(f"Top neighbors for '{target_word}' — Serial vs Parallel")
    plt.legend()
    plt.grid(axis='x', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.show()

def plot_speedup_curve(worker_counts, times):
    # times is dict mapping workers->time
    workers = sorted(worker_counts)
    t = [times[w] for w in workers]
    speedup = [t[0]/x if x>0 else 0 for x in t]
    plt.figure(figsize=(7,4))
    plt.plot(workers, speedup, marker='o')
    plt.xlabel("Number of worker threads")
    plt.ylabel("Speedup (time_serial / time_workers)")
    plt.title("Speedup vs Number of Workers")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.show()

def plot_tsne_two_models(serial_vecs, parallel_vecs, words):
    # serial_vecs, parallel_vecs: arrays shape (n, dim)
    # We will project them separately (fit TSNE on concatenated for better comparison)
    concat = np.vstack([serial_vecs, parallel_vecs])
    tsne = TSNE(n_components=2, random_state=42, init='random', perplexity=5)
    proj = tsne.fit_transform(concat)
    n = serial_vecs.shape[0]
    s_proj = proj[:n]
    p_proj = proj[n:]
    plt.figure(figsize=(9,6))
    plt.scatter(s_proj[:,0], s_proj[:,1], c='orange', label='Serial', alpha=0.8)
    plt.scatter(p_proj[:,0], p_proj[:,1], c='green', label='Parallel', alpha=0.6)
    for i,w in enumerate(words):
        plt.text(s_proj[i,0]+0.5, s_proj[i,1]+0.5, w, fontsize=9, color='darkorange')
    plt.title("t-SNE: Serial vs Parallel Embeddings (sample words)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
