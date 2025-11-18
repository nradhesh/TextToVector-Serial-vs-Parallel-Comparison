# run_experiments.py
"""
Run experiments and produce graphs + summary outputs.
Usage:
  python run_experiments.py

This script:
 - loads dataset (text8 if available),
 - runs serial vs parallel Word2Vec trainings,
 - computes similarities and top-k lists,
 - generates graphs (time, similarity hist, topk comparison, speedup curve, t-SNE)
 - prints a numeric summary.
"""

from data_loader import load_text8_as_sentences
from trainer import run_single_comparison, set_seed
from evaluate import compare_embeddings, topk_neighbors
from visualize import (
    plot_time_comparison, plot_similarity_hist, plot_topk_comparison,
    plot_speedup_curve, plot_tsne_two_models
)
import numpy as np
import random
import argparse
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_tokens", type=int, default=500000,
                        help="Limit tokens from text8 for quicker runs (use large for real runs).")
    parser.add_argument("--workers_list", type=int, nargs="+", default=[1,2,4,8,12],
                        help="Worker thread counts to test; first element treated as baseline (serial).")
    parser.add_argument("--vector_size", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--min_count", type=int, default=5)
    parser.add_argument("--sample_words", type=int, default=25,
                        help="Number of words to sample for TSNE visualisation.")
    args = parser.parse_args()

    # load dataset
    sentences = load_text8_as_sentences(max_tokens=args.max_tokens)
    print(f"Using {len(sentences)} sentences for training (approx tokens ~ {args.max_tokens if args.max_tokens else 'full'})")

    # run baseline (serial)
    set_seed(123)
    baseline_result = run_single_comparison(sentences, {
        "vector_size": args.vector_size,
        "window": 5,
        "min_count": args.min_count,
        "workers_parallel": args.workers_list[0],
        "epochs": args.epochs,
        "sg": 1
    })
    serial_model = baseline_result["serial_model"]
    serial_time = baseline_result["serial_time"]
    print(f"Baseline serial training time: {serial_time:.3f}s")

    # run other worker counts for speedup curve
    times = {1: serial_time}
    models = {1: serial_model}
    for w in args.workers_list[1:]:
        print(f"\nTraining with {w} workers...")
        set_seed(123)
        result = run_single_comparison(sentences, {
            "vector_size": args.vector_size,
            "window": 5,
            "min_count": args.min_count,
            "workers_parallel": w,
            "epochs": args.epochs,
            "sg": 1
        })
        times[w] = result["parallel_time"]
        models[w] = result["parallel_model"]
        print(f"Workers {w} training time: {times[w]:.3f}s")

    # Compare baseline serial vs one parallel model (choose max workers tried)
    max_w = max(args.workers_list)
    parallel_model = models[max_w]
    parallel_time = times[max_w]

    # evaluation: similarities
    sims, avg_sim = compare_embeddings(serial_model, parallel_model, topk=2000)
    print(f"\nCompared {len(sims)} words. Average cosine similarity (serial vs {max_w} workers): {avg_sim:.4f}")

    # top-k neighbor comparison for a sample word
    # choose a frequent word present in both models
    common_words = [w for w,_ in sims]
    target_word = None
    for cand in ["the", "and", "learning", "artificial", "system", "data"]:
        if cand in serial_model.wv.key_to_index and cand in parallel_model.wv.key_to_index:
            target_word = cand
            break
    if not target_word:
        target_word = common_words[0] if common_words else None

    serial_topk = topk_neighbors(serial_model, target_word, k=10) if target_word else []
    parallel_topk = topk_neighbors(parallel_model, target_word, k=10) if target_word else []

    # Plot graphs
    plot_time_comparison(serial_time, parallel_time, label_serial="Serial (1 thread)", label_parallel=f"Parallel ({max_w} threads)")
    plot_similarity_hist(sims, bins=40)
    if target_word:
        plot_topk_comparison(serial_topk, parallel_topk, target_word)

    # Speedup curve plot across workers tried
    worker_list_sorted = sorted(times.keys())
    plot_speedup_curve(worker_list_sorted, times)

    # t-SNE for sample words
    sample_count = min(args.sample_words, len(common_words))
    sample_words = random.sample(common_words, sample_count) if sample_count>0 else []
    serial_vecs = np.array([serial_model.wv[w] for w in sample_words])
    parallel_vecs = np.array([parallel_model.wv[w] for w in sample_words])
    if len(sample_words) >= 5:
        plot_tsne_two_models(serial_vecs, parallel_vecs, sample_words)

    # Summary
    print("\n===== SUMMARY =====")
    print(f"Workers tested         : {sorted(times.keys())}")
    for w in sorted(times.keys()):
        print(f"  workers={w}  time={times[w]:.3f}s  (speedup vs serial={times[1]/times[w]:.2f}x)")
    print(f"Avg embedding similarity (serial vs parallel[{max_w}]): {avg_sim:.4f}")
    print("=====================")

if __name__ == "__main__":
    main()
