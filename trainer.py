# trainer.py
"""
Functions to train Word2Vec models (serial and parallel).
"""

import time
from gensim.models import Word2Vec
import numpy as np

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)

def train_word2vec(sentences, vector_size=100, window=5, min_count=5, workers=1, epochs=5, sg=1):
    """
    Train a Word2Vec model using gensim. Returns (model, training_time_seconds).
    """
    start = time.perf_counter()
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
        epochs=epochs
    )
    end = time.perf_counter()
    duration = end - start
    return model, duration

def run_single_comparison(sentences, config):
    """
    Runs one serial vs parallel training comparison.
    config: dict with keys: vector_size, window, min_count, workers_parallel, epochs
    Returns a dict with results and trained models.
    """
    set_seed(123)
    # serial
    serial_model, serial_time = train_word2vec(
        sentences=sentences,
        vector_size=config.get("vector_size",100),
        window=config.get("window",5),
        min_count=config.get("min_count",1),
        workers=1,
        epochs=config.get("epochs",5),
        sg=config.get("sg",1)
    )

    set_seed(123)
    # parallel with given workers
    parallel_model, parallel_time = train_word2vec(
        sentences=sentences,
        vector_size=config.get("vector_size",100),
        window=config.get("window",5),
        min_count=config.get("min_count",1),
        workers=config.get("workers_parallel",4),
        epochs=config.get("epochs",5),
        sg=config.get("sg",1)
    )

    return {
        "serial_model": serial_model,
        "parallel_model": parallel_model,
        "serial_time": serial_time,
        "parallel_time": parallel_time
    }
