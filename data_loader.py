import gensim.downloader as api
from gensim.utils import simple_preprocess

def load_text8_as_sentences(max_tokens=None):
    """
    Loads text8 dataset from gensim.
    Returns list of sentences (list[list[str]])
    """
    try:
        print("Attempting to download/load 'text8' dataset...")
        words = api.load("text8")  # yields a generator of tokens
        words = list(words)  # flat list of tokens
        if max_tokens:
            words = words[:max_tokens]
        # Create sentences by grouping 100 words each
        sent_len = 100
        sentences = []
        for i in range(0, len(words), sent_len):
            chunk = words[i:i + sent_len]
            # ensure it's a flat list of strings
            if isinstance(chunk[0], list):  
                # flatten if double-nested
                flat = [token for sublist in chunk for token in sublist]
                sentences.append(flat)
            else:
                sentences.append(chunk)
        print(f"Loaded text8: {len(sentences)} sentences, {len(words)} tokens.")
        return sentences

    except Exception:
        print("⚠️ Download failed — using small fallback text corpus.")
        small_text = """
        Artificial intelligence and machine learning are revolutionizing industries.
        Word embeddings like Word2Vec and GloVe capture semantic relationships.
        Parallel processing makes training faster on large corpora.
        Serial training is deterministic but slower.
        Deep learning techniques are applied to text, images, and audio.
        Neural networks form the backbone of modern AI systems.
        """
        return [simple_preprocess(s) for s in small_text.strip().split("\n")]
