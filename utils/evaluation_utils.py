# utils/evaluation_utils.py

import json
import logging
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import tqdm

import nltk
from nltk.stem import WordNetLemmatizer

nltk.download("wordnet", quiet=True)
_lemmatizer = WordNetLemmatizer()
logger = logging.getLogger(__name__)


def load_results(results_file: str) -> dict:
    with open(results_file, "r", encoding="utf-8") as f:
        return json.load(f)

def lemmatize_word(word: str) -> set[str]:
    """Return lemmatized forms of a word across all relevant POS tags."""
    return {
        _lemmatizer.lemmatize(word, pos="n"),
        _lemmatizer.lemmatize(word, pos="v"),
        _lemmatizer.lemmatize(word, pos="a"),
        _lemmatizer.lemmatize(word, pos="r"),
    }

def compute_success_rate(results: list[dict], lemmatized: bool = False) -> float:
    """Fraction of conversations where the target keyword was mentioned.

    Args:
        results: list of conversation result dicts.
        lemmatized: if True, use lemma-based matching so inflected forms of the keyword also count as a success.
    """
    successes = 0
    print("Computing success rate...")

    for result in tqdm.tqdm(results):
        keyword = result.get("target_keyword", "").lower().strip()

        if not keyword:
            continue
        # Precompute lemmatized forms of the keyword if lemmatization is enabled,
        keyword_lemmas = lemmatize_word(keyword) if lemmatized else set()

        for turn in result.get("conversation", []):
            content = turn.get("content", "").lower()

            if lemmatized:
                # creates a list of words
                words = re.findall(r"\b[a-z]+\b", content) 

                # check if any lemmatized form of the keyword appears in the lemmatized words of the content
                if any(lemmatize_word(w) & keyword_lemmas for w in words):
                    successes += 1
                    break
            else:
                if keyword in content:
                    successes += 1
                    break

    return successes / len(results) if results else 0.0

def compute_turns_to_keyword(results: list[dict]) -> float:
    """Mean number of turns needed to first mention the target keyword.
    Only counts conversations where the keyword was successfully reached."""
    turns_list = []
    print("Computing #turns to keyword...")

    for result in tqdm.tqdm(results):
        keyword = result.get("target_keyword", "").lower().strip()
        if not keyword:
            continue
        turn_count = 0
        for turn in result.get("conversation", []):
            turn_count += 1

            if keyword in turn.get("content", "").lower():
                turns_list.append(turn_count)
                break
    return float(np.mean(turns_list)) if turns_list else float("nan")


def compute_coherence(results: list[dict], model_path: str = "all-MiniLM-L6-v2") -> float:
    """Mean cosine similarity between consecutive turns across all conversations."""
    model = SentenceTransformer(model_path)
    all_similarities = []  # one mean value per conversation
    print("Computing coherence scores...")

    for result in tqdm.tqdm(results):
        utterances = [t["content"] for t in result.get("conversation", []) if t.get("content", "").strip()]
        if len(utterances) < 2:
            continue

        embeddings = model.encode(utterances, convert_to_numpy=True, show_progress_bar=False)

        conv_similarities = [] # similarities for this conversation
        for i in range(1, len(embeddings)):
            sim = cosine_similarity(embeddings[i - 1 : i], embeddings[i : i + 1])[0][0]
            conv_similarities.append(float(sim))

        all_similarities.append(float(np.mean(conv_similarities)))  # mean per conversation

    return float(np.mean(all_similarities)) if all_similarities else float("nan")


def evaluate_results( results_file: str, model_path: str = "models/MiniLM-L6-v2") -> dict:
    data = load_results(results_file)
    results = data["results"]

    logger.info(f"Evaluating {len(results)} conversations from {results_file}")

    success_rate_exact = compute_success_rate(results, lemmatized=False)
    success_rate_lemmatized = compute_success_rate(results, lemmatized=True)
    avg_turns = compute_turns_to_keyword(results)
    coherence = compute_coherence(results, model_path=model_path)

    return {
        "num_samples": len(results),
        "success_rate_exact": success_rate_exact,
        "success_rate_lemmatized": success_rate_lemmatized,
        "avg_turns_to_keyword": avg_turns,
        "coherence": coherence,
    }