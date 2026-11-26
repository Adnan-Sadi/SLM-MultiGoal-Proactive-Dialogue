# utils/state_evaluation_utils.py

import json
import logging
import numpy as np
import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from utils.evaluation_utils import compute_coherence

logger = logging.getLogger(__name__)


def load_results(results_file: str) -> dict:
    with open(results_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_state_config(state_config_file: str) -> dict:
    with open(state_config_file, "r", encoding="utf-8") as f:
        return json.load(f)

def compute_completion_rate(results: list[dict], state_config: dict) -> float:
    """If the assistant takes the conversation through all the phases (states) defined in the instructions, that is considered a complete conversation.
    Gives us the he percentage of time the LLM was able to successfully go through all the target states within the conversations."""
    
    defined_states = {state["name"] for state in state_config.get("states", [])}
    end_state = state_config.get("end_state")
    defined_states.add(end_state)  # Ensure end state is included as a required state

    C = len(results) # total conversations

    if C == 0:
        print("No conversations to evaluate.")
        return float("nan")
    
    print(f"Computing completion rate for {C} conversations...")
    print(f"Defined states to Found: {defined_states}")

    # check how many conversations have all the defined states in their predicted state trace
    C_complete = sum(
        1 for r in results
        if defined_states.issubset(set(r.get("state_trace", [])))
    )

    return C_complete / C

def compute_average_turns_to_completion(results: list[dict], state_config: dict) -> dict:
    """Calculates the average number of turns taken to complete the conversation.
    Returns averages for both complete conversations only and all conversations."""

    defined_states = {state["name"] for state in state_config.get("states", [])}
    end_state = state_config.get("end_state")
    defined_states.add(end_state)

    C = len(results)
    if C == 0:
        return {"complete_conversations": float("nan"), "all_conversations": float("nan")}
    
    # for all complete conversations, get a list containing the number of turns
    complete_turns = [
        len(r.get("conversation", [])) for r in results
        if defined_states.issubset(set(r.get("state_trace", [])))
    ]
    # for all conversations, get a list containing the number of turns
    all_turns = [len(r.get("conversation", [])) for r in results]

    C_complete = len(complete_turns)

    if C_complete > 0:
        avg_complete = sum(complete_turns) / C_complete
    else:
        avg_complete = float("nan")

    avg_all = sum(all_turns) / C

    return {
        "complete_conversations": avg_complete,
        "all_conversations": avg_all,
    }


def compute_state_coherence(
    results: list[dict],
    state_config: dict,
    model: SentenceTransformer,
    nlp,
    top_k: int = 5,
    return_per_state: bool = False,
) -> float | tuple[float, dict[str, float]]:
    """
    Measures how semantically aligned each utterance is with the instructions of the state it was produced in. aka "Instruction Coherence (IC)".

    For each state S, extract the top-k keyphrases K_S from the instructions of that state using PyTextRank.
    StateCoherence_{i,S}  = mean cosine similarity of all utterances in state S to K_S.
    ConvStateCoherence_i  = mean of StateCoherence_{i,S} across all states in conversation i.
    StateCoherence        = mean of ConvStateCoherence_i across all conversations.
    """

    # Extract top-k keyphrase embeddings for every state from its instructions
    state_keyword_embs = {}
    for state in state_config.get("states", []):
        name = state["name"]
        instructions = state.get("instructions", state.get("description", ""))
        if not instructions:
            continue
        # if top_k = 0, use the full instructions text as the single "keyphrase"
        if top_k == 0:
            phrases = [instructions]
        else:
            doc = nlp(instructions)
            phrases = [p.text for p in doc._.phrases[:top_k]]

        if not phrases:
            print(f"Warning: No keyphrases found for state '{name}'. Using full instructions as fallback.")
            phrases = [instructions]  # fallback: embed full instructions text
        
        phrase_embs = model.encode(phrases, convert_to_numpy=True, show_progress_bar=False)
        state_keyword_embs[name] = phrase_embs  # (top_k, dim)

    # Compute StateCoherence for each conversation
    conv_state_coherences = []
    per_state_scores: dict[str, list[float]] = {}

    for result in tqdm.tqdm(results, desc="Computing state coherence"):
        # Group utterance contents by the state they belong to. Here, key is state name, value is list of utterances in that state
        turns_by_state: dict[str, list[str]] = {}
        for turn in result.get("conversation", []):
            state_name = turn.get("state")
            content = turn.get("content", "").strip()
            if state_name and content and state_name in state_keyword_embs:
                turns_by_state.setdefault(state_name, []).append(content)

        # StateCoherence_{i,S} for each visited state
        state_coherences = []
        for state_name, utterances in turns_by_state.items():
            K_S = state_keyword_embs[state_name]
            utt_embs = model.encode(utterances, convert_to_numpy=True, show_progress_bar=False)

            # Compute cosine similarity of each utterance embedding to the state keywords and average them
            sim_scores = [float(np.mean(cosine_similarity(emb.reshape(1, -1), K_S))) for emb in utt_embs]

            score = float(np.mean(sim_scores))
            state_coherences.append(score)  # mean over T_{i,S} turns
            per_state_scores.setdefault(state_name, []).append(score)

        if state_coherences:
            conv_state_coherences.append(float(np.mean(state_coherences)))  # mean over S_N states

    #  Average across all C conversations
    sc_avg = float(np.mean(conv_state_coherences)) if conv_state_coherences else float("nan")

    if return_per_state:
        sc_avg_per_state = {name: float(np.mean(scores)) for name, scores in per_state_scores.items()}
        return sc_avg, sc_avg_per_state
    return sc_avg


def lcs_length(seq1: list[str], seq2: list[str]) -> int:
    """Length of the Longest Common Subsequence of two sequences."""
    m, n = len(seq1), len(seq2)
    # dp table with dimensions (m+1) x (n+1), initialized to 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # If the elements match, take the diagonal value + 1
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            # If they don't match, take the max of left and top cell
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def compute_state_sequence_accuracy(results: list[dict], state_config: dict) -> float:
    """
    StateSequenceAcc = |LCS(S_target, S_predicted)| / |S_target|, averaged across all conversations.
    S_target is the ordered list of states defined in the config plus the end_state.
    S_predicted is the state_trace recorded during the simulation.
    """
    target_sequence = [s["name"] for s in state_config.get("states", [])]
    end_state = state_config.get("end_state")
    if end_state:
        target_sequence.append(end_state)

    N = len(target_sequence)

    # Compute LCS-based sequence accuracy score for each conversation
    scores = [
        lcs_length(target_sequence, result.get("state_trace", [])) / N
        for result in results
    ]

    avg_score = float(np.mean(scores)) if scores else float("nan")
    return avg_score


def evaluate_results(
    results_file: str,
    state_config_file: str,
    model_path: str = "models/MiniLM-L6-v2",
    nlp=None,
    top_k: int = 5,
) -> dict:
    """
    Runs all evaluation metrics on an activity-mode results file.

    Args:
        results_file:      path to the simulation results JSON.
        state_config_file: path to the state config JSON (e.g. memory_activity.json).
        model_path:        SentenceTransformer model path.
        nlp:               spaCy pipeline with PyTextRank already added.
                           If None, state_coherence is skipped.
        top_k:             number of keyphrases to extract per state instruction.
    """
    data = load_results(results_file)
    results = data["results"]
    state_config = load_state_config(state_config_file)

    logger.info(f"Evaluating {len(results)} conversations from {results_file}")

    completion_rate = compute_completion_rate(results, state_config)
    avg_turns = compute_average_turns_to_completion(results, state_config)
    coherence = compute_coherence(results, model_path=model_path)
    seq_acc = compute_state_sequence_accuracy(results, state_config)

    state_coh = None
    
    if nlp is not None:
        model = SentenceTransformer(model_path)
        state_coh = compute_state_coherence(results, state_config, model, nlp, top_k=top_k, return_per_state=True)

    return {
        "num_samples": len(results),
        "completion_rate": completion_rate,
        "avg_turns_to_completion": avg_turns,
        "coherence": coherence,
        "state_coherence": state_coh,
        "state_sequence_accuracy": seq_acc,
        "state_coherence_top_k": top_k,
    }