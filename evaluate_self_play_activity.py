# evaluate_self_play_activity.py

import argparse
import json
import logging
import os

import spacy
import pytextrank

from utils.evaluation_utils_activity import evaluate_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate activity-mode self-play simulation results."
    )
    parser.add_argument(
        "--results_file",
        type=str,
        required=True,
        help="Path to the simulation results JSON file.",
    )
    parser.add_argument(
        "--state_config",
        type=str,
        required=True,
        help="Path to the state config JSON file (e.g. memory_activity.json).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Path to the local SentenceTransformer model for coherence scoring.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of top keyphrases to extract per state for state coherence.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    logger.info("Loading spaCy pipeline with PyTextRank...")
    nlp = spacy.load("en_core_web_sm")
    nlp.add_pipe("textrank")

    metrics = evaluate_results(
        results_file=args.results_file,
        state_config_file=args.state_config,
        model_path=args.model_path,
        nlp=nlp,
        top_k=args.top_k,
    )

    # state_coherence is a (score, per_state_dict) tuple when nlp is provided
    state_coh_score, state_coh_per_state = (
        metrics["state_coherence"] if metrics["state_coherence"] is not None else (None, None)
    )
    avg_turns = metrics["avg_turns_to_completion"]

    print("\n=== Activity Mode Evaluation Results ===")
    print(f"  Samples evaluated          : {metrics['num_samples']}")
    print(f"  Completion rate            : {metrics['completion_rate']:.2%}")
    print(f"  Avg turns (complete conv.) : {avg_turns['complete_conversations']:.2f}")
    print(f"  Avg turns (all conv.)      : {avg_turns['all_conversations']:.2f}")
    print(f"  Coherence (cosine)         : {metrics['coherence']:.4f}")
    print(f"  State sequence accuracy    : {metrics['state_sequence_accuracy']:.4f}")
    print(f"  State Coherence top_k       : {metrics['state_coherence_top_k']}")

    if state_coh_score is not None and state_coh_per_state is not None:
        print(f"  State coherence            : {state_coh_score:.4f}")
        print(f"  State coherence (per state):")
        for state, score in state_coh_per_state.items():
            print(f"    {state:<35}: {score:.4f}")

    if args.output_file:
        output = dict(metrics)
        if state_coh_score is not None and state_coh_per_state is not None:
            output["state_coherence"] = {
                "score": state_coh_score,
                "per_state": state_coh_per_state,
            }
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Metrics saved to {args.output_file}")