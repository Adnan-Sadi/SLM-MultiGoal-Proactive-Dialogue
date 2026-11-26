# evaluate_self_play.py

import argparse
import json
import logging

from utils.evaluation_utils import evaluate_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate self-play simulation results."
    )
    parser.add_argument(
        "--results_file",
        type=str,
        required=True,
        help="Path to the simulation results JSON file (output of self_play_simulation.py).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Path to the local sentence-transformers model for coherence scoring.",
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
    metrics = evaluate_results(args.results_file, model_path=args.model_path)

    print("\n=== Evaluation Results ===")
    print(f"  Samples evaluated       : {metrics['num_samples']}")
    print(f"  Success rate (exact)    : {metrics['success_rate_exact']:.2%}")
    print(f"  Success rate (lemmatized): {metrics['success_rate_lemmatized']:.2%}")
    print(f"  Avg turns (success)     : {metrics['avg_turns_to_keyword']:.2f}")
    print(f"  Coherence (cosine)      : {metrics['coherence']:.4f}")

    if args.output_file:
        import os
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to {args.output_file}")