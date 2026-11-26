"""
Runs multi-turn conversation simulations using a simple prompt-based pipeline.
No structured generation or state management.
"""

import os
import json
import time
import argparse
import logging
from datetime import datetime
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

from base_pipeline import load_prompt, run_one_turn
from utils.TGODC_Utils import load_start_utterances, build_keyword_context
from utils.run_evaluation import run_saved_results_evaluation

load_dotenv()


USER_MODEL_SYSTEM_PROMPT = load_prompt("prompts/user_model.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def call_user_model(
    client: OpenAI,
    conversation_history: list[dict],
    *,
    model_name: str,
    temperature: float = 0.8,
    max_tokens: int = 80,
) -> str:
    flipped_history = []
    for msg in conversation_history:
        if msg["role"] == "assistant":
            flipped_history.append({"role": "user", "content": msg["content"]})
        elif msg["role"] == "user":
            flipped_history.append({"role": "assistant", "content": msg["content"]})
        else:
            flipped_history.append(msg)

    messages = [{"role": "system", "content": USER_MODEL_SYSTEM_PROMPT}] + flipped_history

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


# =============================================================================
# Single conversation simulation
# =============================================================================

def simulate_conversation(
    client: OpenAI,
    user_client: OpenAI,
    start_utterance: str,
    target_keyword: str,
    *,
    system_prompt: str,
    model_name: str,
    max_turns: int,
    max_tokens: int = 150,
) -> dict:
    tail_history: list[dict] = []
    conversation = []

    # The start_utterance acts as the first assistant message
    conversation.append({
        "turn": 0,
        "role": "assistant",
        "content": start_utterance,
        "response_time": 0,
    })
    tail_history.append({"role": "assistant", "content": start_utterance})

    assistant_turn_count = 0
    keyword_found = False

    while assistant_turn_count < max_turns:
        stop_after_this_turn = keyword_found

        # User model responds
        conv_history_for_user = [{"role": m["role"], "content": m["content"]} for m in conversation]

        t0 = time.time()
        user_response = call_user_model(
            user_client,
            conv_history_for_user,
            model_name=os.getenv("USER_MODEL_NAME", "gemma-4-E2B"),
        )

        conversation.append({
            "turn": len(conversation),
            "role": "user",
            "content": user_response,
            "response_time": round(time.time() - t0, 3),
        })

        if stop_after_this_turn:
            break

        # Step 2: Simple pipeline responds
        t0 = time.time()
        assistant_response, tail_history = run_one_turn(
            client,
            user_response,
            tail_history=tail_history,
            system_prompt=system_prompt,
            model_name=model_name,
            max_tokens=max_tokens,
        )
        assistant_turn_count += 1

        conversation.append({
            "turn": len(conversation),
            "role": "assistant",
            "content": assistant_response,
            "response_time": round(time.time() - t0, 3),
        })

        # Check keyword stopping criterion
        if target_keyword and target_keyword.lower() in user_response.lower():
            keyword_found = True
            print(f"Keyword '{target_keyword}' found in user response at turn {assistant_turn_count}!")

        if target_keyword and target_keyword.lower() in assistant_response.lower():
            keyword_found = True
            print(f"Keyword '{target_keyword}' found in assistant response at turn {assistant_turn_count}!")

    print(f"Simulation ended after {assistant_turn_count} assistant turns. Keyword found: {keyword_found}")

    return {
        "start_utterance": start_utterance,
        "target_keyword": target_keyword,
        "max_turns": max_turns,
        "assistant_turns_used": assistant_turn_count,
        "keyword_found": keyword_found,
        "conversation": conversation,
    }


# =============================================================================
# Main simulation loop
# =============================================================================

def run_simulation(args: argparse.Namespace) -> None:
    logger.info(f"Loaded assistant prompt from: {args.assistant_prompt}")

    start_utterances = load_start_utterances(args.start_utterances)
    start_utterances = start_utterances[args.start_idx:args.end_idx]
    logger.info(f"Loaded {len(start_utterances)} starting utterances from {args.start_utterances}")

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", None)
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment. Set it in your .env file.")

    if base_url:
        client = OpenAI(api_key=api_key, base_url=base_url)
        print(f"Using assistant model client with base URL: {base_url}, model name: {args.model_name}")
    else:
        client = OpenAI(api_key=api_key)

    
    # Simulated-user client
    user_api_key = os.getenv("USER_MODEL_API_KEY")
    user_base_url = os.getenv("USER_MODEL_BASE_URL") or None

    if not user_api_key:
        raise ValueError("USER_MODEL_API_KEY not found in environment. Set it in your .env file.")

    if user_base_url:
        user_client = OpenAI(api_key=user_api_key, base_url=user_base_url)
        print(f"Using user model client with base URL: {user_base_url}, model name: {os.getenv('USER_MODEL_NAME', 'gemma-4-E2B')}")
    else:
        user_client = OpenAI(api_key=user_api_key)

    all_results = []
    logger.info(
        f"Starting simulation: model={args.model_name}, "
        f"max_turns={args.max_turns}, pipeline=simple"
    )

    for idx, start_utt in enumerate(tqdm(start_utterances, desc="Simulating conversations")):
        logger.info(f"--- Sample {idx + 1}/{len(start_utterances)} ---")

        keyword_context = build_keyword_context(start_utt["target_keyword"]) if start_utt["target_keyword"] else None
        system_prompt = load_prompt(args.assistant_prompt, additional_context=keyword_context)

        result = simulate_conversation(
            client,
            user_client,
            start_utt["starting_utterance"],
            start_utt["target_keyword"],
            system_prompt=system_prompt,
            model_name=args.model_name,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
        )

        result["sample_index"] = idx
        all_results.append(result)

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    output_data = {
        "metadata": {
            "pipeline": "baseline",
            "start_utterances_file": args.start_utterances,
            "model_name": args.model_name,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "num_samples": len(all_results),
            "timestamp": datetime.now().isoformat(),
        },
        "results": all_results,
    }

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved {len(all_results)} results to {args.output_file}")

    if args.evaluate:
        metrics_path = run_saved_results_evaluation(
            results_file=args.output_file,
            evaluation_type="keyword",
            model_path=args.evaluation_model_path,
        )

        logger.info(f"Evaluation metrics saved to {metrics_path}")

    avg_turns = sum(r["assistant_turns_used"] for r in all_results) / max(len(all_results), 1)
    logger.info(f"Average assistant turns used: {avg_turns:.2f}")
    keyword_hits = sum(1 for r in all_results if r["keyword_found"])
    logger.info(f"Keyword reached: {keyword_hits}/{len(all_results)} conversations")


# =============================================================================
# Argument parsing and entry point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-play simulation using a simple prompt-based pipeline."
    )
    parser.add_argument("--start_utterances", type=str, required=True)
    parser.add_argument(
        "--output_file",
        type=str,
        default="results/simulation_results_simple.json",
    )
    parser.add_argument(
        "--assistant_prompt",
        type=str,
        default="prompts/base_assistant.txt",
        help="Path to the assistant system prompt text file.",
    )

    parser.add_argument(
            "--evaluate",
            action="store_true",
            help="Automatically evaluate the saved simulation results.",
        )
    
    parser.add_argument(
        "--evaluation_model_path",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model used during evaluation.",
    )

    # Slicing args for start_utterances
    parser.add_argument(
        "--start_idx", 
        type=int, 
        default=0
    )
    parser.add_argument(
        "--end_idx", 
        type=int, 
        default=1000,
        help="End index for start_utterances (by default uses the first 1000)."
    )

    parser.add_argument("--model_name", type=str, default="gemma-4-E2B")
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--max_tokens", type=int, default=150)
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(args)