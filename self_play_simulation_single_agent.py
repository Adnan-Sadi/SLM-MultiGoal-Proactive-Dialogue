"""
Runs multi-turn conversation simulations using a single-agent pipeline.
Saves results to a JSON file for later evaluation.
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

from single_agent_pipeline import run_one_turn

from utils.TGODC_Utils import load_start_utterances, build_keyword_context, load_activity_samples
from utils.chat_utils import load_prompt, load_state_config, get_available_states, format_available_states
from utils.run_evaluation import run_saved_results_evaluation

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

CLOSE_SESSION_STATE = "close_session"
CLOSE_SESSION_DESCRIPTION = (
    "- close_session: TERMINAL — **transition here only after end_conversation**, once you have said goodbye, conversation "
    "is fully complete and the user has been properly farewelled. "
    "This triggers automatic session termination. Never skip directly to this from other states."
)


# =============================================================================
# User model
# =============================================================================

def call_user_model(
    client: OpenAI,
    conversation_history: list[dict],
    *,
    model_name: str,
    user_model_prompt: str,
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

    messages = (
        [{"role": "system", "content": user_model_prompt}]
        + flipped_history
    )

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
    state_config: dict,
    states: list[dict],
    available_states_text: str,
    model_name: str,
    user_model_prompt_path: str,
    stopping_mode: str,
    max_turns: int,
    max_tokens: int = 700,
) -> dict:
    keyword_context = build_keyword_context(target_keyword) if target_keyword else None
    end_state = state_config.get("end_state", "end_conversation")
    starting_state = states[0]["name"]

    user_model_prompt = load_prompt(user_model_prompt_path)

    pipeline_state = {
        "current_scenario": starting_state,
        "agent_memory": {"key_entities": [], "important_facts": []},
        "tail_history": [],
    }

    conversation = []
    state_trace = [starting_state]

    # The start_utterance acts as the first assistant message
    conversation.append({
        "turn": 0,
        "role": "assistant",
        "content": start_utterance,
        "state": starting_state,
        "response_time": 0,  # pre-defined, not generated
    })
    pipeline_state["tail_history"].append({"role": "assistant", "content": start_utterance})

    assistant_turn_count = 0
    reached_end_state = False

    # will be used as a stopping criterion for keyword-based simulations.
    keyword_found = False

    while assistant_turn_count < max_turns:
        stop_after_this_turn = keyword_found if stopping_mode == "turn" else False

        # Step 1: User model responds
        conv_history_for_user = [{"role": m["role"], "content": m["content"]} for m in conversation]

        t0 = time.time()
        user_response = call_user_model(
            user_client,
            conv_history_for_user,
            model_name=os.getenv("USER_MODEL_NAME", "gemma-4-E2B"),
            user_model_prompt=user_model_prompt,
        )

        conversation.append({
            "turn": len(conversation),
            "role": "user",
            "content": user_response,
            "state": pipeline_state["current_scenario"],
            "response_time": round(time.time() - t0, 3),
        })
        # storing current state seprately, as pipeline_state["current_scenario"] may get updated during the assistant turn
        current_state = pipeline_state["current_scenario"]

        # Step 2: Single agent responds
        t0 = time.time()
        assistant_response, agent_output = run_one_turn(
            client,
            user_response,
            pipeline_state=pipeline_state,
            states=states,
            available_states_text=available_states_text,
            model_name=model_name,
            max_tokens=max_tokens,
            additional_context=keyword_context,
        )

        assistant_turn_count += 1

        conversation.append({
            "turn": len(conversation),
            "role": "assistant",
            "content": assistant_response,
            "state": current_state,
            "agent_output": agent_output,
            "response_time": round(time.time() - t0, 3),
        })

        if not state_trace or state_trace[-1] != current_state:
            state_trace.append(current_state)

        # Check stopping criterion

        # check if keyword is found in the user response
        if target_keyword and target_keyword.lower() in user_response.lower():
            keyword_found = True
            print(f"Keyword '{target_keyword}' found in user response at turn {assistant_turn_count}!")

        # Check if keyword appeared in this assistant response
        if target_keyword and target_keyword.lower() in assistant_response.lower():
            keyword_found = True
            print(f"Keyword '{target_keyword}' found in assistant response at turn {assistant_turn_count}!")

        if stop_after_this_turn:
            break

        # state-based stopping criterion (Used only for state-based simulations)
        if stopping_mode == "state" and current_state == end_state:
            reached_end_state = True
            break
    
    result = {
        "start_utterance": start_utterance,
        "target_keyword": target_keyword,
        "stopping_mode": stopping_mode,
        "max_turns": max_turns,
        "assistant_turns_used": assistant_turn_count,
        "reached_end_state": reached_end_state,
        "final_state": pipeline_state["current_scenario"],
        "state_trace": state_trace,
        "conversation": conversation,
    }

    print(f"Simulation ended after {assistant_turn_count} assistant turns. Keyword found: {keyword_found}")

    return result

# =============================================================================
# Main simulation loop
# =============================================================================

def run_simulation(args: argparse.Namespace) -> None:
    state_config = load_state_config(args.state_config)
    states = get_available_states(state_config)
    available_states_text = format_available_states(states)

    logger.info(f"Loaded {len(states)} states from {args.state_config}")

    if args.start_utterances:
        start_utterances = load_start_utterances(args.start_utterances)
        start_utterances = start_utterances[args.start_idx:args.end_idx or None]
        logger.info(f"Loaded {len(start_utterances)} starting utterances from {args.start_utterances}")
    else:
        start_utterances = load_activity_samples(args.num_samples)

        # add the close_session state to the states list (only for multi-goal activity)
        available_states_text += f"\n{CLOSE_SESSION_DESCRIPTION}"
        states.append({"name": CLOSE_SESSION_STATE, "description": CLOSE_SESSION_DESCRIPTION})
        
    logger.info(f"Available states:\n{available_states_text}")
    # And compute max_turns:
    max_turns = args.max_turns if args.max_turns > 0 else args.max_turns_factor * len(states)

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
        f"stopping_mode={args.stopping_mode}, max_turns={max_turns}, max_turns_factor={args.max_turns_factor},"
        f"pipeline=single_agent"
    )

    for idx, start_utt in enumerate(tqdm(start_utterances, desc="Simulating conversations")):
        logger.info(f"--- Sample {idx + 1}/{len(start_utterances)} ---")

        result = simulate_conversation(
            client,
            user_client,
            start_utt["starting_utterance"],
            start_utt["target_keyword"],
            state_config=state_config,
            states=states,
            available_states_text=available_states_text,
            model_name=args.model_name,
            user_model_prompt_path=args.user_model_prompt,
            stopping_mode=args.stopping_mode,
            max_turns=max_turns,
            max_tokens=args.max_tokens,
        )

        result["sample_index"] = idx
        all_results.append(result)

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    output_data = {
        "metadata": {
            "pipeline": "single_agent",
            "state_config": args.state_config,
            "start_utterances_file": args.start_utterances,
            "model_name": args.model_name,
            "stopping_mode": args.stopping_mode,
            "max_turns": max_turns,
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
        evaluation_type = "activity" if args.stopping_mode == "state" else "keyword"

        metrics_path = run_saved_results_evaluation(
            results_file=args.output_file,
            evaluation_type=evaluation_type,
            state_config=args.state_config if evaluation_type == "activity" else None,
            model_path=args.evaluation_model_path,
        )
        logger.info(f"Evaluation metrics saved to {metrics_path}")

    if args.stopping_mode == "state":
        reached = sum(1 for r in all_results if r["reached_end_state"])
        logger.info(f"Summary: {reached}/{len(all_results)} conversations reached the end state")

    avg_turns = sum(r["assistant_turns_used"] for r in all_results) / max(len(all_results), 1)
    logger.info(f"Average assistant turns used: {avg_turns:.2f}")


# =============================================================================
# Argument parsing and entry point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-play simulation using a single-agent pipeline."
    )
    parser.add_argument(
        "--state_config",
        type=str,
        required=True,
        help="Path to the state instructions JSON file.",
    )
    parser.add_argument(
        "--start_utterances",
        type=str,
        default=None,
        help="Path to the CSV file with starting utterances and target keywords. Used for keyword-based target-guided simulations. If not provided, activity-mode simulations will be run using --start_utterance and --num_samples.",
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

    parser.add_argument(
        "--num_samples", 
        type=int, 
        default=20,
        help="Number of conversations to simulate in activity mode."
    )

    parser.add_argument(
        "--user_model_prompt",
         type=str, 
         default="prompts/user_model.txt",
         help="Path to the user model system prompt text file."
    )

    parser.add_argument(
        "--output_file",
        type=str,
        default="results/simulation_results_single_agent.json",
        help="Path to save the simulation results JSON.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="gemma-4-E2B",
        help="Model used for the assistant/chat agents.",
    )
    parser.add_argument(
        "--stopping_mode",
        type=str,
        choices=["turn", "state"],
        default="turn",
        help="Stopping criterion: 'turn' or 'state'.",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=-1,
        help="Safety cap on turns. If -1, computed as max_turns_factor * num_states.",
    )

    parser.add_argument(
        "--max_turns_factor", 
        type=int, 
        default=5
    )

    parser.add_argument(
        "--max_tokens",
        type=int,
        default=700,
        help="Max tokens for the agent's JSON output per turn.",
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

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(args)