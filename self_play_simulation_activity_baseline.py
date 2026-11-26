"""
Runs activity-task self-play simulations using the all-instructions baseline.

The model receives all state instructions on every turn instead of dynamically
receiving only the instructions for the current state.
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from base_pipeline_activity import run_one_turn
from utils.TGODC_Utils import load_activity_samples
from utils.chat_utils import format_available_states, get_available_states, load_prompt, load_state_config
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

def simulate_conversation(
    client: OpenAI,
    user_client: OpenAI,
    start_utterance: str,
    *,
    state_config: dict,
    states: list[dict],
    available_states_text: str,
    model_name: str,
    user_model_prompt_path: str,
    max_turns: int,
    max_tokens: int = 700,
) -> dict:
    """Simulate one activity conversation."""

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

    while assistant_turn_count < max_turns:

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

        # Step 2: assistant responds
        t0 = time.time()
        assistant_response, agent_output = run_one_turn(
            client,
            user_response,
            pipeline_state=pipeline_state,
            states=states,
            available_states_text=available_states_text,
            model_name=model_name,
            max_tokens=max_tokens,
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

        if current_state == end_state:
            reached_end_state = True
            break

    result ={
        "start_utterance": start_utterance,
        "target_keyword": None,
        "stopping_mode": "state",
        "max_turns": max_turns,
        "assistant_turns_used": assistant_turn_count,
        "reached_end_state": reached_end_state,
        "final_state": pipeline_state["current_scenario"],
        "state_trace": state_trace,
        "conversation": conversation,
    }
    print(f"Simulation ended after {assistant_turn_count} assistant turns.")
    
    return result

def run_simulation(args: argparse.Namespace) -> None:
    state_config = load_state_config(args.state_config)
    states = get_available_states(state_config)
    available_states_text = format_available_states(states)

    logger.info(f"Loaded {len(states)} states from {args.state_config}")

    # Add the synthetic terminal state used by the simulation loop.
    available_states_text += f"\n{CLOSE_SESSION_DESCRIPTION}"

    logger.info(f"Available states:\n{available_states_text}")

    states.append({"name": CLOSE_SESSION_STATE, "description": CLOSE_SESSION_DESCRIPTION, "instructions": ""})

    start_utterances = load_activity_samples(args.num_samples)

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
        f"max_turns={max_turns}, max_turns_factor={args.max_turns_factor},"
        f"pipeline=single_agent"
    )

    for idx, start_utt in enumerate(tqdm(start_utterances, desc="Simulating conversations")):
        logger.info(f"--- Sample {idx + 1}/{len(start_utterances)} ---")

        result = simulate_conversation(
            client,
            user_client,
            start_utt["starting_utterance"],
            state_config=state_config,
            states=states,
            available_states_text=available_states_text,
            model_name=args.model_name,
            user_model_prompt_path=args.user_model_prompt,
            max_turns=max_turns,
            max_tokens=args.max_tokens,
        )

        result["sample_index"] = idx
        all_results.append(result)

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    

    output_data = {
        "metadata": {
            "pipeline": "activity_baseline_all_state_instructions",
            "state_config": args.state_config,
            "model_name": args.model_name,
            "stopping_mode": "state",
            "max_turns": max_turns,
            "max_turns_factor": args.max_turns_factor,
            "max_tokens": args.max_tokens,
            "num_samples": len(all_results),
            "timestamp": datetime.now().isoformat(),
        },
        "results": all_results,
    }

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {len(all_results)} results to {args.output_file}")


    reached = sum(1 for r in all_results if r["reached_end_state"])
    logger.info(f"Summary: {reached}/{len(all_results)} conversations reached the end state")

    if args.evaluate:
        metrics_path = run_saved_results_evaluation(
            results_file=args.output_file,
            evaluation_type="activity",
            state_config=args.state_config,
            model_path=args.evaluation_model_path,
        )

        logger.info(f"Evaluation metrics saved to {metrics_path}")

    avg_turns = sum(r["assistant_turns_used"] for r in all_results) / max(len(all_results), 1)
    logger.info(f"Average assistant turns used: {avg_turns:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Activity self-play simulation using the "
            "all-state-instructions baseline."
        )
    )

    parser.add_argument(
        "--state_config",
        type=str,
        default="memory_activity.json",
        help="Path to the state instructions JSON file.",
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of activity conversations to simulate.",
    )

    parser.add_argument(
        "--user_model_prompt",
        type=str,
        default="prompts/user_model_mem.txt",
        help="Path to the simulated user system prompt.",
    )

    parser.add_argument(
        "--output_file",
        type=str,
        default=(
            "results/mem_act/"
            "sim_baseline_activity_memory.json"
        ),
        help="Path to save the simulation results.",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="gemma-4-E2B",
        help="Model used for the assistant/chat agents.",
    )

    parser.add_argument(
        "--max_turns",
        type=int,
        default=-1,
        help=(
            "Maximum assistant turns. If -1, use "
            "max_turns_factor multiplied by the number of states."
        ),
    )

    parser.add_argument(
        "--max_turns_factor",
        type=int,
        default=5,
        help="Multiplier used when max_turns is -1.",
    )

    parser.add_argument(
        "--max_tokens",
        type=int,
        default=700,
        help="Maximum tokens for the agent JSON output.",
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