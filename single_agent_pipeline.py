"""
Single-agent pipeline, it is kinda equivalent to multi_agent_pipeline but with one agent.
"""

import json
import logging
from typing import Optional
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from utils.chat_utils import get_instruction_text

logger = logging.getLogger(__name__)

# =============================================================================
# Prompt builder
# =============================================================================

def build_agent_system_prompt(
    *,
    available_states_text: str,
    current_state: str,
    instructions_text: str,
    current_memory: Optional[dict] = None,
    additional_context: Optional[str] = None,
) -> str:
    """Build the system prompt for the single agent."""

    memory_section = ""
    if current_memory and (current_memory.get("key_entities") or current_memory.get("important_facts")):
        entities = ", ".join(current_memory.get("key_entities", [])) or "none"
        facts_list = current_memory.get("important_facts", [])
        facts = "\n".join(f"  - {f}" for f in facts_list) or "  none"
        memory_section = f"""
        YOUR WORKING MEMORY (accumulated from previous turns):
        Key entities: {entities}
        Important facts:
        {facts}

        Carry this forward in your output. Keep what's still relevant, add new things, drop what's no longer needed.
        """

    additional_context_section = f"\nAdditional context:\n{additional_context}\n" if additional_context else ""

    return f"""
    You are a conversational assistant having a target-guided conversation.

    The conversation is organized into states. Each state has specific goals and transition conditions.

    Here is an ordered list of AVAILABLE_STATES:
    {available_states_text}

    CURRENT_STATE:
    "{current_state}"

    INSTRUCTIONS FOR CURRENT_STATE:
    ----------------
    {instructions_text}

    {additional_context_section}

    Based on the conversation history and your working memory, your tasks:

    1. **Assess Progress**: How well have the current state's objectives been met?
    2. **Compose Response**: Write a direct, natural reply to the user that fulfills the current state's goal.
    3. **State Transition**: Should we stay in current state or move to the next?

    Guidelines for your response:
    - Respond in plain natural language only.
    - Keep it short and friendly (1-3 sentences).
    - Do NOT use emojis or emoticons.
    - Do NOT include meta-commentary, reasoning, or analysis in the response field.

    State Transition Rules:
    - Only advance states when current objectives are complete.
    - If user seems confused or off-track, stay in current state.
    - Choose the most logical next state from available options.

    Output format: Valid JSON only, no markdown.

    Required fields:
    - "response": Your direct conversational reply to the user
    - "next_state": Current state name or next appropriate state
    - "updated_memory": A dictionary containing your working memory with "key_entities" (list of strings) and "important_facts" (list of strings)

    {memory_section}
    Conversation History:
    """.strip()


# =============================================================================
# LLM invocation
# =============================================================================

def call_agent(
    client: OpenAI,
    messages: list[ChatCompletionMessageParam],
    current_state: str,
    *,
    model_name: str,
    temperature: float = 0.7,
    max_tokens: int = 700,
) -> dict:
    """Call the agent and return parsed JSON output."""
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="none",
        response_format={"type": "json_object"},
    )
    raw_text = (resp.choices[0].message.content or "").strip()

    try:
        parsed = json.loads(raw_text)

        # Validate the parsed output
        if not isinstance(parsed, dict):
            raise ValueError("response must be a JSON object")
        # Validate required fields
        for field in ("response", "next_state"):
            if not isinstance(parsed.get(field), str):
                raise ValueError(f"{field} must be a string")
        # Validate updated_memory
        updated_memory = parsed.get("updated_memory")
        if not isinstance(updated_memory, dict):
            logger.warning("Invalid or missing updated_memory; using empty memory.")
            
            updated_memory = {"key_entities": [], "important_facts": []}
            parsed["updated_memory"] = updated_memory

        # Validate key_entities and important_facts
        for field in ("key_entities", "important_facts"):
            if field not in updated_memory:
                logger.warning("Missing updated_memory.%s; using an empty list.", field)
                updated_memory[field] = []
            values = updated_memory[field]
            if values is None:
                updated_memory[field] = []
            elif isinstance(values, list):
                updated_memory[field] = [str(value) for value in values]
            else:
                updated_memory[field] = [str(values)]

            if updated_memory[field] != values:
                logger.warning("Normalized updated_memory.%s to a list of strings",field)

    except ValueError as exc:
        logger.warning("Invalid agent output (%s), using defaults. Raw: %s", exc, raw_text[:200])
        parsed = {
            "response": "I see, tell me more.",
            "next_state": current_state,
            "updated_memory": {"key_entities": [], "important_facts": []},
        }
    return parsed


# =============================================================================
# Main pipeline: one turn
# =============================================================================

def run_one_turn(
    client: OpenAI,
    user_text: str,
    *,
    pipeline_state: dict,
    states: list[dict],
    available_states_text: str,
    model_name: str,
    max_tokens: int = 700,
    additional_context: Optional[str] = None,
) -> tuple[str, dict]:
    """
    Execute one turn of the single-agent pipeline.

    Args:
        client: OpenAI client instance.
        user_text: The user's message for this turn.
        pipeline_state: Mutable dict that persists across turns. Contains:
            - "current_scenario": current state name
            - "agent_memory": dict with key_entities and important_facts
            - "tail_history": list of message dicts (rolling window)
        states: list of state dicts from the config.
        available_states_text: formatted string of available states.
        model_name: model name for the agent.
        max_tokens: max tokens for the agent's full JSON output.
        additional_context: optional extra context string injected into the prompt.

    Returns:
        Tuple of (response_text, agent_output_dict).
    """
    start_state = states[0]["name"]
    current = pipeline_state.get("current_scenario", start_state)
    tail_history = pipeline_state.get("tail_history", [])

    instructions_text = get_instruction_text(states, current)

    agent_system = build_agent_system_prompt(
        available_states_text=available_states_text,
        current_state=current,
        instructions_text=instructions_text,
        current_memory=pipeline_state.get("agent_memory"),
        additional_context=additional_context,
    )

    messages = (
        [{"role": "system", "content": agent_system}]
        + tail_history
        + [{"role": "user", "content": user_text}]
    )

    agent_output = call_agent(
        client,
        messages,
        current_state=current,
        model_name=model_name,
        temperature=0.7,
        max_tokens=max_tokens,
    )

    response_text = agent_output.get("response", "I see, tell me more.").strip()
    pipeline_state["current_scenario"] = agent_output.get("next_state", current)
    pipeline_state["agent_memory"] = agent_output.get(
        "updated_memory", {"key_entities": [], "important_facts": []}
    )

    tail_history.append({"role": "user", "content": user_text})
    tail_history.append({"role": "assistant", "content": response_text})

    if len(tail_history) > 10:
        tail_history = tail_history[-10:]

    pipeline_state["tail_history"] = tail_history

    return response_text, agent_output