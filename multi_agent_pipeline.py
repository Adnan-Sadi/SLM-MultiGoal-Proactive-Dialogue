"""
Multi-agent pipeline
"""

import json
import logging
from typing import Optional
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from utils.chat_utils import get_instruction_text, ChatState

logger = logging.getLogger(__name__)


# =============================================================================
# Prompt builders
# =============================================================================

def build_agent1_system_prompt(*, agent2_instructions: str, instruction_text: str, add_state_instruction: bool) -> str:
    """Build the system prompt for Agent-1 (response generator)."""
    if add_state_instruction:
        state_instruction = f"""
        CURRENT_STATE_INSTRUCTION:
        ----------------
        {instruction_text}
        
        This instruction is provides context regarding the current conversation state. You should should use this as a reference when following the supervisors instructions.
        """
    else:
        state_instruction = ""

    return f"""
    You are an assistant whose job is to respond to user queries. You will be given instructions 
    by your superiors on how to respond to the user. You will need to follow those instructions.
    But **Remember, your instructions will only provide general guidelines on how to respond, 
    and you need to match them to the specific context of the conversation based on conversation history.**

    {state_instruction}

    SUPERVISOR INSTRUCTIONS:
    ----------------
    {agent2_instructions}
    ----------------

    Rules:
    - Respond in plain natural language only.
    - Follow the supervisor's guidance while maintaining a natural flow
    - Do NOT mention the supervisor instructions.
    - Do NOT include explanations, reasoning, or analysis.
    - Keep it short and friendly.
    - Do not use emojis or emoticons.

    Current Conversation History:
    """.strip()


def build_agent2_system_prompt(
    *,
    available_states_text: str,
    current_state: str,
    instructions_text: str,
    current_memory: Optional[dict] = None,
    additional_context: Optional[str] = None,
) -> str:
    """Build the system prompt for Agent-2 (state predictor / supervisor)."""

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
    You are a conversation specialist supervising another assistant.

    The conversation is structured into states. Each state has goals and transition conditions.

    Here is an ordered list of AVAILABLE_STATES:
    {available_states_text}

    CURRENT_STATE:
    "{current_state}"

    INSTRUCTIONS FOR CURRENT_STATE:
    ----------------
    {instructions_text}

    {additional_context_section}
    
    Based on the conversation history and your working memory from previous turns, your tasks:

    1. **Assess Progress**: How well have the current state's objectives been met?
    2. **Plan Next Response**: What should the assistant focus on in their immediate response?
    3. **State Transition**: Should we stay in current state or move to the next?

    Guidelines for agent1_instructions:
    - Be specific about what to address or ask
    - Include any key information to convey
    - Specify the tone or approach needed
    - **Only give your assistant clear guidance on how to respond in the current context.** For example, instead of telling the assistant to say "Hello, how can I help you today?", you might instruct them to "Greet the user warmly and ask how you can assist them with their current needs."

    State Transition Rules:
    - Only advance states when current objectives are complete
    - If user seems confused or off-track, stay in current state
    - Choose the most logical next state from available options

    Output format: Valid JSON only, no markdown.
    
    Required fields:
    - "agent1_instructions": Specific guidance for the assistant's response
    - "next_state": Current state name or next appropriate state
    - "updated_memory": A dictionary containing your working memory with "key_entities" (list of strings) and "important_facts" (list of strings)

    {memory_section}
    Conversation History:
    """.strip()


# =============================================================================
# LLM invocation helpers
# =============================================================================

def call_agent1(
    client: OpenAI,
    messages: list[ChatCompletionMessageParam],
    *,
    model_name: str,
    temperature: float = 0.7,
    max_tokens: int = 256,
) -> str:
    """Call Agent-1 (free-form response generation)."""
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="none",
    )
    return (resp.choices[0].message.content or "").strip()


def call_agent2(
    client: OpenAI,
    messages: list[ChatCompletionMessageParam],
    current_state: str,
    *,
    model_name: str,
    temperature: float = 0.2,
    max_tokens: int = 700,
) -> dict:
    """
    Call Agent-2 (state prediction + supervisor instructions).
    Returns parsed JSON dict with keys: agent1_instructions, next_state, updated_memory.
    """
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
        for field in ("agent1_instructions", "next_state"):
            if not isinstance(parsed.get(field), str):
                raise ValueError(f"{field} must be a string")
        # Validate updated_memory
        updated_memory = parsed.get("updated_memory")
        if not isinstance(updated_memory, dict):
            logger.warning("Invalid or missing updated_memory; using empty memory.")
            # replace with empty memory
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
            "agent1_instructions": "Respond warmly and briefly.",
            "next_state": current_state,
            "updated_memory": {"key_entities": [], "important_facts": []},
        }
    return parsed


# =============================================================================
# Main pipeline: one turn of the multi-agent conversation
# =============================================================================

def run_one_turn(
    client: OpenAI,
    user_text: str,
    *,
    pipeline_state: dict,
    states: list[dict],
    available_states_text: str,
    model_name: str,
    agent1_max_tokens: int = 256,
    agent2_max_tokens: int = 700,
    additional_context: Optional[str] = None,
) -> tuple[str, dict]:
    """
    Execute one turn of the two-agent pipeline

    Args:
        client: OpenAI client instance.
        user_text: The user's message for this turn.
        pipeline_state: Mutable dict that persists across turns. Contains:
            - "current_scenario": current state name
            - "agent2_instructions": last instructions from Agent-2
            - "agent2_memory": dict with key_entities and important_facts
            - "tail_history": list of message dicts (rolling window)
        states: list of state dicts from the config.
        available_states_text: formatted string of available states.
        model_name: model name for both agents.
        agent1_max_tokens: max tokens for Agent-1 response.
        agent2_max_tokens: max tokens for Agent-2 response.
    Returns:
        The assistant's response text.
    """
    start_state = states[0]["name"]
    current = pipeline_state.get("current_scenario", start_state)
    tail_history = pipeline_state.get("tail_history", [])

    # Agent-2 analyze conversation and predict state
    instructions_text = get_instruction_text(states, current)

    agent2_system = build_agent2_system_prompt(
        available_states_text=available_states_text,
        current_state=current,
        instructions_text=instructions_text,
        current_memory=pipeline_state.get("agent2_memory"),
        additional_context=additional_context,
    )

    agent2_messages = (
        [{"role": "system", "content": agent2_system}]
        + tail_history
        + [{"role": "user", "content": user_text}]
    )

    agent2_output = call_agent2(
        client, 
        agent2_messages,
        current_state=current, 
        model_name=model_name, 
        temperature=0.2,
        max_tokens=agent2_max_tokens
    )

    # Update pipeline state from Agent-2's output
    pipeline_state["agent2_instructions"] = agent2_output.get(
        "agent1_instructions",
        "Respond warmly and briefly.", # default instructions if not provided
    )
    pipeline_state["current_scenario"] = agent2_output.get("next_state", current)
    pipeline_state["agent2_memory"] = agent2_output.get(
        "updated_memory", {"key_entities": [], "important_facts": []}
    )

    # Agent-1 generate response
    agent1_system = build_agent1_system_prompt(
        agent2_instructions=pipeline_state["agent2_instructions"],
        instruction_text=instructions_text,
        add_state_instruction=False
    )

    agent1_messages = (
        [{"role": "system", "content": agent1_system}]
        + tail_history
        + [{"role": "user", "content": user_text}]
    )

    assistant_text = call_agent1(
        client,
        agent1_messages,
        model_name=model_name,
        max_tokens=agent1_max_tokens,
    )

    # Update rolling tail history (keep last 10 messages = 5 turns)
    tail_history.append({"role": "user", "content": user_text})
    tail_history.append({"role": "assistant", "content": assistant_text})

    if len(tail_history) > 10:
        tail_history = tail_history[-10:]

    pipeline_state["tail_history"] = tail_history

    return assistant_text, agent2_output