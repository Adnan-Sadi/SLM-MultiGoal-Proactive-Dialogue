"""
Simple prompt-based text completion pipeline.
No structured JSON output, no state management.
"""

import logging
from typing import Optional
from openai import OpenAI
from utils.chat_utils import load_prompt

logger = logging.getLogger(__name__)

def run_one_turn(
    client: OpenAI,
    user_text: str,
    *,
    tail_history: list[dict],
    system_prompt: str,
    model_name: str,
    temperature: float = 0.7,
    max_tokens: int = 150,
) -> tuple[str, list[dict]]:
    messages = (
        [{"role": "system", "content": system_prompt}]
        + tail_history
        + [{"role": "user", "content": user_text}]
    )

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        #reasoning_effort="none" #only need for the gemma-31B model
    )
    response_text = (resp.choices[0].message.content or "").strip()
    
    # Update tail history with the new user and assistant messages, keeping only the last 10 messages for context
    tail_history = tail_history + [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": response_text},
    ]
    if len(tail_history) > 10:
        tail_history = tail_history[-10:]

    return response_text, tail_history