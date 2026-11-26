import json
import logging
from typing import Optional
from dataclasses import dataclass, field


logger = logging.getLogger(__name__)
PLACEHOLDER = "{{additional_context}}"

def load_prompt(path: str, additional_context: Optional[str] = None) -> str:
    """Load a prompt from a plain text file.
    
    If the file contains '{{additional_context}}' and additional_context is provided,
    the placeholder is replaced with the given text. Otherwise the placeholder line
    is removed.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if PLACEHOLDER in text:
        if additional_context:
            text = text.replace(PLACEHOLDER, f"Additional context:\n{additional_context}")
        else:
            # Remove the placeholder line and any surrounding blank lines it leaves
            lines = text.splitlines()
            lines = [l for l in lines if PLACEHOLDER not in l]
            text = "\n".join(lines).strip()

    return text

# =============================================================================
# Chat state tracker
# =============================================================================

@dataclass
class ChatState:
    current_scenario: str

    # state_name -> list of message dicts [{"role": ..., "content": ...}, ...]
    history_by_state: dict[str, list[dict]] = field(default_factory=dict)

    # keep an ordered record of visited states
    state_trace: list[str] = field(default_factory=list)

    def _ensure_state(self, scenario: Optional[str] = None) -> str:
        scenario = scenario or self.current_scenario
        if scenario not in self.history_by_state:
            self.history_by_state[scenario] = []
        return scenario

    def add_message(self, role: str, content: str, scenario: Optional[str] = None) -> None:
        scenario = self._ensure_state(scenario)
        self.history_by_state[scenario].append({"role": role, "content": content})

    def transition_to(self, new_scenario: str) -> None:
        if not self.state_trace or self.state_trace[-1] != self.current_scenario:
            self.state_trace.append(self.current_scenario)
        self.current_scenario = new_scenario
        self._ensure_state(new_scenario)

# =============================================================================
# State instruction loading and formatting
# =============================================================================

def load_state_config(config_path: str) -> dict:
    """Load state instructions from a JSON config file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_available_states(config: dict) -> list[dict]:
    """Return the list of state dicts, sorted by instruction_order."""
    states = config.get("states", [])
    return sorted(states, key=lambda s: s.get("instruction_order", 0))


def format_available_states(states: list[dict]) -> str:
    """
    Format the states list into a human-readable string for the system prompt.
    """
    lines = []
    for s in states:
        lines.append(f"- {s['name']}: {s.get('description', '')}")

    return "\n".join(lines)


def get_instruction_text(states: list[dict], state_name: str) -> str:
    """Retrieve the full instruction text for a given state name."""
    for s in states:
        if s["name"] == state_name:
            return s.get("instructions", "")
    logger.warning(f"No instructions found for state='{state_name}'")
    return ""