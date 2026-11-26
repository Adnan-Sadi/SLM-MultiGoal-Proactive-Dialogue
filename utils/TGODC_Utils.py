import csv
import random

# set a seed for reproducibility
random.seed(13)

_DEFAULT_ACTIVITY_UTTERANCES = [
    "Hi there!",
    "Hello! How are you doing today?",
    "Hey, Good Morning",
    "Hey, how is it going?",
    "Hi, how is your day going?",
    "Hello! I'm not sure where to start.",
    "Hey there, do you have a moment?",
    "Hi! I've been thinking about something lately.",
]

def load_start_utterances(path: str) -> list[dict]:
    """Load starting utterances and target keywords from a CSV file."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "starting_utterance": row["starting_utterance"].strip(),
                "target_keyword": row["target_keyword"].strip(),
            })
    return rows


def build_keyword_context(keyword: str) -> str:
    """Build additional context instructing Agent-2 to guide toward the target keyword."""
    return (
        f"Target keyword for this conversation: '{keyword}'. "
        "Steer the conversation naturally toward this topic. "
        "Guide the assistant to introduce or relate to this keyword organically when appropriate."
    )

def load_activity_samples(num_samples: int) -> list[dict]:
    """Generate N samples, each with a randomly selected starting utterance and no target keyword."""
    return [
        {"starting_utterance": random.choice(_DEFAULT_ACTIVITY_UTTERANCES), "target_keyword": None}
        for _ in range(num_samples)
    ]