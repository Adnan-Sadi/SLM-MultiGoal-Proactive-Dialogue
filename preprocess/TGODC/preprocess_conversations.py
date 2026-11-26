import json
import os


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def parse_utterances(line: str) -> list[str]:
    """Split a source.txt line on '|||' into individual utterances."""
    return [u.strip() for u in line.split("|||")]


def is_continuation(prev: list[str], curr: list[str]) -> bool:
    """
    Return True if `curr` continues the same conversation as `prev`.

    The rule: the last utterance of `prev` must appear somewhere inside
    `curr` (but NOT as the very last element, which is always the new one).
    """
    last_utt_in_prev = prev[-1]
    return last_utt_in_prev in curr[:-1]


def build_full_dialogue(samples: list[dict]) -> list[str]:
    """
    Reconstruct the complete ordered dialogue from all samples in a conversation.

    Each sample adds one or more new utterances beyond the previous sample.
    We locate where the previous sample's last utterance appears in the current
    sample's history and collect every utterance that comes after it.
    """
    if not samples:
        return []

    full: list[str] = list(samples[0]["history"])

    for i in range(1, len(samples)):
        prev_last = samples[i - 1]["history"][-1]
        curr_history = samples[i]["history"]

        # Find where the previous row's last utterance sits in the current row
        for j, utt in enumerate(curr_history):
            if utt == prev_last:
                # Everything after position j is new
                for new_utt in curr_history[j + 1:]:
                        full.append(new_utt)
                break

    return full

def finalize_conversation(current_samples, conversations) -> dict | None:
    """Finalize the current conversation by building its full dialogue and assigning an ID."""
    if not current_samples:
        return None

    conv = {
        "conversation_id": len(conversations) + 1,
        "full_dialogue": build_full_dialogue(current_samples),
        "samples": current_samples,
    }

    return conv

# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_split(split_dir: str) -> list[dict]:
    """
    Read all parallel files for one split and return a list of conversation dicts.
    """
    source_lines  = load_lines(os.path.join(split_dir, "source.txt"))
    keyword_lines = load_lines(os.path.join(split_dir, "keywords.txt"))
    context_lines = load_lines(os.path.join(split_dir, "context.txt"))

    n = len(source_lines)
    assert len(keyword_lines) == n, "keywords.txt row count mismatch"
    assert len(context_lines) == n, "context.txt row count mismatch"


    conversations: list[dict] = []
    current_samples: list[dict] = []
    prev_utts: list[str] | None = None
    next_utt_keywords: str = ""

    for i in range(n):
        # Parse the current line into utterances
        curr_utts = parse_utterances(source_lines[i])

        # Check if this line continues the current conversation or starts a new one
        if prev_utts is None or not is_continuation(prev_utts, curr_utts):
            # Finalize the previous conversation (if any) and start a new one
            conv = finalize_conversation(current_samples, conversations)
            if conv is not None:
                conversations.append(conv)
            current_samples = []
            next_utt_keywords = ""

        
        sample: dict = {
            "history": curr_utts,
            "last_utterance": curr_utts[-1],
            "last_utterance_keywords": next_utt_keywords,
            "context_keywords": context_lines[i],
        }

        current_samples.append(sample)
        prev_utts = curr_utts
        next_utt_keywords = keyword_lines[i]

    conv = finalize_conversation(current_samples, conversations)  # flush the last conversation
    if conv is not None:
        conversations.append(conv)

    return conversations


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "TGODC")

    splits = [("train", 8939), ("test", 500), ("valid", 500)]

    for split_name, expected in splits:
        split_dir = os.path.join(data_root, split_name)
        print(f"Processing {split_name} ...", end=" ", flush=True)

        conversations = process_split(split_dir)
        n_found = len(conversations)

        status = "OK" if n_found == expected else f"WARNING: expected {expected}"
        print(f"{n_found} conversations  [{status}]")

        out_path = os.path.join(split_dir, f"{split_name}_conversations.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {"split": split_name, "num_conversations": n_found,
                 "conversations": conversations},
                f, indent=2, ensure_ascii=False,
            )
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()