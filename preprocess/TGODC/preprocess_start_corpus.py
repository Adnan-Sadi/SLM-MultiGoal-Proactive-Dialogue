"""
Build a CSV of unique starting utterances paired with a random target keyword.
"""
import csv
import os
import random


def load_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def main() -> None:
    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "TGODC")

    start_corpus_path = os.path.join(data_root, "start_corpus.txt")
    keywords_path     = os.path.join(data_root, "target_keywords_for_simulation.txt")
    out_path          = os.path.join(data_root, "unique_starts_with_keywords.csv")

    all_starts = load_lines(start_corpus_path)
    keywords   = load_lines(keywords_path)

    # remove duplicates from the start corpus
    seen: set[str] = set()
    unique_starts: list[str] = []
    for utt in all_starts:
        if utt not in seen:
            seen.add(utt)
            unique_starts.append(utt)

    print(f"Total lines      : {len(all_starts)}")
    print(f"Unique utterances: {len(unique_starts)}")
    print(f"Available keywords: {len(keywords)}")
    
    # randomly pair each unique starting utterance with a target keyword and save to CSV
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["starting_utterance", "target_keyword"])
        for utt in unique_starts:
            writer.writerow([utt, random.choice(keywords)])

    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()