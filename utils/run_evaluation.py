import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_saved_results_evaluation(
    *,
    results_file: str,
    evaluation_type: str,
    state_config: str | None = None,
    model_path: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5,
) -> Path:
    """Run the appropriate evaluator for a saved simulation file."""

    results_path = Path(results_file).resolve()
    metrics_path = results_path.with_name(
        f"{results_path.stem}_metrics.json"
    )

    if evaluation_type == "keyword":
        command = [
            sys.executable,
            str(PROJECT_ROOT / "evaluate_self_play.py"),
            "--results_file",
            str(results_path),
            "--model_path",
            model_path,
            "--output_file",
            str(metrics_path),
        ]

    elif evaluation_type == "activity":
        if not state_config:
            raise ValueError(
                "state_config is required for activity evaluation."
            )

        command = [
            sys.executable,
            str(PROJECT_ROOT / "evaluate_self_play_activity.py"),
            "--results_file",
            str(results_path),
            "--state_config",
            str(Path(state_config).resolve()),
            "--model_path",
            model_path,
            "--top_k",
            str(top_k),
            "--output_file",
            str(metrics_path),
        ]

    else:
        raise ValueError(
            f"Unknown evaluation type: {evaluation_type}"
        )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    return metrics_path