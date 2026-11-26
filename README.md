# SLM-MultiGoal-Proactive-Dialogue
This repository contains the source code for the paper "Towards Adapting Small Language Models for Proactive Dialogue: An Agentic Framework for Multi-goal Conversations" that was accepted at EACL 2027 (Findings). The paper proposes a framework for adapting small language models to handle proactive multi-goal conversations. 

---

## Setup

**1. Create and activate a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```
**2. Install dependencies**

```bash
pip install -r requirements.txt
```
Download the English-language pipeline from spacy:
```bash
python -m spacy download en_core_web_sm
```

**3. Set up environment variables**

The simulation scripts connect to an existing OpenAI-compatible model server; they do not start or deploy the model. `OPENAI_BASE_URL` identifies the assistant endpoint, while `USER_MODEL_BASE_URL` identifies the simulated-user endpoint. Both clients may use the same server.

Create a `.env` file in the project root and add your OpenAI API key:

```env
OPENAI_API_KEY=your_assistant_endpoint_key # replace with your own key
OPENAI_BASE_URL=http://localhost:8000/v1   # replace with you own deployment endpoint

USER_MODEL_API_KEY=your_user_endpoint_key # replace with your own key
USER_MODEL_BASE_URL=http://localhost:8000/v1 # replace with you own deployment endpoint
USER_MODEL_NAME=gemma-4-E2B
```

## Usage

### Target-Keyword Task Simulation inputs
The target-keyword task simulation inputs use the included [`data/TGODC/unique_starts_with_keywords.csv`](data/TGODC/unique_starts_with_keywords.csv).
Preprocessing is not required to run the experiments with this file. Our experiments use the first 1000 samples (0–999) of this CSV. All three keyword simulation scripts select these rows by default.

To generate a new CSV, place the following input files under `data/TGODC/`:

```text
start_corpus.txt
target_keywords_for_simulation.txt
```

Then run:

```bash
python preprocess/TGODC/preprocess_start_corpus.py
```

The original source dataset files are not included in this repository. Regeneration randomly assigns keywords to starting utterances and may produce different
pairs. The original Target-Guided Open-Domain Conversation dataset is available from the [TGODC project page](https://targetconversation-sysu.github.io/TGODC.html).

## Run Self-play Simulation
Runs multi-turn conversations between a simulated user and the assistant pipeline. Two simulation modes are supported:

- **Keyword mode**: A random starting utterance and a target keyword are drawn from a CSV. The simulation stops one exchange after the keyword appears, or when `max_turns` is reached.
- **Activity mode**: A set of opening utterances are selected based on the `num_samples` conversations. The simulation stops when the assistant reaches the terminal state (`close_session`), or when `max_turns` is reached as a safety cap. `max_turns` can be set explicitly or computed automatically as `max_turns_factor × num_states`. `max_turns` counts generated assistant responses. With ten activity states, factor five permits 50 assistant responses and up to 101 recorded utterances when including the opening and user responses.

**Please adjust the `output_file` file names accordingly when running the commands.**
The simulation scripts' `--evaluate` option automatically evaluates newly generated outputs. For activity simulations, it computes IC@5 by default;
run the activity [evaluation commands](#evaluate-sec) with `--top_k 0` to obtain IC@all.

### Baseline Pipeline
- **Keyword mode**:
The baseline uses a simple prompt-based pipeline with no state management. Only keyword mode is supported.

```bash
python self_play_simulation_beseline.py \
    --start_utterances data/TGODC/unique_starts_with_keywords.csv \
    --output_file results/TGODC/self-play/sim_baseline.json \
    --model_name gemma-4-E2B \
    --max_turns 8 \
    --evaluate
```
- **Activity Mode**:
This is the composite-prompt ablation from Section 5. It retains the single-agent setup's structured output, state prediction, and working memory, but supplies all state instructions on every turn instead of retrieving only the current state's instructions.
```bash
python self_play_simulation_activity_baseline.py \
  --state_config memory_activity.json \
  --num_samples 100 \
  --output_file results/mem_act/sim_baseline_memory_activity.json \
  --model_name gemma-4-E2B \
  --max_turns_factor 5 \
  --user_model_prompt prompts/user_model_mem.txt \
  --evaluate
```


### Single-agent pipeline self-play
- **Keyword mode**:
```bash
python self_play_simulation_single_agent.py \
    --state_config state_instructions.json \
    --start_utterances data/TGODC/unique_starts_with_keywords.csv \
    --output_file results/sim_single_agent.json \
    --model_name gemma-4-E2B \
    --stopping_mode turn \
    --max_turns 8 \
    --user_model_prompt prompts/user_model.txt \
    --evaluate
```
- **Activity mode**:
```bash
python self_play_simulation_single_agent.py \
    --state_config memory_activity.json \
    --num_samples 100 \
    --output_file results/mem_act/sim_single_agent_memory_activity.json \
    --model_name gemma-4-E2B \
    --stopping_mode state \
    --max_turns_factor 5 \
    --user_model_prompt prompts/user_model_mem.txt \
    --evaluate
```

### Multi-agent pipeline self-play
- **Keyword mode**:
```bash
# Turn-based stopping (assistant gets 8 chances)
python self_play_simulation_multi_agent.py \
    --state_config state_instructions.json \
    --start_utterances data/TGODC/unique_starts_with_keywords.csv \
    --start_idx 0 \
    --end_idx 1000 \
    --output_file results/TGODC/sim_multi_agent.json \
    --model_name gemma-4-E2B \
    --stopping_mode turn \
    --max_turns 8 \
    --user_model_prompt prompts/user_model.txt \
    --evaluate
```

- **Activity mode**:
```bash
python self_play_simulation_multi_agent.py \
    --state_config memory_activity.json \
    --num_samples 100 \
    --output_file results/mem_act/sim_multi_agent_memory_activity.json \
    --model_name gemma-4-E2B \
    --stopping_mode state \
    --max_turns_factor 5 \
    --user_model_prompt prompts/user_model_mem.txt \
    --evaluate
```

<a id="evaluate-sec"></a>
## Evaluate Self-play Results
Evaluates the conversations generated by the self-play simulation using evaluation metrics. The default embedding model is
`sentence-transformers/all-MiniLM-L6-v2`. Use `--model_path` to select a local copy or a different model.

- **Keyword mode evaluation**:
```bash
python evaluate_self_play.py \
  --results_file results/sim_multi_agent.json \
  --output_file results/eval_metrics.json
```

- **Activity mode evaluation**:
```bash
python evaluate_self_play_activity.py \
  --results_file results/mem_act/sim_multi_agent_merged.json \
  --state_config memory_activity.json \
  --top_k 5 \
  --output_file results/mem_act/metrics/eval_metrics_activity.json
```
Use --top_k 0 for IC@all and --top_k 5 for IC@5.