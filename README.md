# genagents: Generative Agent Simulations of 1,000 People

![Cover Image](static_dir/cover3.png)

## Overview

This project introduces a novel agent architecture that simulates the attitudes and behaviors of real individuals by applying large language models (LLMs) to qualitative interviews about their lives. These agents replicate participants' responses on various social science measures, providing a foundation for new tools to investigate individual and collective behavior.

In the coming months, the authors at Stanford University plan to make available generative agents of 1,000 people—based on 2,000 hours of interviews—via a restricted API for research purposes. To support research while protecting participant privacy, this restricted access will offer a two-pronged system:

1. **Open Access to Aggregated Responses on Fixed Tasks**: Researchers can access aggregated data to analyze general trends and patterns.
2. **Restricted Access to Individual Responses on Open Tasks**: Researchers can request access to individual agents' responses for more detailed studies, subject to a review process ensuring ethical considerations are met.

This codebase offers two main components:

1. **Codebase for Creating and Interacting with Generative Agents**: Tools to build new agents based on your own data and interact with them. Query agents with surveys, experiments, and other stimuli to study their responses.
2. **Demographic Agent Banks**: A bank of over 3,000 agents created using demographic information from the General Social Survey (GSS) as a starting point to explore the codebase. *Note: The names and addresses are fictional.*

Additionally, to provide users with a sense of the interview-based agents, we offer an example generative agent of one of the authors, created using the same interview protocol used in our paper.

## Table of Contents

- [Installation](#installation)
  - [Requirements](#requirements)
  - [Dependencies](#dependencies)
  - [Configuration](#configuration)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
  - [Creating a Generative Agent](#creating-a-generative-agent)
  - [Interacting with Agents](#interacting-with-agents)
    - [Categorical Responses](#categorical-responses)
    - [Numerical Responses](#numerical-responses)
    - [Open-Ended Questions](#open-ended-questions)
  - [Memory and Reflection](#memory-and-reflection)
    - [Adding Memories](#adding-memories)
    - [Reflection](#reflection)
  - [Saving and Loading Agents](#saving-and-loading-agents)
- [Sample Agent](#sample-agent)
- [Retrieving Memories from HippoRAG](#retrieving-memories-from-hipporag)
- [Benchmarking on POV Wiki Profiles](#benchmarking-on-pov-wiki-profiles)
- [Agent Bank Access](#agent-bank-access)
- [Contributing](#contributing)
- [License](#license)
- [References](#references)
- [Contact](#contact)

## Installation

### Requirements

- Python 3.7 or higher
- An OpenAI API key with access to GPT-4 or GPT-3.5-turbo models

### Dependencies

Install the required Python packages using pip:

```bash
pip install -r requirements.txt
```

### Configuration

Create a `settings.py` file in the `simulation_engine` folder (where `example-settings.py` is located). Place the following content in `settings.py`:

```python
from pathlib import Path

OPENAI_API_KEY = "YOUR_API_KEY"  # example-settings.py reads the environment variable
KEY_OWNER = "YOUR_NAME"

DEBUG = False

MAX_CHUNK_SIZE = 4

LLM_VERS = "gpt-4o-mini"

BASE_DIR = f"{Path(__file__).resolve().parent.parent}"

POPULATIONS_DIR = f"{BASE_DIR}/agent_bank/populations"
LLM_PROMPT_DIR = f"{BASE_DIR}/simulation_engine/prompt_template"
```

Replace `"YOUR_API_KEY"` with your actual OpenAI API key and `"YOUR_NAME"` with your name.

## Repository Structure

- `genagents/`: Core module for creating and interacting with generative agents
  - `genagents.py`: Main class for the generative agent
  - `modules/`: Submodules for interaction and memory management
    - `interaction.py`: Handles agent interactions and responses
    - `memory_stream.py`: Manages the agent's memory and reflections
- `simulation_engine/`: Contains settings and global methods
  - `prompt_template/`: All LLM prompts used in this project
  - `settings.py`: Configuration settings for the simulation engine
  - `global_methods.py`: Helper functions used across modules
  - `gpt_structure.py`: Functions for interacting with the GPT models
  - `llm_json_parser.py`: Parses JSON outputs from language models
- `agent_bank/`: Directory for storing agent data
  - `populations/`: Contains pre-generated agents
    - `gss_agents/`: Demographic agent data based on the GSS
    - `single_agent/`: Example agent data (see [Sample Agent](#sample-agent))
- `benchmark/`: Benchmarks agents built from POV Wiki profiles
- `tests/`: Offline tests (`python -m unittest`)
- `README.md`: This readme file
- `requirements.txt`: List of Python dependencies

## Usage

### Creating a Generative Agent

To create a new generative agent, use the `GenerativeAgent` class from the `genagents` module:

```python
from genagents.genagents import GenerativeAgent

# Initialize a new agent
agent = GenerativeAgent()

# Update the agent's scratchpad with personal information
agent.update_scratch({
    "first_name": "John",
    "last_name": "Doe",
    "age": 30,
    "occupation": "Software Engineer",
    "interests": ["reading", "hiking", "coding"]
})
```

The `update_scratch` method allows you to add personal attributes to the agent, which are used in interactions.

### Interacting with Agents

#### Categorical Responses

You can ask the agent to respond to categorical survey questions:

```python
questions = {
    "Do you enjoy outdoor activities?": ["Yes", "No", "Sometimes"]
}

response = agent.categorical_resp(questions)
print(response["responses"])
```

#### Numerical Responses

For numerical questions:

```python
questions = {
    "On a scale of 1 to 10, how much do you enjoy coding?": [1, 10]
}

response = agent.numerical_resp(questions, float_resp=False)
print(response["responses"])
```

#### Open-Ended Questions

Have the agent generate open-ended responses:

```python
dialogue = [
    ("Interviewer", "Tell me about your favorite hobby."),
]

response = agent.utterance(dialogue)
print(response)
```

### Memory and Reflection

Agents have a memory stream that allows them to remember and reflect on experiences.

#### Adding Memories

```python
agent.remember("Went for a hike in the mountains.", time_step=1)
```

#### Reflection

Agents can reflect on their memories to form new insights:

```python
agent.reflect(anchor="outdoor activities", time_step=2)
```

### Saving and Loading Agents

You can save the agent's state to a directory for later use:

```python
agent.save("path/to/save_directory")
```

To load an existing agent:

```python
agent = GenerativeAgent(agent_folder="path/to/save_directory")
```

## Sample Agent

A sample agent is provided in the `agent_bank/populations/single_agent/` directory. This agent includes a pre-populated memory stream and scratchpad information for demonstration purposes.

You can load and interact with the sample agent as follows:

```python
agent = GenerativeAgent(agent_folder="agent_bank/populations/single_agent")

# Interact with the agent
questions = {
    "Do you enjoy outdoor activities?": ["Yes", "No", "Sometimes"]
}
response = agent.categorical_resp(questions)
print(response["responses"])
```

## Retrieving Memories from HippoRAG

By default an agent speaks from the 120 memories closest to the conversation. It can instead ask a [HippoRAG profile service](https://github.com/yuguang/HippoRAG) (`hipporag-profiles`), which runs in its own environment and is reached over HTTP. This is off unless `HIPPORAG_URL` is set.

```bash
export HIPPORAG_URL=http://127.0.0.1:8791
export HIPPORAG_PROFILES_TOKEN=...   # only if the service requires one

# Index an agent's memories. This sends them to the service and its model provider.
python -m genagents.modules.profile_qa sync path/to/agent_folder --yes

# Then chat with that folder (set agent_folder at the bottom of main.py).
python main.py
```

- The folder's name, lower-cased, names the index, so it must be up to 80 of `a-z`, `0-9`, `_` and `-`, starting with a letter or digit.
- The service is asked for 10 passages, using the interviewer's last two turns. If it fails or takes over 5 seconds, a warning is logged and the memory stream is used.
- Agents with 120 or fewer memories already see all of them, so they never call the service. That includes the sample agent.
- Only `utterance` uses it; categorical and numerical answers do not.
- Run `sync` again after adding memories; until then the service doesn't have them.

## Benchmarking on POV Wiki Profiles

`benchmark/` builds agents from the profiles of a [POV Wiki](https://povwiki.com) checkout and tests whether they predict what each person really said or did on an occasion the agent has not seen. It reads the checkout in place (`../povwikidemo` by default; change it with `--povwiki-dir` or `POVWIKI_DIR`) and never writes to it.

The agents run on a local Qwen2-7B, so [start its server](#running-the-agent-on-vllm) before `run`.

```bash
cp simulation_engine/example-settings.py simulation_engine/settings.py  # once
python -m benchmark list                 # profiles and question sets, no API calls
python -m benchmark run --limit 10       # a small trial
python -m benchmark run                  # every question; keeps the trial's answers
```

### How the agent is used

The agent is the model that plays the person. It has no tools and takes no steps of its own: each question is one prompt and one short answer.

1. **Build.** `benchmark/arms.py` makes a `GenerativeAgent` from the person's name, introduction and views. Which of these it gets depends on the arm (below).
2. **Retrieve.** If it has more than 120 views, the 120 closest to the question are chosen with OpenAI embeddings.
3. **Answer.** The agent model (`--model`) gets those views and the question, and replies as the person, in at most 90 words, as `{"utterance": "..."}`. With `--task choice` it picks one of two options instead.
4. **Grade.** The judge (`--judge-model` in `run`) compares the answer with what the person really said or did, without being told which arm wrote it. `run` grades once; `compare` grades five times and takes the majority.

| Work | Model | Where |
|---|---|---|
| Playing the person | `mlx-community/Qwen2-7B-Instruct-4bit` | Your vLLM server |
| Judging, and finding which answers a page holds | `gpt-6.1-terra` | OpenAI |
| Embedding views and questions | `text-embedding-3-small` | OpenAI |

So a run still needs an OpenAI key and still costs money, most of it for the judge. One model plays every arm of a run, so a gap between arms comes from what the agent was given. `main.py` is separate: it chats with the `LLM_VERS` model from `settings.py`.

### Running the agent on vLLM

On an Apple Silicon Mac with macOS 15 or later:

```bash
# Once
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal

# In its own terminal; downloads 4.3 GB the first time. Ctrl-C stops it.
vllm serve mlx-community/Qwen2-7B-Instruct-4bit --host 127.0.0.1 --port 6580 \
  --gpu-memory-utilization 0.4 --max-model-len 16384 --max-num-seqs 8

# In another terminal
python -m benchmark run --limit 10
```

- **Routing.** A `--model` with a slash in its name goes to the vLLM server; any other name goes to OpenAI. The OpenAI key is never sent to the vLLM server. Set `VLLM_BASE_URL` if it is not at `http://127.0.0.1:6580/v1`.
- **Check first.** `run` and `compare` stop before any paid call if the server is not up or serves another model.
- **Cost.** The agent's calls count as $0 toward `--max-usd`.
- **Memory.** `--gpu-memory-utilization` is the share of GPU memory the server may take, as if it were alone. Stop other model servers, such as HippoRAG's, or lower it. A server short of memory makes the whole machine swap.
- **Another model.** Serve it and pass its name: `--model mlx-community/Qwen2.5-14B-Instruct-4bit`. The sampling settings in `vllm_request` (`simulation_engine/gpt_structure.py`) are Qwen2's. Models that think before answering need that turned off on the server, for example with `--default-chat-template-kwargs '{"enable_thinking": false}'`.
- **NVIDIA GPU.** Use the regular `vllm` package with `Qwen/Qwen2-7B-Instruct`, and pass that as `--model`. This has not been tried here.

### Arms and question sets

Each question is asked of up to four agents. They get the same question, so the gaps between them are what to read:

| Arm | The agent is given | It shows |
|---|---|---|
| `blind` | The question with the name masked | What the wording gives away |
| `name` | Name and introduction | What the model already knows |
| `profile` | Plus every view dated before the held-out act | **What the profile adds** (`profile - name`) |
| `full` | Plus today's whole page, which may hold the answer | Whether the agent uses what a page records |

| Question set | Questions | Tasks |
|---|---|---|
| `round26` (default) | 102 | `open` |
| `round25` | 113 | `open`, `choice` |
| A file from `generate` | Any profile with a recent enough act | `open`, `choice` |

- **`--task open`** (default): the agent answers freely and a judge model (`--judge-model`) compares the answer with the fact, without being told which arm wrote it.
- **`--task choice`**: the agent picks between the real answer and an opposite one, with no judge. Look at `blind` first: in a 12-question trial on `round25` it was right 11 times, so the options' wording gave most answers away.

To benchmark other profiles, have a model write questions about their recent acts, and read them before trusting a score:

```bash
python -m benchmark generate --people sam-altman dario-amodei --out benchmark_runs/questions/mine.json
python -m benchmark run --questions benchmark_runs/questions/mine.json
```

Things to know:

- **Comparing runs.** Only compare scores of runs with the same agent and judge models.
- **Training cutoff.** The built-in questions are about acts from July to December 2026. Qwen has published no cutoff for Qwen2, but it was released on 7 June 2024, so it cannot know of later acts. A model (`--model`) trained on later data may simply remember them. For `generate`, set `--since` after the model's cutoff.
- **Retrieval.** As elsewhere in this repository, an agent sees the 120 memories closest to the question. Views get equal importance instead of a model-given score.
- **Output.** Each run folder in `benchmark_runs/` (not in git) holds `results.jsonl`, `report.json` and `report.md`. Running the same command again resumes and retries failures. Ranges are 95%, from resampling people; they do not cover the randomness of asking a model again.
- **Answers are simulations, not quotes.** Do not publish them as something a real person said.

### Retrieval arms: does HippoRAG choose the views better?

`compare --retrieval-arms` asks the same questions about one page four times: with today's search at 120 views and at 10, with the 10 views [HippoRAG](https://github.com/yuguang/HippoRAG)'s profile service picks, and with no page. Start the service (`hipporag-profiles --root <folder>`), set `HIPPORAG_URL` (and `HIPPORAG_PROFILES_TOKEN` if the service requires one), and set a spending limit on the OpenAI project the service uses: `--max-usd` covers only this program's calls.

```bash
ARGS="compare --retrieval-arms --person <slug> --page new=<page.md>"

# 1. Estimate. Sends and writes nothing.
python -m benchmark $ARGS --questions <questions.json> --dry-run

# 2. Index the page. Sends its views to the service, which sends them to its model provider.
python -m benchmark $ARGS --index-only --yes

# 3. Run. A stopped run resumes with the same command.
python -m benchmark $ARGS --questions <questions.json> --out <run folder> --max-usd <limit> --name-average <percent>
```

- The run never indexes. It refuses to start unless the index is ready and holds as many documents as the page has views.
- All lookups come first, one at a time, into `evidence.jsonl`, each tried once with a 30-second limit. A failed one stops the run and is listed in `lookup_failures.jsonl`; no other search takes its place. A new index version stops the run too.
- The views go into the prompt in page order in every arm, so only the choice differs. `evidence.jsonl` keeps HippoRAG's rank order.
- `--coverage-from <run folder>` reuses which questions the page answers from an earlier run of the same page and questions.
- `--service-llm` and `--service-embedding` record what the service runs; it does not report this. The indexing cost in the report is priced from the service's token counts. Its model calls at lookup time are not measured.

## Agent Bank Access

Due to participant privacy concerns, the full agent bank containing over 1,000 generative agents based on real interviews is not publicly available at the moment. However, we plan to make aggregated responses on fixed tasks accessible for general research use in the coming months. Researchers interested in accessing individual responses on open tasks can request restricted access by contacting the authors and following a review process that ensures ethical considerations are met.

## Contributing

We welcome contributions to enhance the functionality and usability of this project. If you are interested in contributing, please follow these steps:

1. **Fork the Repository**: Click on the "Fork" button at the top right corner of this page to create a copy of the repository on your GitHub account.
2. **Clone the Forked Repository**: Use `git clone` to clone the repository to your local machine.
3. **Create a New Branch**: Create a new branch for your feature or bug fix.
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Make Changes**: Implement your feature or fix the bug.
5. **Commit Changes**: Commit your changes with a descriptive commit message.
   ```bash
   git commit -am "Add new feature: your feature name"
   ```
6. **Push to GitHub**: Push your changes to your forked repository.
   ```bash
   git push origin feature/your-feature-name
   ```
7. **Submit a Pull Request**: Go to the original repository and create a pull request from your forked repository.

Please ensure that your code follows the project's coding conventions and includes relevant tests and documentation.

## License

This project is licensed under the [MIT License](LICENSE).

## References

Please refer to the original paper for detailed information on the methodology and findings:

- Park, J. S., Zou, C. Q., Shaw, A., Hill, B. M., Cai, C., Morris, M. R., Willer, R., Liang, P., & Bernstein, M. S. (2024). *Generative Agent Simulations of 1,000 People*.

## Acknowledgements
We thank Akaash Kolluri (Github: akaashkolluri) for the help setting up this open source repository. 

In addition, we thank Douglas Guilbeault, Amir Goldberg, Diyi Yang, Jeff Hancock, Serina Chang for their insights and discussions. 


## Contact

For questions or inquiries, please contact the corresponding author:

- **Joon Sung Park**: [joonspk@stanford.edu](mailto:joonspk@stanford.edu)