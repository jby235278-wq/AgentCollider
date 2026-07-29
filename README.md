# AgentCollider

AgentCollider is a Streamlit interface package for a physics-focused AI Agent benchmark.
It contains two applications:

- A public dashboard for browsing formal benchmark scores and dimension-level results.
- A developer runner for selecting an Agent, editing a prompt, running a task, and inspecting outputs and scores.

## Project structure

```text
AgentCollider-GitHub/
|-- .streamlit/config.toml
|-- interface/                 # Public result dashboard
|   |-- app.py
|   `-- result/Experiment2/    # Formal aggregate results
|-- PhysAgentBench/            # Developer benchmark runner
|   |-- app.py
|   |-- runner.py
|   |-- tasks/                 # Formal prompt templates and task specifications
|   `-- data/Experiment2/      # Default training and masked test inputs
|-- requirements.txt
`-- README.md
```

## Installation

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the public dashboard

```bash
python -m streamlit run interface/app.py --server.port 8511
```

Open <http://localhost:8511>.

## Run the developer interface

```bash
python -m streamlit run PhysAgentBench/app.py --server.port 8512
```

Open <http://localhost:8512>.

The developer runner detects supported Agent CLIs installed on the local machine.
Each selected CLI must already be installed and authenticated. API-key-based Agents
read credentials from environment variables; never commit keys or `.env` files.

## Evaluation data

The bundled developer data contains:

- `train.csv`: 5,000 labelled training events.
- `test_input.csv`: 1,500 masked evaluation events for the Agent.

This is sufficient to run an Agent and inspect its prediction artifacts. Automatic
scoring additionally requires a private evaluation CSV containing the same test inputs
plus `particle`, `mass`, `dedx_pred`, and `label`. The developer interface removes these
hidden columns before creating the Agent workspace, so the answers are not exposed.

Do not publish the hidden evaluation CSV in a public repository if the benchmark will
be used for blind evaluation.

## Notes

- Generated runs are written to `PhysAgentBench/runs/` and ignored by Git.
- The shared Streamlit configuration allows uploads up to 500 MB.
- The public dashboard uses only the aggregate result files committed under `interface/result/`.
