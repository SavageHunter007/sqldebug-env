---
title: SQLDebugEnv
emoji: 🗄️
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# SQLDebug-Env
**A SQL Pipeline Debugging Environment for OpenEnv**

An AI agent environment where agents diagnose and repair broken SQL queries against real SQLite databases. Tasks escalate from syntax fixes to debugging multi-stage ETL pipelines with cascading failures -- a genuine data engineering challenge that every team faces weekly.

## Why This Environment?

Data engineers spend **40% of their time** debugging broken queries and data pipelines. This environment models that real-world pain point:

- **Not a toy problem** -- broken SQL queries are a universal, daily challenge
- **Deterministic grading** -- the grader *actually executes SQL* and diffs outputs, no LLM judgment
- **Exploit-proof** -- you can't spam actions; only correct SQL produces the expected output
- **Rich signal** -- per-step rewards for progress, penalties for regressions and repetition

## Tasks

| Task | Difficulty | Max Steps | Description |
|------|-----------|-----------|-------------|
| `syntax_repair` | Easy | 8 | Fix SQL syntax errors: typos, missing commas, wrong keywords, unmatched brackets |
| `logic_repair` | Medium | 12 | Fix SQL logic errors: wrong JOINs, bad aggregations, incorrect filters, missing DISTINCT |
| `pipeline_repair` | Hard | 20 | Debug a 3-stage ETL pipeline with cascading bugs across CREATE/SELECT stages |

Each task has **10 seed variants** ensuring the environment tests generalization, not memorization.

### Difficulty Progression

- **Easy**: Single syntax error in a single query. Agent needs 2 steps minimum (inspect -> fix).
- **Medium**: Query runs but returns wrong data. Agent must compare output to expected, diagnose the logic bug, and fix it. Minimum 3 steps.
- **Hard**: 3 interdependent SQL stages where fixing stage 1 wrong can break stage 2 even more. Tests dependency reasoning. Minimum 5 steps.

## Action Space

```python
class SQLAction(BaseModel):
    action_type: Literal[
        "run_query",        # Execute current SQL, see output/error
        "inspect_schema",   # View table definitions and column types
        "inspect_data",     # Sample rows from a table (or "stage0"/"stage1" for temp tables)
        "apply_fix",        # Submit a corrected SQL string
        "explain_query",    # Get EXPLAIN QUERY PLAN output
        "check_output",     # Compare current output to expected (MOST USEFUL diagnostic)
        "use_hint",         # Get a hint (costs -0.1 reward)
    ]
    target: Optional[str]   # Table name, query stage index, or "stageN" for temp tables
    sql: Optional[str]      # For apply_fix and run_query
```

## Observation Space

```python
class SQLObservation(BaseModel):
    task_name: str                          # Current task
    task_description: str                   # What needs to be fixed
    current_queries: List[QueryStageInfo]   # The SQL(s) with status
    database_schema: str                    # Full table schemas
    last_action_type: Optional[str]         # What agent did last
    last_action_result: str                 # Detailed result/error
    expected_output_preview: str            # Per-stage expected output previews
    steps_taken: int                        # Current step count
    max_steps: int                          # Episode limit
    fixes_applied: int                      # Total fix attempts
    total_stages: int                       # 1 or 3
    stages_fixed: int                       # How many stages pass
    hint_used: bool                         # Whether hint was consumed
    done: bool                              # Episode over?
    last_reward: float                      # Reward from last step
```

## Reward Design

### Per-Step Rewards (Non-Sparse!)

| Action | Reward | Condition |
|--------|--------|-----------|
| `inspect_schema` / `inspect_data` | +0.02 | Successful inspection |
| `inspect_data` (stage temp table) | +0.05 | Inspecting pipeline stage data (highly useful) |
| `run_query` | +0.03 | Query executed (even if error -- seeing error is useful) |
| `check_output` | +0.08 | Output comparison shown (MOST valuable diagnostic) |
| `apply_fix` (runs, wrong output) | +0.05 | Minimal credit -- query executes but doesn't match |
| `apply_fix` (CREATE stage correct) | +0.30 | Intermediate pipeline stage fixed |
| `apply_fix` (SELECT stage correct) | +0.50 | Stage fully fixed |
| `apply_fix` (regression) | -0.10 | New fix is worse than previous |
| `use_hint` | -0.10 | Hint costs reward |
| Same broken fix repeated | -0.20 | Severe repetition penalty |
| 3 bad fixes on same stage | -0.30 + end | Episode terminated |
| Stuck in loop (3x same action) | -0.15 + end | Episode terminated |

### Final Score (Deterministic Grader)

```
base_score = stages_fixed / total_stages        # 0.0 - 1.0
efficiency = max(0.5, 1.0 - (steps - min_steps) * 0.03)
final_score = base_score * efficiency - (0.05 if hint_used)
clamped to [0.0, 1.0]
```

Key properties:
- **0 fixes = 0.0 score** (no free points for broken stages)
- **Random spammer gets 0.0** (can't produce correct SQL by accident)
- **Per-stage bad fix tracking**: 3 wrong fixes on any single stage terminates the episode
- **CREATE stage awareness**: `run_query` tells agent when output mismatches expected

## Database Schema

The environment generates an in-memory SQLite database with 5 interconnected tables:

- **departments** (5 rows) -- Engineering, Marketing, Sales, HR, Finance
- **employees** (12 rows) -- With salaries, hire dates, active status
- **projects** (6 rows) -- Active and completed projects with budgets
- **tasks** (12 rows) -- With priorities, status tracking, hour estimates
- **sales** (10 rows) -- Product sales with amounts, quantities, regions

All databases are generated **in-memory at reset()** -- no file dependencies, perfectly reproducible.

## Setup & Usage

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn server.app:app --host 0.0.0.0 --port 7860

# Run tests (no server needed)
python test_env.py

# In another terminal, run inference
python inference.py
```

### Docker

```bash
# Build
docker build -t sqldebug-env .

# Run
docker run -p 7860:7860 sqldebug-env
```

### Environment Variables

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="your-token-here"
export ENV_URL="http://localhost:7860"  # or your HF Space URL
```

## Baseline Scores

Tested with `Qwen/Qwen2.5-72B-Instruct` via HuggingFace Router:

| Task | Score | Steps | Notes |
|------|-------|-------|-------|
| `syntax_repair` | 0.94 | 4 | Model reliably identifies and fixes syntax errors |
| `logic_repair` | 0.97 | 4 | Logic bugs require careful output comparison |
| `pipeline_repair` | 0.97 | 6 | Pipeline with per-stage mismatch detection guides agent |
| **Average** | **0.96** | -- | Perfect play with correct SQL scoring |

**Random agent baseline**: 0.00 (random actions cannot produce valid SQL fixes)

## Project Structure

```
sqldebug-env/
|-- openenv.yaml          # OpenEnv manifest
|-- Dockerfile            # Container definition
|-- requirements.txt      # Python dependencies
|-- pyproject.toml        # Package config
|-- inference.py          # Baseline inference script
|-- test_env.py           # Comprehensive test suite
|-- __init__.py           # Root exports
|-- models.py             # Root model re-exports
|-- README.md             # This file
+-- server/
    |-- __init__.py
    |-- app.py            # FastAPI server (/reset, /step, /state)
    |-- env.py            # Core environment logic
    |-- models.py         # Typed Pydantic models
    +-- tasks.py          # 10 task variants per difficulty level
```

## Anti-Exploit Design

1. **Deterministic SQL execution**: Grader runs actual SQL and diffs output -- no wiggle room
2. **Per-stage bad fix tracking**: 3 wrong fixes on any stage = episode termination with penalty
3. **Repetition detection**: Same broken fix repeated = severe penalty (-0.20)
4. **Redundant action penalty**: Repeating the same action 3x terminates episode
5. **Efficiency scoring**: Extra steps beyond minimum reduce final score
6. **Hint cost**: Using hints deducts from final score
7. **Zero baseline**: A random agent gets exactly 0.0 because 0 stages fixed = 0.0 score
8. **CREATE stage mismatch**: Agent is told when CREATE stages produce wrong output

## License

MIT
