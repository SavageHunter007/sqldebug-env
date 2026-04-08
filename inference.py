"""
SQLDebug-Env Inference Script
==============================
Mandatory OpenEnv inference script using OpenAI-compatible client.
Runs all 3 tasks (syntax_repair, logic_repair, pipeline_repair) and
emits structured [START]/[STEP]/[END] stdout logs.
"""

import os
import json
import textwrap
import requests
from typing import List, Optional

from openai import OpenAI

# ─── Env variables (mandatory) ───
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"

# Environment server URL — local Docker or HF Space
ENV_URL = os.getenv("ENV_URL", "http://localhost:7860")
BENCHMARK = "sqldebug_env"

# Task configs
TASKS = [
    {"name": "syntax_repair", "max_steps": 8, "seed": 42},
    {"name": "logic_repair", "max_steps": 12, "seed": 42},
    {"name": "pipeline_repair", "max_steps": 20, "seed": 42},
]


# ─── Logging helpers ───

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Sanitize action string — remove newlines
    action_clean = action.replace("\n", " ").replace("\r", "")[:200]
    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


# ─── System prompts ───

SYSTEM_PROMPT_BASE = textwrap.dedent("""
You are an expert SQL debugging agent. You are interacting with a SQL debugging environment.
The environment contains a broken SQL query (or multi-stage pipeline) that you must diagnose and fix.

Available actions (respond with valid JSON):
{
    "action_type": "run_query",       // Execute current SQL, see output or error
    "target": "0",                    // Stage index (0 for single-query tasks)
    "sql": null                       // Optional: custom SQL to run
}
{
    "action_type": "inspect_schema",  // View table definitions
    "target": null,                   // Optional: specific table name
    "sql": null
}
{
    "action_type": "inspect_data",    // Sample 5 rows from a table
    "target": "employees",            // Required: table name, or "stage0"/"stage1" for pipeline temp tables
    "sql": null
}
{
    "action_type": "apply_fix",       // Submit corrected SQL
    "target": "0",                    // Stage index to fix
    "sql": "SELECT ..."              // The corrected SQL query
}
{
    "action_type": "check_output",    // Compare current output to expected (MOST USEFUL for diagnosis)
    "target": "0",                    // Stage index
    "sql": null
}
{
    "action_type": "explain_query",   // Get EXPLAIN QUERY PLAN
    "target": "0",
    "sql": null
}

Strategy:
1. First, run the broken query to see the error or wrong output
2. Use check_output to compare your current output vs expected — this shows exactly what's wrong
3. Inspect the schema to understand table structure
4. Diagnose the bug and apply a fix with apply_fix
5. After applying a fix, verify by running check_output again

IMPORTANT: check_output is your MOST VALUABLE action — use it to see exactly how your output differs from expected.

RESPOND WITH ONLY A JSON OBJECT. No explanation, no markdown, just the JSON action.
""").strip()

SYSTEM_PROMPT_PIPELINE = textwrap.dedent("""

PIPELINE TASK STRATEGY:
This is a multi-stage pipeline with 3 SQL queries that feed into each other (CREATE TEMP TABLE stages).

CRITICAL: CREATE TEMP TABLE stages have NO visible syntax errors — run_query will say "success" even if the logic is WRONG.
You MUST use check_output after each stage to verify the data is logically correct.

Step-by-step approach:
1. Use check_output target=0 to see if stage 0 output matches expected
2. If stage 0 is wrong, read the SQL carefully and apply_fix with corrected SQL
3. After fixing stage 0, verify with check_output target=0
4. Move to stage 1: use check_output target=1
5. Fix stage 1 if needed, verify, then move to stage 2
6. Use inspect_data target=stage0 or target=stage1 to see temp table contents

Common pipeline bugs to look for:
- SUM(quantity) instead of SUM(amount) for revenue
- GROUP BY wrong column (e.g., assigned_to instead of project_id)
- JOIN on wrong column (e.g., e.id instead of e.department_id)
- ORDER BY ASC instead of DESC (or vice versa)
- LEFT JOIN instead of INNER JOIN
- WHERE filtering wrong status value
- Missing GROUP BY column when SELECT has multiple non-aggregated columns
- Integer division instead of float division (missing * 1.0)

Fix stages IN ORDER: stage 0 → stage 1 → stage 2. Earlier stage bugs cascade to later stages.
""").strip()


def build_user_prompt(obs: dict, step_num: int) -> str:
    """Build a user prompt from the environment observation."""
    observation = obs.get("observation", obs)

    queries_info = ""
    current_queries = observation.get("current_queries", [])
    for q in current_queries:
        queries_info += f"\n  Stage {q['stage_index']} [{q['status']}]: {q['sql']}"

    return textwrap.dedent(f"""
Task: {observation.get('task_name', 'unknown')}
Description: {observation.get('task_description', '')}
Step: {observation.get('steps_taken', 0)} / {observation.get('max_steps', 8)}
Stages fixed: {observation.get('stages_fixed', 0)} / {observation.get('total_stages', 1)}

Current queries:{queries_info}

Last action: {observation.get('last_action_type', 'none')}
Last result: {observation.get('last_action_result', '')}
Last reward: {observation.get('last_reward', 0.0):.2f}

Expected output preview:
{observation.get('expected_output_preview', '')}

What is your next action? Respond with JSON only.
""").strip()


def get_model_action(client: OpenAI, obs: dict, step_num: int) -> dict:
    """Call the LLM to get the next action."""
    observation = obs.get("observation", obs)
    task_name = observation.get("task_name", "")

    # FIX 5: Use pipeline-specific system prompt for pipeline tasks
    system_prompt = SYSTEM_PROMPT_BASE
    if task_name == "pipeline_repair":
        system_prompt = SYSTEM_PROMPT_BASE + "\n\n" + SYSTEM_PROMPT_PIPELINE

    user_prompt = build_user_prompt(obs, step_num)

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,  # Lower temperature for more precise SQL
            max_tokens=800,   # More tokens for complex SQL fixes
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()

        # Try to parse JSON from response
        # Handle markdown code blocks
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()

        action = json.loads(text)
        return action
    except json.JSONDecodeError:
        # Fallback: try to extract action_type from text
        if "inspect_schema" in text.lower():
            return {"action_type": "inspect_schema"}
        elif "check_output" in text.lower():
            return {"action_type": "check_output", "target": "0"}
        elif "run_query" in text.lower():
            return {"action_type": "run_query", "target": "0"}
        else:
            # Smart fallback sequence for pipeline tasks
            observation = obs.get("observation", obs)
            task = observation.get("task_name", "")
            stages_fixed = observation.get("stages_fixed", 0)
            if task == "pipeline_repair":
                target = str(stages_fixed)  # focus on first unfixed stage
                return {"action_type": "check_output", "target": target}
            else:
                return {"action_type": "check_output", "target": "0"}
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        # Rotate fallback actions to avoid triggering the env's repetition penalty
        # during API rate-limits or downtime.
        observation = obs.get("observation", obs)
        stages_fixed = str(observation.get("stages_fixed", 0))
        fallback_actions = [
            {"action_type": "check_output", "target": stages_fixed},
            {"action_type": "inspect_schema", "target": None},
            {"action_type": "run_query", "target": stages_fixed},
        ]
        return fallback_actions[step_num % len(fallback_actions)]


def env_reset(task_name: str, seed: int) -> dict:
    """Call /reset on the environment."""
    resp = requests.post(
        f"{ENV_URL}/reset",
        json={"task_name": task_name, "seed": seed},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def env_step(action: dict) -> dict:
    """Call /step on the environment."""
    resp = requests.post(
        f"{ENV_URL}/step",
        json={"action": action},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def env_grade() -> float:
    """Call /grade on the environment."""
    resp = requests.get(f"{ENV_URL}/grade", timeout=10)
    resp.raise_for_status()
    return resp.json().get("score", 0.0)


def run_task(client: OpenAI, task_config: dict) -> float:
    """Run a single task episode and return the score."""
    task_name = task_config["name"]
    max_steps = task_config["max_steps"]
    seed = task_config["seed"]

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env_reset(task_name, seed)

        for step in range(1, max_steps + 1):
            if obs.get("done", False):
                break

            action = get_model_action(client, obs, step)
            action_str = f"{action.get('action_type', 'unknown')}({action.get('target', '')})"

            obs = env_step(action)
            reward = obs.get("reward", 0.0)
            done = obs.get("done", False)
            error = obs.get("info", {}).get("error", None)

            rewards.append(reward)
            steps_taken = step

            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            if done:
                break

        # Get deterministic grade
        score = env_grade()
        success = score >= 0.5

    except Exception as e:
        print(f"[DEBUG] Task {task_name} error: {e}", flush=True)
        score = 0.0

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


def main():
    """Run all 3 tasks and report scores."""
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    print(f"\n{'='*60}", flush=True)
    print(f"SQLDebug-Env Inference — Model: {MODEL_NAME}", flush=True)
    print(f"{'='*60}\n", flush=True)

    all_scores = {}
    for task_config in TASKS:
        score = run_task(client, task_config)
        all_scores[task_config["name"]] = score
        print(f"\n--- {task_config['name']}: score={score:.2f} ---\n", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("FINAL SCORES:", flush=True)
    for name, score in all_scores.items():
        print(f"  {name}: {score:.2f}", flush=True)
    avg = sum(all_scores.values()) / len(all_scores)
    print(f"  AVERAGE: {avg:.2f}", flush=True)
    print(f"{'='*60}\n", flush=True)


if __name__ == "__main__":
    main()
