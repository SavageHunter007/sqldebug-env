"""FastAPI server for SQLDebug-Env — OpenEnv compliant."""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .models import SQLAction, SQLObservation, StepResponse
from .env import env

app = FastAPI(
    title="SQLDebug-Env",
    description="SQL Pipeline Debugging OpenEnv Environment",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "status": "ok",
        "environment": "sqldebug-env",
        "version": "1.0.0",
        "description": "SQL Pipeline Debugging Environment for RL agent training",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "service": "sqldebug-env"}


@app.post("/reset")
async def reset_env(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    task_name = body.get("task_name", "syntax_repair")
    seed = body.get("seed", None)

    obs = env.reset(task_name=task_name, seed=seed)
    return {
        "observation": obs.model_dump(),
        "reward": 0.0,
        "done": False,
    }


@app.post("/step")
async def step_env(request: Request):
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid JSON body"}

    action_data = body.get("action", body)
    try:
        action = SQLAction(**action_data)
    except Exception as e:
        return {
            "observation": {"error": f"Invalid action: {str(e)}"},
            "reward": -0.1,
            "done": False,
            "info": {"error": str(e)},
        }

    obs, reward, done, info = env.step(action)
    return StepResponse(
        observation=obs, reward=round(reward, 4), done=done, info=info
    ).model_dump()


@app.get("/state")
async def get_state():
    return env.state()


@app.get("/grade")
async def get_grade():
    score = env.grade()
    return {
        "score": round(score, 4),
        "task": env._task_name,
        "stages_fixed": env._stages_fixed,
        "total_stages": env._task["num_stages"] if env._task else 0,
    }


@app.get("/tasks")
async def get_tasks():
    return {
        "tasks": [
            {
                "name": "syntax_repair",
                "difficulty": "easy",
                "description": "Fix SQL syntax errors (typos, missing keywords, unmatched brackets).",
                "max_steps": 8,
            },
            {
                "name": "logic_repair",
                "difficulty": "medium",
                "description": "Fix SQL logic errors (wrong joins, aggregation bugs, incorrect filters).",
                "max_steps": 12,
            },
            {
                "name": "pipeline_repair",
                "difficulty": "hard",
                "description": "Debug a 3-stage ETL pipeline with cascading bugs across CREATE/SELECT stages.",
                "max_steps": 20,
            },
        ],
        "action_types": [
            "run_query", "inspect_schema", "inspect_data",
            "apply_fix", "explain_query", "check_output", "use_hint",
        ],
    }


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
