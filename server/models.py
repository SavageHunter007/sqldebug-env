"""Pydantic models for SQLDebug-Env — SQL Pipeline Debugging Environment."""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any


class SQLAction(BaseModel):
    """Action the agent can take to debug SQL queries.
    
    Actions:
        run_query      — Execute the current (possibly broken) SQL and see output/error
        inspect_schema — View table definitions and column types
        inspect_data   — Sample rows from a specific table (first 5 rows)
        apply_fix      — Submit a corrected SQL string for a specific query stage
        explain_query  — Get the EXPLAIN QUERY PLAN output for a query
        check_output   — Compare current query output to expected output
        use_hint       — Get a hint about what's wrong (costs -0.1 reward)
    """
    action_type: Literal[
        "run_query",
        "inspect_schema",
        "inspect_data",
        "apply_fix",
        "explain_query",
        "check_output",
        "use_hint",
    ]
    target: Optional[str] = Field(
        None,
        description="Table name for inspect_data/inspect_schema, or query stage index (0,1,2) for multi-stage tasks"
    )
    sql: Optional[str] = Field(
        None,
        description="Corrected SQL string for apply_fix, or custom SQL for run_query"
    )


class QueryStageInfo(BaseModel):
    """Information about a single SQL query stage."""
    stage_index: int = Field(..., description="0-indexed stage number")
    sql: str = Field(..., description="Current SQL for this stage")
    status: Literal["broken", "fixed", "untested"] = "untested"
    last_error: Optional[str] = None
    last_output_preview: Optional[str] = None


class SQLObservation(BaseModel):
    """Full environment observation visible to the agent."""
    task_name: str = Field(..., description="Current task: syntax_repair, logic_repair, or pipeline_repair")
    task_description: str = Field("", description="Human readable description of what needs to be fixed")
    current_queries: List[QueryStageInfo] = Field(
        default_factory=list,
        description="The SQL query/queries to fix (1 for easy/medium, 3 for hard)"
    )
    database_schema: str = Field("", description="Table schemas in the database")
    last_action_type: Optional[str] = None
    last_action_result: str = Field("Episode started.", description="Result of last action")
    expected_output_preview: str = Field(
        "",
        description="Preview of the first 3 rows of expected correct output"
    )
    steps_taken: int = 0
    max_steps: int = 8
    fixes_applied: int = 0
    total_stages: int = 1
    stages_fixed: int = 0
    hint_used: bool = False
    done: bool = False
    episode_step: int = 0
    last_reward: float = 0.0


class StepResponse(BaseModel):
    """Response from step() endpoint."""
    observation: SQLObservation
    reward: float
    done: bool
    info: Dict[str, Any] = {}


class ResetRequest(BaseModel):
    """Request body for reset() endpoint."""
    task_name: str = "syntax_repair"
    seed: Optional[int] = None
