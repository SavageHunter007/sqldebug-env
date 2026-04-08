"""Test script — validates all 3 tasks, graders, and reward logic locally (no server needed)."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.env import SQLDebugEnv
from server.models import SQLAction


def test_task(env: SQLDebugEnv, task_name: str, seed: int = 42):
    """Test a single task end-to-end with correct fixes."""
    print(f"\n{'='*60}")
    print(f"TESTING: {task_name} (seed={seed})")
    print(f"{'='*60}")

    obs = env.reset(task_name=task_name, seed=seed)
    print(f"  Task: {obs.task_name}")
    print(f"  Description: {obs.task_description}")
    print(f"  Stages: {obs.total_stages}")
    print(f"  Max steps: {obs.max_steps}")
    print(f"  Queries:")
    for q in obs.current_queries:
        print(f"    Stage {q.stage_index} [{q.status}]: {q.sql[:80]}...")

    # Step 1: inspect schema
    obs, r, done, info = env.step(SQLAction(action_type="inspect_schema"))
    print(f"\n  [Step 1] inspect_schema -> reward={r:.2f}, done={done}")
    assert not done, "Should not be done after schema inspect"
    assert r >= 0, "Schema inspect should not penalize"

    # Step 2: check output (most useful action)
    obs, r, done, info = env.step(SQLAction(action_type="check_output", target="0"))
    print(f"  [Step 2] check_output -> reward={r:.2f}, done={done}")
    assert r == 0.08, f"check_output should give 0.08, got {r}"

    # Step 3: run the broken query
    obs, r, done, info = env.step(SQLAction(action_type="run_query", target="0"))
    print(f"  [Step 3] run_query -> reward={r:.2f}, done={done}")
    print(f"    Result: {obs.last_action_result[:150]}...")

    # Step 4: apply the correct fix for stage 0
    correct_sql = env._task["correct_sqls"][0]
    obs, r, done, info = env.step(SQLAction(action_type="apply_fix", target="0", sql=correct_sql))
    print(f"  [Step 4] apply_fix (correct) -> reward={r:.2f}, done={done}")
    print(f"    Result: {obs.last_action_result[:150]}...")
    assert r > 0, f"Correct fix should give positive reward, got {r}"

    # For pipeline tasks, fix remaining stages
    if task_name == "pipeline_repair":
        for stage_idx in range(1, env._task["num_stages"]):
            correct_sql = env._task["correct_sqls"][stage_idx]
            obs, r, done, info = env.step(
                SQLAction(action_type="apply_fix", target=str(stage_idx), sql=correct_sql)
            )
            print(f"  [Step {4+stage_idx}] apply_fix stage {stage_idx} -> reward={r:.2f}, done={done}")
            assert r > 0, f"Correct fix for stage {stage_idx} should give positive reward"

    assert done or env._stages_fixed == env._task["num_stages"], \
        f"All stages should be fixed. Fixed: {env._stages_fixed}/{env._task['num_stages']}"

    # Grade
    score = env.grade()
    print(f"\n  GRADE: {score:.4f}")
    assert 0.0 < score < 1.0, f"Score out of range: {score}"
    assert score > 0.3, f"Perfect play should score > 0.3, got {score}"

    return score


def test_wrong_fix(env: SQLDebugEnv):
    """Test that wrong fixes get appropriate rewards and low grade."""
    print(f"\n{'='*60}")
    print("TESTING: wrong fix handling")
    print(f"{'='*60}")

    env.reset(task_name="syntax_repair", seed=42)

    # Apply a wrong fix
    obs, r, done, info = env.step(
        SQLAction(action_type="apply_fix", target="0", sql="SELECT totally_wrong FROM nowhere;")
    )
    print(f"  Wrong fix -> reward={r:.2f}")
    assert r <= 0, f"Wrong fix should not give positive reward, got {r}"

    score = env.grade()
    print(f"  Grade with wrong fix: {score:.4f}")
    # FIX 1: With fixed grader, 0 stages fixed = 0.01 score
    assert score == 0.01, f"Wrong fix should score 0.01, got {score}"


def test_repetition_penalty(env: SQLDebugEnv):
    """Test repetition detection and episode termination."""
    print(f"\n{'='*60}")
    print("TESTING: repetition penalty")
    print(f"{'='*60}")

    env.reset(task_name="syntax_repair", seed=0)

    bad_sql = "SELECT broken FROM nothing;"
    for i in range(4):  # 1st is initial, 2nd+ is repeated
        obs, r, done, info = env.step(
            SQLAction(action_type="apply_fix", target="0", sql=bad_sql)
        )
        print(f"  Repeat {i+1} -> reward={r:.2f}, done={done}")
        if done:
            break

    assert done, "Should terminate after repeated bad fixes on same stage"
    score = env.grade()
    print(f"  Grade: {score:.4f}")
    assert score == 0.01, f"Repeated broken fixes should score 0.01, got {score}"


def test_random_spammer_gets_zero(env: SQLDebugEnv):
    """Test that a random action spammer gets ~0.0, not 0.5."""
    print(f"\n{'='*60}")
    print("TESTING: random spammer gets ~0.0")
    print(f"{'='*60}")

    for task in ["syntax_repair", "logic_repair", "pipeline_repair"]:
        env.reset(task_name=task, seed=42)

        # Spam random actions
        actions = [
            SQLAction(action_type="run_query", target="0"),
            SQLAction(action_type="inspect_schema"),
            SQLAction(action_type="run_query", target="0"),
            SQLAction(action_type="inspect_data", target="employees"),
        ]
        for action in actions:
            if env._done:
                break
            env.step(action)

        score = env.grade()
        print(f"  {task} random spam grade: {score:.4f}")
        assert score == 0.01, f"Random spammer should get 0.01 for {task}, got {score}"


def test_per_stage_bad_fix_tracking(env: SQLDebugEnv):
    """Test that alternating bad fixes still get tracked per stage."""
    print(f"\n{'='*60}")
    print("TESTING: per-stage bad fix tracking")
    print(f"{'='*60}")

    env.reset(task_name="syntax_repair", seed=42)

    # Apply different wrong fixes
    bad_fixes = [
        "SELECT wrong1 FROM employees;",
        "SELECT wrong2 FROM departments;",
        "SELECT wrong3 FROM projects;",
    ]
    for i, sql in enumerate(bad_fixes):
        obs, r, done, info = env.step(
            SQLAction(action_type="apply_fix", target="0", sql=sql)
        )
        print(f"  Bad fix {i+1} -> reward={r:.2f}, done={done}, bad_count={env._bad_fixes_per_stage.get(0, 0)}")

    # Should have tracked 3 bad fixes on stage 0
    assert env._bad_fixes_per_stage.get(0, 0) >= 3, \
        f"Should have 3+ bad fixes on stage 0, got {env._bad_fixes_per_stage.get(0, 0)}"
    assert done, "Should terminate after 3 bad fixes on same stage"


def test_pipeline_create_mismatch_detection(env: SQLDebugEnv):
    """Test that run_query on CREATE stages tells agent when output is wrong."""
    print(f"\n{'='*60}")
    print("TESTING: pipeline CREATE mismatch detection")
    print(f"{'='*60}")

    env.reset(task_name="pipeline_repair", seed=42)

    # Run stage 0 (should be a broken CREATE)
    obs, r, done, info = env.step(SQLAction(action_type="run_query", target="0"))
    print(f"  run_query stage 0 -> reward={r:.2f}")
    print(f"    Result: {obs.last_action_result[:200]}...")
    assert "NOT match expected" in obs.last_action_result or "matches expected" in obs.last_action_result, \
        "run_query on CREATE should indicate match/mismatch status"

    # check_output should show comparison
    obs, r, done, info = env.step(SQLAction(action_type="check_output", target="0"))
    print(f"  check_output stage 0 -> reward={r:.2f}")
    assert r == 0.08, f"check_output should give 0.08, got {r}"
    assert "EXPECTED OUTPUT" in obs.last_action_result, "check_output should show expected vs current"


def test_inspect_stage_data(env: SQLDebugEnv):
    """Test inspect_data on temp tables from pipeline stages."""
    print(f"\n{'='*60}")
    print("TESTING: inspect_data for stage temp tables")
    print(f"{'='*60}")

    env.reset(task_name="pipeline_repair", seed=42)

    # Inspect stage0 temp table
    obs, r, done, info = env.step(SQLAction(action_type="inspect_data", target="stage0"))
    print(f"  inspect_data stage0 -> reward={r:.2f}")
    print(f"    Result: {obs.last_action_result[:200]}...")
    assert r > 0 or "Error" not in obs.last_action_result[:20], \
        "inspect_data on stage0 should work for pipeline tasks"


def test_multiple_seeds(env: SQLDebugEnv):
    """Test that different seeds produce different scenarios."""
    print(f"\n{'='*60}")
    print("TESTING: seed variation")
    print(f"{'='*60}")

    descriptions = set()
    for seed in range(5):
        obs = env.reset(task_name="syntax_repair", seed=seed)
        descriptions.add(obs.task_description)
        print(f"  Seed {seed}: {obs.task_description[:60]}...")

    assert len(descriptions) >= 2, f"Expected variation across seeds, got {len(descriptions)} unique"
    print(f"  [OK] Got {len(descriptions)} unique variants across 5 seeds")


def test_pipeline_expected_preview(env: SQLDebugEnv):
    """Test that pipeline tasks show per-stage expected previews."""
    print(f"\n{'='*60}")
    print("TESTING: pipeline per-stage expected previews")
    print(f"{'='*60}")

    obs = env.reset(task_name="pipeline_repair", seed=42)
    preview = obs.expected_output_preview
    print(f"  Preview length: {len(preview)} chars")
    print(f"  Preview (first 300):\n{preview[:300]}...")

    assert "Stage 0" in preview, "Pipeline preview should mention Stage 0"
    assert "Stage 1" in preview or "Stage 2" in preview, "Pipeline preview should mention multiple stages"


def main():
    env = SQLDebugEnv()

    scores = {}
    for task in ["syntax_repair", "logic_repair", "pipeline_repair"]:
        scores[task] = test_task(env, task)

    test_wrong_fix(env)
    test_repetition_penalty(env)
    test_random_spammer_gets_zero(env)
    test_per_stage_bad_fix_tracking(env)
    test_pipeline_create_mismatch_detection(env)
    test_inspect_stage_data(env)
    test_multiple_seeds(env)
    test_pipeline_expected_preview(env)

    print(f"\n{'='*60}")
    print("ALL TESTS PASSED!")
    print(f"{'='*60}")
    print("Scores:")
    for task, score in scores.items():
        print(f"  {task}: {score:.4f}")
    print(f"  Average: {sum(scores.values())/len(scores):.4f}")


if __name__ == "__main__":
    main()
