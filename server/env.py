"""
SQLDebug Environment — core logic for step/reset/state.

Manages the SQLite databases, tracks state, computes step-level rewards,
and enforces episode boundaries including repetition penalties.
"""

import sqlite3
import json
from typing import Dict, Any, List, Optional, Tuple
from uuid import uuid4

from .models import SQLAction, SQLObservation, QueryStageInfo
from .tasks import build_db, get_task, get_schema_text, get_expected_output, format_rows_preview


class SQLDebugEnv:
    """OpenEnv-compliant SQL debugging environment."""

    def __init__(self):
        self._conn: Optional[sqlite3.Connection] = None
        self._task: Optional[Dict[str, Any]] = None
        self._task_name: str = "syntax_repair"
        self._episode_id: str = ""
        self._step_count: int = 0
        self._done: bool = False
        self._current_sqls: List[str] = []
        self._stage_status: List[str] = []
        self._fixes_applied: int = 0
        self._stages_fixed: int = 0
        self._hint_used: bool = False
        self._action_history: List[str] = []
        self._last_action_result: str = "Episode started."
        self._last_action_type: Optional[str] = None
        self._last_reward: float = 0.0
        self._cumulative_reward: float = 0.0
        self._schema_text: str = ""
        self._expected_outputs: List[List[Dict[str, Any]]] = []
        self._expected_preview: str = ""
        self._repeated_fix_count: int = 0
        self._last_fix_sql: Optional[str] = None
        self._bad_fixes_per_stage: Dict[int, int] = {}
        self._seed: Optional[int] = None

    # ──────────────────────── reset ────────────────────────

    def reset(self, task_name: str = "syntax_repair", seed: Optional[int] = None) -> SQLObservation:
        """Reset environment for a new episode."""
        if self._conn:
            try:
                self._conn.close()
            except Exception:
                pass

        self._task_name = task_name
        self._seed = seed
        self._task = get_task(task_name, seed)
        self._conn = build_db()
        self._episode_id = str(uuid4())
        self._step_count = 0
        self._done = False
        self._current_sqls = list(self._task["broken_sqls"])
        self._stage_status = ["broken"] * self._task["num_stages"]
        self._fixes_applied = 0
        self._stages_fixed = 0
        self._hint_used = False
        self._action_history = []
        self._last_action_result = "Episode started. Use inspect_schema, run_query, or check_output to investigate."
        self._last_action_type = None
        self._last_reward = 0.0
        self._cumulative_reward = 0.0
        self._repeated_fix_count = 0
        self._last_fix_sql = None
        self._bad_fixes_per_stage = {}
        self._schema_text = get_schema_text(self._conn)
        self._expected_outputs = get_expected_output(self._conn, self._task["correct_sqls"])

        # Build expected output preview — per-stage for pipeline tasks
        self._expected_preview = self._build_expected_preview()

        return self._make_observation()

    # ──────────────────────── step ─────────────────────────

    def step(self, action: SQLAction) -> Tuple[SQLObservation, float, bool, Dict[str, Any]]:
        """Execute one step. Returns (observation, reward, done, info)."""
        if self._done:
            return self._make_observation(), 0.0, True, {"error": "Episode already done"}

        self._step_count += 1
        reward = 0.0
        info: Dict[str, Any] = {}

        action_key = f"{action.action_type}:{action.target}:{action.sql and action.sql[:50]}"

        # Check for repeated identical actions (not apply_fix — those have separate tracking)
        if action.action_type != "apply_fix":
            if len(self._action_history) >= 3:
                last_three = self._action_history[-3:]
                if all(k == action_key for k in last_three):
                    reward -= 0.15
                    info["penalty"] = "stuck_in_loop"
                    self._done = True  # kill episode if truly stuck

        self._action_history.append(action_key)

        # Dispatch action
        try:
            if action.action_type == "run_query":
                reward += self._handle_run_query(action)
            elif action.action_type == "inspect_schema":
                reward += self._handle_inspect_schema(action)
            elif action.action_type == "inspect_data":
                reward += self._handle_inspect_data(action)
            elif action.action_type == "apply_fix":
                reward += self._handle_apply_fix(action)
            elif action.action_type == "explain_query":
                reward += self._handle_explain_query(action)
            elif action.action_type == "check_output":
                reward += self._handle_check_output(action)
            elif action.action_type == "use_hint":
                reward += self._handle_use_hint(action)
            else:
                self._last_action_result = f"Unknown action type: {action.action_type}"
                reward = -0.1
        except Exception as e:
            self._last_action_result = f"Internal error: {str(e)}"
            reward = -0.1

        self._last_action_type = action.action_type

        # Check episode end conditions
        max_steps = self._task["max_steps"] if self._task else 20
        if self._step_count >= max_steps:
            self._done = True
            info["termination"] = "max_steps_reached"

        # Check if any stage has 3+ bad fixes — terminate
        for stage_idx, bad_count in self._bad_fixes_per_stage.items():
            if bad_count >= 3:
                self._done = True
                reward -= 0.3
                info["termination"] = "too_many_bad_fixes"
                self._last_action_result += f" | EPISODE ENDED: Too many wrong fixes on stage {stage_idx}."
                break

        # Check if all stages are fixed
        if all(s == "fixed" for s in self._stage_status):
            self._done = True
            info["termination"] = "all_stages_fixed"

        # Clamp reward
        reward = max(-1.0, min(1.0, reward))
        self._last_reward = reward
        self._cumulative_reward += reward

        obs = self._make_observation()
        return obs, round(reward, 4), self._done, info

    # ──────────────────────── state ────────────────────────

    def state(self) -> Dict[str, Any]:
        """Return current environment state."""
        return {
            "episode_id": self._episode_id,
            "step_count": self._step_count,
            "task_name": self._task_name,
            "done": self._done,
            "fixes_applied": self._fixes_applied,
            "stages_fixed": self._stages_fixed,
            "cumulative_reward": round(self._cumulative_reward, 4),
            "hint_used": self._hint_used,
        }

    # ──────────────────── action handlers ──────────────────

    def _handle_run_query(self, action: SQLAction) -> float:
        """Run the current (possibly broken) SQL and show output/error."""
        stage_idx = self._parse_stage_index(action.target)
        if stage_idx >= len(self._current_sqls):
            self._last_action_result = f"Invalid stage index {stage_idx}. Valid: 0-{len(self._current_sqls)-1}"
            return -0.05

        sql = action.sql if action.sql else self._current_sqls[stage_idx]
        conn = build_db()  # fresh DB for each run to avoid temp table pollution
        cursor = conn.cursor()

        try:
            # For pipeline tasks, run preceding stages first
            if self._task["num_stages"] > 1 and stage_idx > 0:
                for i in range(stage_idx):
                    cursor.execute(self._current_sqls[i])

            cursor.execute(sql)

            if sql.strip().upper().startswith("CREATE"):
                # FIX 2: For CREATE stages, verify output and tell agent if wrong
                is_correct = self._verify_stage(conn, stage_idx)
                if is_correct:
                    self._last_action_result = (
                        f"Stage {stage_idx} CREATE executed successfully. "
                        f"[OK] Output matches expected."
                    )
                else:
                    # Extract the temp table name and show sample data
                    table_name = self._extract_temp_table_name(sql)
                    data_preview = ""
                    if table_name:
                        try:
                            cursor.execute(f"SELECT * FROM {table_name} LIMIT 3")
                            cols = [d[0] for d in cursor.description] if cursor.description else []
                            rows = cursor.fetchall()
                            result_dicts = [dict(zip(cols, row)) for row in rows]
                            data_preview = f"\nCurrent data in {table_name}:\n{format_rows_preview(result_dicts, max_rows=3)}"
                        except Exception:
                            pass
                    self._last_action_result = (
                        f"Stage {stage_idx} CREATE executed (no syntax error), "
                        f"BUT output does NOT match expected. "
                        f"Use check_output target={stage_idx} to see the difference, "
                        f"then apply_fix to correct the logic.{data_preview}"
                    )
                conn.close()
                return 0.03  # FIX 3: run_query reward lowered
            else:
                cols = [d[0] for d in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                result_dicts = [dict(zip(cols, row)) for row in rows]
                preview = format_rows_preview(result_dicts, max_rows=5)
                self._last_action_result = f"Query output ({len(rows)} rows):\n{preview}"
                conn.close()
                return 0.03  # FIX 3: run_query reward lowered
        except Exception as e:
            self._last_action_result = f"SQL Error: {str(e)}"
            conn.close()
            return 0.0  # seeing the error is useful info, no penalty

    def _handle_inspect_schema(self, action: SQLAction) -> float:
        """Return database schema."""
        if action.target:
            # Specific table
            cursor = self._conn.cursor()
            cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?;", (action.target,))
            row = cursor.fetchone()
            if row:
                self._last_action_result = f"Schema for {action.target}:\n{row[0]}"
            else:
                self._last_action_result = f"Table '{action.target}' not found. Available: departments, employees, projects, tasks, sales"
                return -0.02
        else:
            self._last_action_result = f"Database Schema:\n{self._schema_text}"
        return 0.02

    def _handle_inspect_data(self, action: SQLAction) -> float:
        """Show sample rows from a table. Supports temp tables from pipeline stages."""
        if not action.target:
            self._last_action_result = "Error: target (table name) is required for inspect_data."
            return -0.02

        target = action.target.strip()

        # FIX 6: Check if this is a temp/stage table reference
        if target.lower().startswith("stage"):
            return self._inspect_stage_table(target)

        # Regular table inspection
        cursor = self._conn.cursor()
        try:
            cursor.execute(f"SELECT * FROM {target} LIMIT 5;")
            cols = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
            result_dicts = [dict(zip(cols, row)) for row in rows]
            preview = format_rows_preview(result_dicts, max_rows=5)
            self._last_action_result = f"Sample data from {target} ({len(rows)} rows):\n{preview}"
            return 0.02
        except Exception as e:
            self._last_action_result = f"Error inspecting '{target}': {str(e)}"
            return -0.02

    def _inspect_stage_table(self, target: str) -> float:
        """Inspect a temp table created by a pipeline stage."""
        # Parse stage number from target like "stage0", "stage1", "stage2"
        try:
            stage_num = int(''.join(c for c in target if c.isdigit()))
        except (ValueError, IndexError):
            self._last_action_result = f"Invalid stage reference: {target}. Use stage0, stage1, etc."
            return -0.02

        if stage_num >= len(self._current_sqls):
            self._last_action_result = f"Stage {stage_num} doesn't exist. Valid: 0-{len(self._current_sqls)-1}"
            return -0.02

        sql = self._current_sqls[stage_num]
        if not sql.strip().upper().startswith("CREATE"):
            self._last_action_result = f"Stage {stage_num} is a SELECT query, not a CREATE. Use run_query instead."
            return -0.02

        # Run the pipeline up to this stage and inspect the temp table
        conn = build_db()
        cursor = conn.cursor()
        try:
            for i in range(stage_num + 1):
                cursor.execute(self._current_sqls[i])

            table_name = self._extract_temp_table_name(sql)
            if not table_name:
                self._last_action_result = f"Cannot extract table name from stage {stage_num} CREATE statement."
                conn.close()
                return -0.02

            cursor.execute(f"SELECT * FROM {table_name} LIMIT 5;")
            cols = [d[0] for d in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            result_dicts = [dict(zip(cols, row)) for row in rows]
            preview = format_rows_preview(result_dicts, max_rows=5)
            self._last_action_result = (
                f"Data from {table_name} (stage {stage_num}, {len(rows)} rows shown):\n{preview}"
            )
            conn.close()
            return 0.05  # Higher reward — inspecting stage data is very useful
        except Exception as e:
            self._last_action_result = f"Error inspecting stage {stage_num}: {str(e)}"
            try:
                conn.close()
            except:
                pass
            return -0.02

    def _handle_apply_fix(self, action: SQLAction) -> float:
        """Apply a corrected SQL for a stage."""
        if not action.sql:
            self._last_action_result = "Error: sql field is required for apply_fix."
            return -0.05

        stage_idx = self._parse_stage_index(action.target)
        if stage_idx >= len(self._current_sqls):
            self._last_action_result = f"Invalid stage index {stage_idx}."
            return -0.05

        # FIX 4: Per-stage bad fix tracking
        fix_key = f"{stage_idx}:{action.sql.strip()}"
        if fix_key == self._last_fix_sql:
            # Exact same fix repeated
            self._repeated_fix_count += 1
            self._bad_fixes_per_stage[stage_idx] = self._bad_fixes_per_stage.get(stage_idx, 0) + 1
            bad_count = self._bad_fixes_per_stage[stage_idx]
            self._last_action_result = (
                f"WARNING: Same fix applied again ({bad_count}/3 bad fixes on stage {stage_idx}). "
                f"Try a DIFFERENT approach. Episode ends at 3 bad fixes."
            )
            return -0.2
        else:
            self._last_fix_sql = fix_key

        self._fixes_applied += 1
        old_sql = self._current_sqls[stage_idx]
        self._current_sqls[stage_idx] = action.sql.strip()

        # Test the fix by running it
        conn = build_db()
        cursor = conn.cursor()
        reward = 0.0

        try:
            # Run preceding stages first for pipeline tasks
            if self._task["num_stages"] > 1 and stage_idx > 0:
                for i in range(stage_idx):
                    cursor.execute(self._current_sqls[i])

            cursor.execute(action.sql.strip())

            if action.sql.strip().upper().startswith("CREATE"):
                # For CREATE statements, verify by comparing output
                if self._verify_stage(conn, stage_idx):
                    self._stage_status[stage_idx] = "fixed"
                    self._stages_fixed = sum(1 for s in self._stage_status if s == "fixed")
                    reward = 0.3
                    self._last_action_result = f"Stage {stage_idx} FIXED! [OK] CREATE output matches expected."
                else:
                    self._stage_status[stage_idx] = "broken"
                    # Track as bad fix
                    self._bad_fixes_per_stage[stage_idx] = self._bad_fixes_per_stage.get(stage_idx, 0) + 1
                    reward = 0.05  # minimal credit — runs but wrong
                    self._last_action_result = (
                        f"Stage {stage_idx} fix applied — CREATE runs but output doesn't match expected. "
                        f"({self._bad_fixes_per_stage[stage_idx]}/3 bad fixes on this stage)"
                    )
            else:
                cols = [d[0] for d in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                result_dicts = [dict(zip(cols, row)) for row in rows]

                if self._verify_stage(conn, stage_idx):
                    self._stage_status[stage_idx] = "fixed"
                    self._stages_fixed = sum(1 for s in self._stage_status if s == "fixed")
                    preview = format_rows_preview(result_dicts, max_rows=3)
                    self._last_action_result = f"Stage {stage_idx} FIXED! [OK] Output matches expected.\n{preview}"
                    reward = 0.5
                else:
                    preview = format_rows_preview(result_dicts, max_rows=3)
                    # Track as bad fix
                    self._bad_fixes_per_stage[stage_idx] = self._bad_fixes_per_stage.get(stage_idx, 0) + 1
                    self._last_action_result = (
                        f"Stage {stage_idx} fix applied — query runs but output doesn't match expected. "
                        f"({self._bad_fixes_per_stage[stage_idx]}/3 bad fixes)\n{preview}"
                    )
                    reward = 0.05  # minimal partial credit

        except Exception as e:
            self._last_action_result = f"Stage {stage_idx} fix FAILED — SQL Error: {str(e)}"
            self._stage_status[stage_idx] = "broken"
            self._bad_fixes_per_stage[stage_idx] = self._bad_fixes_per_stage.get(stage_idx, 0) + 1
            # Check if this made things worse (regression)
            try:
                test_conn = build_db()
                test_cursor = test_conn.cursor()
                if self._task["num_stages"] > 1 and stage_idx > 0:
                    for i in range(stage_idx):
                        test_cursor.execute(self._current_sqls[i])
                test_cursor.execute(old_sql)
                test_conn.close()
                reward = -0.1  # regression: new fix is worse than before
                self._last_action_result += " (regression: previous SQL was at least runnable)"
            except Exception:
                reward = -0.05  # both broken, slight penalty
                try:
                    test_conn.close()
                except:
                    pass

        conn.close()
        return reward

    def _handle_explain_query(self, action: SQLAction) -> float:
        """Get EXPLAIN QUERY PLAN output."""
        stage_idx = self._parse_stage_index(action.target)
        if stage_idx >= len(self._current_sqls):
            self._last_action_result = f"Invalid stage index {stage_idx}."
            return -0.02

        sql = self._current_sqls[stage_idx]
        if sql.strip().upper().startswith("CREATE"):
            # extract the SELECT part from CREATE TEMP TABLE ... AS SELECT ...
            as_pos = sql.upper().find(" AS ")
            if as_pos >= 0:
                sql = sql[as_pos + 4:]
            else:
                self._last_action_result = "Cannot EXPLAIN a CREATE statement without AS SELECT."
                return -0.02

        conn = build_db()
        cursor = conn.cursor()
        try:
            cursor.execute(f"EXPLAIN QUERY PLAN {sql}")
            rows = cursor.fetchall()
            lines = [f"  {row[3]}" if len(row) > 3 else str(row) for row in rows]
            self._last_action_result = f"EXPLAIN QUERY PLAN for stage {stage_idx}:\n" + "\n".join(lines)
            conn.close()
            return 0.02
        except Exception as e:
            self._last_action_result = f"EXPLAIN failed: {str(e)}"
            conn.close()
            return 0.0

    def _handle_check_output(self, action: SQLAction) -> float:
        """Compare current query output to expected -- the MOST useful diagnostic action.
        
        Includes structural diff hints for pipeline stages so the agent knows
        WHAT is wrong, not just THAT it's wrong.
        """
        stage_idx = self._parse_stage_index(action.target)
        final_idx = len(self._current_sqls) - 1

        if stage_idx > final_idx:
            self._last_action_result = f"Invalid stage {stage_idx}."
            return -0.02

        expected = self._expected_outputs[stage_idx] if stage_idx < len(self._expected_outputs) else []
        expected_preview = format_rows_preview(expected, max_rows=5)
        is_match = False
        current_rows_count = 0
        expected_rows_count = len(expected) if expected else 0

        # Try running current SQL
        conn = build_db()
        cursor = conn.cursor()
        try:
            if self._task["num_stages"] > 1 and stage_idx > 0:
                for i in range(stage_idx):
                    cursor.execute(self._current_sqls[i])
            cursor.execute(self._current_sqls[stage_idx])

            if self._current_sqls[stage_idx].strip().upper().startswith("CREATE"):
                table_name = self._extract_temp_table_name(self._current_sqls[stage_idx])
                if table_name:
                    cursor.execute(f"SELECT * FROM {table_name} ORDER BY 1")
                    cols = [d[0] for d in cursor.description] if cursor.description else []
                    rows = cursor.fetchall()
                    result_dicts = [dict(zip(cols, row)) for row in rows]
                    current_preview = format_rows_preview(result_dicts, max_rows=5)
                    current_rows_count = len(rows)
                    is_match = self._verify_stage(conn, stage_idx)
                    match_indicator = "[OK MATCH]" if is_match else "[X MISMATCH -- needs fix]"
                else:
                    current_preview = "(CREATE statement -- cannot extract table name)"
                    match_indicator = ""
            else:
                cols = [d[0] for d in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                result_dicts = [dict(zip(cols, row)) for row in rows]
                current_preview = format_rows_preview(result_dicts, max_rows=5)
                current_rows_count = len(rows)
                is_match = self._verify_stage(conn, stage_idx)
                match_indicator = "[OK MATCH]" if is_match else "[X MISMATCH -- needs fix]"
        except Exception as e:
            current_preview = f"(Error: {str(e)})"
            match_indicator = "[X ERROR]"
        conn.close()

        # For pipeline CREATE stages with empty expected, compute from correct SQL
        if expected == [] and self._current_sqls[stage_idx].strip().upper().startswith("CREATE"):
            expected_preview = self._get_correct_stage_preview(stage_idx)

        # Build the base comparison
        self._last_action_result = (
            f"=== Stage {stage_idx} Output Comparison {match_indicator} ===\n"
            f"EXPECTED OUTPUT ({expected_rows_count} rows):\n{expected_preview}\n\n"
            f"CURRENT OUTPUT ({current_rows_count} rows):\n{current_preview}"
        )

        # FIX: Add structural diff hints for pipeline stages when mismatched
        if not is_match and self._task and self._task["num_stages"] > 1:
            hints = self._compute_structural_hints(stage_idx)
            if hints:
                self._last_action_result += "\n\n" + "\n".join(hints)

        # FIX 3: Urgency message if agent keeps checking without fixing
        check_key_prefix = f"check_output:{action.target or '0'}"
        recent_checks = sum(
            1 for k in self._action_history[-6:]
            if k.startswith(check_key_prefix)
        )
        recent_fixes = sum(
            1 for k in self._action_history[-6:]
            if k.startswith("apply_fix:")
        )
        if recent_checks >= 2 and recent_fixes == 0:
            self._last_action_result = (
                ">> URGENT: You have checked this stage multiple times without applying a fix. "
                "You have enough diagnostic info. Use apply_fix NOW with your corrected SQL. <<\n\n"
                + self._last_action_result
            )

        return 0.08

    def _handle_use_hint(self, action: SQLAction) -> float:
        """Give the agent a hint (costs reward)."""
        stage_idx = self._parse_stage_index(action.target)
        if stage_idx < len(self._task["hints"]):
            self._hint_used = True
            self._last_action_result = f"[HINT] Stage {stage_idx}: {self._task['hints'][stage_idx]}"
            return -0.1
        else:
            self._last_action_result = f"No hint available for stage {stage_idx}."
            return -0.02

    # ──────────────────── helpers ───────────────────────────

    def _compute_structural_hints(self, stage_idx: int) -> List[str]:
        """Compute structural differences between broken and correct SQL to guide the agent."""
        if not self._task or stage_idx >= len(self._task["correct_sqls"]):
            return []

        broken_sql = self._current_sqls[stage_idx].upper()
        correct_sql = self._task["correct_sqls"][stage_idx].upper()
        
        hints = []
        # Check common differences
        if "SUM(QUANTITY)" in broken_sql and "SUM(AMOUNT)" in correct_sql:
            hints.append("Hint: Check your SUM() column — quantity vs amount")
        if "GROUP BY" in broken_sql and "GROUP BY" in correct_sql:
            broken_gb = broken_sql.split("GROUP BY")[1].split("ORDER BY")[0].strip()
            correct_gb = correct_sql.split("GROUP BY")[1].split("ORDER BY")[0].strip()
            if broken_gb != correct_gb:
                hints.append("Hint: Check your GROUP BY column(s)")
        
        if "ORDER BY" in broken_sql:
            broken_ob = broken_sql[broken_sql.index("ORDER BY"):].split("LIMIT")[0].strip()
            correct_ob = correct_sql[correct_sql.index("ORDER BY"):].split("LIMIT")[0].strip() if "ORDER BY" in correct_sql else ""
            if broken_ob != correct_ob:
                if "ASC" in broken_sql and "DESC" in correct_sql:
                    hints.append("Hint: Check your ORDER BY direction (ASC vs DESC)")
                elif "DESC" in broken_sql and "ASC" in correct_sql:
                    hints.append("Hint: Check your ORDER BY direction (ASC vs DESC)")
                else:
                    hints.append("Hint: Check your ORDER BY clause")
        
        if "LEFT JOIN" in broken_sql and "INNER JOIN" in correct_sql:
            hints.append("Hint: Check your JOIN type")
        
        if "ON E.ID = D.ID" in broken_sql and "ON E.DEPARTMENT_ID = D.ID" in correct_sql:
            hints.append("Hint: Check your JOIN key on the departments table")
        
        return hints

    def _parse_stage_index(self, target: Optional[str]) -> int:
        """Parse stage index from target string, default 0."""
        if target is None:
            return 0
        try:
            return int(target)
        except (ValueError, TypeError):
            return 0

    def _verify_stage(self, conn: sqlite3.Connection, stage_idx: int) -> bool:
        """Check if stage output matches expected."""
        if stage_idx >= len(self._expected_outputs):
            return False

        sql = self._current_sqls[stage_idx]
        if sql.strip().upper().startswith("CREATE"):
            # Run the correct SQL on a fresh DB and compare
            correct_conn = build_db()
            correct_cursor = correct_conn.cursor()
            test_conn = build_db()
            test_cursor = test_conn.cursor()
            try:
                # Run all stages up to and including current on both
                for i in range(stage_idx + 1):
                    correct_cursor.execute(self._task["correct_sqls"][i])
                    test_cursor.execute(self._current_sqls[i])

                # Extract table name from CREATE TEMP TABLE <name> AS ...
                table_name = self._extract_temp_table_name(sql)
                if table_name:
                    correct_cursor.execute(f"SELECT * FROM {table_name} ORDER BY 1")
                    test_cursor.execute(f"SELECT * FROM {table_name} ORDER BY 1")
                    correct_rows = correct_cursor.fetchall()
                    test_rows = test_cursor.fetchall()
                    correct_conn.close()
                    test_conn.close()
                    return self._rows_match(correct_rows, test_rows)
            except Exception:
                pass
            try:
                correct_conn.close()
            except:
                pass
            try:
                test_conn.close()
            except:
                pass
            return False
        else:
            # SELECT query — compare outputs directly
            correct_conn = build_db()
            correct_cursor = correct_conn.cursor()
            test_conn = build_db()
            test_cursor = test_conn.cursor()
            try:
                for i in range(stage_idx):
                    correct_cursor.execute(self._task["correct_sqls"][i])
                    test_cursor.execute(self._current_sqls[i])
                correct_cursor.execute(self._task["correct_sqls"][stage_idx])
                test_cursor.execute(self._current_sqls[stage_idx])
                correct_rows = correct_cursor.fetchall()
                test_rows = test_cursor.fetchall()
                correct_conn.close()
                test_conn.close()
                return self._rows_match(correct_rows, test_rows)
            except Exception:
                try:
                    correct_conn.close()
                except:
                    pass
                try:
                    test_conn.close()
                except:
                    pass
                return False

    def _extract_temp_table_name(self, sql: str) -> Optional[str]:
        """Extract table name from CREATE TEMP TABLE <name> AS ..."""
        upper = sql.upper().strip()
        for prefix in ["CREATE TEMP TABLE ", "CREATE TEMPORARY TABLE "]:
            if upper.startswith(prefix):
                rest = sql.strip()[len(prefix):]
                name = rest.split()[0].strip()
                return name
        return None

    def _rows_match(self, expected_rows: list, actual_rows: list) -> bool:
        """Compare two result sets, tolerating float rounding."""
        if len(expected_rows) != len(actual_rows):
            return False
        for er, ar in zip(expected_rows, actual_rows):
            if len(er) != len(ar):
                return False
            for ev, av in zip(er, ar):
                if isinstance(ev, float) and isinstance(av, float):
                    if abs(ev - av) > 0.01:
                        return False
                elif str(ev) != str(av):
                    return False
        return True

    def _build_expected_preview(self) -> str:
        """Build expected output preview — per-stage for pipeline tasks."""
        if not self._task:
            return ""

        if self._task["num_stages"] == 1:
            # Single-stage: just show the final output
            final_output = self._expected_outputs[-1] if self._expected_outputs else []
            return format_rows_preview(final_output)
        else:
            # FIX 7: Multi-stage pipeline — show all stage previews
            previews = []
            for i in range(self._task["num_stages"]):
                sql = self._task["broken_sqls"][i]
                if sql.strip().upper().startswith("CREATE"):
                    # For CREATE stages, compute expected from correct SQL
                    correct_preview = self._get_correct_stage_preview(i)
                    previews.append(
                        f"--- Stage {i} (CREATE -> verify with check_output or inspect_data) ---\n"
                        f"Expected output:\n{correct_preview}"
                    )
                else:
                    exp = self._expected_outputs[i] if i < len(self._expected_outputs) else []
                    preview = format_rows_preview(exp, max_rows=3)
                    previews.append(f"--- Stage {i} (SELECT) ---\nExpected output:\n{preview}")
            return "\n\n".join(previews)

    def _get_correct_stage_preview(self, stage_idx: int) -> str:
        """Get the expected output preview for a CREATE stage by running the correct SQL."""
        conn = build_db()
        cursor = conn.cursor()
        try:
            # Run all correct SQLs up to this stage
            for i in range(stage_idx + 1):
                cursor.execute(self._task["correct_sqls"][i])

            sql = self._task["correct_sqls"][stage_idx]
            table_name = self._extract_temp_table_name(sql)
            if table_name:
                cursor.execute(f"SELECT * FROM {table_name} ORDER BY 1 LIMIT 5")
                cols = [d[0] for d in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                result_dicts = [dict(zip(cols, row)) for row in rows]
                conn.close()
                return format_rows_preview(result_dicts, max_rows=3)
        except Exception as e:
            pass
        try:
            conn.close()
        except:
            pass
        return "(unable to compute expected — check correct SQL)"

    def _make_observation(self) -> SQLObservation:
        """Build the current observation."""
        stages = []
        for i, sql in enumerate(self._current_sqls):
            stages.append(QueryStageInfo(
                stage_index=i,
                sql=sql,
                status=self._stage_status[i] if i < len(self._stage_status) else "untested",
            ))

        return SQLObservation(
            task_name=self._task_name,
            task_description=self._task["description"] if self._task else "",
            current_queries=stages,
            database_schema=self._schema_text,
            last_action_type=self._last_action_type,
            last_action_result=self._last_action_result,
            expected_output_preview=self._expected_preview,
            steps_taken=self._step_count,
            max_steps=self._task["max_steps"] if self._task else 8,
            fixes_applied=self._fixes_applied,
            total_stages=self._task["num_stages"] if self._task else 1,
            stages_fixed=self._stages_fixed,
            hint_used=self._hint_used,
            done=self._done,
            episode_step=self._step_count,
            last_reward=self._last_reward,
        )

    def grade(self) -> float:
        """
        Deterministic grader: returns score 0.01 – 0.99.

        FIX 1: Removed inverted partial bonus. Score is now:
          - Base: stages_fixed / total_stages (0.01 – 0.99)
          - Efficiency: penalizes extra steps only if something was fixed
          - Hint penalty: -0.05 if hint was used
          - 0 fixes = 0.01 score (no free points)
        """
        if not self._task:
            return 0.01

        total_stages = self._task["num_stages"]

        # Base score: proportion of stages fixed
        base_score = self._stages_fixed / total_stages if total_stages > 0 else 0.0

        # Only apply efficiency penalty if something was actually fixed
        if base_score > 0:
            min_steps = self._task["min_steps"]
            efficiency = max(0.5, 1.0 - (self._step_count - min_steps) * 0.03)
            base_score *= efficiency

        # Hint penalty
        if self._hint_used:
            base_score = max(0.0, base_score - 0.05)

        # Clamp to valid strictly (0, 1) range
        return max(0.01, min(0.99, round(base_score, 4)))


# Module-level singleton
env = SQLDebugEnv()
