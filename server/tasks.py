"""
SQL Debugging Task Definitions — 10 variants per difficulty level.

Each task generates an in-memory SQLite database, a broken query (or pipeline),
and the expected correct output. Seeds control which variant is selected.
"""

import sqlite3
import random
from typing import Dict, List, Tuple, Any, Optional


# ─────────────────────── shared DB builder ───────────────────────

def _build_db() -> sqlite3.Connection:
    """Create an in-memory SQLite DB with realistic tables and seed data."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    c.executescript("""
    CREATE TABLE departments (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        budget REAL NOT NULL,
        location TEXT NOT NULL
    );

    CREATE TABLE employees (
        id INTEGER PRIMARY KEY,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        email TEXT NOT NULL,
        department_id INTEGER REFERENCES departments(id),
        salary REAL NOT NULL,
        hire_date TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 1
    );

    CREATE TABLE projects (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        department_id INTEGER REFERENCES departments(id),
        budget REAL NOT NULL,
        start_date TEXT NOT NULL,
        end_date TEXT,
        status TEXT NOT NULL DEFAULT 'active'
    );

    CREATE TABLE tasks (
        id INTEGER PRIMARY KEY,
        project_id INTEGER REFERENCES projects(id),
        assigned_to INTEGER REFERENCES employees(id),
        title TEXT NOT NULL,
        priority TEXT NOT NULL CHECK(priority IN ('low','medium','high','critical')),
        status TEXT NOT NULL DEFAULT 'open',
        hours_estimated REAL,
        hours_actual REAL DEFAULT 0
    );

    CREATE TABLE sales (
        id INTEGER PRIMARY KEY,
        employee_id INTEGER REFERENCES employees(id),
        product TEXT NOT NULL,
        amount REAL NOT NULL,
        quantity INTEGER NOT NULL,
        sale_date TEXT NOT NULL,
        region TEXT NOT NULL
    );

    -- departments
    INSERT INTO departments VALUES (1,'Engineering',500000,'New York');
    INSERT INTO departments VALUES (2,'Marketing',200000,'San Francisco');
    INSERT INTO departments VALUES (3,'Sales',300000,'Chicago');
    INSERT INTO departments VALUES (4,'HR',150000,'New York');
    INSERT INTO departments VALUES (5,'Finance',250000,'Chicago');

    -- employees
    INSERT INTO employees VALUES (1,'Alice','Smith','alice@co.com',1,95000,'2020-03-15',1);
    INSERT INTO employees VALUES (2,'Bob','Johnson','bob@co.com',1,88000,'2021-06-01',1);
    INSERT INTO employees VALUES (3,'Carol','Williams','carol@co.com',2,72000,'2019-11-20',1);
    INSERT INTO employees VALUES (4,'Dave','Brown','dave@co.com',3,68000,'2022-01-10',1);
    INSERT INTO employees VALUES (5,'Eve','Davis','eve@co.com',3,71000,'2020-08-25',1);
    INSERT INTO employees VALUES (6,'Frank','Miller','frank@co.com',4,65000,'2021-03-30',1);
    INSERT INTO employees VALUES (7,'Grace','Wilson','grace@co.com',1,105000,'2018-05-12',1);
    INSERT INTO employees VALUES (8,'Hank','Moore','hank@co.com',5,82000,'2020-09-01',1);
    INSERT INTO employees VALUES (9,'Ivy','Taylor','ivy@co.com',2,69000,'2022-07-15',0);
    INSERT INTO employees VALUES (10,'Jack','Anderson','jack@co.com',3,73000,'2019-04-22',1);
    INSERT INTO employees VALUES (11,'Karen','Thomas','karen@co.com',1,91000,'2021-01-08',1);
    INSERT INTO employees VALUES (12,'Leo','Jackson','leo@co.com',5,78000,'2020-12-03',1);

    -- projects
    INSERT INTO projects VALUES (1,'Project Alpha',1,100000,'2023-01-01','2023-12-31','completed');
    INSERT INTO projects VALUES (2,'Project Beta',1,150000,'2023-06-01',NULL,'active');
    INSERT INTO projects VALUES (3,'Campaign X',2,50000,'2023-03-01','2023-09-30','completed');
    INSERT INTO projects VALUES (4,'Sales Push Q4',3,75000,'2023-10-01','2023-12-31','active');
    INSERT INTO projects VALUES (5,'HR Revamp',4,30000,'2023-04-01','2023-08-31','completed');
    INSERT INTO projects VALUES (6,'Budget Review',5,20000,'2023-07-01',NULL,'active');

    -- tasks
    INSERT INTO tasks VALUES (1,1,1,'Build API','high','done',40,38);
    INSERT INTO tasks VALUES (2,1,2,'Write tests','medium','done',20,25);
    INSERT INTO tasks VALUES (3,2,7,'Design system','critical','in_progress',60,30);
    INSERT INTO tasks VALUES (4,2,11,'Code review','high','open',15,0);
    INSERT INTO tasks VALUES (5,3,3,'Social media plan','medium','done',30,28);
    INSERT INTO tasks VALUES (6,4,4,'Client outreach','high','in_progress',25,12);
    INSERT INTO tasks VALUES (7,4,5,'Lead follow-up','medium','open',20,0);
    INSERT INTO tasks VALUES (8,4,10,'CRM update','low','done',10,8);
    INSERT INTO tasks VALUES (9,5,6,'Policy update','high','done',35,40);
    INSERT INTO tasks VALUES (10,6,8,'Q3 report','critical','in_progress',50,35);
    INSERT INTO tasks VALUES (11,6,12,'Audit prep','high','open',30,0);
    INSERT INTO tasks VALUES (12,2,1,'Deploy v2','critical','open',20,0);

    -- sales
    INSERT INTO sales VALUES (1,4,'Widget A',1200,10,'2023-10-05','East');
    INSERT INTO sales VALUES (2,5,'Widget B',800,5,'2023-10-12','West');
    INSERT INTO sales VALUES (3,10,'Widget A',1500,12,'2023-10-18','East');
    INSERT INTO sales VALUES (4,4,'Widget C',2000,8,'2023-11-01','Central');
    INSERT INTO sales VALUES (5,5,'Widget A',900,7,'2023-11-10','West');
    INSERT INTO sales VALUES (6,10,'Widget B',1100,9,'2023-11-15','East');
    INSERT INTO sales VALUES (7,4,'Widget A',1800,15,'2023-12-01','Central');
    INSERT INTO sales VALUES (8,5,'Widget C',600,3,'2023-12-05','West');
    INSERT INTO sales VALUES (9,10,'Widget A',2200,18,'2023-12-10','East');
    INSERT INTO sales VALUES (10,4,'Widget B',950,6,'2023-12-20','Central');
    """)
    conn.commit()
    return conn


# ─────────────── EASY: syntax_repair variants ────────────────────

EASY_VARIANTS = [
    {
        "description": "Fix the syntax error: missing comma between selected columns.",
        "broken_sql": "SELECT first_name last_name, salary FROM employees WHERE is_active = 1;",
        "correct_sql": "SELECT first_name, last_name, salary FROM employees WHERE is_active = 1;",
        "hint": "Look at the SELECT column list — are all columns properly separated?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: wrong keyword FORM instead of FROM.",
        "broken_sql": "SELECT name, budget FORM departments WHERE budget > 200000;",
        "correct_sql": "SELECT name, budget FROM departments WHERE budget > 200000;",
        "hint": "Check the SQL keywords carefully — is FROM spelled correctly?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: unmatched parenthesis in WHERE clause.",
        "broken_sql": "SELECT * FROM employees WHERE (salary > 70000 AND department_id = 1;",
        "correct_sql": "SELECT * FROM employees WHERE (salary > 70000 AND department_id = 1);",
        "hint": "Count the opening and closing parentheses in the WHERE clause.",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: missing closing quote in string literal.",
        "broken_sql": "SELECT * FROM departments WHERE location = 'New York;",
        "correct_sql": "SELECT * FROM departments WHERE location = 'New York';",
        "hint": "Check the string literals — are all quotes properly closed?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: using WHERE instead of HAVING with GROUP BY.",
        "broken_sql": "SELECT department_id, COUNT(*) as cnt FROM employees GROUP BY department_id WHERE cnt > 2;",
        "correct_sql": "SELECT department_id, COUNT(*) as cnt FROM employees GROUP BY department_id HAVING cnt > 2;",
        "hint": "When filtering on aggregated values after GROUP BY, which keyword should you use?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: missing AS keyword in subquery alias.",
        "broken_sql": "SELECT d.name, sub.total FROM departments d JOIN (SELECT department_id, SUM(salary) total FROM employees GROUP BY department_id) sub ON d.id = sub.department_id;",
        "correct_sql": "SELECT d.name, sub.total FROM departments d JOIN (SELECT department_id, SUM(salary) AS total FROM employees GROUP BY department_id) sub ON d.id = sub.department_id;",
        "hint": "Check if column aliases in the subquery use proper AS keyword.",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: ORDER BY references non-existent alias.",
        "broken_sql": "SELECT first_name, salary FROM employees ORDER BY full_name;",
        "correct_sql": "SELECT first_name, salary FROM employees ORDER BY first_name;",
        "hint": "The ORDER BY references a column — does that column exist in the SELECT or the table?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: SELCT typo in keyword.",
        "broken_sql": "SELCT name, status FROM projects WHERE status = 'active';",
        "correct_sql": "SELECT name, status FROM projects WHERE status = 'active';",
        "hint": "Is the first SQL keyword spelled correctly?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: missing ON clause in JOIN.",
        "broken_sql": "SELECT e.first_name, d.name FROM employees e JOIN departments d WHERE e.department_id = d.id;",
        "correct_sql": "SELECT e.first_name, d.name FROM employees e JOIN departments d ON e.department_id = d.id;",
        "hint": "JOINs need an ON clause to specify the join condition — is WHERE the right keyword here?",
        "min_steps": 2,
    },
    {
        "description": "Fix the syntax error: double comma in SELECT list.",
        "broken_sql": "SELECT name,, budget FROM departments;",
        "correct_sql": "SELECT name, budget FROM departments;",
        "hint": "Look at the punctuation between column names in the SELECT clause.",
        "min_steps": 2,
    },
]


# ─────────────── MEDIUM: logic_repair variants ───────────────────

MEDIUM_VARIANTS = [
    {
        "description": "The query should return total salary per department but it's missing a GROUP BY column, causing wrong results. Fix the logic.",
        "broken_sql": "SELECT d.name, d.location, SUM(e.salary) AS total_salary FROM employees e JOIN departments d ON e.department_id = d.id GROUP BY d.name;",
        "correct_sql": "SELECT d.name, d.location, SUM(e.salary) AS total_salary FROM employees e JOIN departments d ON e.department_id = d.id GROUP BY d.name, d.location;",
        "hint": "When you SELECT non-aggregated columns, all of them must be in GROUP BY.",
        "min_steps": 3,
    },
    {
        "description": "The query should show only active employees but uses wrong comparison operator (= 0 instead of = 1). Fix it.",
        "broken_sql": "SELECT first_name, last_name, salary FROM employees WHERE is_active = 0 ORDER BY salary DESC;",
        "correct_sql": "SELECT first_name, last_name, salary FROM employees WHERE is_active = 1 ORDER BY salary DESC;",
        "hint": "Check the WHERE condition — what does is_active=0 vs is_active=1 mean?",
        "min_steps": 3,
    },
    {
        "description": "The query should find employees earning above the company average, but it compares with a hardcoded wrong value. Use a subquery instead.",
        "broken_sql": "SELECT first_name, last_name, salary FROM employees WHERE salary > 50000 AND is_active = 1;",
        "correct_sql": "SELECT first_name, last_name, salary FROM employees WHERE salary > (SELECT AVG(salary) FROM employees) AND is_active = 1;",
        "hint": "The threshold for 'above average' shouldn't be hardcoded — compute the average dynamically.",
        "min_steps": 3,
    },
    {
        "description": "The query uses LEFT JOIN but should use INNER JOIN, causing NULL department names in results.",
        "broken_sql": "SELECT e.first_name, e.last_name, d.name AS dept FROM employees e LEFT JOIN departments d ON e.department_id = d.id WHERE e.is_active = 1 ORDER BY d.name;",
        "correct_sql": "SELECT e.first_name, e.last_name, d.name AS dept FROM employees e INNER JOIN departments d ON e.department_id = d.id WHERE e.is_active = 1 ORDER BY d.name;",
        "hint": "Consider whether employees without departments should appear. Which JOIN type excludes unmatched rows?",
        "min_steps": 3,
    },
    {
        "description": "The query counts ALL tasks per project but should only count OPEN tasks. Fix the WHERE clause.",
        "broken_sql": "SELECT p.name, COUNT(t.id) AS open_tasks FROM projects p LEFT JOIN tasks t ON p.id = t.project_id GROUP BY p.name ORDER BY open_tasks DESC;",
        "correct_sql": "SELECT p.name, COUNT(t.id) AS open_tasks FROM projects p LEFT JOIN tasks t ON p.id = t.project_id AND t.status = 'open' GROUP BY p.name ORDER BY open_tasks DESC;",
        "hint": "The query counts all tasks — how do you filter to only 'open' tasks in a LEFT JOIN?",
        "min_steps": 3,
    },
    {
        "description": "Sales query uses SUM(quantity) but should use SUM(amount) to get revenue. Fix the aggregation.",
        "broken_sql": "SELECT product, SUM(quantity) AS total_revenue FROM sales GROUP BY product ORDER BY total_revenue DESC;",
        "correct_sql": "SELECT product, SUM(amount) AS total_revenue FROM sales GROUP BY product ORDER BY total_revenue DESC;",
        "hint": "Check what column is being aggregated — is quantity the same as revenue?",
        "min_steps": 3,
    },
    {
        "description": "The query should show departments with average salary above 75000, but the HAVING condition is backwards (<= instead of >).",
        "broken_sql": "SELECT d.name, AVG(e.salary) AS avg_salary FROM employees e JOIN departments d ON e.department_id = d.id GROUP BY d.name HAVING avg_salary <= 75000;",
        "correct_sql": "SELECT d.name, AVG(e.salary) AS avg_salary FROM employees e JOIN departments d ON e.department_id = d.id GROUP BY d.name HAVING avg_salary > 75000;",
        "hint": "Look at the HAVING condition — does <= match the requirement of 'above 75000'?",
        "min_steps": 3,
    },
    {
        "description": "Task completion query divides hours wrong: should be actual/estimated but does estimated/actual.",
        "broken_sql": "SELECT t.title, p.name AS project, ROUND(t.hours_estimated * 1.0 / t.hours_actual, 2) AS completion_ratio FROM tasks t JOIN projects p ON t.project_id = p.id WHERE t.hours_actual > 0 ORDER BY completion_ratio DESC;",
        "correct_sql": "SELECT t.title, p.name AS project, ROUND(t.hours_actual * 1.0 / t.hours_estimated, 2) AS completion_ratio FROM tasks t JOIN projects p ON t.project_id = p.id WHERE t.hours_actual > 0 ORDER BY completion_ratio DESC;",
        "hint": "Completion ratio = actual / estimated, but the query has the fraction inverted.",
        "min_steps": 3,
    },
    {
        "description": "The DISTINCT is missing, causing duplicate employee names when they have multiple sales.",
        "broken_sql": "SELECT e.first_name, e.last_name, d.name AS department FROM employees e JOIN departments d ON e.department_id = d.id JOIN sales s ON e.id = s.employee_id WHERE s.amount > 500 ORDER BY e.last_name;",
        "correct_sql": "SELECT DISTINCT e.first_name, e.last_name, d.name AS department FROM employees e JOIN departments d ON e.department_id = d.id JOIN sales s ON e.id = s.employee_id WHERE s.amount > 500 ORDER BY e.last_name;",
        "hint": "Employees with multiple qualifying sales appear multiple times. How do you eliminate duplicates?",
        "min_steps": 3,
    },
    {
        "description": "Query joins on wrong column — uses project_id instead of department_id to link employees to departments.",
        "broken_sql": "SELECT e.first_name, d.name AS department, e.salary FROM employees e JOIN departments d ON e.id = d.id WHERE e.salary > 80000;",
        "correct_sql": "SELECT e.first_name, d.name AS department, e.salary FROM employees e JOIN departments d ON e.department_id = d.id WHERE e.salary > 80000;",
        "hint": "Check the JOIN condition — which column in employees references departments?",
        "min_steps": 3,
    },
]


# ─────────────── HARD: pipeline_repair variants ──────────────────

HARD_VARIANTS = [
    {
        "description": "3-stage ETL pipeline for quarterly sales report. Stage 1 aggregates sales by employee, Stage 2 joins with employee details, Stage 3 creates the final ranked report. Multiple bugs across stages.",
        "broken_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT employee_id, SUM(quantity) AS total_revenue, COUNT(*) AS num_sales FROM sales GROUP BY employee_id;",
            "CREATE TEMP TABLE stage2 AS SELECT s.employee_id, e.first_name, e.last_name, d.name AS department, s.total_revenue, s.num_sales FROM stage1 s LEFT JOIN employees e ON s.employee_id = e.id LEFT JOIN departments d ON e.id = d.id;",
            "SELECT department, first_name, last_name, total_revenue, RANK() OVER (PARTITION BY department ORDER BY total_revenue ASC) AS dept_rank FROM stage2 WHERE total_revenue > 0 ORDER BY department, dept_rank;",
        ],
        "correct_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT employee_id, SUM(amount) AS total_revenue, COUNT(*) AS num_sales FROM sales GROUP BY employee_id;",
            "CREATE TEMP TABLE stage2 AS SELECT s.employee_id, e.first_name, e.last_name, d.name AS department, s.total_revenue, s.num_sales FROM stage1 s INNER JOIN employees e ON s.employee_id = e.id INNER JOIN departments d ON e.department_id = d.id;",
            "SELECT department, first_name, last_name, total_revenue, RANK() OVER (PARTITION BY department ORDER BY total_revenue DESC) AS dept_rank FROM stage2 WHERE total_revenue > 0 ORDER BY department, dept_rank;",
        ],
        "hints": [
            "Stage 1: Should SUM quantity or amount for revenue?",
            "Stage 2: Check the JOIN condition between employees and departments — which column links them?",
            "Stage 3: For ranking top performers, should ORDER BY be ASC or DESC?",
        ],
        "min_steps": 5,
    },
    {
        "description": "3-stage pipeline for project health dashboard. Stage 1 computes task stats per project, Stage 2 joins project metadata, Stage 3 generates the health score. Bugs in aggregation and join logic.",
        "broken_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT project_id, COUNT(*) AS total_tasks, SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_tasks, SUM(hours_estimated) AS est_hours, SUM(hours_actual) AS act_hours FROM tasks GROUP BY assigned_to;",
            "CREATE TEMP TABLE stage2 AS SELECT p.name AS project_name, p.status AS project_status, p.budget, s.total_tasks, s.done_tasks, s.est_hours, s.act_hours FROM stage1 s JOIN projects p ON s.project_id = p.id;",
            "SELECT project_name, project_status, total_tasks, done_tasks, ROUND(done_tasks * 1.0 / total_tasks, 2) AS completion_pct, ROUND(act_hours * 1.0 / est_hours, 2) AS hour_ratio FROM stage2 WHERE total_tasks > 0 ORDER BY completion_pct;",
        ],
        "correct_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT project_id, COUNT(*) AS total_tasks, SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_tasks, SUM(hours_estimated) AS est_hours, SUM(hours_actual) AS act_hours FROM tasks GROUP BY project_id;",
            "CREATE TEMP TABLE stage2 AS SELECT p.name AS project_name, p.status AS project_status, p.budget, s.total_tasks, s.done_tasks, s.est_hours, s.act_hours FROM stage1 s JOIN projects p ON s.project_id = p.id;",
            "SELECT project_name, project_status, total_tasks, done_tasks, ROUND(done_tasks * 1.0 / total_tasks, 2) AS completion_pct, ROUND(act_hours * 1.0 / est_hours, 2) AS hour_ratio FROM stage2 WHERE total_tasks > 0 ORDER BY completion_pct DESC;",
        ],
        "hints": [
            "Stage 1: GROUP BY should match what you're aggregating per — project or assignee?",
            "Stage 2: This stage looks correct, but verify the JOIN condition.",
            "Stage 3: For a dashboard, you'd want to see highest completion first. Check ORDER BY direction.",
        ],
        "min_steps": 5,
    },
    {
        "description": "3-stage pipeline for department budget utilization report. Stage 1 sums employee costs, Stage 2 sums project costs, Stage 3 compares budgets. Bugs in filters, joins, and calculations.",
        "broken_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT department_id, SUM(salary) AS total_salaries, COUNT(*) AS headcount FROM employees GROUP BY department_id;",
            "CREATE TEMP TABLE stage2 AS SELECT department_id, SUM(budget) AS total_project_budget, COUNT(*) AS num_projects FROM projects WHERE status = 'completed' GROUP BY department_id;",
            "SELECT d.name, d.budget AS dept_budget, COALESCE(s1.total_salaries, 0) AS salary_cost, COALESCE(s2.total_project_budget, 0) AS project_cost, ROUND((COALESCE(s1.total_salaries, 0) + COALESCE(s2.total_project_budget, 0)) / d.budget, 2) AS utilization FROM departments d LEFT JOIN stage1 s1 ON d.id = s1.department_id LEFT JOIN stage2 s2 ON d.id = s2.department_id ORDER BY utilization;",
        ],
        "correct_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT department_id, SUM(salary) AS total_salaries, COUNT(*) AS headcount FROM employees WHERE is_active = 1 GROUP BY department_id;",
            "CREATE TEMP TABLE stage2 AS SELECT department_id, SUM(budget) AS total_project_budget, COUNT(*) AS num_projects FROM projects GROUP BY department_id;",
            "SELECT d.name, d.budget AS dept_budget, COALESCE(s1.total_salaries, 0) AS salary_cost, COALESCE(s2.total_project_budget, 0) AS project_cost, ROUND((COALESCE(s1.total_salaries, 0) + COALESCE(s2.total_project_budget, 0)) * 1.0 / d.budget, 2) AS utilization FROM departments d LEFT JOIN stage1 s1 ON d.id = s1.department_id LEFT JOIN stage2 s2 ON d.id = s2.department_id ORDER BY utilization DESC;",
        ],
        "hints": [
            "Stage 1: Should inactive employees be included in salary costs?",
            "Stage 2: Should utilization only count completed projects, or all projects?",
            "Stage 3: Integer division might truncate results. Also consider ORDER BY direction.",
        ],
        "min_steps": 5,
    },
    {
        "description": "3-stage pipeline for employee performance scoring. Stage 1 gathers task metrics, Stage 2 gathers sales metrics, Stage 3 combines into a final score. Multiple logic bugs.",
        "broken_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT assigned_to AS employee_id, COUNT(*) AS tasks_completed, SUM(hours_actual) AS total_hours FROM tasks WHERE status = 'open' GROUP BY assigned_to;",
            "CREATE TEMP TABLE stage2 AS SELECT employee_id, SUM(amount) AS total_sales, COUNT(*) AS num_deals FROM sales GROUP BY product;",
            "SELECT e.first_name, e.last_name, COALESCE(s1.tasks_completed, 0) AS tasks_done, COALESCE(s2.total_sales, 0) AS sales_revenue, COALESCE(s1.tasks_completed, 0) * 10 + COALESCE(s2.total_sales, 0) / 1000 AS perf_score FROM employees e LEFT JOIN stage1 s1 ON e.id = s1.employee_id LEFT JOIN stage2 s2 ON e.id = s2.employee_id WHERE e.is_active = 1 ORDER BY perf_score;",
        ],
        "correct_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT assigned_to AS employee_id, COUNT(*) AS tasks_completed, SUM(hours_actual) AS total_hours FROM tasks WHERE status = 'done' GROUP BY assigned_to;",
            "CREATE TEMP TABLE stage2 AS SELECT employee_id, SUM(amount) AS total_sales, COUNT(*) AS num_deals FROM sales GROUP BY employee_id;",
            "SELECT e.first_name, e.last_name, COALESCE(s1.tasks_completed, 0) AS tasks_done, COALESCE(s2.total_sales, 0) AS sales_revenue, COALESCE(s1.tasks_completed, 0) * 10 + COALESCE(s2.total_sales, 0) / 1000 AS perf_score FROM employees e LEFT JOIN stage1 s1 ON e.id = s1.employee_id LEFT JOIN stage2 s2 ON e.id = s2.employee_id WHERE e.is_active = 1 ORDER BY perf_score DESC;",
        ],
        "hints": [
            "Stage 1: 'tasks_completed' should count completed tasks, not open ones. Check the WHERE.",
            "Stage 2: GROUP BY should be by employee, not by product.",
            "Stage 3: Top performers should appear first. Check ORDER BY direction.",
        ],
        "min_steps": 5,
    },
    {
        "description": "3-stage pipeline for regional sales analysis. Stage 1 aggregates by region, Stage 2 adds rankings, Stage 3 filters top performers. Bugs in aggregation and filtering.",
        "broken_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT region, product, SUM(quantity) AS total_sold, SUM(amount) AS total_revenue FROM sales GROUP BY region;",
            "CREATE TEMP TABLE stage2 AS SELECT region, product, total_sold, total_revenue, RANK() OVER (PARTITION BY region ORDER BY total_revenue ASC) AS product_rank FROM stage1;",
            "SELECT region, product, total_revenue, product_rank FROM stage2 WHERE product_rank <= 3 ORDER BY region, product_rank;",
        ],
        "correct_sqls": [
            "CREATE TEMP TABLE stage1 AS SELECT region, product, SUM(quantity) AS total_sold, SUM(amount) AS total_revenue FROM sales GROUP BY region, product;",
            "CREATE TEMP TABLE stage2 AS SELECT region, product, total_sold, total_revenue, RANK() OVER (PARTITION BY region ORDER BY total_revenue DESC) AS product_rank FROM stage1;",
            "SELECT region, product, total_revenue, product_rank FROM stage2 WHERE product_rank <= 3 ORDER BY region, product_rank;",
        ],
        "hints": [
            "Stage 1: You SELECT both region AND product, but only GROUP BY region. What's missing?",
            "Stage 2: Ranking top products — should highest revenue be rank 1 (DESC) or rank last (ASC)?",
            "Stage 3: This stage looks correct as written.",
        ],
        "min_steps": 4,
    },
]


def get_task(task_name: str, seed: Optional[int] = None) -> Dict[str, Any]:
    """
    Return a task definition dict for the given task name and seed.
    
    Returns:
        {
            "task_name": str,
            "description": str,
            "broken_sqls": List[str],     # 1 for easy/medium, 3 for hard
            "correct_sqls": List[str],
            "hints": List[str],
            "min_steps": int,
            "max_steps": int,
            "num_stages": int,
        }
    """
    if seed is not None:
        rng = random.Random(seed)
    else:
        rng = random.Random()

    if task_name == "syntax_repair":
        variant = rng.choice(EASY_VARIANTS)
        return {
            "task_name": task_name,
            "description": variant["description"],
            "broken_sqls": [variant["broken_sql"]],
            "correct_sqls": [variant["correct_sql"]],
            "hints": [variant["hint"]],
            "min_steps": variant["min_steps"],
            "max_steps": 8,
            "num_stages": 1,
        }
    elif task_name == "logic_repair":
        variant = rng.choice(MEDIUM_VARIANTS)
        return {
            "task_name": task_name,
            "description": variant["description"],
            "broken_sqls": [variant["broken_sql"]],
            "correct_sqls": [variant["correct_sql"]],
            "hints": [variant["hint"]],
            "min_steps": variant["min_steps"],
            "max_steps": 12,
            "num_stages": 1,
        }
    elif task_name == "pipeline_repair":
        variant = rng.choice(HARD_VARIANTS)
        return {
            "task_name": task_name,
            "description": variant["description"],
            "broken_sqls": variant["broken_sqls"],
            "correct_sqls": variant["correct_sqls"],
            "hints": variant["hints"],
            "min_steps": variant["min_steps"],
            "max_steps": 20,
            "num_stages": 3,
        }
    else:
        raise ValueError(f"Unknown task: {task_name}")


def build_db() -> sqlite3.Connection:
    """Public wrapper so env.py can import it."""
    return _build_db()


def get_schema_text(conn: sqlite3.Connection) -> str:
    """Return human-readable schema for all tables."""
    cursor = conn.cursor()
    cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;")
    rows = cursor.fetchall()
    lines = []
    for row in rows:
        lines.append(f"-- {row[0]}")
        lines.append(row[1] + ";")
        lines.append("")
    return "\n".join(lines)


def get_expected_output(conn: sqlite3.Connection, correct_sqls: List[str]) -> List[List[Dict[str, Any]]]:
    """Execute the correct SQL(s) and return expected output per stage.
    
    For CREATE stages, queries the temp table to get the actual expected data
    (instead of returning empty list).
    """
    results = []
    temp_conn = _build_db()  # fresh db to avoid contamination
    cursor = temp_conn.cursor()
    for sql in correct_sqls:
        try:
            cursor.execute(sql)
            if sql.strip().upper().startswith("CREATE"):
                # Extract temp table name and query it for expected data
                table_name = _extract_temp_table_name(sql)
                if table_name:
                    try:
                        cursor.execute(f"SELECT * FROM {table_name} ORDER BY 1")
                        cols = [d[0] for d in cursor.description] if cursor.description else []
                        rows = cursor.fetchall()
                        results.append([dict(zip(cols, row)) for row in rows])
                    except Exception:
                        results.append([])
                else:
                    results.append([])
            else:
                cols = [d[0] for d in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                results.append([dict(zip(cols, row)) for row in rows])
        except Exception as e:
            results.append([{"error": str(e)}])
    temp_conn.close()
    return results


def _extract_temp_table_name(sql: str) -> Optional[str]:
    """Extract table name from CREATE TEMP TABLE <name> AS ..."""
    upper = sql.upper().strip()
    for prefix in ["CREATE TEMP TABLE ", "CREATE TEMPORARY TABLE "]:
        if upper.startswith(prefix):
            rest = sql.strip()[len(prefix):]
            name = rest.split()[0].strip()
            return name
    return None


def format_rows_preview(rows: List[Dict[str, Any]], max_rows: int = 3) -> str:
    """Format result rows as a readable string preview."""
    if not rows:
        return "(no rows)"
    lines = []
    cols = list(rows[0].keys())
    lines.append(" | ".join(cols))
    lines.append("-" * len(lines[0]))
    for row in rows[:max_rows]:
        lines.append(" | ".join(str(row.get(c, "")) for c in cols))
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows)} rows total)")
    return "\n".join(lines)
